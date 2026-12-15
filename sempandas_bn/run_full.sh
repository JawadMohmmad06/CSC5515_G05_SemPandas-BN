#!/usr/bin/env bash
# SemPandas-BN FULL run (final results) on one RunPod A100 80GB.
#   01 teacher data (SP_N_CSV tables)  02 split + dedup  03 bring in the human TEST set (with leak checks)
#   04 QLoRA x 3 training seeds        05 evaluate students on human + synthetic tests
#   05b teacher (Baseline B) on human   06 report     07 DS-1000 regression check
#   08 multi-model voting on human + synthetic tests   09 voting analysis   10 final report + manifest
# Human questions are TEST ONLY: stage 03 runs after training data is fixed and nothing reads them for training.
# SP_SMOKE=1 runs a tiny version end-to-end (few tables, short training, few items) to test the pipeline cheaply.
set -uo pipefail
export SP_ROOT=${SP_ROOT:-/workspace/run}
export HF_HOME=${HF_HOME:-/workspace/hf}
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false
CODE_DIR=$(cd "$(dirname "$0")" && pwd)
HUMAN_SRC=${SP_HUMAN_SRC:-$CODE_DIR/../human_upload}
cd "$CODE_DIR"
mkdir -p "$SP_ROOT/logs" "$SP_ROOT/results/vote"
PIPE="$SP_ROOT/logs/00_pipeline.log"
rm -f "$SP_ROOT/DONE" "$SP_ROOT/FAILED"

if [ "${SP_SMOKE:-0}" = "1" ]; then
  export SP_N_CSV=${SP_N_CSV:-14} SP_Q_PER_CSV=${SP_Q_PER_CSV:-8}
  EPOCHS=0.3; SEEDS="1 2"; LIMIT=12; DS_LIMIT=20
  VOTE_MEMBERS=${VOTE_MEMBERS:-"ft3b base3b qwen3_4b"}
else
  export SP_N_CSV=${SP_N_CSV:-200} SP_Q_PER_CSV=${SP_Q_PER_CSV:-20}
  EPOCHS=2; SEEDS="1 2 3"; LIMIT=0; DS_LIMIT=0
  VOTE_MEMBERS=${VOTE_MEMBERS:-"ft3b base3b coder7b qwen3_4b phi4mini granite8b"}
fi

say() { echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') | $*" | tee -a "$PIPE"; }
stage() {   # stage <name> <command...>   -- a failure stops the run
  local name=$1; shift
  say "STAGE START: $name"
  local t0=$(date +%s)
  if "$@" >> "$SP_ROOT/logs/${name}.stdout.log" 2>&1; then
    say "STAGE END:   $name  (ok, $(( ($(date +%s) - t0) / 60 )) min)"
  else
    say "STAGE FAILED: $name  (see logs/${name}.stdout.log)"
    tail -n 40 "$SP_ROOT/logs/${name}.stdout.log" | tee -a "$PIPE"
    touch "$SP_ROOT/FAILED"; exit 1
  fi
}
soft() {    # soft <name> <command...>    -- extra analyses: a failure is recorded but the run continues
  local name=$1; shift
  say "STAGE START: $name (optional)"
  local t0=$(date +%s)
  if "$@" >> "$SP_ROOT/logs/${name}.stdout.log" 2>&1; then
    say "STAGE END:   $name  (ok, $(( ($(date +%s) - t0) / 60 )) min)"
  else
    say "STAGE FAILED (optional, run continues): $name  (see logs/${name}.stdout.log)"
    tail -n 20 "$SP_ROOT/logs/${name}.stdout.log" | tee -a "$PIPE"
    echo "$name" >> "$SP_ROOT/OPTIONAL_FAILED"
  fi
}

# ---- proof of environment ----
for v in RUNPOD_POD_ID RUNPOD_GPU_COUNT RUNPOD_DC_ID RUNPOD_PUBLIC_IP; do
  if [ -z "${!v:-}" ] && [ -r /proc/1/environ ]; then
    export "$v=$(tr '\0' '\n' < /proc/1/environ | grep "^$v=" | cut -d= -f2-)"
  fi
done
{
  echo "=== SemPandas-BN FULL run ==="
  echo "date_utc:      $(date -u '+%Y-%m-%d %H:%M:%S')"
  echo "runpod_pod_id: ${RUNPOD_POD_ID:-unknown}"
  echo "runpod_gpu:    ${RUNPOD_GPU_COUNT:-?} x $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  echo "smoke:         ${SP_SMOKE:-0}   N_CSV=$SP_N_CSV  Q_PER_CSV=$SP_Q_PER_CSV  epochs=$EPOCHS  seeds=$SEEDS"
  echo "vote members:  $VOTE_MEMBERS"
  echo "hostname:      $(hostname)"
  echo "python:        $(python --version 2>&1)"
  echo "--- nvidia-smi ---"; nvidia-smi
  echo "--- cpu/mem ---"; nproc; free -g
  echo "--- key packages ---"
  pip list 2>/dev/null | grep -iE "^(torch|vllm|transformers|peft|bitsandbytes|pandas|numpy|scikit-learn|datasketch|faker|accelerate|datasets) "
  echo "--- code checksums ---"; sha256sum "$CODE_DIR"/*.py "$CODE_DIR"/*.sh
  echo "--- human test set checksums (uploaded) ---"; sha256sum "$HUMAN_SRC"/human.jsonl "$HUMAN_SRC"/tables/*.csv
} > "$SP_ROOT/logs/00_environment.txt" 2>&1
say "environment recorded -> logs/00_environment.txt"

nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,power.draw \
  --format=csv -l 30 > "$SP_ROOT/logs/gpu_utilization.csv" 2>&1 &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null' EXIT

# download the voting members + DS-1000 in the background while the teacher works
VOTE_MEMBERS="$VOTE_MEMBERS" python - > "$SP_ROOT/logs/00_background_download.log" 2>&1 <<'EOF' &
import os
from vote_generate import MEMBERS
from huggingface_hub import snapshot_download
want = os.environ["VOTE_MEMBERS"].split()
done = set()
for k in want:
    m = MEMBERS[k]
    if (m["model"], m["rev"]) in done: continue
    p = snapshot_download(m["model"], revision=m["rev"], allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.py"])
    done.add((m["model"], m["rev"])); print("downloaded", k, m["model"], m["rev"], p, flush=True)
from datasets import load_dataset
load_dataset("xlangai/DS-1000", split="test"); print("downloaded DS-1000", flush=True)
EOF
DL_PID=$!

ADAPTERS=""; for s in $SEEDS; do ADAPTERS="$ADAPTERS $s=$SP_ROOT/models/qlora_seed$s"; done
LIM=""; [ "$LIMIT" != "0" ] && LIM="--limit $LIMIT"
DSL=""; [ "$DS_LIMIT" != "0" ] && DSL="--limit $DS_LIMIT"

say "PIPELINE START (N_CSV=$SP_N_CSV, Q_PER_CSV=$SP_Q_PER_CSV, seeds=$SEEDS)"
stage 01_teacher_generate python teacher_generate.py
stage 02_split_dedup      python split_dedup.py
stage 03_pack_human       python pack_human.py "$HUMAN_SRC"
for s in $SEEDS; do
  stage 04_train_qlora_seed$s python train_qlora.py --seed $s --epochs $EPOCHS
done
stage 05_evaluate         python evaluate.py --splits test_unseen test_seen --seeds 1 2 3 \
                                 --human "$SP_ROOT/data/human.jsonl" --adapters $ADAPTERS $LIM
stage 05b_evaluate_teacher python evaluate.py --teacher --human "$SP_ROOT/data/human.jsonl" --seeds 1 2 3 \
                                 --out teacher_results.jsonl $LIM
stage 06_report           python report.py
wait $DL_PID; say "background downloads finished (see logs/00_background_download.log)"
soft  07_ds1000           python ds1000_check.py --adapters $ADAPTERS $DSL
for m in $VOTE_MEMBERS; do
  soft 08_vote_$m         python vote_generate.py --member $m --splits dev test_unseen test_seen human \
                                 --adapter "$SP_ROOT/models/qlora_seed1" $LIM
done
soft  09_vote_analyze     python vote_analyze.py
stage 10_report_final     python report.py
say "PIPELINE DONE"
touch "$SP_ROOT/DONE"
