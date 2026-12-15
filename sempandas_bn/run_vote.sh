#!/usr/bin/env bash
# SemPandas-BN novelty run: multi-model execution-voting agent on one RunPod GPU pod.
# Needs the pilot outputs in $SP_ROOT: data/ (splits + tables), models/qlora_seed1, results/fewshot_examples.json
# Writes: results/vote/ (per-member candidates, VOTE_RESULTS.md, figures), logs/ (every stage + tool call).
set -uo pipefail
export SP_ROOT=${SP_ROOT:-/workspace/run}
export HF_HOME=${HF_HOME:-/workspace/hf}
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false
CODE_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$CODE_DIR"
mkdir -p "$SP_ROOT/logs" "$SP_ROOT/results/vote"
PIPE="$SP_ROOT/logs/10_vote_pipeline.log"
rm -f "$SP_ROOT/VOTE_DONE" "$SP_ROOT/VOTE_FAILED"
MEMBERS=${VOTE_MEMBERS:-"ft3b base3b coder7b qwen3_4b phi4mini granite8b"}
LIMIT=${VOTE_LIMIT:-0}

say() { echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') | $*" | tee -a "$PIPE"; }
stage() {
  local name=$1; shift
  say "STAGE START: $name"
  local t0=$(date +%s)
  if "$@" >> "$SP_ROOT/logs/${name}.stdout.log" 2>&1; then
    say "STAGE END:   $name  (ok, $(( ($(date +%s) - t0) / 60 )) min)"
  else
    say "STAGE FAILED: $name  (see logs/${name}.stdout.log)"
    tail -n 30 "$SP_ROOT/logs/${name}.stdout.log" | tee -a "$PIPE"
    return 1
  fi
}

for v in RUNPOD_POD_ID RUNPOD_GPU_COUNT RUNPOD_DC_ID; do
  if [ -z "${!v:-}" ] && [ -r /proc/1/environ ]; then
    export "$v=$(tr '\0' '\n' < /proc/1/environ | grep "^$v=" | cut -d= -f2-)"
  fi
done
{
  echo "=== SemPandas-BN multi-model voting run ==="
  echo "date_utc:      $(date -u '+%Y-%m-%d %H:%M:%S')"
  echo "runpod_pod_id: ${RUNPOD_POD_ID:-unknown}"
  echo "runpod_gpu:    ${RUNPOD_GPU_COUNT:-?} x $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  echo "members:       $MEMBERS   (limit=$LIMIT)"
  echo "--- nvidia-smi ---"; nvidia-smi
  echo "--- cpu/mem ---"; nproc; free -g
  echo "--- key packages ---"
  pip list 2>/dev/null | grep -iE "^(torch|vllm|transformers|pandas|numpy|matplotlib) "
  echo "--- code checksums ---"; sha256sum "$CODE_DIR"/*.py "$CODE_DIR"/*.sh
  echo "--- input checksums ---"; sha256sum "$SP_ROOT"/data/{dev,test_unseen,test_seen}.jsonl \
      "$SP_ROOT"/models/qlora_seed1/adapter_model.safetensors "$SP_ROOT"/results/fewshot_examples.json
} > "$SP_ROOT/logs/10_vote_environment.txt" 2>&1
say "environment recorded -> logs/10_vote_environment.txt"

nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,power.draw \
  --format=csv -l 30 > "$SP_ROOT/logs/vote_gpu_utilization.csv" 2>&1 &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null' EXIT

# download every member's weights up front (in the background, in order) so GPU time is not spent waiting
python - > "$SP_ROOT/logs/10_vote_download.log" 2>&1 <<'EOF' &
from vote_generate import MEMBERS
from huggingface_hub import snapshot_download
done = set()
for k, m in MEMBERS.items():
    if (m["model"], m["rev"]) in done: continue
    p = snapshot_download(m["model"], revision=m["rev"], allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.py"])
    done.add((m["model"], m["rev"])); print("downloaded", m["model"], m["rev"], p, flush=True)
EOF

say "VOTE PIPELINE START"
FAILED=0
for m in $MEMBERS; do
  stage "11_vote_${m}" python vote_generate.py --member "$m" --limit "$LIMIT" || FAILED=1
done
stage 12_vote_analyze python vote_analyze.py || FAILED=1
if [ "$FAILED" = 0 ]; then say "VOTE PIPELINE DONE"; touch "$SP_ROOT/VOTE_DONE"
else say "VOTE PIPELINE FINISHED WITH FAILURES"; touch "$SP_ROOT/VOTE_FAILED"; fi
