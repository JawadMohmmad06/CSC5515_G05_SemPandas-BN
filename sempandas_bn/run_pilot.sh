#!/usr/bin/env bash
# SemPandas-BN pilot: full pipeline on one RunPod GPU pod.
# Writes everything under $SP_ROOT (default /workspace/run): data/, logs/, models/, results/.
set -uo pipefail
export SP_ROOT=${SP_ROOT:-/workspace/run}
export HF_HOME=${HF_HOME:-/workspace/hf}
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false
CODE_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$CODE_DIR"
mkdir -p "$SP_ROOT/logs" "$SP_ROOT/results"
PIPE="$SP_ROOT/logs/00_pipeline.log"
rm -f "$SP_ROOT/DONE" "$SP_ROOT/FAILED"

say() { echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') | $*" | tee -a "$PIPE"; }

stage() {  # stage <name> <command...>
  local name=$1; shift
  say "STAGE START: $name"
  local t0=$(date +%s)
  if "$@" >> "$SP_ROOT/logs/${name}.stdout.log" 2>&1; then
    say "STAGE END:   $name  (ok, $(( ($(date +%s) - t0) / 60 )) min)"
  else
    say "STAGE FAILED: $name  (see logs/${name}.stdout.log)"
    tail -n 40 "$SP_ROOT/logs/${name}.stdout.log" | tee -a "$PIPE"
    touch "$SP_ROOT/FAILED"
    exit 1
  fi
}

# ---- proof of environment ----
# RunPod sets RUNPOD_* only for the container's main process; read them from there if needed.
for v in RUNPOD_POD_ID RUNPOD_GPU_COUNT RUNPOD_DC_ID RUNPOD_PUBLIC_IP; do
  if [ -z "${!v:-}" ] && [ -r /proc/1/environ ]; then
    export "$v=$(tr '\0' '\n' < /proc/1/environ | grep "^$v=" | cut -d= -f2-)"
  fi
done
{
  echo "=== SemPandas-BN pilot run ==="
  echo "date_utc:      $(date -u '+%Y-%m-%d %H:%M:%S')"
  echo "runpod_pod_id: ${RUNPOD_POD_ID:-unknown}"
  echo "runpod_gpu:    ${RUNPOD_GPU_COUNT:-?} x $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  echo "hostname:      $(hostname)"
  echo "python:        $(python --version 2>&1)"
  echo "--- nvidia-smi ---"; nvidia-smi
  echo "--- cpu/mem ---"; nproc; free -g
  echo "--- key packages ---"
  pip list 2>/dev/null | grep -iE "^(torch|vllm|transformers|peft|bitsandbytes|pandas|numpy|scikit-learn|datasketch|faker|accelerate) "
  echo "--- code checksums ---"; sha256sum "$CODE_DIR"/*.py "$CODE_DIR"/*.sh
} > "$SP_ROOT/logs/00_environment.txt" 2>&1
say "environment recorded -> logs/00_environment.txt"

# GPU utilisation trace every 30 s for the whole run (proof the GPU was used)
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,power.draw \
  --format=csv -l 30 > "$SP_ROOT/logs/gpu_utilization.csv" 2>&1 &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null' EXIT

say "PIPELINE START (N_CSV=${SP_N_CSV:-100}, Q_PER_CSV=${SP_Q_PER_CSV:-20})"
stage 01_teacher_generate python teacher_generate.py
stage 02_split_dedup      python split_dedup.py
stage 04_train_qlora      python train_qlora.py --seed 1 --epochs 2
stage 05_evaluate         python evaluate.py --splits test_unseen test_seen --seeds 1 2 3 \
                                 --adapter "$SP_ROOT/models/qlora_seed1" ${SP_HUMAN:+--human "$SP_HUMAN"}
stage 06_report           python report.py
say "PIPELINE DONE"
touch "$SP_ROOT/DONE"
