#!/bin/bash
# Extra experiment: the same pipeline with a 7B student (Qwen2.5-Coder-7B-Instruct), 1 QLoRA training seed.
# Reuses the main run's data unchanged (same train/dev/test splits and the same packed human set), so the
# 3B and 7B results are directly comparable. Writes to its own root, so the main run is never touched.
# Fine-tuned 7B: 1 training seed x 3 sampling seeds (SD = sampling only, not training variance).
set -uo pipefail
export MAIN_ROOT=${MAIN_ROOT:-/workspace/run}
export SP_ROOT=${SP_ROOT:-/workspace/run7b}
export HF_HOME=${HF_HOME:-/workspace/hf}
export HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false
export SP_STUDENT=Qwen/Qwen2.5-Coder-7B-Instruct
export SP_STUDENT_REV=c03e6d358207e414f1eca0bb1891e29f1db0e242
export SP_STUDENT_SIZE=7B
EPOCHS=${EPOCHS:-2}
CODE_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$CODE_DIR"

mkdir -p "$SP_ROOT/logs" "$SP_ROOT/results" "$SP_ROOT/models"
[ -e "$SP_ROOT/data" ] || ln -s "$MAIN_ROOT/data" "$SP_ROOT/data"      # same data, read-only use
# teacher answers on the human split are model-independent: reuse them for the 7B vs teacher comparison
cp "$MAIN_ROOT/results/teacher_results.jsonl" "$SP_ROOT/results/"
PLOG="$SP_ROOT/logs/00_pipeline.log"
log() { echo "$(date -u '+%F %T') UTC | $*" | tee -a "$PLOG"; }

{ echo "student: $SP_STUDENT @ $SP_STUDENT_REV"; echo "data: symlink to $MAIN_ROOT/data"
  echo "code sha256:"; sha256sum "$CODE_DIR"/*.py "$CODE_DIR"/*.sh
  nvidia-smi; pip freeze 2>/dev/null | grep -iE "^(vllm|torch|transformers|peft|bitsandbytes|pandas)=" ; } > "$SP_ROOT/logs/00_environment.txt"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 30 > "$SP_ROOT/logs/00_gpu_trace.csv" 2>&1 &
GPU_PID=$!

stage() { local name=$1; shift; log "STAGE START: $name"; local t=$(date +%s)
  if "$@" > "$SP_ROOT/logs/$name.stdout.log" 2>&1; then log "STAGE END:   $name  (ok, $(( ($(date +%s)-t)/60 )) min)"
  else log "STAGE FAIL:  $name (see logs/$name.stdout.log)"; kill $GPU_PID; touch "$SP_ROOT/FAILED"; exit 1; fi; }
soft() { local name=$1; shift; log "STAGE START: $name (optional)"
  if "$@" > "$SP_ROOT/logs/$name.stdout.log" 2>&1; then log "STAGE END:   $name  (ok)"
  else log "STAGE SOFT-FAIL: $name"; echo "$name" >> "$SP_ROOT/OPTIONAL_FAILED"; fi; }

log "7B PIPELINE START (epochs=$EPOCHS, 1 training seed)"
stage 04_train_qlora_seed1 python train_qlora.py --seed 1 --epochs $EPOCHS
stage 05_evaluate python evaluate.py --splits test_unseen test_seen --seeds 1 2 3 \
      --human "$SP_ROOT/data/human.jsonl" --adapter "$SP_ROOT/models/qlora_seed1"
stage 06_report python report.py
soft  07_ds1000 python ds1000_check.py --adapters 1="$SP_ROOT/models/qlora_seed1"
stage 10_report_final python report.py
kill $GPU_PID 2>/dev/null
log "7B PIPELINE DONE"; touch "$SP_ROOT/DONE"
