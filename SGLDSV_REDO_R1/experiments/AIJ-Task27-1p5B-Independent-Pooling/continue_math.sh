#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/root/autodl-tmp/SGLDSV_REDO_R1
PY=/root/autodl-tmp/sgldsv-env/bin/python
RUN="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/experiments/AIJ-Task24-Independent-Pooling-Pilot:$ROOT/experiments/AIJ-Task22-Pooling-Benchmark:$ROOT/experiments/AIJ-Task18-Single-TopK-Pilot:$ROOT/experiments/AIJ-Task08-Frozen-Correction-Pilot:$ROOT:/root/autodl-tmp/SGLDSV_REDO"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0
unset CUBLAS_WORKSPACE_CONFIG
step=preflight
trap 'rc=$?; printf "TASK27_MATH_BLOCKED step=%s exit=%s\n" "$step" "$rc"; "$PY" -Bu "$RUN/publish_math.py" --blocker "$step" "$rc" || true; exit "$rc"' ERR
exec 9>"$RUN/job.lock"
flock -n 9
exec 8<"$ROOT/runtime/cr40_gpu_queue.lock"
flock -nx 8 || { printf 'GPU_QUEUE_BUSY\n'; false; }
[[ -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)" ]] || { printf 'GPU_PROCESS_BUSY\n'; false; }
printf 'TASK27_MATH_CONTINUE_START %s\n' "$(date -Is)"
step=raw_cache
"$PY" -Bu "$RUN/math_extract.py"
step=independent_head_training
"$PY" -Bu "$RUN/replicate.py" math
step=report
"$PY" -Bu "$RUN/replicate.py" report
"$PY" -Bu "$RUN/publish_math.py"
"$PY" -Bu "$RUN/publish_math.py" --check
