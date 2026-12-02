#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/root/autodl-tmp/SGLDSV_REDO_R1
PY=/root/autodl-tmp/sgldsv-env/bin/python
RUN="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/experiments/AIJ-Task24-Independent-Pooling-Pilot:$ROOT/experiments/AIJ-Task22-Pooling-Benchmark:$ROOT/experiments/AIJ-Task18-Single-TopK-Pilot:$ROOT/experiments/AIJ-Task08-Frozen-Correction-Pilot:$ROOT:/root/autodl-tmp/SGLDSV_REDO"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0
unset CUBLAS_WORKSPACE_CONFIG
exec 9>"$RUN/job.lock"
flock -n 9
trap 'rc=$?; printf "AIJ_TASK25_BLOCKED exit=%s line=%s\n" "$rc" "$LINENO"; exit "$rc"' ERR
printf 'AIJ_TASK25_QUEUE %s\n' "$(date -Is)"
exec 8<"$ROOT/runtime/cr40_gpu_queue.lock"
flock -x 8
while [[ -n "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)" ]]; do
    printf 'GPU_BUSY_WAIT %s\n' "$(date -Is)"
    sleep 20
done
printf 'AIJ_TASK25_START %s\n' "$(date -Is)"
"$PY" -Bu "$RUN/replicate.py" "$@"
