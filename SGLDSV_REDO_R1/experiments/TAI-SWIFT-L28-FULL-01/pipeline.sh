#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
py=/root/miniconda3/bin/python
test -f PREFLIGHT.json
if test -f COMPLETE.json; then exit 0; fi
"$py" -Bu - <<'PY'
import torch
from preflight import ROOT,read,sha,save,check
p=read(ROOT/"PREFLIGHT.json");check(p["status"]=="PASS" and len(p["specs"])==21,"gate")
lock=ROOT/"RUNTIME_LOCK.json"
h=sha(ROOT/"engine.py")
if lock.exists():check(read(lock)["trainer_sha"]==h,"sealed trainer")
else:
 save(lock,{"trainer_sha":h,"protocol_sha":p["protocol_sha"],"gate_sha":sha(ROOT/"PREFLIGHT.json"),
  "model_dim":{"QM7":3584,"LM3":3072,"QM1.5":1536},"frozen_source":"original controlled SWIFT train and target score modules",
  "packing":"native Full, cached FP16 and byte-checked FP32 tensor and Boolean mask","torch":str(torch.__version__),
  "gpu":torch.cuda.get_device_name(),"matmul_precision":torch.get_float32_matmul_precision(),
  "target_batch_rule":"immutable historical target entry/record; QM7 and LM3 share the 7B target route"})
PY
for model in QM7 LM3 QM1.5; do "$py" -Bu engine.py fit "$model"; done
"$py" -Bu engine.py lock
while [ ! -f SCORE_BATCH_LOCK.json ]; do sleep 5; done
for model in QM7 LM3 QM1.5; do "$py" -Bu engine.py score "$model"; done
echo SCORES_SEALED
while [ ! -e analysis_ready ]; do sleep 5; done
"$py" -Bu finalize.py
