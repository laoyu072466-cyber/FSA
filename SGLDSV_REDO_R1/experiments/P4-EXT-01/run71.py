"""Run one numerical phase at a time, within the read-only CPU budget."""
import json,os,subprocess,sys,time,resource
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
P=Path(__file__).resolve().parent
def stamp():return datetime.now(ZoneInfo('Asia/Taipei')).isoformat(timespec='seconds')
g0=json.loads((P/'G0_ASSETS.json').read_text());stages=[dict(stage='assets71.py',elapsed_s=g0['elapsed_s'],end=g0['asof'],returncode=0)]
for script in ['freeze71.py','evaluate71.py','independent71.py','verify_ext.py']:
    start=stamp();tic=time.monotonic();limit=1800-sum(v['elapsed_s'] for v in stages)
    with (P/(script+'.log')).open('x') as f:
        proc=subprocess.run([sys.executable,'-Bu',str(P/script)],cwd=P,stdout=f,stderr=subprocess.STDOUT,timeout=limit)
    stages.append(dict(stage=script,start=start,end=stamp(),elapsed_s=time.monotonic()-tic,returncode=proc.returncode))
    (P/'NUMERIC_STAGES.json').write_text(json.dumps(stages,indent=2))
    print(stamp(),script,proc.returncode,stages[-1]['elapsed_s'],flush=True)
    if proc.returncode:raise SystemExit(proc.returncode)
    assert sum(f.stat().st_size for f in P.rglob('*') if f.is_file())<=2**30
(P/'NUMERIC_RESOURCE.json').write_text(json.dumps(dict(stages=stages,numeric_elapsed_s=sum(s['elapsed_s'] for s in stages),children_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,thread_env={x:os.environ.get(x) for x in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']}),indent=2))
