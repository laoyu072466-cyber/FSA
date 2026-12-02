"""Record the compact on-disk index dtype and rerun the portable checksum verifier."""
from extcore import *
import platform,resource,sys
from verify_portable71 import verify
old=J(P/'NUMERIC_STAGES.json')
assert [s['returncode'] for s in old]==[0,0,0,0,1]
dtypes={}
for p in POOLS:
    receipt=J(P/'G0_ASSETS.json')['pools'][p]['boot']
    a=arr(pin(receipt),'question_indices')['question_indices'];assert a.dtype.str=='<u2'
    dtypes[p]=a.dtype.str
tic=time.perf_counter();start=now();res=verify();secs=time.perf_counter()-tic
save('PORTABLE_VERIFICATION.json',dict(**res,disk_dtypes=dtypes,original_file=ref(P/'verify_ext.py'),corrected_file=ref(P/'verify_portable71.py'),fix='首版便携哈希将重抽索引转为 int32；三个父收据均实存 little-endian uint16。仅修正序列化。原数据、锁和主统计文件未编辑。',elapsed_s=secs))
stages=old+[dict(stage='verify_portable71.py',start=start,end=now(),elapsed_s=secs,returncode=0)]
save('NUMERIC_RESOURCE.json',dict(stages=stages,numeric_elapsed_s=sum(x['elapsed_s'] for x in stages),thread_env={x:os.environ.get(x) for x in ['CUDA_VISIBLE_DEVICES','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']},python=platform.python_version(),numpy=np.__version__,cpu=next((l.split(':',1)[-1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'NA'),note='G0、冻结、主统计、原件独立复算、首版与修正便携核验均计入。'))
log('PORTABLE_VERIFIED',res)
