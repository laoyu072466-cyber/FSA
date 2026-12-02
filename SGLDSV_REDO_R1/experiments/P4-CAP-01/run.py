"""Single-use, budgeted v70 stage runner for a fresh experiment directory."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import os,sys,time,subprocess,signal,hashlib,json,traceback
ROOT=Path(__file__).resolve().parent
DISK=2**30
TIME=1800
TASK_SHA='5f348141ea7f6499b51a8f86d97eee4af7983bf1b61a5e0e14a9c9ec2e3eb7c0'
def stamp():return datetime.now(ZoneInfo('Asia/Taipei')).isoformat(timespec='seconds')
def dump(n,d):
    tmp=ROOT/(n+'.part');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');tmp.replace(ROOT/n)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def used():return sum(f.stat().st_size for f in ROOT.rglob('*') if f.is_file())
def group_rss(group):
    total=0
    for ent in Path('/proc').iterdir():
        if not ent.name.isdecimal():continue
        try:
            if os.getpgid(int(ent.name))!=group:continue
            line=next((r for r in (ent/'status').read_text().splitlines() if r.startswith('VmRSS:')),None)
            if line:total+=int(line.split()[1])
        except (OSError,StopIteration,ValueError):pass
    return total
def run():
    if any((ROOT/f).exists() for f in ('PRELOCK.json','FORMAL_STARTED.json','STAGES.json')):raise RuntimeError('new experiment directory required')
    if sha(ROOT/'TASK_v70.md')!=TASK_SHA:raise RuntimeError('task SHA')
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
    os.environ.update(CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1')
    dump('PRELOCK.json',dict(task=TASK_SHA,at=stamp(),new_fits=6,sources=[42,123,456],wide=384,matched_parameters=[6337,25345],new_updates=25560,budget=dict(seconds=TIME,additional_bytes=DISK,parallel_single_threaded_training_workers=3),primary_family=['G_P','G_F','Delta_384','J'],pools=['GSM8K_FIXED','SVAMP_OOD'],percentiles=[.003125,.996875],per_pool_reps=10000,bootstrap_seeds=[102025,202025],practical_pp=1.,equivalence=[-1,1],retention='lo > -1',strong='same pool G_P_lo > 1 and J_hi < 0',weak_prediction='SVAMP G_P positive and J negative if capacity competition; no GSM direction',training='20 original question orders, 8 questions; last 5 divide by 8; AdamW lr=.001 wd=.0001 eps=1e-8 betas=.9,.999 clip=1. First best trained DEV epoch.',secondary='Full 240 epoch TRAIN/DEV L2,L8 after fitting, plus selected and last diagnostics; TRAIN Best uses uniform min(8,n), DEV uses official R9. A: official nested K; B: exact all-subsets. Pointwise auxiliary intervals only.'))
    files=sorted([*ROOT.glob('*.py'),ROOT/'TASK_v70.md',ROOT/'PRELOCK.json']);dump('CODE_LOCK.json',{p.name:sha(p) for p in files})
    stages=[];t0=time.monotonic();wallstart=stamp()
    for name,script in [('G0_MATH','math_gate.py'),('G0_IDENTITY','g0.py'),('G1_TRAIN','train.py'),('G1_DIAGNOSTICS','diagnose.py'),('G2_SCORE','predict.py'),('G2_STATISTICS','evaluate.py'),('G2_INDEPENDENT','independent.py'),('G2_PORTABLE','verify_eight.py')]:
        if name=='G1_TRAIN':
            gate=json.loads((ROOT/'G0_GATE.json').read_text())
            if gate['status']!='PASS' or gate['forecast_numeric_seconds']+time.monotonic()-t0>TIME:raise RuntimeError('resource or G0 gate')
            with (ROOT/'FORMAL_STARTED.json').open('x') as w:json.dump({'at':stamp(),'G0_SHA':sha(ROOT/'G0_GATE.json'),'fits':6},w)
        record=dict(stage=name,script=script,start=stamp(),status='RUNNING',peak_process_group_rss_kib=0);stages.append(record)
        dump('STAGES.json',dict(start=wallstart,stages=stages));print(stamp(),'START',name,flush=True);t=time.monotonic();tick=0
        with (ROOT/(name+'.log')).open('x') as f:
            p=subprocess.Popen([sys.executable,'-Bu',str(ROOT/script)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            while p.poll() is None:
                record['peak_process_group_rss_kib']=max(record['peak_process_group_rss_kib'],group_rss(p.pid))
                if time.monotonic()-t0>TIME or (tick%3==0 and used()>DISK):
                    os.killpg(p.pid,signal.SIGTERM);p.wait();raise RuntimeError('actual resource bound '+name)
                time.sleep(.7);tick+=1
        record.update(status='PASS' if p.returncode==0 else 'FAILED',exit_code=p.returncode,end=stamp(),seconds=time.monotonic()-t,new_bytes=used())
        dump('STAGES.json',dict(start=wallstart,as_of=stamp(),numeric_seconds=time.monotonic()-t0,stages=stages));print(stamp(),record['status'],name,record['seconds'],flush=True)
        if p.returncode!=0:raise RuntimeError('stage '+name+'; inspect '+name+'.log')
    dump('NUMERIC_DONE.json',dict(status='PASS',start=wallstart,end=stamp(),seconds=time.monotonic()-t0,new_bytes=used()))
if __name__=='__main__':
    try:run()
    except Exception as e:
        dump('STOP.json',dict(status='STOPPED',error=str(e),at=stamp()));traceback.print_exc();sys.exit(1)
