"""Single-use stage driver. Training is enabled only after approval and the sealed G0."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,time
from datetime import datetime
from zoneinfo import ZoneInfo
P=Path(__file__).resolve().parent
def now():return datetime.now(ZoneInfo('Asia/Taipei')).isoformat(timespec='seconds')
def dump(name,value):
    p=P/name;tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def read(name):return json.loads((P/name).read_text())
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def disk_used():return sum(p.stat().st_size for p in P.rglob('*') if p.is_file())
def memory_tree(pid):
    seen=set();total=0;queue=[pid]
    while queue:
        n=queue.pop()
        if n in seen:continue
        seen.add(n)
        try:
            st=Path(f'/proc/{n}/status').read_text()
            total+=int(next(l.split()[1] for l in st.splitlines() if l.startswith('VmRSS:')))
            queue.extend(map(int,Path(f'/proc/{n}/task/{n}/children').read_text().split()))
        except (OSError,StopIteration):continue
    return total
def run_stage(name,cmd):
    start=now();tic=time.monotonic();peak=0;log=P/(name+'.log')
    with log.open('x') as out:
        pr=subprocess.Popen([sys.executable,'-Bu',*cmd],stdout=out,stderr=subprocess.STDOUT,cwd=P)
        while pr.poll() is None:
            peak=max(peak,memory_tree(pr.pid));time.sleep(.3)
    ledger_path=P/'STAGES.json';st=read('STAGES.json') if ledger_path.exists() else {}
    st[name]=dict(start=start,end=now(),wall_s=time.monotonic()-tic,tree_peak_rss_kib=peak,returncode=pr.returncode,increment_bytes= disk_used(),
                  log_sha256=digest(log));dump('STAGES.json',st)
    print(name,'exit',pr.returncode,'seconds',round(st[name]['wall_s'],2),log.read_text()[-700:],flush=True)
    if pr.returncode or st[name]['increment_bytes']>=2**30:raise RuntimeError('stage or disk gate '+name)
def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='-1':raise RuntimeError('CPU only')
    if (P/'FORMAL_STARTED.json').exists() or (P/'COMPLETE.json').exists():raise RuntimeError('one formal execution only')
    if not ((P/'ASSETS.json').exists() and read('G0_MATH.json')['status']=='PASS'):raise RuntimeError('bind and first math gate required')
    if (P/'G0_CODE_LOCK.json').exists():raise RuntimeError('stage driver already entered')
    task_sha=digest(P/'TASK_v63.md')
    if task_sha!='98a6db9ce9f98e93eab0f27c8f3b0df5d098180cdf9565c79725e1c7c79a775c':raise RuntimeError('task identity')
    dump('PRELOCK.json',dict(locked=now(),task_sha256=task_sha,source_domain='MATH',cpu_only=True,arms=['P','T','L','MC','FSA'],sources=[42,123,456],gradient_batch=8,epochs=20,updates_per_fit=3560,seed=302025,replicates=10000,primary_family=5,percentiles=[.005,.995],weak_prediction='FSA minus P point estimate positive; low confidence',disk_ceiling_bytes=2**30))
    files=sorted(P.glob('*.py'))+[P/'TASK_v63.md',P/'PRELOCK.json',P/'ASSETS.json',P/'G0_MATH.json',P/'RUN_APPROVAL.json']
    dump('G0_CODE_LOCK.json',{f.name:digest(f) for f in files})
    try:
        run_stage('G0_PROFILES',['g0_extension.py']);run_stage('G0_DRY',['g0_real.py'])
        if read('G0_GATE.json')['status']!='PASS' or read('G0_MATH_PROFILES.json')['status']!='PASS' or not read('RUN_APPROVAL.json')['full_run']:raise RuntimeError('gate or approval')
        with (P/'FORMAL_STARTED.json').open('x') as f:json.dump(dict(start=now(),approval=digest(P/'RUN_APPROVAL.json'),gate=digest(P/'G0_GATE.json')),f)
        for key,script in [('G1','train.py'),('G2_PREDICT','predict.py'),('G2_EVAL','evaluate.py'),('INDEPENDENT','independent.py')]:
            run_stage(key,[script])
    except Exception as exc:
        dump('STOP_RECEIPT.json',dict(status='STOP',when=now(),error=str(exc),formal_began=(P/'FORMAL_STARTED.json').exists()))
        raise
if __name__=='__main__':main()
