from core72 import *
import signal,subprocess
def bytes_used():return sum(f.stat().st_size for f in R.rglob('*') if f.is_file())
def main():
    ck(J(R/'G0.json')['status']=='PASS','gate');ledger=[]
    # Include the first stopped G0 read and CPU initialization in the budget.
    for fn,name,default in [('G0_FIRST.log','G0 field mapping stop',30),('G0_BOUND.log','G0 receipt',J(R/'G0.json')['elapsed_s']+6)]:
        f=R/fn;born=float(subprocess.check_output(['stat','-c','%W',str(f)],text=True).strip())
        wall=max(0.,f.stat().st_mtime-born) if born>0 else default
        ledger.append(dict(stage=name,elapsed_s=wall,seconds_basis='log creation (integer seconds) to last write' if born>0 else 'conservative budget allowance',log=fn,returncode=1 if fn=='G0_FIRST.log' else 0))
    for script in ('risk72.py','score72.py','stats72.py','independent72.py','verify_bridge.py'):
        tic=time.monotonic();peak=0;largest=0;start=ts();remaining=1800-sum(v['elapsed_s'] for v in ledger)
        with dest(script+'.log').open('x') as f:
            proc=subprocess.Popen([sys.executable,'-Bu',str(R/script)],cwd=R,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            while proc.poll() is None:
                mem=Path(f'/proc/{proc.pid}/status')
                if mem.exists():
                    try:
                        lines=mem.read_text().splitlines();peak=max([peak]+[int(z.split()[1]) for z in lines if z.startswith(('VmHWM:','VmRSS:'))])
                    except (FileNotFoundError,ProcessLookupError):pass
                largest=max(largest,bytes_used())
                if time.monotonic()-tic>=remaining or largest>=2**30:
                    os.killpg(proc.pid,signal.SIGTERM);proc.wait();raise RuntimeError('numeric/disk budget')
                time.sleep(.5)
        ledger.append(dict(stage=script,start=start,end=ts(),elapsed_s=time.monotonic()-tic,returncode=proc.returncode,peak_rss_kib=peak,sampled_max_project_bytes=largest))
        save('STAGES.json',ledger);log(script,proc.returncode,ledger[-1]['elapsed_s'])
        if proc.returncode:raise SystemExit(proc.returncode)
    save('NUMERIC_DONE.json',dict(status='PASS',elapsed=sum(v['elapsed_s'] for v in ledger),max_rss_kib=max(v.get('peak_rss_kib',0) for v in ledger),stages=ledger))
if __name__=='__main__':main()
