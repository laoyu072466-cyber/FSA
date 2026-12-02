"""Continue from the frozen scores following the documented archive writer failure; no fitting or rescoring."""
from run import ROOT,DISK,TIME,stamp,dump,sha,used,group_rss
from datetime import datetime
import os,sys,time,json,subprocess,traceback,signal
def read(n):return json.loads((ROOT/n).read_text())
def main():
    stop=read('CONTINUATION_STOP.json');old=read('STAGES_COMPLETE.json')
    assert stop['error']=='G2_INDEPENDENT' and old['stages'][-1]['status']=='FAILED' and 'questions is not a file in the archive' in (ROOT/'G2_INDEPENDENT.log').read_text()
    assert read('G2_RESULTS.json')['status']=='EVALUATED' and read('PREDICTIONS_SEALED.json')['total']==24
    for k,v in read('CODE_LOCK.json').items():assert sha(ROOT/k)==v
    for rec in read('PREDICTIONS_SEALED.json')['raw']+read('TARGET_SEAL.json')['locked']:assert sha(__import__('pathlib').Path(rec['path']))==rec['sha256']
    assert not (ROOT/'INDEPENDENT_INPUT_FIX.json').exists()
    first=datetime.fromisoformat(old['start']).timestamp()
    note=dict(start=stamp(),original_stop=sha(ROOT/'CONTINUATION_STOP.json'),prior_stages=sha(ROOT/'STAGES_COMPLETE.json'),sealed_primary=sha(ROOT/'PRIMARY_SIM8.csv'),raw_score_seal=sha(ROOT/'PREDICTIONS_SEALED.json'),original_independent=sha(ROOT/'independent.py'),change='Only TRAIN has no questions field in the candidate binding. Read its order from the archived group table; verify candidate question IDs, indices, full question coverage and original SHA. All other arrays and independent numerical methods unchanged.',new_fits=0,new_primary_evaluations=0,new_code={name:sha(ROOT/name) for name in ['independent_input.py','resume_independent.py']})
    dump('INDEPENDENT_INPUT_FIX.json',note);stages=old['stages'].copy()
    for name,script in [('G2_INDEPENDENT_INPUT','independent_input.py'),('G2_PORTABLE','verify_eight.py')]:
        r=dict(stage=name,script=script,start=stamp(),status='RUNNING',peak_process_group_rss_kib=0);stages.append(r);print(stamp(),'START',name,flush=True)
        dump('STAGES_FINAL.json',dict(start=old['start'],stages=stages));tic=time.monotonic()
        with (ROOT/(name+'.log')).open('x') as f:
            p=subprocess.Popen([sys.executable,'-Bu',script],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            tick=0
            while p.poll() is None:
                r['peak_process_group_rss_kib']=max(r['peak_process_group_rss_kib'],group_rss(p.pid))
                if time.time()-first>TIME or (tick%3==0 and used()>DISK):
                    os.killpg(p.pid,signal.SIGTERM);p.wait();raise RuntimeError('actual resource bound '+name)
                time.sleep(.7);tick+=1
        r.update(status='PASS' if p.returncode==0 else 'FAILED',end=stamp(),seconds=time.monotonic()-tic,exit_code=p.returncode,new_bytes=used())
        dump('STAGES_FINAL.json',dict(start=old['start'],stages=stages,as_of=stamp(),numeric_seconds=time.time()-first));print(stamp(),r['status'],name,r['seconds'],flush=True)
        if p.returncode:raise RuntimeError(name)
    dump('STOP_RESOLVED.json',dict(at=stamp(),historical_stop=sha(ROOT/'STOP.json'),correction=sha(ROOT/'EVALUATION_CONTINUATION.json'),independent_input=sha(ROOT/'INDEPENDENT_INPUT_FIX.json'),sealed_primary=sha(ROOT/'PRIMARY_SIM8.csv'),verified=sha(ROOT/'INDEPENDENT_REPLAY.json'),status='RESOLVED_WITH_FROZEN_SCORES'))
    dump('NUMERIC_DONE.json',dict(status='PASS',start=old['start'],end=stamp(),seconds=time.time()-first,active_seconds=sum(r['seconds'] for r in stages),new_bytes=used()))
if __name__=='__main__':
    try:main()
    except Exception as e:
        dump('INDEPENDENT_INPUT_STOP.json',dict(status='STOPPED',error=str(e),time=stamp()));traceback.print_exc();sys.exit(1)
