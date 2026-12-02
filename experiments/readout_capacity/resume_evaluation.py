"""Continue from the frozen scores following the documented archive writer failure; no fitting or rescoring."""
from run import ROOT,DISK,TIME,stamp,dump,sha,used,group_rss
from datetime import datetime
import os,sys,time,json,subprocess,traceback,signal
def read(n):return json.loads((ROOT/n).read_text())
def main():
    stop=read('STOP.json');old=read('STAGES.json')
    assert stop['error'].startswith('stage G2_STATISTICS') and old['stages'][-1]['status']=='FAILED' and "got multiple values for argument 'n'" in (ROOT/'G2_STATISTICS.log').read_text()
    assert read('G0_GATE.json')['status']=='PASS' and read('PREDICTIONS_SEALED.json')['total']==24
    for k,v in read('CODE_LOCK.json').items():assert sha(ROOT/k)==v
    for rec in read('PREDICTIONS_SEALED.json')['raw']+read('TARGET_SEAL.json')['locked']:assert sha(__import__('pathlib').Path(rec['path']))==rec['sha256']
    assert not (ROOT/'EVALUATION_CONTINUATION.json').exists()
    first=datetime.fromisoformat(old['start']).timestamp()
    note=dict(start=stamp(),original_stop=sha(ROOT/'STOP.json'),original_stages=sha(ROOT/'STAGES.json'),target_seal=sha(ROOT/'TARGET_SEAL.json'),raw_score_seal=sha(ROOT/'PREDICTIONS_SEALED.json'),original_code_lock=sha(ROOT/'CODE_LOCK.json'),change='The G2 writer function parameter n conflicted with the portable candidate-count member n. Archive path becomes positional-only in adapter. Same NumPy atomic npz serialization, original evaluate.py and all scientific code unchanged.',no_training_restart=True,new_fits_in_continuation=0,new_target_scores_in_continuation=0,new_code={name:sha(ROOT/name) for name in ['evaluation_export.py','resume_evaluation.py']})
    dump('EVALUATION_CONTINUATION.json',note);stages=old['stages'].copy()
    for name,script in [('G2_STATISTICS_EXPORT','evaluation_export.py'),('G2_INDEPENDENT','independent.py'),('G2_PORTABLE','verify_eight.py')]:
        r=dict(stage=name,script=script,start=stamp(),status='RUNNING',peak_process_group_rss_kib=0);stages.append(r);print(stamp(),'START',name,flush=True)
        dump('STAGES_COMPLETE.json',dict(start=old['start'],stages=stages));tic=time.monotonic()
        with (ROOT/(name+'.log')).open('x') as f:
            p=subprocess.Popen([sys.executable,'-Bu',script],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            tick=0
            while p.poll() is None:
                r['peak_process_group_rss_kib']=max(r['peak_process_group_rss_kib'],group_rss(p.pid))
                if time.time()-first>TIME or (tick%3==0 and used()>DISK):
                    os.killpg(p.pid,signal.SIGTERM);p.wait();raise RuntimeError('actual resource bound '+name)
                time.sleep(.7);tick+=1
        r.update(status='PASS' if p.returncode==0 else 'FAILED',end=stamp(),seconds=time.monotonic()-tic,exit_code=p.returncode,new_bytes=used())
        dump('STAGES_COMPLETE.json',dict(start=old['start'],stages=stages,as_of=stamp(),numeric_seconds=time.time()-first));print(stamp(),r['status'],name,r['seconds'],flush=True)
        if p.returncode:raise RuntimeError(name)
    dump('STOP_RESOLVED.json',dict(at=stamp(),historical_stop=sha(ROOT/'STOP.json'),correction=sha(ROOT/'EVALUATION_CONTINUATION.json'),verified=sha(ROOT/'INDEPENDENT_REPLAY.json'),status='RESOLVED_WITH_FROZEN_SCORES'))
    dump('NUMERIC_DONE.json',dict(status='PASS',start=old['start'],end=stamp(),seconds=time.time()-first,active_seconds=sum(r['seconds'] for r in stages),new_bytes=used()))
if __name__=='__main__':
    try:main()
    except Exception as e:
        dump('CONTINUATION_STOP.json',dict(status='STOPPED',error=str(e),time=stamp()));traceback.print_exc();sys.exit(1)
