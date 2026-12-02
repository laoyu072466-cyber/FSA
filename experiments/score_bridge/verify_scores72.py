"""Rebuild every official R9 group and all fixed-head original-question vectors from portable scores."""
from pathlib import Path
import json,random,subprocess,sys
import numpy as np
P=Path(__file__).resolve().parent
def main():
    total=0;streams=0;er=0
    for pool in ('GSM8K_FIXED','SVAMP_OOD','MATH_FIXED'):
        with np.load(P/'PORTABLE_INPUT'/(pool+'.npz'),allow_pickle=False) as z, np.load(P/'QUESTION'/(pool+'.npz'),allow_pickle=False) as q:
            names=q['questions'];cand=z['candidate_id'];qs=z['question'];lab=z['label'];g=np.full((len(names),50,8),-1,dtype='i4')
            for i,name in enumerate(names):
                sel=np.flatnonzero(qs==name);sel=sel[np.argsort(cand[sel])];rr=random.Random(2024+1000003*int(name)+8072);k=min(len(sel),8);g[i,:,:k]=[rr.sample(sel.tolist(),k) for _ in range(50)]
            assert np.array_equal(g,z['groups']);ix=np.maximum(g,0);valid=g>=0;total+=int(len(names)*50)
            for source in (42,123,456):
                for head in ('P','FSA'):
                    key=f'{source}/{head}/';a={}
                    for cond in ('F','H0'):
                        s=z[key+cond];val=np.where(valid,s[ix],-np.inf);top=(val==np.max(val,axis=2,keepdims=True))&valid;a[cond]=(lab[ix]&top).sum(2)/top.sum(2)
                        er=max(er,float(np.max(np.abs(a[cond].mean(1)-q[key+cond]))));streams+=1
                    c=np.abs(a['H0']-a['F']).mean(1);er=max(er,float(np.max(abs(c-q[key+'c']))))
    assert er<=1e-12
    t=subprocess.run([sys.executable,'-B',str(P/'verify_bridge.py')],cwd=P,check=True,capture_output=True,text=True);out=json.loads(t.stdout);out.update(rebuilt_groups=total,verified_F_and_H0_streams=streams,raw_question_max_error=er);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
