"""Portable NumPy-only check of eight simultaneous paired intervals directly from raw candidate scores."""
import csv,random
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def main():
    with (ROOT/'PRIMARY_SIM8.csv').open() as f:official=list(csv.DictReader(f))
    assert len(official)==8
    total=0;worst=0
    for pool,seed in [('GSM8K_FIXED',102025),('SVAMP_OOD',202025)]:
        with np.load(ROOT/'RAW'/f'{pool}.npz',allow_pickle=False) as z,np.load(ROOT/'REVIEW_INPUT'/f'{pool}.npz',allow_pickle=False) as label:
            q=z['question'].astype(str);ids=z['candidate_id'];names=z['questions'].astype(str);y=label['labels'];by=defaultdict(list)
            for i,name in enumerate(q):by[name].append(i)
            g=[]
            for name in names:
                rng=random.Random(2024+int(name)*1000003+8*1009);rows=sorted(by[name],key=lambda i:ids[i]);g.append([rng.sample(rows,8) for _ in range(50)])
            g=np.asarray(g);scores={}
            for c in ('P96','F96','P384','F384'):
                per=[]
                for s in (42,123,456):
                    v=z[f'{s}/{c}'][g];top=v==v.max(-1,keepdims=True);per.append(((top&y[g]).sum(-1)/top.sum(-1)).mean(-1))
                scores[c]=np.stack(per).mean(0)
        gp=scores['P384']-scores['P96'];gf=scores['F384']-scores['F96'];dw=scores['F384']-scores['P384'];a=np.column_stack([gp,gf,dw,gf-gp])*100;n=len(a)
        rng=np.random.Generator(np.random.PCG64(seed));reps=np.concatenate([a[rng.integers(n,size=(100,n))].mean(1) for _ in range(100)])
        b=np.vstack([a.mean(0),np.quantile(reps,[.003125,.996875],axis=0)])
        for j,e in enumerate(('G_P','G_F','Delta_384','J')):
            rec=next(r for r in official if r['pool']==pool and r['effect']==e);old=np.array([float(rec[f]) for f in ('pp','pp_lo','pp_hi')]);err=np.max(np.abs(b[:,j]-old));assert err<1e-9,(pool,e,err);worst=max(worst,err);total+=1
            print(f'{pool} {e:10s} {b[0,j]:+.6f} [{b[1,j]:+.6f}, {b[2,j]:+.6f}]')
    print(f'PASS {total}/8, maximum error {worst:.3g} pp')
if __name__=='__main__':main()
