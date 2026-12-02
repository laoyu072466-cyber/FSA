"""Standalone reproduction of the six primary contrasts using only this review pack and NumPy."""
from pathlib import Path
import csv,random
import numpy as np
P=Path(__file__).resolve().parent
def main():
    with (P/'PRIMARY_SIM6.csv').open() as f:official=list(csv.DictReader(f))
    for pool,seed in [('GSM8K_FIXED',102025),('SVAMP_OOD',202025)]:
        controls=['P'] if seed==102025 else ['P','T','L','MC','Majority']
        with np.load(P/f'RAW/{pool}.npz',allow_pickle=False) as raw,np.load(P/f'REVIEW_INPUT/{pool}.npz',allow_pickle=False) as meta:
            y=meta['labels'].astype(bool);qid=raw['question'];cid=raw['candidate_id'];qs=raw['questions'];rows=[]
            for q in qs:
                ids=np.flatnonzero(qid==q);ids=ids[np.argsort(cid[ids])].tolist();rng=random.Random(2024+int(q)*1000003+8*1009);rows.append([rng.sample(ids,8) for _ in range(50)])
            g=np.array(rows);out={}
            for arm in ('P','T','L','MC','FSA'):
                per=[]
                for s in (42,123,456):
                    z=raw[f'{s}/{arm}'][g];top=(z==z.max(-1,keepdims=True));per.append(((y[g]&top).sum(-1)/top.sum(-1)).mean(-1))
                out[arm]=np.stack(per).mean(0)
            out['Majority']=y[raw['vote8']].mean(-1);delta=np.stack([out['FSA']-out[c] for c in controls],axis=1)*100
        n=len(qs);rng=np.random.default_rng(seed);reps=[]
        for j in range(100):reps.append(delta[rng.integers(0,n,(100,n))].mean(1))
        lo,hi=np.quantile(np.vstack(reps),[.05/12,1-.05/12],axis=0)
        for j,c in enumerate(controls):
            v=np.array([delta[:,j].mean(),lo[j],hi[j]]);rec=next(r for r in official if r['pool']==pool and r['contrast']=='FSA-'+c)
            np.testing.assert_allclose(v,[float(rec[k]) for k in ('delta_pp','lo_pp','hi_pp')],atol=1e-9,rtol=0);print(pool,'FSA-'+c,*(f'{vv:+.3f}' for vv in v))
    print('PASS: 6/6')
if __name__=='__main__':main()
