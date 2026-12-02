"""Reproduce the five official MATH comparisons with Python and NumPy."""
import csv
import random
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
ARMS=('P','T','L','MC','FSA')
CONTROLS=('P','T','L','MC','Majority')
def main():
    with np.load(ROOT/'RAW/MATH_FIXED.npz',allow_pickle=False) as scores, np.load(ROOT/'REVIEW_INPUT/MATH_FIXED.npz',allow_pickle=False) as meta:
        names=scores['questions'].astype(str);q=scores['question'].astype(str);cid=scores['candidate_id'];y=meta['labels'].astype(bool);codes=meta['answer_code']
        rows=defaultdict(list)
        for i,qn in enumerate(q):rows[qn].append(i)
        groups=np.full((len(names),50,8),-1,dtype=int);voted=np.empty((len(names),50),int)
        for i,name in enumerate(names):
            ordered=sorted(rows[name],key=lambda j:cid[j]);rng=random.Random(2024+int(name)*1000003+8*1009)
            k=min(8,len(ordered))
            for j in range(50):
                draw=rng.sample(ordered,k);groups[i,j,:k]=draw
                freq=Counter(codes[v] for v in draw);m=max(freq.values())
                voted[i,j]=min((v for v in draw if freq[codes[v]]==m),key=lambda v:cid[v])
        np.testing.assert_array_equal(voted,scores['vote8'])
        valid=groups>=0;indices=np.maximum(groups,0);out={'Majority':y[voted].mean(1)}
        for arm in ARMS:
            per=[]
            for src in (42,123,456):
                g=np.where(valid,scores[f'{src}/{arm}'][indices],-np.inf);top=valid&(g==g.max(-1,keepdims=True))
                per.append(((top&y[indices]).sum(-1)/top.sum(-1)).mean(1))
            out[arm]=np.mean(per,axis=0)
    delta=np.column_stack([out['FSA']-out[c] for c in CONTROLS])*100;n=len(names)
    gen=np.random.Generator(np.random.PCG64(302025))
    b=np.vstack([delta[gen.integers(0,n,(100,n))].mean(1) for _ in range(100)])
    bounds=np.quantile(b,[.005,.995],axis=0)
    with (ROOT/'PRIMARY_SIM5.csv').open() as f:expected={r['contrast']:r for r in csv.DictReader(f)}
    assert len(expected)==5 and n==340
    for j,c in enumerate(CONTROLS):
        key='FSA-'+c;r=expected[key];v=[delta[:,j].mean(),*bounds[:,j]]
        np.testing.assert_allclose(v,[float(r[k]) for k in ('delta_pp','lo_pp','hi_pp')],rtol=0,atol=1e-9)
        print(key,*(f'{i:+.6f}' for i in v))
    print('PASS: 5/5')
if __name__=='__main__':main()
