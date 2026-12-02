"""Recompute the primary paired estimates and percentile bounds from the bundled question vectors."""
from pathlib import Path
import csv,hashlib,json,numpy as np
root=Path(__file__).resolve().parent
def rows(n):
    with (root/n).open() as f:return list(csv.DictReader(f))
def run():
    ext=(root/'FUSION_PRIMARY_SIM9.csv').is_file()
    for p,seed in zip(('GSM8K_FIXED','SVAMP_OOD','MATH_FIXED'),(102025,202025,302025)):
        with np.load(root/'QUESTION'/f'{p}.npz') as q:
            for name in (['FUSION_PRIMARY_SIM9.csv','FUSED_EXTERNAL_CONTRASTS.csv'] if ext else ['PRIMARY_SIM9.csv']):
                rr=[r for r in rows(name) if r['pool']==p]
                def get(m):
                    if ext:return q[m+'/equal/A/8']
                    return np.mean([q[f'{m}/{s}/A/8'] for s in [42,123,456]],axis=0)
                x=100*np.column_stack([get(r['left'])-get(r['right']) for r in rr]);n=len(x);gen=np.random.Generator(np.random.PCG64(seed));tot=int(rr[0]['reps']);m=int(rr[0]['m']);dist=[]
                for i in range(0,tot,200):
                    draw=gen.integers(n,size=(min(tot-i,200),n));cnt=np.bincount((draw+n*np.arange(len(draw))[:,None]).ravel(),minlength=len(draw)*n).reshape(-1,n);dist.append(cnt@x/n)
                bounds=np.quantile(np.concatenate(dist),[.025/m,1-.025/m],axis=0)
                for j,r in enumerate(rr):
                    assert np.allclose([x[:,j].mean(),*bounds[:,j]],[float(r[c]) for c in ['point','lo','hi']],rtol=0,atol=1e-10),r
                print(p,name,len(rr),'PASS',flush=True)
if __name__=='__main__':run()
