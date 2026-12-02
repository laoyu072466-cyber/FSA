"""Portable verification using only Python and NumPy, with no source archives required."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def read_csv(name):
    with (ROOT/name).open(encoding='utf-8') as f:return list(csv.DictReader(f))
def read_json(name):return json.loads((ROOT/name).read_text())
def verify():
    lock=read_json('FAMILY_LOCK.json');contr=read_csv('FSA_EXTERNAL_CONTRASTS.csv');main=read_csv('BENCHMARK_MAIN.csv')
    m=lock['count'];members={(x['pool'],x['method_id']) for x in lock['members']}
    assert len(contr)==m==len(members) and members=={(x['pool'],x['external_id']) for x in contr}
    mx=0.;abserr=0
    for pool,seed in lock['seed'].items():
        with np.load(ROOT/'QUESTION'/(pool+'.npz'),allow_pickle=False) as f:
            rows=[x for x in contr if x['pool']==pool];delta=[]
            for x in [t for t in main if t['grade']=='A' and t['pool']==pool]:
                key=x['method_id'];src=x['sources'].split('/');assert len(set(src))==len(src)
                v=np.mean([f[key+'/'+s] for s in src],axis=0)
                assert np.allclose(v,f[key+'/equal'],atol=1e-13,rtol=0)
                abserr=max(abserr,abs(100*v.mean()-float(x['Best'])))
            for x in rows:delta.append(100*(f['FSA96/equal']-f[x['external_id']+'/equal']))
            d=np.column_stack(delta);n=len(f['questions'])
        gen=np.random.Generator(np.random.PCG64(seed));buf=[];h=hashlib.sha256()
        for i in range(0,10000,50):
            ii=gen.integers(n,size=(50,n),dtype=np.int64);h.update(ii.tobytes())
            buf.append(d[ii].mean(1))
        # Parent archives may store compact int32. Convert the freshly drawn values to the receipt's dtype for hashing.
        receipt=read_json('BOOTSTRAP/'+pool+'.json')
        if h.hexdigest()!=receipt['indices_array_sha256']:
            compact=hashlib.sha256();gen=np.random.Generator(np.random.PCG64(seed))
            for i in range(0,10000,50):compact.update(gen.integers(n,size=(50,n),dtype=np.int64).astype('int32').tobytes())
            assert compact.hexdigest()==receipt['indices_array_sha256'],pool
        q=np.quantile(np.concatenate(buf),[.025/m,1-.025/m,.025,.975],axis=0)
        for j,r in enumerate(rows):
            got=[d[:,j].mean(),*q[:,j]];wanted=[float(r[k]) for k in ['pp','sim_lo','sim_hi','pointwise_lo','pointwise_hi']]
            mx=max(mx,float(np.max(np.abs(np.array(got)-wanted))))
    assert mx<1e-8 and abserr<1e-9,(mx,abserr)
    return dict(status='PASS',family=m,max_abs_Best_pp=abserr,max_contrast_or_interval_difference_pp=mx)
if __name__=='__main__':print(json.dumps(verify(),ensure_ascii=False),flush=True)
