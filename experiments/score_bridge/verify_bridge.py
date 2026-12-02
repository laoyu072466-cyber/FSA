"""Stand-alone CPU verifier of all primary intervals and the sealed P68-3 comparison."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
P=Path(__file__).resolve().parent
pools=('GSM8K_FIXED','SVAMP_OOD','MATH_FIXED');seeds=[102025,202025,302025]
def reader(n):
    with (P/n).open() as f:return list(csv.DictReader(f))
def main():
    pri=reader('PRIMARY_SIM5.csv');cap=reader('P68_3.csv');rl=reader('RISK_LISTS.csv');pre=json.loads((P/'PRELOCK.json').read_text());maxerr=0.;caperr=0.;tot=np.zeros(3)
    for pool,seed in zip(pools,seeds):
        z=np.load(P/'QUESTION'/(pool+'.npz'));r=np.load(P/'LISTS'/(pool+'.npz'));names=z['questions'];n=len(names);idx=np.array([int(x) for x in names]);pc=[v for v in pri if v['pool']==pool]
        q={}
        for hd in ('P','FSA'):
            for k in ('H0','F','c'):
                v=np.mean([z[f'{s}/{hd}/{k}'] for s in (42,123,456)],axis=0);np.testing.assert_allclose(v,z[hd+'/'+k],atol=1e-12,rtol=0);q[hd,k]=v
            risk=sum(r[f'{s}/{hd}/riskunits'] for s in (42,123,456));D=r['Dbar'];masks={}
            for typ,arr in [('R',risk),('D',D)]:
                sel=np.lexsort((idx,-arr))[:(n+4)//5];ids=names[sel].tolist();mask=np.zeros(n,bool);mask[sel]=True
                assert np.array_equal(mask,r[hd+'/'+typ+'_mask'])
                assert [x['question_id'] for x in rl if x['pool']==pool and x['head']==hd and x['list']==typ]==ids
                assert hashlib.sha256(('\n'.join(ids)+'\n').encode()).hexdigest()==pre['ordered_id_sha256'][pool+'/'+hd+'/'+typ+'_mask']
                masks[typ]=mask
            c=q[hd,'c'];aa=np.mean(c*masks['R']);bb=np.mean(c*masks['D']);cc=c.mean();tot+=[aa,bb,cc]
            old=next(x for x in cap if x['pool']==pool and x['head']==hd);caperr=max(caperr,max(abs(v-float(old[k])) for k,v in [('R_captured_allq_mean',aa),('D_captured_allq_mean',bb),('total_mean',cc)]))
        a=q['FSA','H0']-q['FSA','F'];b=q['FSA','H0']-q['P','H0'];c=b-(q['FSA','F']-q['P','F'])
        mat=np.column_stack([100*({'Z4':b,'Z5':c}.get(row['Z'],a)) for row in pc]);rg=np.random.Generator(np.random.PCG64(seed));vals=[];digest=hashlib.sha256()
        for j in range(0,10000,50):
            ii=rg.integers(n,size=(50,n),dtype=np.int64);digest.update(ii.astype('<u2').tobytes());vals.append(mat[ii].mean(1))
        assert digest.hexdigest()==json.loads((P/'BOOT'/(pool+'.json')).read_text())['index_bytes_sha256']
        lo,hi=np.quantile(np.vstack(vals),[.0025,.9975],axis=0)
        for j,row in enumerate(pc):
            maxerr=max(maxerr,max(abs(u-float(row[k])) for u,k in [(mat[:,j].mean(),'point'),(lo[j],'sim_lo'),(hi[j],'sim_hi')]))
    old=next(x for x in cap if x['pool']=='ALL_SIX')
    if tot[2]>0:caperr=max(caperr,abs(tot[0]/tot[2]-float(old['R_capture'])),abs(tot[1]/tot[2]-float(old['D_capture'])))
    assert len(pri)==5 and maxerr<1e-9 and caperr<1e-12
    print(json.dumps(dict(status='PASS',primary=5,risk_cells=6,primary_error_pp=maxerr,capture_error=caperr)),flush=True)
if __name__=='__main__':main()
