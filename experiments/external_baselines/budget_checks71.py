from extcore import *
from evaluate71 import allbudget
from itertools import combinations
def main():
    tic=time.perf_counter();tabledata=csvrows(P/'BUDGET_ABSOLUTES.csv');maxerr=0.;tested=0;points=0
    for p in POOLS:
        meta=arr(P/f'BINDINGS/{p}.npz');n=meta['n'];y=meta['labels'];names=meta['questions'];g=meta['groups'];raw=arr(P/f'FROZEN_SCORES/{p}.npz');rows=splitrows(meta['question'],names,meta['candidate_id'])
        subset=[r for r in tabledata if r['pool']==p];ref={(r['form'],r['k'],r['scope']):r for r in subset if r['method_id']=='FSA96'}
        for r in subset:
            key=r['form'],r['k'],r['scope'];base=ref[key]
            assert abs(float(r['Oracle'])-float(base['Oracle']))<1e-10
            if r['k'] in ('All','16'):assert abs(float(r['Oracle'])-100)<1e-10
            if r['Best']==NA:assert r['Oracle_minus_Best']==NA;continue
            if r['k']=='1':assert abs(float(r['Best'])-float(base['Best']))<1e-10
            assert abs(float(r['Oracle'])-float(r['Best'])-float(r['Oracle_minus_Best']))<1e-10
            assert -1e-10<=float(r['Oracle_minus_Best'])<=100+1e-10
            points+=1
        # Exhaustively enumerate subsets in strata with short and complete candidate lists, including tied scores.
        for ii in sorted(set([int(np.argmin(n)),int(np.argmax(n))])):
            ids=rows[ii];local=np.arange(len(ids));sub=[local.astype('i4')];gg=np.arange(min(8,len(ids)),dtype='i4')[None,None,:]
            for sc in [raw['FSA96/42'][ids],raw['CL__QM/det'][ids],np.arange(len(ids))%3,np.ones(len(ids))]:
                z=np.asarray(sc,dtype='d');yy=y[ids];res=allbudget(z,yy,sub,np.array([len(ids)]),gg)['B']
                for k in [1,2,4,8,'All']:
                    kk=len(ids) if k=='All' else min(k,len(ids));sets=np.array(list(combinations(local.tolist(),kk)));scv=z[sets];best=scv==scv.max(1,keepdims=True);labs=yy[sets];ex=((best&labs).sum(1)/best.sum(1)).mean();orr=labs.any(1).mean()
                    err=float(np.max(np.abs(res[str(k)][0]-[ex,orr,orr-ex])));maxerr=max(err,maxerr);tested+=1
    assert maxerr<1e-12
    save('BUDGET_CHECKS.json',dict(status='PASS',available_budget_cells_checked=points,enumeration_tests=tested,max_abs_enumeration_error=maxerr,elapsed_s=time.perf_counter()-tic))
    log('BUDGET_CHECKS_PASS',points,tested,maxerr)
if __name__=='__main__':main()
