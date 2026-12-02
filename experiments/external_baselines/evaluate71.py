"""A uses the archived R9 order; B uses finite-population, exact tie-aware combinatorics."""
from extcore import *
KS=('1','2','4','8','All','16')
def atA(z,y,g,chosen=None):
    valid=g>=0;ix=np.maximum(g,0);yy=y[ix];oracle=(yy&valid).any(-1).mean(1)
    if chosen is not None:best=y[chosen].mean(1)
    else:
        v=np.where(valid,z[ix],-np.inf);top=valid&(v==v.max(-1,keepdims=True));best=((yy&top).sum(-1)/top.sum(-1)).mean(1)
    return np.column_stack([best,oracle,oracle-best])
@lru_cache(None)
def combvec(n,k):
    return np.array([math.comb(j,k) if j>=k else 0 for j in range(n+1)],dtype='d')
def allbudget(z,y,rows,n,groups):
    b={k:np.full((len(n),3),np.nan) for k in KS};a={}
    for k in (1,2,4,8):a[str(k)]=atA(z,y,groups[:,:,:k])
    for num in np.unique(n):
        pick=np.flatnonzero(n==num);ix=np.stack([rows[i] for i in pick]);v=z[ix];order=np.argsort(-v,axis=1,kind='stable');sv=np.take_along_axis(v,order,1);lab=np.take_along_axis(y[ix],order,1)
        start=np.ones_like(sv,dtype=bool);start[:,1:]=sv[:,1:]!=sv[:,:-1];end=np.ones_like(start);end[:,:-1]=start[:,1:];idx=np.arange(num)
        left=np.maximum.accumulate(np.where(start,idx,0),axis=1);right=np.minimum.accumulate(np.where(end,idx+1,num)[:,::-1],axis=1)[:,::-1]
        for k in KS:
            if k=='16' and num!=16:continue
            kk=int(num) if k=='All' else min(int(k),int(num));comb=combvec(int(num),kk);den=comb[num];o=1-comb[num-lab.sum(1)]/den
            wt=(comb[num-left]-comb[num-right])/((right-left)*den);best=(wt*lab).sum(1);b[k][pick]=np.column_stack([best,o,o-best])
    a['All']=b['All'];a['16']=b['16']
    return {'A':a,'B':b}
def oracle_array(y,rows,n,groups):
    # Oracle is defined by the pool even for group-native methods with unavailable output.
    return allbudget(np.zeros(len(y)),y,rows,n,groups)
def scopes(pool,k,n):
    if k!='16':yield 'all',np.ones(len(n),bool)
    yield 'n16',n==16
    if pool=='MATH_FIXED' and k=='8':yield 'n_ge8',n>=8
def boot(p,n):
    ref0=J(P/'G0_ASSETS.json')['pools'][p]['boot'];a=arr(pin(ref0),'question_indices')['question_indices'];w=np.zeros((10000,n));gen=np.random.Generator(np.random.PCG64(BOOTS[p]))
    for st in range(0,10000,100):
        ix=gen.integers(n,size=(100,n),dtype=np.int64);eq(ix,a[st:st+100],'parent bootstrap');off=np.arange(100)[:,None]*n
        w[st:st+100]=np.bincount((ix+off).ravel(),minlength=100*n).reshape(100,n)
    save('BOOTSTRAP/'+p+'.json',dict(questions=n,reps=10000,seed=BOOTS[p],source=ref0,all_indices_equal=True,indices_array_sha256=hasharr(a)));return w
def evaluate(pool,cases,m,main,budget,absolute,contrasts):
    meta=arr(P/f'BINDINGS/{pool}.npz');raw=arr(P/f'FROZEN_SCORES/{pool}.npz');ng=arr(P/f'NATIVE/{pool}.npz');fusion=arr(P/f'FUSIONS_Q/{pool}.npz')
    q=meta['question'];cid=meta['candidate_id'];names=meta['questions'];y=meta['labels'];n=meta['n'];g=meta['groups'];rows=splitrows(q,names,cid)
    oracle=oracle_array(y,rows,n,g);series={};off={};full={};reps=boot(pool,len(names))
    def detail(r,s,z,tag=False):
        values={};met={}
        if z is None:
            k=r['family']
            for kk in KS:
                base=oracle['A'][kk];w=None
                if k=='Majority':
                    if kk in ('1','2','4','8'):w=atA(None,y,g[:,:,:int(kk)],meta['vote'+kk])[:,0]
                    else:w=y[meta['voteAll']].astype(float).reshape(-1)
                elif k.startswith('Fusion-') and kk=='8':w=fusion[r['method_id']+'/'+s]
                elif k+'/'+('All' if kk=='16' else kk) in ng:w=ng[k+'/'+('All' if kk=='16' else kk)]
                if w is not None:values['A',kk]=np.column_stack([w,base[:,1],base[:,1]-w])
            best=values['A','8'][:,0];met=dict(Best=100*best.mean(),Pair=NA,AUROC=NA)
        else:
            v=allbudget(z,y,rows,n,g);values={(form,k):u for form,mm in v.items() for k,u in mm.items()}
            best,pa,auc=metrics_primary(z,y,g,rows);eq(best,values['A','8'][:,0],'official R9')
            met=dict(Best=100*best.mean(),Pair=100*np.nanmean(pa),AUROC=100*auc)
            check(np.max(np.abs(values['A','1'][:,0]-oracle['A']['1'][:,1]))<1e-12,'prefix K1')
            check(np.max(np.abs(values['B','1'][:,0]-oracle['B']['1'][:,1]))<1e-12,'uniform K1')
            check(np.all(values['A','All'][:,1]==1) and np.array_equal(values['A','All'],values['B','All']),'full mixed pool')
        return values,met,best
    for r in cases:
        method=r['method_id'];source_values=[];source_metrics=[];source_best=[]
        for s in r['sources']:
            values,met,best=detail(r,s,raw.get(method+'/'+s));source_values.append(values);source_metrics.append(met);source_best.append(best);full[method+'/'+s]=best
            absolute.append(dict(pool=pool,method_id=method,name=r['name'],category=r['category'],source=s,grade='A',questions=len(names),candidates=len(y),r9_groups=len(names)*50,**met))
        vals={k:np.stack([v[k] for v in source_values]).mean(0) for k in source_values[0]};mb=np.mean(source_best,axis=0);series[method]=mb;full[method+'/equal']=mb
        means={k:float(np.mean([v[k] for v in source_metrics])) if source_metrics[0][k]!=NA else NA for k in ('Best','Pair','AUROC')}
        rec=dict(pool=pool,method_id=method,method=r['name'],category=r['category'],grade='A',sources='/'.join(r['sources']),q=len(n),candidates=len(y),groups=50*len(n),**means,alias_of=r['alias'] or '',primary=r['primary'])
        main.append(rec);off[method]=rec
        for form in ['A','B']:
            for kk in KS:
                for scope,mask in scopes(pool,kk,n):
                    rr=dict(pool=pool,method_id=method,method=r['name'],category=r['category'],form=form,k=kk,scope=scope,questions=int(mask.sum()),candidates=int(n[mask].sum()),sources='/'.join(r['sources']))
                    va=vals.get((form,kk))
                    if va is None:
                        rr.update(Best=NA,Oracle=float(np.mean(oracle[form][kk][mask,1])*100),Oracle_minus_Best=NA,availability='缺少该组/预算原生输出；精确 B 仅适用于组无关候选标量')
                    else:
                        rr.update(Best=float(np.mean(va[mask,0])*100),Oracle=float(np.mean(va[mask,1])*100),Oracle_minus_Best=float(np.mean(va[mask,2])*100),availability='verified')
                    budget.append(rr)
    pack('QUESTION/'+pool+'.npz',questions=names,n=n,**full)
    primary=[r for r in cases if r['primary']];D=np.stack([(series['FSA96']-series[r['method_id']])*100 for r in primary],axis=1);bootd=reps@D/len(n)
    a=.025/m;bounds=np.quantile(bootd,[a,1-a,.025,.975],axis=0)
    for j,r in enumerate(primary):
        lo,hi,pl,ph=(float(v) for v in bounds[:,j]);pt=float(D[:,j].mean())
        if lo>1:decision='实用优势'
        elif hi< -1:decision='实用损失'
        elif lo>=-1 and hi<=1:decision='近似等效'
        elif lo> -1:decision='非劣'
        else:decision='未决'
        contrasts.append(dict(pool=pool,external_id=r['method_id'],external=r['name'],category=r['category'],sources='/'.join(r['sources']),fsa_sources='42/123/456',questions=len(n),family_m=m,reps=10000,seed=BOOTS[pool],pp=pt,sim_lo=lo,sim_hi=hi,pointwise_lo=pl,pointwise_hi=ph,noninferior=lo> -1,practical_advantage=lo>1,practical_loss=hi< -1,equivalent=lo>=-1 and hi<=1,decision=decision))
    log('G2_POOL',pool,len(cases),len(primary))
def main():
    lock=J(P/'FAMILY_LOCK.json')
    for n,h in lock['locks'].items():check(digest(P/n)==h,'frozen '+n)
    main=[];budget=[];ab=[];ct=[];tic=time.perf_counter()
    for p in POOLS:evaluate(p,[r for r in lock['cases'] if r['pool']==p],lock['count'],main,budget,ab,ct)
    for r in csvrows(P/'MISSING_ASSETS.csv'):
        main.append(dict(pool=r['pool'],method_id=r['method_id'],method=r['method'],category='缺口或异口径',grade=r['grade'],Best=NA,Pair=NA,AUROC=NA,primary=False,missing=r['reason']))
    table('BENCHMARK_MAIN.csv',main);table('BENCHMARK_BY_SOURCE.csv',ab);table('BUDGET_ABSOLUTES.csv',budget);table('FSA_EXTERNAL_CONTRASTS.csv',ct)
    check(len(ct)==lock['count'],'family complete')
    save('STATISTICS_DONE.json',dict(status='PASS',family=len(ct),absolute_rows=len(main),budget_rows=len(budget),source_rows=len(ab),elapsed_s=time.perf_counter()-tic,asof=now()))
if __name__=='__main__':main()
