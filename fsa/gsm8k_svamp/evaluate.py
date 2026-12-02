from common import *
from metrics import *
from criteria import risk_moments
import resource
BS={'GSM8K_FIXED':102025,'SVAMP_OOD':202025}
def finiteavg(v):
    v=np.asarray(v);return float(v[np.isfinite(v)].mean()) if np.isfinite(v).any() else None
def fit_variance():
    d=Data(SPLITS[0],True);rows=[]
    for s in SEEDS:
        x=X(d.split,s);plan=readz(ROOT/f'DRAWS/{s}.npz','draws')['draws'][-1]
        for arm in ('MC','FSA'):
            z=score(x,fromfile(ROOT/f'SELECTED/{s}_{arm}.npz'));qs=[]
            for i,r in enumerate(d.rows):
                y=d.y[r];u=z[r].astype('d');k=min(len(r),8);avg,var,_=risk_moments(u,y,k);sel=plan[i,:,:k];t=u[sel];p=y[sel];v=np.logaddexp(0,np.where(~p,t,-np.inf).max(1)-np.where(p,t,-np.inf).max(1))
                qs.append((avg,var,var/32,v.mean(),(v.mean()-avg)**2))
            b=np.asarray(qs);pack(f'MC_VARIANCE/{s}_{arm}.npz',questions=d.names,exact_mean=b[:,0],subset_variance=b[:,1],variance_of_mean32=b[:,2],realized32=b[:,3],squared_error=b[:,4])
            rows.append(dict(source=s,checkpoint_arm=arm,questions=len(qs),exact_loss=b[:,0].mean(),single_draw_variance=b[:,1].mean(),expected_variance_mean32=b[:,2].mean(),realized_rmse=np.sqrt(b[:,4].mean()),exact_sampling_variance=0))
    table('MC_VARIANCE.csv',rows)
def get_boot(pool,n):
    rng=np.random.Generator(np.random.PCG64(BS[pool]));ix=rng.integers(0,n,size=(10000,n),dtype=np.int64).astype('uint16')
    pack(f'BOOTSTRAP/{pool}.npz',question_indices=ix,seed=np.int64(BS[pool]))
    return np.stack([np.bincount(i,minlength=n) for i in ix]).astype('d')
def aggregate(pool,d,Q,bs,absolute,comparisons,primaries):
    methods={'A':(*ARMS,'Majority'),'B':ARMS};labels=[];cols=[];prs=[]
    for form,arms in methods.items():
        for k in KSET:
            for scope in ('all','n16'):
                sel=(d.n==16) if scope=='n16' else np.ones(len(d.n),bool)
                if k=='16' and scope=='all' and not (d.n>16).any():continue
                sm={}
                for arm in arms:
                    sources=('shared',) if arm=='Majority' else tuple(map(str,SEEDS))
                    z=np.stack([Q[f'{form}/{s}/{arm}/{k}'] for s in sources]);mean=z.mean(0);sm[arm]=mean
                    for source,arr in [*zip(sources,z),('equal',mean)]:
                        ok=sel&np.isfinite(arr[:,0]);nq=int(ok.sum());v=arr[ok]
                        if nq:
                            absolute.append(dict(pool=pool,form=form,k=k,scope=scope,source=source,arm=arm,q=nq,candidates=int(d.n[ok].sum()),mixed_q=int(np.isfinite(v[:,6]).sum()),**{c:finiteavg(v[:,j]*100) for j,c in enumerate(FIELDS)}))
                for arm in arms:
                    if arm=='FSA':continue
                    for j,field in enumerate(FIELDS):
                        delta=(sm['FSA'][:,j]-sm[arm][:,j])*100;delta=np.where(sel,delta,np.nan);ok=np.isfinite(delta)
                        if not ok.any():continue
                        i=len(cols);cols.append(delta);lab=dict(pool=pool,form=form,k=k,scope=scope,contrast='FSA-'+arm,field=field,q=int(ok.sum()),delta_pp=float(delta[ok].mean()));labels.append(lab)
                        if j==0 and form=='A' and k=='8' and scope=='all' and (arm=='P' or pool=='SVAMP_OOD'):prs.append(i)
    V=np.column_stack(cols);mask=np.isfinite(V)
    # Repeated columns (e.g. Oracle, loss and pure-label coverage) use the same resampled original-question rows.
    bsden=bs@mask.astype('d');bnum=bs@np.nan_to_num(V);reps=np.divide(bnum,bsden,out=np.full_like(bnum,np.nan),where=bsden>0);q=np.nanquantile(reps,[.025,.975],axis=0)
    for i,lab in enumerate(labels):comparisons.append(dict(**lab,lo_pp=q[0,i],hi_pp=q[1,i],interval='pointwise_95'))
    for i in prs:
        l,h=np.quantile(reps[:,i],[.05/12,1-.05/12]);primaries.append(dict(**labels[i],lo_pp=l,hi_pp=h,family=6,replicates=10000,seed=BS[pool]))
def analyze(pool,absolute,comparisons,prim,metrics,trans,margin,heat):
    d=Data(pool,True);raw=readz(ROOT/f'RAW/{pool}.npz');g=readz(ROOT/f'GROUPS/{pool}.npz');Q={};transq={};armraw={};n=len(d.names);selset=d.n==16;d0=int(d.n.min());check(d0>=8,'all fixed R9 budgets supported')
    for source,arm in [(str(s),a) for s in SEEDS for a in ARMS]+[('shared','Majority')]:
        maj=arm=='Majority';sc=None if maj else raw[f'{source}/{arm}'];target=f'{source}/{arm}'
        for k in ('1','2','4','8'):
            v,frac=official_fixed(sc,d.y,g[f'K{k}'],raw['vote'+k] if maj else None);Q['A/'+target+'/'+k]=v
            if k=='8':
                armraw[target]=frac
                if not maj:
                    check(np.array_equal(frac,common_best(sc,d.y,d.g)/840),'R9 original exact values')
                    p,auc=pair_auc(sc,d);Q['Pair/'+target]=p
                    metrics.append(dict(pool=pool,source=source,arm=arm,q=n,mixed_q=int(np.isfinite(p).sum()),Best=v[:,0].mean()*100,Pair_Macro=finiteavg(p*100),AUROC=100*auc))
                else:metrics.append(dict(pool=pool,source=source,arm=arm,q=n,mixed_q='',Best=v[:,0].mean()*100,Pair_Macro='',AUROC=''))
        v=all_members(sc,d,raw['voteAll'] if maj else None);Q['A/'+target+'/All']=v;Q['A/'+target+'/16']=np.where(selset[:,None],v,np.nan)
        if not maj:
            vb=outcomes(sc,d)
            for k,V in vb.items():Q['B/'+target+'/'+k]=V
            fracpos=np.array([d.y[r].mean() for r in d.rows]);check(np.array_equal(vb['1'][:,0],fracpos) and np.array_equal(vb['All'][:,0],v[:,0]) and np.array_equal(vb['1'][:,2],np.zeros(n)),'exact budget boundaries')
            # Descriptive target-label stratification only after every score stream is sealed.
            z=sc[d.g].astype('d');y=d.y[d.g];pc=y.sum(-1)
            maxp=np.max(np.where(y,z,-np.inf),axis=-1);maxn=np.max(np.where(~y,z,-np.inf),axis=-1)
            for h in range(9):
                mask=pc==h
                if not mask.any():continue
                mix=0<h<8;vec=(maxn[mask]-maxp[mask]) if mix else None
                margin.append(dict(pool=pool,source=source,arm=arm,positive_per_eight=h,groups=int(mask.sum()),questions=int(mask.any(1).sum()),group_weighted_Best=armraw[target][mask].mean()*100,mean_margin_neg_minus_pos=float(vec.mean()) if mix else '',mean_softplus=float(np.logaddexp(0,vec).mean()) if mix else '',median_margin=float(np.median(vec)) if mix else ''))
            if arm=='FSA':
                wh=np.zeros((16,16));con=[];qq=0
                for r in d.rows:
                    res=risk_moments(sc[r],d.y[r],min(8,len(r)))
                    if res:
                        _,_,w=res;wh[:w.shape[0],:w.shape[1]]+=w;con.append(float((w*w).sum()));qq+=1
                for u,v0 in zip(*np.nonzero(wh)):heat.append(dict(pool=pool,source=source,positive_rank=u+1,negative_rank=v0+1,mean_weight=wh[u,v0]/qq,mean_HHI=np.mean(con),mixed_questions=qq))
    one=Q['A/shared/Majority/1']
    check(all(np.array_equal(arr,one,equal_nan=True) for k,arr in Q.items() if k.startswith('A/') and k.endswith('/1')),'common K1')
    for s in SEEDS:
        v=armraw[f'{s}/P'];w=armraw[f'{s}/FSA'];cat=lambda x:np.where(x==0,0,np.where(x==1,2,1));a,b=cat(v),cat(w);names=['wrong','fractional','correct']
        for i in range(3):
            for j in range(3):
                t=((a==i)&(b==j)).mean(1);transq[f'{s}/{names[i]}->{names[j]}']=t;trans.append(dict(pool=pool,source=s,P_state=names[i],FSA_state=names[j],q=n,groups=int(((a==i)&(b==j)).sum()),macro_pct=t.mean()*100))
        transq[f'{s}/net_best']=np.mean(w-v,1)
    pack(f'QUESTION/{pool}.npz',question=d.names,candidate_count=d.n,**Q);pack(f'TRANSITIONS/{pool}.npz',question=d.names,**transq)
    aggregate(pool,d,Q,get_boot(pool,n),absolute,comparisons,prim)
def main():
    setup();seal=js(ROOT/'PREDICTIONS_SEALED.json');verify_lock('EVAL_CODE_WEIGHTS_LOCK.json');[pin(f) for f in seal['raw']];st=time.perf_counter();start=clock();fit_variance()
    ab=[];co=[];pr=[];met=[];tr=[];ma=[];heat=[]
    for pool in POOLS:analyze(pool,ab,co,pr,met,tr,ma,heat);log('G2_BENCHMARK',pool)
    for pool in POOLS:
        for arm in ARMS:
            v=[r for r in met if r['pool']==pool and r['arm']==arm];met.append(dict(pool=pool,source='equal',arm=arm,q=v[0]['q'],mixed_q=v[0]['mixed_q'],**{k:np.mean([r[k] for r in v]) for k in ('Best','Pair_Macro','AUROC')}))
    check(len(pr)==6,'six only');table('PRIMARY_SIM6.csv',pr);table('AUX_BUDGET_EFFECTS.csv',co);table('BUDGET_ABSOLUTES.csv',ab);table('ABSOLUTE_METRICS.csv',met);table('R9_TRANSITIONS.csv',tr);table('R9_MARGIN_STRATA.csv',ma);table('RANK_WEIGHTS.csv',heat)
    def lo(pool,arm):return next(r['lo_pp'] for r in pr if r['pool']==pool and r['contrast']=='FSA-'+arm)
    gsm=lo(POOLS[0],'P');sv=lambda a:lo(POOLS[1],a)
    save('G2_RESULTS.json',dict(status='EVALUATED',start=start,end=clock(),elapsed_s=time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,decision=dict(adopt=bool(sv('P')>1 and gsm>-1),gsm_noninferior=bool(gsm>-1),svamp_practical_P=bool(sv('P')>1),retain_vs_T_and_L=bool(min(sv('T'),sv('L'))>-1),practical_T=bool(sv('T')>1),practical_L=bool(sv('L')>1),majority_noninferior=bool(sv('Majority')>-1),practical_majority=bool(sv('Majority')>1)),formal=len(pr),auxiliary=len(co)));log('G2_EVALUATED')
if __name__=='__main__':main()
