from common import *
from metrics import *
from criteria import risk_moments
import resource
BS={'MATH_FIXED':302025}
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
    sources=[str(s) for s in SEEDS]
    scopes={'all':np.ones(len(d.n),bool),'n_ge8':d.n>=8,'n16':d.n==16}
    if (d.n>16).any():scopes['n_ge16']=d.n>=16
    series={};requests=[]
    def record(values,rec,field,difference=False,main=False):
        x=np.asarray(values,dtype=float)*100
        good=np.isfinite(x)
        if not good.any():
            if difference:rec.update(q=0,delta_pp=None,lo_pp=None,hi_pp=None)
            else:rec.update({field:None,field+'_lo':None,field+'_hi':None})
            return
        x=np.where(good,x,np.nan)
        key=x.tobytes()
        if key not in series:series[key]=x
        requests.append((key,rec,field,difference,main))
        if difference:rec['q']=int(good.sum())
    for form,arms in [('A',(*ARMS,'Majority')),('B',ARMS)]:
        for k in KSET:
            for scope,sel in scopes.items():
                if k=='16' and not (scope=='n16' or (scope=='n_ge16' and form=='B')):continue
                if scope=='n_ge16' and k!='16':continue
                data={}
                for arm in arms:
                    keys=['shared'] if arm=='Majority' else sources
                    levels={s:Q[f'{form}/{s}/{arm}/{k}'] for s in keys}
                    levels['equal']=np.stack(list(levels.values())).mean(0)
                    data[arm]=levels
                    for s,arr in levels.items():
                        rec=dict(pool=pool,form=form,k=k,scope=scope,source=s,arm=arm,q=int((sel&np.isfinite(arr[:,0])).sum()),candidates=int(d.n[sel&np.isfinite(arr[:,0])].sum()),mixed_q=int((sel&np.isfinite(arr[:,6])).sum()))
                        absolute.append(rec)
                        for j,field in enumerate(FIELDS):record(np.where(sel,arr[:,j],np.nan),rec,field)
                for arm in arms:
                    if arm=='FSA':continue
                    for s in [*sources,'equal']:
                        ctl=data[arm]['shared' if arm=='Majority' else s]
                        for j,field in enumerate(FIELDS):
                            row=dict(pool=pool,form=form,k=k,scope=scope,source=s,contrast='FSA-'+arm,field=field,interval='pointwise_95')
                            comparisons.append(row)
                            main=s=='equal' and form=='A' and k=='8' and scope=='all' and field=='Best'
                            record(np.where(sel,data['FSA'][s][:,j]-ctl[:,j],np.nan),row,field,True,main)
    keys=list(series);stats={}
    for begin in range(0,len(keys),40):
        batch=keys[begin:begin+40];V=np.stack([series[k] for k in batch],axis=1)
        mask=np.isfinite(V);count=bs@mask.astype(float);total=bs@np.nan_to_num(V)
        b=np.divide(total,count,out=np.full_like(total,np.nan),where=count>0)
        bounds=np.nanquantile(b,[.025,.975,.005,.995],axis=0);means=np.nanmean(V,axis=0)
        for j,k in enumerate(batch):stats[k]=(means[j],*bounds[:,j])
    for key,rec,field,difference,main in requests:
        val,lo,hi,l5,h5=stats[key]
        if difference:
            rec.update(delta_pp=val,lo_pp=lo,hi_pp=hi)
            if main:
                primaries.append(dict(pool=pool,form='A',k='8',scope='all',source='equal',contrast=rec['contrast'],field='Best',q=rec['q'],delta_pp=val,lo_pp=l5,hi_pp=h5,family=5,replicates=10000,seed=302025))
        else:rec.update({field:val,field+'_lo':lo,field+'_hi':hi})

def analyze(pool,absolute,comparisons,prim,metrics,trans,margin,heat):
    d=Data(pool,True);raw=readz(ROOT/f'RAW/{pool}.npz');g=readz(ROOT/f'GROUPS/{pool}.npz');Q={};transq={};armraw={};n=len(d.names);selset=d.n==16;d0=int(d.n.min());check(d0==4 and (d.n<=16).all(),'verified MATH coverage')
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
            valid=d.g>=0;safe=np.maximum(d.g,0);z=sc[safe].astype('d');y=d.y[safe]&valid;pc=y.sum(-1);actual=valid.sum(-1)
            maxp=np.where(y,z,-np.inf).max(-1);maxn=np.where(valid&~y,z,-np.inf).max(-1)
            for kk in np.unique(actual):
                for h in range(int(kk)+1):
                    mask=(pc==h)&(actual==kk)
                    if not mask.any():continue
                    mix=0<h<kk;vec=(maxn[mask]-maxp[mask]) if mix else None
                    margin.append(dict(pool=pool,source=source,arm=arm,actual_k=int(kk),positive_count=h,groups=int(mask.sum()),questions=int(mask.any(1).sum()),group_weighted_Best=armraw[target][mask].mean()*100,mean_margin_neg_minus_pos=float(vec.mean()) if mix else '',mean_softplus=float(np.logaddexp(0,vec).mean()) if mix else '',median_margin=float(np.median(vec)) if mix else ''))
            if arm=='FSA':
                wh=np.zeros((16,16));con=[];qq=0
                for r in d.rows:
                    res=risk_moments(sc[r],d.y[r],min(8,len(r)))
                    if res:
                        _,_,w=res;wh[:w.shape[0],:w.shape[1]]+=w;con.append(float((w*w).sum()));qq+=1
                for u,v0 in zip(*np.nonzero(wh)):heat.append(dict(pool=pool,source=source,positive_rank=u+1,negative_rank=v0+1,mean_weight=wh[u,v0]/qq,mean_HHI=np.mean(con),mean_first_pair_weight=wh[0,0]/qq,mixed_questions=qq))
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
    check(len(pr)==5,'five only');table('PRIMARY_SIM5.csv',pr);table('AUX_BUDGET_EFFECTS.csv',co);table('BUDGET_ABSOLUTES.csv',ab);table('ABSOLUTE_METRICS.csv',met);table('R9_TRANSITIONS.csv',tr);table('R9_MARGIN_STRATA.csv',ma);table('RANK_WEIGHTS.csv',heat)
    judgments={}
    for v in pr:
        lo,hi=float(v['lo_pp']),float(v['hi_pp'])
        judgments[v['contrast']]=dict(practical_gain=lo>1,retained=lo>-1,positive=lo>0,practical_loss=hi< -1,near_equivalent=lo>=-1 and hi<=1,
            decision='practical_gain' if lo>1 else 'retained' if lo> -1 else 'practical_loss' if hi< -1 else 'unresolved')
    save('G2_RESULTS.json',dict(status='EVALUATED',start=start,end=clock(),elapsed_s=time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,decision=judgments,formal=len(pr),auxiliary_rows=len(co),auxiliary_defined=sum(v['q']>0 for v in co),absolute_rows=len(ab)))
    log('G2_EVALUATED')
if __name__=='__main__':main()
