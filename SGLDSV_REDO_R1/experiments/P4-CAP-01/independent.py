"""Independent reconstruction from summaries, initial/epoch weights, candidate records and original question draws."""
from common import ROOT,SEEDS,POOLS,FIELDS,RHO,KSET,SPLITS,assets,readz,readrows,sha,check,pin,save,log,clock,verify_lock,js
from collections import Counter,defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import hashlib,json,math,time,random,resource
import numpy as np
import torch
CONDS=('P96','F96','P384','F384')
PARENT=ROOT.parent/'P4-FSA-01'
def choose(n,k):return math.comb(n,k) if 0<=k<=n else 0
@lru_cache(None)
def topmass(l,b,k):return sum(choose(b,h)*choose(l,k-h) for h in range(1,min(b,k)+1))
def uniform_vec(v,y,k):
    n=len(y)
    if k>n:return np.full(7,np.nan)
    tab=defaultdict(list)
    for xi,yi in zip(v,y):tab[float(xi)].append(int(yi))
    rem=n;good=Fraction(0);p=int(y.sum());total=choose(n,k)
    for sc in sorted(tab,reverse=True):
        bb=len(tab[sc]);rem-=bb
        good+=Fraction(sum(tab[sc]),bb)*topmass(rem,bb,k)
    fp=choose(p,k);fn=choose(n-p,k);mix=total-fp-fn
    out=[float(good/total),(total-fn)/total,float((total-fn-good)/total),mix/total,fp/total,fn/total,float((good-fp)/mix) if mix else np.nan]
    return np.array(out)
def vote_simple(row,keys,ids):
    vals=Counter(keys[int(j)] for j in row);mx=max(vals.values());return min((int(j) for j in row if vals[keys[int(j)]]==mx),key=lambda j:ids[j])
def emp(s,y,rows,vote=None):
    yy=y[rows];c=yy.sum(-1);K=rows.shape[-1];mix=(c>0)&(c<K)
    if vote is None:
        a=s[rows];mask=a==np.amax(a,axis=-1)[...,None];win=np.sum(mask&yy,axis=-1)/np.sum(mask,axis=-1)
    else:win=y[vote].astype(float)
    mean=win.mean(-1);oracle=(c>0).mean(-1);nm=mix.sum(-1)
    cond=np.divide((win*mix).sum(-1),nm,out=np.full(len(nm),np.nan),where=nm>0)
    return np.stack([mean,oracle,oracle-mean,mix.mean(-1),(c==K).mean(-1),(c==0).mean(-1),cond],axis=-1)
def feature(split,seed):
    t=readz(assets()['splits'][split]['summary']['path'],f'LEARNED/{seed}/M',f'LEARNED/{seed}/S')
    return np.concatenate([t[f'LEARNED/{seed}/M'],t[f'LEARNED/{seed}/S']],axis=1)
def standardized(split,s,norm):
    return torch.from_numpy(np.ascontiguousarray((feature(split,s)-norm[0])/norm[1],dtype=np.float32))
def score(x,file):
    w,b,a,c=[torch.from_numpy(v) for v in readz(file,*RHO).values()]
    with torch.inference_mode():return torch.addmm(c,torch.addmm(b,x,w.T).clamp_min(0),a.T).flatten().numpy().copy()
def cohort(split):
    rec=assets()['splits'][split];meta=readz(pin(rec['binding']),'problem_id','candidate_index','labels','questions',*(() if split==SPLITS[0] else ('plan',)))
    ids=meta['candidate_index'];names=meta['questions'].astype(str);q=meta['problem_id'].astype(str);y=meta['labels'].astype(bool);by=defaultdict(list)
    for i,qn in enumerate(q):by[qn].append(i)
    rows=[np.array(sorted(by[n],key=lambda j:ids[j]),dtype=np.int64) for n in names];groups=None
    if 'plan' in meta:
        rebuilt=[]
        for name,r in zip(names,rows):
            rng=random.Random(2024+1000003*int(name)+8*1009);lr=r.tolist();rebuilt.append([rng.sample(lr,8) for _ in range(50)])
        groups=np.array(rebuilt);check(np.array_equal(groups,meta['plan']),'independent R9 slots '+split)
    return names,q,ids,y,rows,groups
@lru_cache(None)
def masses(p,m,k):
    count=np.zeros((p,m),dtype=np.int64)
    for group in combinations(range(p+m),k):
        if group[0]>=p or group[-1]<p:continue
        best_negative=next(j for j in group if j>=p)
        count[group[0],best_negative-p]+=1
    return count/count.sum()
def pair_auc(z,y,rows):
    pair=[]
    for r in rows:
        pp=z[r][y[r]];nn=np.sort(z[r][~y[r]])
        pair.append(np.searchsorted(nn,pp,side='left').mean()/len(nn) if len(pp) and len(nn) else np.nan)
    neg=np.sort(z[~y]);pos=z[y]
    auc=np.mean((np.searchsorted(neg,pos,'left')+np.searchsorted(neg,pos,'right'))/(2*len(neg)))
    return np.array(pair),auc
def diagnostic(z,co):
    names,q,ids,y,rows,g=co;risks=[];ub=[]
    for r in rows:
        yy=y[r];v=z[r];pp=np.sort(v[yy].astype('d'))[::-1];mm=np.sort(v[~yy].astype('d'))[::-1];ell=np.logaddexp(0,mm[None,:]-pp[:,None]);k=min(len(r),8)
        risks.append([ell.mean(),(masses(len(pp),len(mm),k)*ell).sum()])
        if g is None:ub.append(uniform_vec(v,yy,k)[:3])
    v=np.asarray(ub) if g is None else emp(z,y,g)[:,:3]
    lb=np.mean(risks,axis=0);overall=v.mean(0)*100;pair,auc=pair_auc(z,y,rows)
    return dict(L2=lb[0],L8=lb[1],Best_pct=overall[0],Oracle_pct=overall[1],loss_pp=overall[2],Pair_pct=np.nanmean(pair)*100,AUROC_pct=100*auc)
def starts(s):
    f=assets()['fronts'][str(s)];orig=readz(pin(f['rho0']),*RHO);n=readz(ROOT/f'INITIAL/{s}_96.npz',*RHO);w=readz(ROOT/f'INITIAL/{s}_384.npz',*RHO)
    v=list(w.values());t=list(orig.values());check(all(np.array_equal(orig[k],n[k]) for k in RHO),'initial narrow')
    sd=int.from_bytes(hashlib.sha256(('P4-CAP-01|wide-extra|'+str(s)).encode('utf8')).digest()[:8],'big')%((1<<63)-1)
    torch.manual_seed(sd);before=torch.get_rng_state().numpy().copy();new=torch.nn.Linear(64,288,dtype=torch.float32);after=torch.get_rng_state().numpy().copy();rng=readz(ROOT/f'INITIAL/{s}_RNG.npz')
    parts=[(v[0][:96],t[0]),(v[0][96:],new.weight.detach().numpy()),(v[1][:96],t[1]),(v[1][96:],new.bias.detach().numpy()),(v[2][:,:96],t[2]),(v[2][:,96:],np.zeros((1,288),'f')),(v[3],t[3]),(before,rng['before']),(after,rng['after'])]
    check(all(np.array_equal(a,b) for a,b in parts) and sum(a.size for a in t)==6337 and sum(a.size for a in v)==25345,'independent wide initializer')
    fp=ROOT/f'ORDERS/{s}.npz';check(sha(fp)==sha(pin(f['order'])),'same original order bytes')
    orders=readz(fp)
    for i in range(1,21):check(np.array_equal(np.sort(orders[f'epoch_{i:02}']),np.arange(1701)),'each order permutation')
def train_audit():
    fits=js(ROOT/'ALL_FITS.json')['conditions'];norms={};co={s:cohort(s) for s in SPLITS[:2]};diagn=readrows(ROOT/'TRAIN_DEV_DIAGNOSTICS.csv')
    ndev=nrows=nupdates=0;maxr=0.
    for s in SEEDS:
        starts(s);t=feature(SPLITS[0],s);mu=np.sum(t,axis=0,dtype='d')/len(t);sd=np.sqrt(np.sum((t-mu)**2,axis=0,dtype='d')/len(t));den=np.where(sd<1e-6,1.,sd)
        stored=readz(ROOT/f'NORMS/{s}.npz');check(all(np.array_equal(stored[k],v) for k,v in [('mean',mu),('sd',sd),('denom',den)]),'full training normalization');norms[s]=(mu,den);x={split:standardized(split,s,(mu,den)) for split in SPLITS[:2]}
        for c in CONDS:
            fit=next(r for r in fits if r['source']==s and r['condition']==c);units=[];wide=c.endswith('384');parentarm='P' if c.startswith('P') else 'FSA'
            base=ROOT/f'FITS/{s}/{c}' if wide else PARENT/f'FIT/{s}/{parentarm}'
            check(sha(pin(fit['initial']))==sha(ROOT/f'INITIAL/{s}_{384 if wide else 96}.npz') and sha(pin(fit['order']))==sha(ROOT/f'ORDERS/{s}.npz'),'shared actual initializer/order')
            for e in range(1,21):
                info=js(base/f'e{e:02}.json');file=pin(info['artifact']);osnap=pin(info['optimizer'])
                z=score(x[SPLITS[1]],file);arch=readz(file,'dev_scores')['dev_scores'];check(np.array_equal(z,arch),'bitwise DEV from weights')
                y,groups=co[SPLITS[1]][3],co[SPLITS[1]][5];a=z[groups];top=a==np.max(a,axis=-1,keepdims=True)
                unit=int(np.rint(np.sum((y[groups]&top).sum(-1)/top.sum(-1))*840));check(unit==info['dev_units'] and info['updates']==213,'epoch DEV/updates');units.append(unit);ndev+=1
                if wide:
                    state=torch.load(osnap,map_location='cpu',weights_only=True)['state'];check(len(state)==4 and all(int(st['step'].item())==213*e for st in state.values()),'AdamW step position');nupdates+=213
            choice=units.index(max(units))+1;check(choice==fit['selected_epoch'] and fit['updates']==4260,'earliest selected epoch')
            sel=pin(fit['selected']);w=readz(sel,*RHO);epar=readz(base/f'e{choice:02}.npz',*RHO);check(all(np.array_equal(w[k],epar[k]) for k in RHO),'selected checkpoint')
            for tag,ep,file in [('selected',choice,sel),('last',20,base/'e20.npz')]:
                for spl,split in zip(('TRAIN','DEV'),SPLITS[:2]):
                    z=score(x[split],file);got=diagnostic(z,co[split]);r=next(q for q in diagn if (q['source'],q['condition'],q['point'],q['split'])==(str(s),c,tag,spl));check(int(r['epoch'])==ep,'diagnostic checkpoint')
                    if not wide and tag=='selected':
                        archived=readz(ROOT/f'G0_NARROW/{s}_{c}.npz','train' if spl=='TRAIN' else 'dev');check(np.array_equal(z,next(iter(archived.values()))),'narrow TRAIN/DEV selected scores')
                    err=max(abs(num-float(r[k])) for k,num in got.items());check(err<1e-9,'independent fixed diagnostics '+str(err));maxr=max(maxr,err);nrows+=1
        log('INDEPENDENT_SOURCE',s)
    check(ndev==240 and nrows==48 and nupdates==25560,'full independent fit coverage')
    return norms,dict(dev_epochs=ndev,train_dev_rows=nrows,wide_updates=nupdates,wide_optimizers=120,max_diagnostic_error=maxr,initializers=3,ordered_source_epochs=60)
def target(pool,norms):
    names,q,ids,y,rr,g=cohort(pool);ns=np.array(list(map(len,rr)));n=len(ns);raw=readz(ROOT/f'RAW/{pool}.npz');original=readz(PARENT/f'RAW/{pool}.npz');stored=readz(ROOT/f'QUESTION/{pool}.npz');review=readz(ROOT/f'REVIEW_INPUT/{pool}.npz')
    check(np.array_equal(q,raw['question']) and np.array_equal(ids,raw['candidate_id']) and np.array_equal(names,stored['questions']) and np.array_equal(ns,stored['n']) and np.array_equal(y,review['labels']),'target keys')
    keys=[];mapping={};enc=[]
    with pin(assets()['splits'][pool]['canonical']).open() as f:
        for j,line in enumerate(f):
            v=json.loads(line);check(q[j]==str(v['problem_id']) and int(ids[j])==v['candidate_index'] and y[j]==bool(v['label']),'canonical row')
            a=v.get('answer_key');key=('answer',str(a)) if a is not None and str(a).strip() else ('unparsed',q[j],int(ids[j]));keys.append(key);mapping.setdefault(key,len(mapping));enc.append(mapping[key])
    check(np.array_equal(enc,review['answer_code']),'portable answer IDs')
    prefix={k:g[:,:,:k] for k in (1,2,4,8)};votes={k:np.array([[vote_simple(row,keys,ids) for row in gs] for gs in groups]) for k,groups in prefix.items()}
    votes['All']=np.array([vote_simple(row,keys,ids) for row in rr]);check(all(np.array_equal(v,raw['vote'+str(k)]) for k,v in votes.items()),'every majority choice')
    maxq=maxscore=0.;D={};off={};official=readrows(ROOT/'OFFICIAL_ABSOLUTES.csv');srcs=[str(s) for s in SEEDS];xx={s:standardized(pool,s,norms[s]) for s in SEEDS}
    def cmp(key,v):
        nonlocal maxq
        a=stored[key];ok=np.isfinite(v);check(np.array_equal(ok,np.isfinite(a)),'coverage '+key)
        err=np.max(np.abs(a[ok]-v[ok])) if ok.any() else 0.;check(err<1e-12,'target question '+key);maxq=max(maxq,float(err));D[key]=v
    for src,c in [(s,c) for s in SEEDS for c in CONDS]+[('shared','Majority')]:
        maj=c=='Majority';z=None;tag=f'{src}/{c}'
        if not maj:
            z=score(xx[src],ROOT/f'SELECTED/{src}_{c}.npz');maxscore=max(maxscore,float(np.max(np.abs(z-raw[tag]))));check(np.array_equal(z,raw[tag]),'independent raw bitwise')
            if c.endswith('96'):
                old=original[f"{src}/{'FSA' if c=='F96' else 'P'}"];check(np.allclose(z,old,atol=2e-5,rtol=2e-5),'v62 raw scores')
                for r in rr:
                    v=z[r];b=old[r];check(np.array_equal(v[:,None]>v,b[:,None]>b),'strict original order')
                check(np.array_equal(z[g]==z[g].max(2,keepdims=True),old[g]==old[g].max(2,keepdims=True)),'v62 top membership')
            B={k:[] for k in KSET}
            for r in rr:
                for k in KSET:B[k].append(uniform_vec(z[r],y[r],len(r) if k=='All' else int(k)))
            for k in KSET:cmp(f'B/{tag}/{k}',np.stack(B[k]))
            pair,auc=pair_auc(z,y,rr);cmp('Pair/'+tag,pair)
        for k,grp in prefix.items():cmp(f'A/{tag}/{k}',emp(z,y,grp,votes[k] if maj else None))
        mx=[]
        for i,r in enumerate(rr):
            yy=y[r];v=float(y[votes['All'][i]]) if maj else yy[z[r]==z[r].max()].mean();p=int(yy.sum());nn=len(r);m=0<p<nn
            mx.append([v,float(p>0),float(p>0)-v,float(m),float(p==nn),float(p==0),v if m else np.nan])
        full=np.array(mx);cmp(f'A/{tag}/All',full);cmp(f'A/{tag}/16',np.where((ns==16)[:,None],full,np.nan))
        vals={'Best':D[f'A/{tag}/8'][:,0].mean()*100}
        if not maj:vals.update(Pair=np.nanmean(pair)*100,AUROC=auc*100)
        off[str(src),c]=vals
    for c in CONDS:off['equal',c]={f:np.mean([off[s,c][f] for s in srcs]) for f in ('Best','Pair','AUROC')}
    for r in [r for r in official if r['pool']==pool]:
        check(all(abs(float(r[f])-val)<1e-9 for f,val in off[r['source'],r['condition']].items()),'all absolute official statistics')
    def values(form,s,c,k):
        if s=='equal':return np.mean([D[f'{form}/{i}/{c}/{k}'] for i in srcs],axis=0)
        return D[f'{form}/{s}/{c}/{k}']
    def diff(form,s,k,j,effect):
        p,f,wp,wf=[values(form,s,c,k)[:,j] for c in CONDS]
        return {'G_P':wp-p,'G_F':wf-f,'Delta_384':wf-wp,'J':(wf-f)-(wp-p),'Delta_96':f-p}[effect]*100
    requests=defaultdict(list);maxpt=0.;ct=Counter()
    def verify(row,vec,field,kind,simul=False):
        nonlocal maxpt
        a=np.array(vec,dtype='d',copy=True);a[~np.isfinite(a)]=np.nan
        if row.get('scope')=='n16':a[ns!=16]=np.nan
        ok=np.isfinite(a)
        if not ok.any():check(row[field]=='','undefined absolute');return
        err=abs(float(row[field])-float(np.mean(a[ok])));maxpt=max(maxpt,err);check(err<1e-9,'unrounded point '+kind+' '+field)
        if field+'_lo' in row:requests[a.tobytes()].append((row,field,kind,simul))
        ct[kind]+=1
    def filtered(nm):return [r for r in readrows(ROOT/(nm+'.csv')) if r['pool']==pool]
    for r in filtered('BUDGET_ABSOLUTES'):
        v=values(r['form'],r['source'],r['condition'],r['k']);mask=ns==16 if r['scope']=='n16' else np.ones(n,bool)
        check(int(mask.sum())==int(r['q']) and int(ns[mask].sum())==int(r['candidates']),'absolute budget coverage')
        for j,field in enumerate(FIELDS):verify(r,v[:,j]*100,field,'absolute')
    for r in filtered('AUX_EFFECTS'):
        v=diff(r['form'],r['source'],r['k'],FIELDS.index(r['field']),r['effect'])
        check(int(r['q'])==(int((ns==16).sum()) if r['scope']=='n16' else n),'aux q')
        verify(r,v,'pp','aux')
    for r in filtered('PRIMARY_SIM8'):verify(r,diff('A','equal','8',0,r['effect']),'pp','primary',True)
    for r in filtered('DELTA96_REFERENCE'):verify(r,diff('A',r['source'],'8',0,'Delta_96'),'pp','Delta96')
    gen=np.random.Generator(np.random.PCG64(102025 if pool=='GSM8K_FIXED' else 202025))
    saved=readz(ROOT/f'BOOTSTRAP/{pool}.npz','question_indices')['question_indices'];check(sha(ROOT/f'BOOTSTRAP/{pool}.npz')==sha(PARENT/f'BOOTSTRAP/{pool}.npz'),'original draw file')
    counts=np.empty((10000,n),dtype='d')
    for start in range(0,10000,125):
        ix=gen.integers(n,size=(125,n),dtype=np.int64);check(np.array_equal(ix,saved[start:start+125]),'independent bootstrap indices');block=np.zeros((125,n));np.add.at(block,(np.arange(125)[:,None],ix),1);counts[start:start+125]=block
    errs=defaultdict(float);kk=list(requests);num=Counter()
    for i in range(0,len(kk),24):
        sl=kk[i:i+24];cols=np.column_stack([np.frombuffer(k,dtype='d') for k in sl]);ok=np.isfinite(cols);den=counts@ok.astype('d');out=(counts@np.nan_to_num(cols))/den
        bounds=np.quantile(out,[.025,.975,.003125,.996875],axis=0)
        for j,k in enumerate(sl):
            for r,f,kind,sim in requests[k]:
                lo,hi=bounds[2:4,j] if sim else bounds[:2,j];errs[kind]=max(errs[kind],abs(lo-float(r[f+'_lo'])),abs(hi-float(r[f+'_hi'])));num[kind]+=1
    check(max(errs.values())<1e-9 and num['primary']==4,'independent confidence bounds')
    return dict(questions=n,n16=int((ns==16).sum()),candidates=len(q),r9_groups=n*50,streams=12,bitwise_raw=True,max_abs_raw=maxscore,narrow_order_and_top_identical=True,question_arrays=len(D),max_abs_question=maxq,max_abs_point_pp=maxpt,intervals=dict(num),maximum_interval_errors_pp=dict(errs),all_bootstrap_indices_identical=True,all_majority_choices_identical=True)
def main():
    check(js(ROOT/'G2_RESULTS.json')['status']=='EVALUATED','independent follows primary freeze')
    verify_lock('CODE_LOCK.json');torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('highest')
    t=time.perf_counter();start=clock();norm,training=train_audit();pools={}
    for p in POOLS:pools[p]=target(p,norm);log('INDEPENDENT_TARGET',p)
    save('INDEPENDENT_REPLAY.json',dict(status='PASS',start=start,end=clock(),elapsed_s=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,training=training,per_pool=pools,method='Separate process; fully reconstructed TRAIN scale and direct addmm; rebuilt 240 DEV checkpoints and 48 selected/last panels, exact mixed-subset enumeration, Fraction tie mass, original slot draws, separately counted bootstrap weights.'))
    log('INDEPENDENT_PASS')
if __name__=='__main__':main()
