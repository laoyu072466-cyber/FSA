"""Independent reimplementation. Does not import the primary metric, loss, inference or bootstrap implementations."""
from common import ROOT,SEEDS,ARMS,POOLS,FIELDS,RHO,KSET,assets,readz,readrows,sha,check,pin,save,table,log,clock,verify_lock,js
from collections import Counter,defaultdict
from fractions import Fraction
from functools import lru_cache
import json,math,time,random,resource
import numpy as np
import torch
def matrix_score(split,seed,weights,norm):
    a=assets();summ=readz(a['splits'][split]['summary']['path'],f'LEARNED/{seed}/M',f'LEARNED/{seed}/S');feat=np.concatenate(list(summ.values()),axis=1)
    x=np.asarray((feat-norm[0])/norm[1],np.float32,order='C');par=readz(weights,*RHO);z=torch.from_numpy(x);ws=[torch.from_numpy(par[name]) for name in RHO]
    # addmm mirrors linear accumulation in FP32 without using the primary scoring function.
    with torch.no_grad():out=torch.addmm(ws[1],z,ws[0].T).clamp_min(0);out=torch.addmm(ws[3],out,ws[2].T).flatten().numpy().copy()
    return out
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
def scopes_and_sources():
    fits=js(ROOT/'ALL_FITS.json')['selected'];norm={};devchecks=0
    for seed in SEEDS:
        t=readz(assets()['splits']['gsm8k_train']['summary']['path'],f'LEARNED/{seed}/M',f'LEARNED/{seed}/S');cal=np.column_stack(list(t.values()));mu=np.sum(cal,axis=0,dtype='d')/len(cal);sd=np.sqrt(np.sum((cal-mu)**2,axis=0,dtype='d')/len(cal));den=np.where(sd<1e-6,1,sd)
        stored=readz(ROOT/f'NORMS/{seed}.npz');check(np.array_equal(stored['mean'],mu) and np.array_equal(stored['denom'],den),'independent full TRAIN scale');norm[seed]=(mu,den)
        d=readz(assets()['splits']['gsm8k_val']['binding']['path'],'plan','labels');g=d['plan'];y=d['labels'].astype(bool)
        for rr in [r for r in fits if r['source']==seed]:
            arm=rr['arm'];scores=[]
            for e in range(1,21):
                j=js(ROOT/f'FIT/{seed}/{arm}/e{e:02}.json');z=readz(pin(j['artifact']),'dev_scores')['dev_scores'];pin(j['optimizer']);a=z[g];tops=a==a.max(2,keepdims=True);units=int(np.rint(np.sum((y[g]&tops).sum(2)/tops.sum(2))*840));scores.append(units);check(units==j['dev_units'] and j['updates']==213,'independent DEV epoch')
            earliest=scores.index(max(scores))+1;check(earliest==rr['selected_epoch'],'independent first best')
            ck=readz(pin(rr['selected']),*RHO);ep=readz(ROOT/f'FIT/{seed}/{arm}/e{earliest:02}.npz',*RHO);check(all(np.array_equal(ep[k],ck[k]) for k in RHO),'best weights');devchecks+=len(scores)
    return norm,devchecks
def one_pool(pool,norm,summary):
    A=assets()['splits'][pool];binding=readz(pin(A['binding']),'problem_id','candidate_index','labels','questions','plan');ids=binding['candidate_index'];names=binding['questions'].astype(str);q=binding['problem_id'].astype(str);y=binding['labels'].astype(bool);g=binding['plan']
    stored=readz(ROOT/f'QUESTION/{pool}.npz');raw=readz(ROOT/f'RAW/{pool}.npz');members=readz(ROOT/f'GROUPS/{pool}.npz');keys=[];grouped=defaultdict(list)
    with pin(A['canonical']).open() as f:
        for j,line in enumerate(f):
            v=json.loads(line);check(q[j]==str(v['problem_id']) and int(ids[j])==v['candidate_index'] and y[j]==bool(v['label']),'original row');a=v.get('answer_key');keys.append(('answer',str(a)) if a is not None and str(a).strip() else ('unparsed',q[j],int(ids[j])));grouped[q[j]].append(j)
    rr=[np.array(sorted(grouped[n],key=lambda j:ids[j])) for n in names];ns=np.array(list(map(len,rr)));check(np.array_equal(q,raw['question']) and np.array_equal(ids,raw['candidate_id']) and np.array_equal(names,stored['question']) and np.array_equal(ns,stored['candidate_count']),'keys/counts')
    prefix={k:[] for k in (1,2,4,8)};voting={k:[] for k in (1,2,4,8,'All')};scoresmax=0.;qmax=0.;nvec=0;D={}
    for i,r in enumerate(rr):
        rng=random.Random(2024+int(names[i])*1000003+8*1009);rows=np.array([rng.sample(r.tolist(),8) for _ in range(50)])
        check(np.array_equal(rows,g[i]),'each original ordered group');voting['All'].append(vote_simple(r,keys,ids))
        for k in prefix:
            sub=rows[:,:k];prefix[k].append(sub);voting[k].append([vote_simple(v,keys,ids) for v in sub])
    for k in prefix:
        prefix[k]=np.asarray(prefix[k]);check(np.array_equal(prefix[k],members[f'K{k}']),'every prefix member')
    for k in voting:voting[k]=np.asarray(voting[k]);check(np.array_equal(voting[k],raw[f'vote{k}']),'majority original answer keys')
    def compare(k,z):
        nonlocal qmax,nvec
        a=stored[k];check(np.array_equal(np.isfinite(z),np.isfinite(a)),'identical masks '+k)
        finite=np.isfinite(z)
        e=float(np.max(np.abs(z[finite]-a[finite]))) if finite.any() else 0;qmax=max(qmax,e);check(e<=1e-12,'question vector '+k+' '+str(e));D[k]=z;nvec+=1
    metrics=readrows(ROOT/'ABSOLUTE_METRICS.csv')
    for s,arm in [(s,a) for s in SEEDS for a in ARMS]+[('shared','Majority')]:
        maj=arm=='Majority';z=None;tag=f'{s}/{arm}'
        if not maj:
            z=matrix_score(pool,s,ROOT/f'SELECTED/{s}_{arm}.npz',norm[s]);diff=float(np.max(np.abs(z-raw[tag])));scoresmax=max(scoresmax,diff);check(np.array_equal(z,raw[tag]),'bitwise independent scores');pair=np.full(len(rr),np.nan);bmat={k:[] for k in KSET}
            for i,r in enumerate(rr):
                v=z[r];yy=y[r]
                if yy.any() and (~yy).any():pair[i]=sum(np.sum(v[~yy]<p) for p in v[yy])/(yy.sum()*(~yy).sum())
                for k in KSET:bmat[k].append(uniform_vec(v,yy,len(r) if k=='All' else int(k)))
            for k in KSET:compare('B/'+tag+'/'+k,np.stack(bmat[k]))
            compare('Pair/'+tag,pair);pos=z[y];neg=np.sort(z[~y]);auc=np.mean((np.searchsorted(neg,pos,'left')+np.searchsorted(neg,pos,'right'))/(2*len(neg)));row=next(r for r in metrics if r['pool']==pool and r['source']==str(s) and r['arm']==arm);check(abs(auc*100-float(row['AUROC']))<1e-10 and abs(np.nanmean(pair)*100-float(row['Pair_Macro']))<1e-10,'AUC & pair')
        for k in prefix:compare('A/'+tag+'/'+str(k),emp(z,y,prefix[k],voting[k] if maj else None))
        vz=[]
        for i,r in enumerate(rr):
            yy=y[r];p=yy.sum();n=len(yy);mx=float(y[voting['All'][i]]) if maj else yy[z[r]==z[r].max()].mean();m=0<p<n;vz.append([mx,float(p>0),float(p>0)-mx,float(m),float(p==n),float(p==0),mx if m else np.nan])
        V=np.asarray(vz);compare('A/'+tag+'/All',V);compare('A/'+tag+'/16',np.where((ns==16)[:,None],V,np.nan))
    recs=[r for r in readrows(ROOT/'AUX_BUDGET_EFFECTS.csv') if r['pool']==pool];primary=[r for r in readrows(ROOT/'PRIMARY_SIM6.csv') if r['pool']==pool]
    armarr={}
    for k in D:
        chunks=k.split('/')
        if len(chunks)!=4:continue
        form,s,a,K=chunks;armarr.setdefault((form,a,K),[]).append(D[k])
    sums={k:np.stack(arr).mean(0) for k,arr in armarr.items()};labels=[];V=[]
    for r in recs:
        form,k=r['form'],r['k'];refarm=r['contrast'].split('-')[1];field=FIELDS.index(r['field']);delta=(sums[form,'FSA',k][:,field]-sums[form,refarm,k][:,field])*100
        if r['scope']=='n16':delta=np.where(ns==16,delta,np.nan)
        ok=np.isfinite(delta);check(ok.sum()==int(r['q']) and abs(delta[ok].mean()-float(r['delta_pp']))<1e-10,'aux mean/count');V.append(delta);labels.append((r['form'],r['k'],r['scope'],r['contrast'],r['field']))
    v=np.column_stack(V);mask=np.isfinite(v);nn=np.nan_to_num(v);gen=np.random.Generator(np.random.PCG64(102025 if pool==POOLS[0] else 202025));ixsave=readz(ROOT/f'BOOTSTRAP/{pool}.npz','question_indices')['question_indices'];R=[];n=len(ns)
    for start in range(0,10000,125):
        ix=gen.integers(0,n,size=(125,n),dtype=np.int64);check(np.array_equal(ix,ixsave[start:start+125]),'independent question resampling')
        weights=np.zeros((len(ix),n));np.add.at(weights,(np.arange(len(ix))[:,None],ix),1)
        denom=weights@mask.astype('d');num=weights@nn;R.append(np.divide(num,denom,out=np.full_like(num,np.nan),where=denom>0))
    R=np.concatenate(R);bounds=np.nanquantile(R,[.025,.975],axis=0);err=0.
    for j,r in enumerate(recs):
        err=max(err,abs(bounds[0,j]-float(r['lo_pp'])),abs(bounds[1,j]-float(r['hi_pp'])))
    perr=0.
    for r in primary:
        j=labels.index(('A','8','all',r['contrast'],'Best'));lo,hi=np.quantile(R[:,j],[.05/(2*6),1-.05/(2*6)]);perr=max(perr,abs(lo-float(r['lo_pp'])),abs(hi-float(r['hi_pp'])))
    check(max(err,perr)<1e-9,'bootstrap intervals')
    summary[pool]=dict(questions=n,candidates=len(q),groups=50*n,score_streams=15,max_abs_score=scoresmax,question_arrays=nvec,max_abs_question=qmax,all_aux_intervals=len(recs),max_abs_aux_interval_pp=err,primary_intervals=len(primary),max_abs_primary_interval_pp=perr,all_bootstrap_row_indices_identical=True,all_prefixes_and_vote_choices_identical=True,n16=int((ns==16).sum()))
def main():
    check(js(ROOT/'G2_RESULTS.json')['status']=='EVALUATED','results first');start=clock();t=time.perf_counter();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);verify_lock('EVAL_CODE_WEIGHTS_LOCK.json')
    norm,eps=scopes_and_sources();su={}
    for pool in POOLS:one_pool(pool,norm,su);log('INDEPENDENT',pool)
    save('INDEPENDENT.json',dict(status='PASS',start=start,end=clock(),elapsed_s=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,DEV_epochs=eps,per_pool=su,method='New process. Independent FP32 addmm, Python key vote, RNG group reconstruction, exact Fraction/tie-group binomial convolution, per-question metrics, fresh bootstrap. Expected scores bitwise; q tolerance 1e-12, interval tolerance 1e-9 pp.'));log('INDEPENDENT_PASS')
if __name__=='__main__':main()
