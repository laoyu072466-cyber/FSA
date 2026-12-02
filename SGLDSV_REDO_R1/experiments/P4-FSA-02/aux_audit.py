"""Separate bootstrap, ranking, transitions and Monte Carlo checks using direct subsets."""
from common import ROOT, SEEDS, ARMS, FIELDS, assets, readrows, readz, check, B, save
import math, json, hashlib
from functools import lru_cache
from itertools import combinations
import numpy as np

def check_intervals(vectors,ns,pool):
    ab=readrows(ROOT/'BUDGET_ABSOLUTES.csv');ef=readrows(ROOT/'AUX_BUDGET_EFFECTS.csv');primary=readrows(ROOT/'PRIMARY_SIM5.csv')
    cached={};tests=[];derived={}
    def vector(form,source,arm,k):
        key=(form,source,arm,k)
        if key not in derived:
            ss=['shared'] if arm=='Majority' else [str(v) for v in SEEDS] if source=='equal' else [str(source)]
            derived[key]=np.stack([vectors[f'{form}/{s}/{arm}/{k}'] for s in ss]).mean(0)
        return derived[key]
    def subset(scope):
        return {'all':np.ones(len(ns),bool),'n16':ns==16,'n_ge8':ns>=8,'n_ge16':ns>=16}[scope]
    def add(x,fieldvals,kind):
        x=np.array(x,dtype=np.float64);ok=np.isfinite(x)
        if not ok.any():
            check(all(v=='' for v in fieldvals),'NA interval');return
        val,lo,hi=map(float,fieldvals);check(abs(np.mean(x[ok])-val)<1e-9,'point estimator')
        x[~ok]=np.nan;key=x.tobytes();cached.setdefault(key,x);tests.append((key,lo,hi,kind))
    for row in ab:
        v=vector(row['form'],row['source'],row['arm'],row['k']);sel=subset(row['scope'])
        check(int(row['q'])==np.sum(sel&np.isfinite(v[:,0])) and int(row['mixed_q'])==np.sum(sel&np.isfinite(v[:,6])),'absolute coverage')
        for j,k in enumerate(FIELDS):add(np.where(sel,v[:,j]*100,np.nan),[row[k],row[k+'_lo'],row[k+'_hi']],'absolute')
    for kind,rows in [('auxiliary',ef),('primary',primary)]:
        for row in rows:
            form,s,k=row['form'],row['source'],row['k'];j=FIELDS.index(row['field']);arm=row['contrast'][4:]
            delta=(vector(form,s,'FSA',k)[:,j]-vector(form,s,arm,k)[:,j])*100
            delta[~subset(row['scope'])]=np.nan
            check(np.isfinite(delta).sum()==int(row['q']),'comparison coverage')
            add(delta,[row['delta_pp'],row['lo_pp'],row['hi_pp']],kind)
    check(len(primary)==5 and len({r['contrast'] for r in primary})==5,'exact five contrasts')
    rng=np.random.Generator(np.random.PCG64(302025));original=readz(ROOT/f'BOOTSTRAP/{pool}.npz','question_indices')['question_indices'];n=len(ns)
    W=np.zeros((10000,n),dtype=np.float64)
    for i in range(0,10000,100):
        idx=rng.integers(0,n,(100,n),dtype=np.int64);check(np.array_equal(idx,original[i:i+100]),'bootstrap original draws')
        np.add.at(W[i:i+100],(np.arange(100)[:,None],idx),1)
    keys=list(cached);bounds={}
    for i in range(0,len(keys),32):
        kk=keys[i:i+32];arr=np.column_stack([cached[key] for key in kk]);yes=np.isfinite(arr)
        cnt=W@yes.astype('d');numer=W@np.where(yes,arr,0)
        reps=np.divide(numer,cnt,out=np.full_like(numer,np.nan),where=cnt>0)
        q=np.nanquantile(reps,[.025,.975,.005,.995],axis=0)
        for j,key in enumerate(kk):bounds[key]=q[:,j]
    maxima={t:0. for t in ('absolute','auxiliary','primary')}
    for key,lo,hi,kind in tests:
        pair=bounds[key][2:] if kind=='primary' else bounds[key][:2]
        maxima[kind]=max(maxima[kind],abs(lo-pair[0]),abs(hi-pair[1]))
    check(max(maxima.values())<1e-9,'all bootstrap endpoints')
    return dict(absolute_rows=len(ab),auxiliary_rows=len(ef),primary_intervals=len(primary),defined_intervals=len(tests),max_interval_error_pp=maxima,all_bootstrap_row_indices_identical=True)

@lru_cache(None)
def groups(n,k):
    return np.asarray(list(combinations(range(n),k)),dtype=np.int16)

def check_diagnostics(pool,rr,raw,y,g,norm,matrix_score):
    valid=g>=0;idx=np.maximum(g,0);lab=y[idx]&valid;group_n=valid.sum(-1);nposit=lab.sum(-1)
    table=readrows(ROOT/'R9_MARGIN_STRATA.csv');weights=readrows(ROOT/'RANK_WEIGHTS.csv');transition=readrows(ROOT/'R9_TRANSITIONS.csv')
    mc=readrows(ROOT/'MC_VARIANCE.csv');tr=readz(ROOT/f'TRANSITIONS/{pool}.npz');rows_checked=0;terr=0.;mcerr=0.
    A=assets()['splits']['math_train'];t=readz(A['group']['path'],'questions','candidate_question','candidate_index')
    ty=readz(A['binding']['path'],'labels')['labels'].astype(bool);by={}
    for i,qn in enumerate(t['candidate_question'].astype(str)):by.setdefault(qn,[]).append(i)
    trains=[np.asarray(sorted(by[qn],key=lambda j:t['candidate_index'][j])) for qn in t['questions'].astype(str)]
    for so in SEEDS:
        src=str(so);wins={}
        for arm in ARMS:
            z=raw[f'{so}/{arm}'];zs=np.where(valid,z[idx],-np.inf);top=valid&(zs==zs.max(-1,keepdims=True));wins[arm]=(lab&top).sum(-1)/top.sum(-1)
            for rec in (r for r in table if r['source']==src and r['arm']==arm):
                k=int(rec['actual_k']);pos=int(rec['positive_count']);sel=(group_n==k)&(nposit==pos)
                check(int(sel.sum())==int(rec['groups']) and np.sum(sel.any(1))==int(rec['questions']),'R9 counts')
                check(abs(float(rec['group_weighted_Best'])-100*wins[arm][sel].mean())<1e-9,'stratum Best')
                if 0<pos<k:
                    raw_scores=z[idx].astype('d');vec=(np.where(valid&~lab,raw_scores,-np.inf).max(-1)-np.where(lab,raw_scores,-np.inf).max(-1))[sel]
                    exp=[vec.mean(),np.logaddexp(0,vec).mean(),np.median(vec)]
                    check(np.allclose(exp,[float(rec[k]) for k in ('mean_margin_neg_minus_pos','mean_softplus','median_margin')],atol=1e-10,rtol=0),'margins')
                rows_checked+=1
        def categories(w):return np.where(w==0,0,np.where(w==1,2,1))
        cats=('wrong','fractional','correct')
        for row in (r for r in transition if r['source']==src):
            a,b=row['P_state'],row['FSA_state'];m=(categories(wins['P'])==cats.index(a))&(categories(wins['FSA'])==cats.index(b))
            check(int(m.sum())==int(row['groups']) and np.array_equal(m.mean(1),tr[f'{so}/{a}->{b}']),'independent transition')
            terr=max(terr,abs(100*m.mean()-float(row['macro_pct'])))
        check(np.allclose((wins['FSA']-wins['P']).mean(1),tr[f'{so}/net_best'],atol=1e-12),'net transition')
        z=raw[f'{so}/FSA'];heat=np.zeros((16,16));hhi=[]
        for ids in rr:
            yy=y[ids];p=int(yy.sum());m=len(yy)-p;k=min(8,len(yy))
            if not p*m:continue
            grp=groups(len(ids),k);mask=yy[grp];grp=grp[mask.any(1)&(~mask).any(1)];mask=yy[grp]
            pos=np.flatnonzero(yy);neg=np.flatnonzero(~yy);rank=np.zeros(len(yy),int)
            for cl in (pos,neg):rank[cl[np.argsort(-z[ids][cl],kind='stable')]]=np.arange(len(cl))
            rp=np.where(mask,rank[grp],99).min(1);rn=np.where(~mask,rank[grp],99).min(1)
            w=np.bincount(rp*m+rn,minlength=p*m).reshape(p,m)/len(grp);heat[:p,:m]+=w;hhi.append(float((w*w).sum()))
        heat/=len(hhi)
        for row in (r for r in weights if r['source']==src):
            w=heat[int(row['positive_rank'])-1,int(row['negative_rank'])-1]
            check(np.allclose([w,heat[0,0],np.mean(hhi)],[float(row[k]) for k in ('mean_weight','mean_first_pair_weight','mean_HHI')],atol=1e-12),'rank weight audit')
        ds=readz(ROOT/f'DRAWS/{so}.npz','draws')['draws'][-1]
        for arm in ('MC','FSA'):
            z=matrix_score('math_train',so,ROOT/f'SELECTED/{so}_{arm}.npz',norm[so]).astype('d');qvals=[]
            for i,row in enumerate(trains):
                yy=ty[row];x=z[row];k=min(8,len(row));g0=groups(len(row),k);labs=yy[g0];g1=g0[labs.any(1)&(~labs).any(1)]
                def loss(positions):
                    l=yy[positions];v=x[positions];return np.logaddexp(0,np.where(~l,v,-np.inf).max(1)-np.where(l,v,-np.inf).max(1))
                dist=loss(g1);act=loss(ds[i,:,:k]).mean();qvals.append([dist.mean(),dist.var(),dist.var()/32,act,(act-dist.mean())**2])
            qvals=np.array(qvals);st=readz(ROOT/f'MC_VARIANCE/{so}_{arm}.npz');keys=['exact_mean','subset_variance','variance_of_mean32','realized32','squared_error']
            mcerr=max(mcerr,float(np.max(abs(qvals-np.column_stack([st[k] for k in keys])))))
            row=next(r for r in mc if r['source']==src and r['checkpoint_arm']==arm)
            check(np.allclose([qvals[:,0].mean(),qvals[:,1].mean(),qvals[:,2].mean(),np.sqrt(qvals[:,4].mean())],[float(row[k]) for k in ('exact_loss','single_draw_variance','expected_variance_mean32','realized_rmse')],atol=1e-10,rtol=0),'Monte Carlo summary')
    check(mcerr<1e-10 and terr<1e-9,'independent diagnostics')
    return dict(margin_rows_checked=rows_checked,max_transition_error_pp=terr,max_MC_moment_error=mcerr,rank_weights_and_HHI='PASS',majority_rule='smallest original candidate ID among tied plurality answers')
