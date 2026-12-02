"""Scoring starts only after all selected heads and evaluation sources are sealed."""
import numpy as np
import torch
from common_f import *
from p408_io import load_binding,verify_bindings,cpu_torch
from p408_extract import transform
from p408_fit import score
from p408_score import auc_kernel
from p408_verify import points

def nominal(p,d):
    check(len(d)==10000 and np.isfinite(d).all() and np.isfinite(p),"all resamples finite")
    l,h=100*np.quantile(d,[.025,.975]);return dict(estimate=100*p,lo=l,hi=h)

def main():
    cfg=check_lock();cpu_torch();seal=load(ROOT/"FITS_SEAL.json");check(seal["heads"]==36 and seal["status"]=="PASS","all fits")
    for r in [seal[k] for k in ("gate","code","protocol")]+list(seal["evaluation"].values()):pin(r)
    fits={(r["domain"],r["seed"],r["operator"]):r for r in seal["runs"]}
    for r in fits.values():
        for k in ("weights","norm","epoch0","init","dev_scores"):pin(r[k])
    sys.path.insert(0,str(EX/"P4-MECH-01"));import p4_core as core
    fn=auc_kernel();one,_=sources();prior={r["pool"]:r["score"] for r in load(P/"K1_SCORES_SEALED.json")["pools"]}
    absolute=[];contrasts=[];mainrows=[];states=[];tr=[];distrib=[];receipts=[]
    for pool,d in POOLS.items():
        bind=load_binding(pin(one[pool]),pool)
        verify_bindings(bind,load_binding(pin(prior[pool]),pool),"P08 candidate/R9 archive "+pool)
        an=core.Analysis(pool,bind);check(core.POOLS[pool][-1]==cfg["bootstrap"]["pcg64"][pool],"random draws")
        valid=an.base>0
        check((an.n,an.rows,len(an.i),an.g.shape[0]*an.g.shape[1])==COUNTS[pool],"target sizes")
        raw={};boots={"question_multiplicities":an.w};details={"pair_ij_question":bind["pairs"],"question_id":bind["questions"],"valid_pair_question":valid}
        summ={};effects={};statuses={};scope=dict(pool=pool,domain=d,questions=an.n,mixed_questions=int(valid.sum()),candidates=an.rows,pairs=len(an.i),r9=an.g.shape[0]*an.g.shape[1])
        for s in SEEDS:
            x=raw_blocks(pool,s)
            for arm in ARMS:
                r=fits[d,s,arm]
                with np.load(r["norm"]["path"],allow_pickle=False) as n:y=transform(matrix(x,arm),n)
                w=torch.load(r["weights"]["path"],map_location="cpu",weights_only=True);v=score(w,y)
                check(v.dtype==np.float32 and v.shape==an.y.shape and np.isfinite(v).all(),"raw candidate stream")
                raw[f"{arm}/{s}"]=v
                measure=an.metrics(v,fn);summ[arm,s]=measure
                q,active,best,auc=points(v,an.y.astype(bool),an.g,bind["pairs"],an.n)
                check(np.array_equal(valid,active) and np.allclose([measure[m][0] for m in METRICS],[q[valid].mean(),best.mean(),auc],rtol=0,atol=2e-12),"independent absolute point estimators")
                margin=v[an.i].astype(np.float64)-v[an.j].astype(np.float64);st=np.sign(margin).astype(np.int8)
                statuses[arm,s]=st;details[f"margin/{arm}/{s}"]=margin;details[f"strict_by_question/{arm}/{s}"]=q
                for val,lab in [(-1,"loss"),(0,"tie"),(1,"win")]:
                    mask=st==val
                    frac=np.bincount(an.pair_q,weights=mask,minlength=an.n)[valid]/an.base[valid]
                    states.append(dict(**scope,arm=arm,seed=s,state=lab,pair_count=int(mask.sum()),micro_pct=100*mask.mean(),macro_pct=100*frac.mean()))
            for comp in COMPS:
                st0= statuses[comp,s];st1=statuses["F",s];effect=details[f"strict_by_question/F/{s}"]-details[f"strict_by_question/{comp}/{s}"]
                effects[comp,s]=effect
                details[f"question_delta/F-{comp}/{s}"]=effect
                details[f"margin_delta/F-{comp}/{s}"]=details[f"margin/F/{s}"]-details[f"margin/{comp}/{s}"]
                for b,base_lab in [(-1,"loss"),(0,"tie"),(1,"win")]:
                    for j,flab in [(-1,"loss"),(0,"tie"),(1,"win")]:
                        yes=(st0==b)&(st1==j);fq=np.bincount(an.pair_q,weights=yes,minlength=an.n)[valid]/an.base[valid]
                        tr.append(dict(**scope,contrast="F-"+comp,seed=s,comparator_state=base_lab,F_state=flab,
                                       pair_count=int(yes.sum()),micro_pct=100*yes.mean(),macro_pct=100*fq.mean()))
        for arm in ARMS:
            summ[arm,"equal_seed"]={m:core.mean([summ[arm,s][m] for s in SEEDS]) for m in METRICS}
            for s in (*SEEDS,"equal_seed"):
                for m in METRICS:
                    pt,dr=summ[arm,s][m];absolute.append(dict(**scope,arm=arm,seed=s,metric=m,unit="percent",**nominal(pt,dr)))
                    boots[f"{arm}/{s}/{m}"]=dr
        for comp in COMPS:
            effects[comp,"equal_seed"]=np.mean([effects[comp,s] for s in SEEDS],axis=0)
            details[f"question_delta/F-{comp}/equal_seed"]=effects[comp,"equal_seed"]
            for s in (*SEEDS,"equal_seed"):
                q=100*effects[comp,s][valid];qt=np.quantile(q,[0,.25,.5,.75,1])
                distrib.append(dict(**scope,contrast="F-"+comp,seed=s,unit="pp",negative=int((q<0).sum()),zero=int((q==0).sum()),positive=int((q>0).sum()),
                                    minimum=qt[0],q25=qt[1],median=qt[2],q75=qt[3],maximum=qt[4],mean=q.mean()))
                for m in METRICS:
                    pt,dr=core.diff(summ["F",s][m],summ[comp,s][m]);boots[f"delta/F-{comp}/{s}/{m}"]=dr
                    row=dict(**scope,contrast="F-"+comp,seed=s,metric=m,unit="pp",**nominal(pt,dr))
                    if s=="equal_seed" and m==METRICS[0]:
                        l,h=100*np.quantile(dr,[.025/15,1-.025/15])
                        check(abs(100*pt-q.mean())<2e-12,"from original questions")
                        row.update(sim_lo=l,sim_hi=h,family=15,**decisions(l,h));mainrows.append(row)
                    contrasts.append(row)
        r=ref(arrays("SCORES/"+pool+".npz",{**bind,**raw}));bs=ref(arrays("BOOTSTRAP/"+pool+".npz",boots))
        pd=ref(arrays("DETAILS/"+pool+".npz",details))
        receipts.append(dict(pool=pool,domain=d,streams=len(raw),scores=r,bootstrap=bs,details=pd,weights_sha=ah(an.w)))
        print("TARGET_SEALED",pool,len(raw),flush=True)
        del an,boots,raw,details,summ,effects,statuses
    for data,group in [(states,("pool","arm","state")),(tr,("pool","contrast","comparator_state","F_state"))]:
        groups={}
        for r in data:groups.setdefault(tuple(r[k] for k in group),[]).append(r)
        for entries in groups.values():
            check(len(entries)==3,"all seeds in states")
            data.append(dict(entries[0],seed="equal_seed",**{k:np.mean([r[k] for r in entries]) for k in ("pair_count","micro_pct","macro_pct")}))
    check((len(absolute),len(contrasts),len(mainrows),sum(r["streams"] for r in receipts))==(216,180,15,54),"counts")
    for n,rr in [("ABSOLUTE_METRICS",absolute),("CONTRASTS",contrasts),("PRIMARY_SIM15",mainrows),("THREE_STATES",states),
                ("THREE_STATE_TRANSITIONS",tr),("QUESTION_EFFECT_DISTRIBUTION",distrib)]:table(n+".csv",rr)
    save("TARGET_SEAL.json",dict(status="PASS",formal_streams=54,pools=receipts,fits_seal=ref(ROOT/"FITS_SEAL.json"),main_family=15,
             results={n:ref(ROOT/(n+".csv")) for n in ("ABSOLUTE_METRICS","CONTRASTS","PRIMARY_SIM15","THREE_STATES","THREE_STATE_TRANSITIONS","QUESTION_EFFECT_DISTRIBUTION")}))
if __name__=="__main__":main()
