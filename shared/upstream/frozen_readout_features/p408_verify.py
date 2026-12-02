"""Read-only score and statistical audit. Does not fit or open raw states."""
from __future__ import annotations

import json
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from p408_io import ROOT, CFG, POOLS, SEEDS, STATES, OPS, RHO, load, pin, check, ah, cpu_torch, paired, telemetry
from p408_score import rows, METRICS, PRIMARY, AUXILIARY, K2_EFFECTS


def close(a,b):
    np.testing.assert_allclose(a,b,atol=3e-12,rtol=0)


def logits(r,x,norm):
    rho=torch.load(pin(r["weights"]),weights_only=True,map_location="cpu")
    v=torch.from_numpy(np.ascontiguousarray((x-norm["mean"])/norm["denominator"],dtype=np.float32))
    u=F.linear(v,rho[RHO[0]],rho[RHO[1]]).relu()
    return F.linear(u,rho[RHO[2]],rho[RHO[3]]).numpy().ravel()


def weights(n,pool):
    rng=np.random.Generator(np.random.PCG64(CFG["bootstrap"]["seeds"][pool]))
    out=np.empty((10000,n),np.float64)
    for i in range(0,len(out),128):
        b=out[i:i+128]
        picked=rng.integers(0,n,size=b.shape)+n*np.arange(len(b))[:,None]
        b[:]=np.bincount(picked.ravel(),minlength=b.size).reshape(b.shape)
    assert (out.sum(1)==n).all()
    return out


def points(scores,y,plan,pairs,nq):
    i,j,q=pairs.T
    win=scores[i]>scores[j]
    den=np.bincount(q,minlength=nq)
    numer=np.bincount(q,weights=win,minlength=nq)
    pair=np.divide(numer,den,out=np.zeros(nq),where=den>0)
    keep=plan>=0
    ix=np.maximum(plan,0)
    g=np.where(keep,scores[ix],-np.inf)
    top=keep&(g==g.max(axis=2,keepdims=True))
    best=((top&y[ix]).sum(2)/top.sum(2)).mean(1)
    neg=np.sort(scores[~y])
    pos=scores[y]
    lt,le=[np.searchsorted(neg,pos,side=s) for s in ("left","right")]
    auc=(lt+le).sum(dtype=np.int64)/(2*len(pos)*len(neg))
    return pair,den>0,best,auc


def check_dev(fits,phase,summaries):
    pick={}
    for r in fits["runs"]:
        domain,seed,state,op=(r[k] for k in ("domain","seed","state","operator"))
        key=f"{state}/{seed}/"+("p" if op=="P" else op)
        with np.load(summaries[domain+"_train"],allow_pickle=False) as f:
            x=f[key]
        assert ah(x)==r["normalization_train_feature_sha256"]
        with np.load(pin(r["norm"]),allow_pickle=False) as f:
            norm=dict(f)
        close(x.mean(0),norm["mean"])
        close(x.std(0),norm["population_std"])
        np.testing.assert_array_equal(x.std(0)<1e-6,norm["flagged"])
        assert int((~norm["flagged"]).sum())==r["effective_columns"]
        with np.load(summaries[domain+"_val"],allow_pickle=False) as f, np.load(pin(r["dev_scores"]),allow_pickle=False) as dev:
            curr=logits(r,f[key],norm)
            np.testing.assert_array_equal(curr,dev["selected_dev"])
            assert max(r["trace"][1:],key=lambda q:q["dev_pair_macro"])["epoch"]==r["selected_epoch"]
            for q in r["trace"]:
                pm,mi,ties=paired(dev[f"epoch_{q['epoch']:02d}"],f["pairs"])
                close(pm,q["dev_pair_macro"])
                close(mi,q["dev_pair_micro"])
                assert ties==q["dev_ties"]
        r["norm_cached"]=norm
        pick[domain,f"{state}/{op}/{seed}"]=r
    assert len(pick)=={"K1":36,"K2":6}[phase]
    return pick


def verify_phase(phase,summaries):
    seal=load(ROOT/f"{phase}_SCORES_SEALED.json")
    f=load(pin(seal["fit"]))
    lookup=check_dev(f,phase,summaries)
    absolute={(r["pool"],r["arm"],r["seed"],r["metric"]):r for r in rows(ROOT/f"{phase}_RESULTS.csv")}
    effects={(r["pool"],r["comparison"],r["seed"],r["metric"]):r for r in rows(ROOT/f"{phase}_EFFECTS.csv")}
    compared=0
    replayed=0
    most=0.
    for p in seal["pools"]:
        pool=p["pool"]
        domain=POOLS[pool]
        with np.load(pin(p["score"]),allow_pickle=False) as s, np.load(summaries[pool],allow_pickle=False) as summary:
            allowed=["problem_id","candidate_index","labels","offsets","questions","owner","pairs","plan"]
            for k in allowed:
                np.testing.assert_array_equal(s[k],summary[k])
            candidate_scores={k:s[k] for k in s.files if k not in allowed}
            for k,v in candidate_scores.items():
                st,op,seed=k.split("/")
                r=lookup[domain,k]
                x=summary[f"{st}/{seed}/"+("p" if op=="P" else op)]
                np.testing.assert_array_equal(v,logits(r,x,r["norm_cached"]))
                replayed+=1
            y,plan,pairs,nq=s["labels"].astype(bool),s["plan"],s["pairs"],len(s["questions"])
        if phase=="K2":
            with np.load(ROOT/"SCORES"/"K1"/f"{pool}.npz",allow_pickle=False) as ps:
                candidate_scores.update({f"LEARNED/{op}/{seed}":ps[f"LEARNED/{op}/{seed}"] for op in OPS for seed in SEEDS})
        w=weights(nq,pool)
        book={}
        with np.load(pin(p["bootstrap"]),allow_pickle=False) as boot:
            for k,v in candidate_scores.items():
                pair,valid,best,auc=points(v,y,plan,pairs,nq)
                for m,point,draw in ((METRICS[0],pair[valid].mean(),(w@pair)/(w@valid.astype(float))),
                                     (METRICS[1],best.mean(),(w@best)/nq),
                                     (METRICS[2],auc,boot[f"{k}/AUROC"])):
                    other=boot[f"{k}/{m}"]
                    close(draw,other)
                    if m!=METRICS[2]:
                        most=max(most,float(abs(draw-other).max()))
                    book[f"{k}/{m}"]=point,draw
            for arm in {key.rsplit("/",1)[0] for key in candidate_scores}:
                for m in METRICS:
                    a=[book[f"{arm}/{seed}/{m}"] for seed in SEEDS]
                    book[f"{arm}/equal_seed/{m}"]=np.mean([v[0] for v in a]),np.mean([v[1] for v in a],axis=0)
            for (p0,arm,s,m),row in absolute.items():
                if p0==pool:
                    point,draw=book[f"{arm}/{s}/{m}"]
                    close(float(row["estimate"]),100*point)
                    close([float(row["ci_low"]),float(row["ci_high"])],100*np.quantile(draw,[.025,.975]))
            for name,a,b,fam,family_size in (PRIMARY+AUXILIARY if phase=="K1" else K2_EFFECTS):
                for s in (*map(str,SEEDS),"equal_seed"):
                    for m in METRICS:
                        r=effects[pool,name,s,m]
                        p0,v0=book[f"{a}/{s}/{m}"]
                        p1,v1=book[f"{b}/{s}/{m}"]
                        diff=v0-v1
                        close(diff,boot[f"effect/{name}/{s}/{m}"])
                        close(float(r["estimate"]),100*(p0-p1))
                        close([float(r["ci_low"]),float(r["ci_high"])],100*np.quantile(diff,[.025,.975]))
                        if s=="equal_seed" and m==METRICS[0]:
                            qs=100*np.quantile(diff,[.025/family_size,1-.025/family_size])
                            close([float(r["simultaneous_low"]),float(r["simultaneous_high"])],qs)
                            assert r["family"]==fam and int(r["family_size"])==family_size
                            compared+=1
    answer={"phase":phase,"sealed_fits":len(lookup),"score_replays":replayed,"absolute_rows":len(absolute),
            "effect_rows":len(effects),"simultaneous":compared,"max_pair_best_draw_difference":most}
    print("AUDIT_PHASE",json.dumps(answer),flush=True)
    return answer


@torch.inference_mode()
def main():
    start=time.monotonic()
    cpu_torch()
    for k in ("PRELOCK_SHA256.txt","EXECUTION_SOURCE_SHA256.txt","DIAGNOSTICS_SOURCE_SHA256.txt"):
        subprocess.run(["sha256sum","--strict","--quiet","-c",k],cwd=ROOT,check=True)
    scan=load(ROOT/"K0_SCAN_SEAL.json")
    assert scan["status"]=="VERIFIED"
    summaries={r["split"]:pin(r["summary"]) for r in scan["splits"]}
    trigger=load(ROOT/"K2_TRIGGER.json")
    for r in trigger["k1_sources"].values():
        pin(r)
    want=[r["pool"] for r in trigger["pool_observations"] if
          min(r["learned_pair_absolute_ci_lows_pct"].values())>50 and r["std_minus_mean_simultaneous_low_pp"]>-5]
    assert trigger["eligible_pools"]==want and trigger["triggered"]==bool(want)
    r=[verify_phase("K1",summaries)]
    if want:
        r.append(verify_phase("K2",summaries))
    assert len(list((ROOT/"TAILS").rglob("rho.pt")))==36+(6 if want else 0)
    diag=load(ROOT/"K2_DIAGNOSTIC_SEAL.json")
    assert diag["status"]=="VERIFIED"
    for z in diag["splits"]:
        pin(z["per_question"])
        pin(z["csv"])
    print("P408_DELIVERY_AUDIT_OK",json.dumps({"fits":sum(z["sealed_fits"] for z in r),
          "streams":sum(z["score_replays"] for z in r),"simultaneous_intervals":sum(z["simultaneous"] for z in r),
          "max_pair_best_draw_error":max(z["max_pair_best_draw_difference"] for z in r),**telemetry(start)}),flush=True)


if __name__=="__main__":
    main()
