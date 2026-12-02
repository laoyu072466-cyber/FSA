"""Independent target scoring, fixed paired families, and the immutable K2 gate."""
from __future__ import annotations

import csv
import ctypes
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from p408_extract import transform
from p408_fit import gate, score
from p408_io import (ROOT, EX, CFG, POOLS, SEEDS, STATES, OPS, check, pin, reference, load,
                     load_binding, verify_bindings, out, save, save_arrays, table, cpu_torch, telemetry)


P01=EX/"P4-MECH-01"
AUC="P4-MECH-03/REPLAY/auc57.so"
METRICS=("strict Pair-Macro","Best","AUROC")
ARMS=tuple(f"{st}/{op}" for st in STATES for op in OPS)
PRIMARY=tuple((f"{op}:LEARNED-INIT",f"LEARNED/{op}",f"INIT/{op}","K1_PRIMARY",9) for op in OPS)
AUXILIARY=tuple((f"LEARNED:S-{op}","LEARNED/S",f"LEARNED/{op}","K1_AUXILIARY",6) for op in ("M","L"))
K2_EFFECTS=tuple((f"P-{op}","LEARNED/P",f"LEARNED/{op}","K2_P_ONLY",9) for op in OPS)


def rows(path):
    with open(path,newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_assets(phase):
    summaries,assets,_=gate(phase)
    fit=load(ROOT/f"{phase}_FITS_SEALED.json")
    check(fit["status"]=="VERIFIED" and fit["fit_count"]=={"K1":36,"K2":6}[phase],"fitting sealed before target scores")
    for r in fit["source_refs"].values():
        pin(r)
    pin(fit["k0_scan"])
    return summaries,assets,fit


def auc_kernel():
    lib=ctypes.CDLL(str(pin({"path":str(EX/AUC),"sha256":CFG["pins"][AUC]})))
    fn=lib.question_auc
    i=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    w=np.ctypeslib.ndpointer(np.int16,flags="C_CONTIGUOUS")
    d=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
    fn.argtypes=(w,ctypes.c_size_t,ctypes.c_size_t,i,ctypes.c_size_t,i,ctypes.c_size_t,i,i,d)
    fn.restype=None
    return fn


def overlap(pool,binding,scores,analysis):
    pos,neg,q=binding["pairs"].T
    den=analysis.base
    active=den>0
    output=[]
    raw=dict(pairs=binding["pairs"],questions=binding["questions"])
    for seed in SEEDS:
        winner=np.stack([scores[f"LEARNED/{op}/{seed}"][pos]>scores[f"LEARNED/{op}/{seed}"][neg] for op in OPS])
        ties=np.stack([scores[f"LEARNED/{op}/{seed}"][pos]==scores[f"LEARNED/{op}/{seed}"][neg] for op in OPS])
        pref=np.array([1,2,4],np.uint8)[:,None]
        code=(winner*pref).sum(axis=0).astype(np.uint8)
        tie_code=(ties*pref).sum(axis=0).astype(np.uint8)
        raw[f"{seed}/wins"]=code
        raw[f"{seed}/ties"]=tie_code
        for mask in range(8):
            use=code==mask
            n=np.bincount(q,weights=use,minlength=len(den))
            output.append(dict(pool=pool,seed=seed,mask=mask,strictly_correct_ops="".join(op for j,op in enumerate(OPS) if mask & (1<<j)),
                               candidate_pairs=int(use.sum()),ties_any_within_mask=int(np.count_nonzero(use & (tie_code!=0))),
                               original_questions=int(active.sum()),macro_percent=float(100*np.mean(n[active]/den[active])),
                               micro_percent=float(100*np.mean(use))))
    for mask in range(8):
        records=[r for r in output if r["mask"]==mask and r["seed"] in SEEDS]
        v=records[0]
        output.append({**v,"seed":"equal_seed",
                       **{k:float(np.mean([r[k] for r in records])) for k in
                          ("candidate_pairs","ties_any_within_mask","macro_percent","micro_percent")}})
    save_arrays(f"DIAGNOSTICS/{pool}_learned_pair_overlap.npz",raw,compressed=True)
    return output


def stats(point,draw,**metadata):
    check(np.isfinite(point) and np.isfinite(draw).all() and len(draw)==10000,"finite bootstrap")
    lo,hi=np.quantile(draw,[0.025,0.975])*100
    return dict(**metadata,estimate=100*point,ci_low=float(lo),ci_high=float(hi),bootstrap_draws=len(draw),
                status="EXPLORATORY")


def decision(lo,hi):
    if lo>1: return "PRACTICAL_POSITIVE"
    if hi<-1: return "PRACTICAL_REVERSE"
    if lo>=-1 and hi<=1: return "APPROX_EQUIVALENT"
    if lo>0 or hi<0: return "DIRECTION_ONLY"
    return "UNRESOLVED"


def score_pool(phase,pool):
    start=time.monotonic()
    summaries,assets,seal=load_assets(phase)
    domain=POOLS[pool]
    p=pin(summaries[pool])
    binding=load_binding(p,pool)
    lock=assets["splits"][pool]
    verify_bindings(binding,load_binding(pin(lock["frozen_binding"]),pool),"target candidate/offset/R9/pair alignment")
    sys.path.insert(0,str(P01))
    import p4_core as core
    check(pin({"path":str(P01/"p4_core.py"),"sha256":CFG["pins"]["P4-MECH-01/p4_core.py"]})==P01/"p4_core.py",
          "exact historical metrics source")
    an=core.Analysis(pool,binding)
    check(core.POOLS[pool][-1]==CFG["bootstrap"]["seeds"][pool] and len(an.w)==10000,"fixed common original-question draws")
    fn=auc_kernel()
    original_fit={(r["state"],r["operator"],r["seed"]):r for r in seal["runs"] if r["domain"]==domain}
    do=ARMS if phase=="K1" else ("LEARNED/P",)
    computed={}
    metadata={}
    with np.load(p,allow_pickle=False) as f:
        for arm in do:
            st,op=arm.split("/")
            for seed in SEEDS:
                r=original_fit[st,op,seed]
                cp=torch.load(pin(r["weights"]),weights_only=True,map_location="cpu")
                with np.load(pin(r["norm"]),allow_pickle=False) as norm:
                    x=transform(f[f"{st}/{seed}/"+("p" if op=="P" else op)],norm)
                raw=score(cp,x)
                check(raw.shape==binding["labels"].shape and raw.dtype==np.float32 and np.isfinite(raw).all(),
                      "one per-candidate target FP32 score")
                k=f"{arm}/{seed}"
                computed[k]=raw
                metadata[k]=r
    scores=dict(computed)
    if phase=="K2":
        prev=load(ROOT/"K1_SCORES_SEALED.json")
        prior=next(q for q in prev["pools"] if q["pool"]==pool)
        prior_score=pin(prior["score"])
        verify_bindings(binding,load_binding(prior_score,pool),"same K1/K2 candidate ordering")
        with np.load(prior_score,allow_pickle=False) as f:
            scores.update({f"LEARNED/{op}/{seed}":f[f"LEARNED/{op}/{seed}"] for op in OPS for seed in SEEDS})
    counts=dict(phase=phase,pool=pool,domain=domain,original_questions=len(binding["questions"]),
                mixed_questions=int((an.base>0).sum()),candidates=len(binding["labels"]),pairs=len(an.i),
                r9_groups=int(np.prod(binding["plan"].shape[:2])))
    computed_arms=tuple(dict.fromkeys(k.rsplit("/",1)[0] for k in scores))
    book,boot={},{}
    absolutes,effects=[],[]
    for arm in computed_arms:
        st,op=arm.split("/")
        ties={}
        for seed in SEEDS:
            k=f"{arm}/{seed}"
            raw=scores[k]
            b=an.metrics(raw,fn)
            ties[seed]=int((raw[an.i]==raw[an.j]).sum())
            book[arm,seed]=b
            for m,(point,draw) in b.items():
                boot[f"{k}/{m}"]=draw
                if k in computed:
                    r=metadata[k]
                    absolutes.append(stats(point,draw,**counts,arm=arm,state=st,operator=op,seed=seed,metric=m,
                                           selected_epoch=r["selected_epoch"],effective_columns=r["effective_columns"],
                                           pair_ties=ties[seed]))
        book[arm,"equal_seed"]={m:core.mean([book[arm,s][m] for s in SEEDS]) for m in METRICS}
        for m,(point,draw) in book[arm,"equal_seed"].items():
            boot[f"{arm}/equal_seed/{m}"]=draw
            if arm in do:
                absolutes.append(stats(point,draw,**counts,arm=arm,state=st,operator=op,seed="equal_seed",
                                       metric=m,selected_epoch="",effective_columns="",pair_ties=float(np.mean(list(ties.values())))))
    for label,a,b,family,k in (PRIMARY+AUXILIARY if phase=="K1" else K2_EFFECTS):
        for s in (*SEEDS,"equal_seed"):
            for metric in METRICS:
                point,draw=core.diff(book[a,s][metric],book[b,s][metric])
                row=stats(point,draw,**counts,comparison=label,left=a,right=b,seed=s,metric=metric,unit="pp")
                if s=="equal_seed" and metric==METRICS[0]:
                    lo,hi=np.quantile(draw,[0.025/k,1-0.025/k])*100
                    row.update(family=family,family_size=k,simultaneous_low=float(lo),simultaneous_high=float(hi),
                               decision=decision(lo,hi),exclude_positive_gt_1pp=bool(hi<1),
                               practical_retention_lower_gt_minus_1=bool(lo>-1),
                               practical_loss_upper_lt_minus_1=bool(hi<-1))
                    # Reconstruct the same question-level paired changes without per-arm metric calls.
                    changes=[(scores[f"{a}/{seed}"][an.i]>scores[f"{a}/{seed}"][an.j]).astype(float)
                             -(scores[f"{b}/{seed}"][an.i]>scores[f"{b}/{seed}"][an.j]).astype(float) for seed in SEEDS]
                    numerator=np.bincount(an.pair_q,weights=np.mean(changes,axis=0),minlength=an.n)
                    alt=(an.per_question(numerator,an.base))
                    check(abs(alt[0]-point)<1e-12 and np.max(abs(alt[1]-draw))<1e-12,"independent strict paired bootstrap")
                effects.append(row)
                boot[f"effect/{label}/{s}/{metric}"]=draw
    scorer=save_arrays(f"SCORES/{phase}/{pool}.npz",dict(**binding,**computed))
    resc=save_arrays(f"BOOTSTRAP/{phase}/{pool}.npz",boot)
    ar=table(f"parts/{phase}_{pool}_results.csv",absolutes)
    er=table(f"parts/{phase}_{pool}_effects.csv",effects)
    ov=table(f"parts/{pool}_overlap.csv",overlap(pool,binding,scores,an)) if phase=="K1" else None
    save(f"parts/{phase}_{pool}_receipt.json",
         dict(status="VERIFIED",pool=pool,new_streams=len(computed),counts=counts,score=reference(scorer),
              bootstrap=reference(resc),results=reference(ar),effects=reference(er),
              overlap=reference(ov) if ov else None,**telemetry(start)))
    print("POOL_SCORED",phase,pool,len(computed),flush=True)


def write_trigger(absolute,effects,k1_score_seal):
    valid=[]
    trace=[]
    for pool in POOLS:
        picks={r["operator"]:float(r["ci_low"]) for r in absolute if r["pool"]==pool and
               r["state"]=="LEARNED" and r["seed"]=="equal_seed" and r["metric"]==METRICS[0]}
        check(set(picks)==set(OPS),"all three absolute Pair intervals")
        row=next(r for r in effects if r["pool"]==pool and r["comparison"]=="LEARNED:S-M"
                 and r["seed"]=="equal_seed" and r["metric"]==METRICS[0])
        lower=float(row["simultaneous_low"])
        eligible=min(picks.values())>CFG["k2_trigger"]["reference_pair_pct"] and lower>CFG["k2_trigger"]["std_minus_mean_lower_pp"]
        if eligible: valid.append(pool)
        trace.append(dict(pool=pool,learned_pair_absolute_ci_lows_pct=picks,
                          std_minus_mean_simultaneous_low_pp=lower,eligible=eligible))
    sources={f:reference(ROOT/f) for f in ("K1_FITS_SEALED.json","K1_RESULTS.csv","K1_EFFECTS.csv",k1_score_seal.name)}
    outpath=ROOT/"K2_TRIGGER.json"
    check(not outpath.exists(),"single immutable trigger evaluation")
    save(outpath.name,dict(triggered=bool(valid),eligible_pools=valid,criteria=CFG["k2_trigger"],
                           pool_observations=trace,fit_limit=6 if valid else 0,k1_sources=sources,
                           status="EXPLORATORY"))
    print("K2_TRIGGER",bool(valid),valid,flush=True)


def score_all(phase):
    start=time.monotonic()
    _,_,_=load_assets(phase)
    finish=ROOT/f"{phase}_SCORES_SEALED.json"
    check(not finish.exists(),"target scoring phase already sealed")

    def worker(pool):
        with out(f"logs/{phase}_score_{pool}.log").open("a",encoding="utf-8") as f:
            subprocess.run([sys.executable,"-u",__file__,"pool",phase,pool],stdout=f,stderr=subprocess.STDOUT,check=True)
        r=load(ROOT/f"parts/{phase}_{pool}_receipt.json")
        check(r["status"]=="VERIFIED","score receipt")
        return r

    with ThreadPoolExecutor(max_workers=3) as executor:
        result=list(executor.map(worker,POOLS))
    absolute=[row for r in result for row in rows(pin(r["results"]))]
    effects=[row for r in result for row in rows(pin(r["effects"]))]
    main=[r for r in effects if r["seed"]=="equal_seed" and r["metric"]==METRICS[0]]
    counts=(sum(r["new_streams"] for r in result),len(absolute),len(effects),len(main))
    check(counts=={"K1":(54,216,180,15),"K2":(9,36,108,9)}[phase],"exact taskbook target results")
    table(f"{phase}_RESULTS.csv",absolute)
    table(f"{phase}_EFFECTS.csv",effects)
    if phase=="K1":
        table("LEARNED_PAIR_OVERLAP.csv",[row for r in result for row in rows(pin(r["overlap"]))])
    save(finish.name,dict(status="VERIFIED",phase=phase,pools=result,streams=counts[0],fit=reference(ROOT/f"{phase}_FITS_SEALED.json"),
                          simultaneous_family_rows=main,**telemetry(start)))
    if phase=="K1":
        write_trigger(absolute,effects,finish)
    print("SCORES_SEALED",phase,counts,flush=True)


if __name__=="__main__":
    cpu_torch()
    mode,phase=sys.argv[1:3]
    if mode=="all": score_all(phase)
    elif mode=="pool": score_pool(phase,sys.argv[3])
    else: raise ValueError(mode)
