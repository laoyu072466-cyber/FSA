"""K2 descriptive distribution and conditional-moment summaries. Reads no scores."""
from __future__ import annotations

import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from p408_extract import FIELDS
from p408_io import (ROOT, DOMAINS, STATES, SEEDS, SPLITS, CFG, check, pin, load, reference, telemetry,
                     load_binding, save, save_arrays, table, out)


SCALED=("a","M","S")
CONDITIONAL=("a","v_plus","ell_plus","a_scaled")
QUANTILES=CFG["summary"]["quantiles"]


def read_scan():
    scan=load(ROOT/"K0_SCAN_SEAL.json")
    check(scan["status"]=="VERIFIED", "same single scan")
    return {r["split"]:r["summary"] for r in scan["splits"]}


def training_scales(summaries):
    scales={}
    rows=[]
    for d in DOMAINS:
        with np.load(pin(summaries[d+"_train"]),allow_pickle=False) as f:
            for s in SEEDS:
                for st in STATES:
                    key=f"{st}/{s}"
                    rms=np.sqrt(np.mean(f[key+"/M"]**2+f[key+"/S"]**2,axis=0))
                    low=rms<CFG["fit"]["scale_floor"]
                    vals=np.where(low,1.0,rms)
                    scales[f"{d}/{key}"]=vals
                    rows.extend(dict(domain=d,state=st,seed=s,channel=j,train_activations_rms=float(rms[j]),
                                     scale_denominator=float(vals[j]),low_scale=bool(low[j])) for j in range(32))
    a=table("TRAIN_CHANNEL_SCALES.csv",rows)
    p=save_arrays("DIAGNOSTICS/TRAIN_CHANNEL_SCALES.npz",scales)
    return reference(p),reference(a)


def qvalues(value,group,mask,nq):
    count=np.zeros((nq,value.shape[1]),dtype=np.int32)
    total=np.zeros_like(count,dtype=np.float64)
    np.add.at(total,group,np.where(mask,value,0.))
    np.add.at(count,group,mask)
    return np.divide(total,count,out=np.zeros_like(total),where=count>0),count


def moments_summary(x,measure,owner,labels,nq):
    valid=np.isfinite(x)
    mean,count=qvalues(x,owner,valid,nq)
    pos,np0=qvalues(x,owner,valid & labels[:,None],nq)
    neg,nn0=qvalues(x,owner,valid & ~labels[:,None],nq)
    active=(np0>0)&(nn0>0)
    gap=pos-neg
    cases={"q_mean":mean,"q_n":count,"q_pos_mean":pos,"q_neg_mean":neg,
           "q_pos_n":np0,"q_neg_n":nn0,"q_pos_minus_neg":np.where(active,gap,0.),"q_mixed":active}

    def get_stats(v,mean,count,gap,mixed,channel):
        q=np.quantile(v,QUANTILES) if v.size else [""]*len(QUANTILES)
        alive=count>0
        return dict(measure=measure,channel=channel,covered_candidates=len(v) if channel!="all" else "",
                    candidate_channel_cells=len(v),available_question_cells=int(alive.sum()),
                    mixed_question_cells=int(mixed.sum()),
                    candidate_cell_mean=float(v.mean()) if v.size else "",
                    question_equal_mean=float(mean[alive].mean()) if alive.any() else "",
                    same_question_pos_minus_neg=float(gap[mixed].mean()) if mixed.any() else "",
                    **{f"p{int(100*p):02d}":float(t) if t!="" else "" for p,t in zip(QUANTILES,q,strict=True)})

    rows=[get_stats(x[valid],mean,count,gap,active,"all")]
    for j in range(x.shape[1]):
        rows.append(get_stats(x[:,j][valid[:,j]],mean[:,j],count[:,j],gap[:,j],active[:,j],j))
    return rows,cases


def describe_split(split):
    start=time.monotonic()
    r=read_scan()[split]
    path=pin(r)
    b=load_binding(path,split)
    if "owner" in b:
        owner,q=b["owner"],b["questions"]
    else:
        q,owner=np.unique(b["problem_id"],return_inverse=True)
    labels=b["labels"].astype(bool)
    domain=SPLITS[split]
    output=[]
    qdata=dict(questions=q,owner=owner,labels=b["labels"],length=np.diff(b["offsets"]))
    scale_ref=load(ROOT/"DIAGNOSTIC_INPUT_SEAL.json")["train_scales"]
    with np.load(pin(scale_ref),allow_pickle=False) as scales,np.load(path,allow_pickle=False) as a:
        for seed in SEEDS:
            for st in STATES:
                key=f"{st}/{seed}"
                arr={field:a[f"{key}/{field}"].astype(np.float64,copy=False) for field in (*FIELDS,"all_zero","all_positive")}
                denom=scales[f"{domain}/{key}"]
                arr.update({k+"_scaled":arr[k]/denom for k in SCALED})
                for k in CONDITIONAL:
                    arr[k]=np.where(arr["all_zero"]==0,arr[k],np.nan)
                total_variance=arr["S"]**2
                arr["within_positive_var_share"]=np.divide(
                    arr["p"]*np.nan_to_num(arr["v_plus"]),total_variance,out=np.full_like(total_variance,np.nan),where=total_variance>0)
                arr["lme_two_point_gap_fraction"]=np.divide(
                    arr["lme_excess"],arr["L"],out=np.full_like(arr["L"],np.nan),where=arr["L"]>0)
                arr["activation_p_minus_p_eps"]=arr["p"]-arr["p_eps"]
                for name,value in arr.items():
                    rows,cases=moments_summary(value,name,owner,labels,len(q))
                    output.extend(dict(split=split,domain=domain,state=st,seed=seed,
                                       candidate_total=len(owner),original_questions=len(q),
                                       role="EXPLORATORY_DESCRIPTIVE",**r) for r in rows)
                    qdata.update({f"{key}/{name}/{k}":v for k,v in cases.items()})
    csv_payload=table(f"parts/{split}_activation_diagnostics.csv",output)
    npz_payload=save_arrays(f"DIAGNOSTICS/{split}_question_moments.npz",qdata,compressed=True)
    save(f"parts/{split}_activation_receipt.json",dict(split=split,rows=len(output),status="VERIFIED",
                                                      csv=reference(csv_payload),per_question=reference(npz_payload),
                                                      **telemetry(start)))
    print("K2_DESCRIPTIVE_SPLIT",split,len(output),flush=True)


def describe_all():
    import csv

    start=time.monotonic()
    check(not (ROOT/"K2_DIAGNOSTIC_SEAL.json").exists(),"unspent descriptive stage")
    summaries=read_scan()
    scale,table_ref=training_scales(summaries)
    save("DIAGNOSTIC_INPUT_SEAL.json",dict(train_scales=scale,scale_table=table_ref,
                                          k0=reference(ROOT/"K0_SCAN_SEAL.json"),source=reference(__file__)))

    def worker(split):
        with out(f"logs/diag_{split}.log").open("a",encoding="utf-8") as f:
            subprocess.run([sys.executable,"-B","-u",__file__,"split",split],stdout=f,stderr=subprocess.STDOUT,check=True)
        return load(ROOT/f"parts/{split}_activation_receipt.json")

    with ThreadPoolExecutor(max_workers=3) as jobs:
        done=list(jobs.map(worker,SPLITS))
    entries=[]
    for r in done:
        with pin(r["csv"]).open(newline="",encoding="utf-8") as f:
            entries.extend(csv.DictReader(f))
    allrows=table("ACTIVATION_DISTRIBUTIONS.csv",entries)
    measures=("p","p_eps","all_zero","all_positive","a","M","S","L","S_two","L_two","var_excess","lme_excess",
              "a_scaled","M_scaled","S_scaled","within_positive_var_share","lme_two_point_gap_fraction")
    pools=[]
    for split in SPLITS:
        for state in STATES:
            for measure in measures:
                choose=[q for q in entries if q["split"]==split and q["state"]==state and
                        q["measure"]==measure and q["channel"]=="all"]
                check(len(choose)==3,"descriptive summaries for all three seeds")
                pools.append(dict(split=split,state=state,measure=measure,
                                  **{key:float(np.mean([float(r[key]) for r in choose if r[key]!=""])) if
                                     any(r[key]!="" for r in choose) else "" for key in
                                     ("question_equal_mean","candidate_cell_mean","same_question_pos_minus_neg",
                                      "available_question_cells","mixed_question_cells","p05","p25","p50","p75","p95")}))
    summary=table("ACTIVATION_SPLIT_SUMMARY.csv",pools)
    save("K2_DIAGNOSTIC_SEAL.json",dict(status="VERIFIED",rows=len(entries),splits=done,
                                       all_distributions=reference(allrows),split_summary=reference(summary),
                                       description="all channels; no extra significance screening or new fit",
                                       **telemetry(start)))
    print("K2_DIAGNOSTICS_SEALED",len(entries),flush=True)


if __name__=="__main__":
    check(sys.argv[1] in ("all","split"),"valid diagnostic stage")
    if sys.argv[1]=="all": describe_all()
    else: describe_split(sys.argv[2])
