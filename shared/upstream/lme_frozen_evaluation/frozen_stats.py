"""Use Task57 question-cluster resamples to recompute the frozen comparison families."""
from __future__ import annotations
import argparse
import ctypes
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from frozen_inputs import (ARMS, DIAGNOSTICS, DRAWS, LOCK, POOLS, ROOT, SEEDS, TASK57, VIEWS,
                           array_sha, arrays, atom_json, check, check_stat, opened, read_json, read_jsonl, sha, subkeys)
from vc_metrics import Pairs, auroc, gap_stats

RESULT = ROOT/"CPU_RESULTS.json"
REPLAY = ROOT/"CPU_VERIFIED.json"
GPU = ROOT/"GPU_COMPLETE.json"
PREFLIGHT = ROOT/"GPU_PREFLIGHT.json"
METRICS = ("pair_macro","best8","auroc")
VARIANTS = ("C3_swap","C3_off")
METHODS = (*ARMS,"native",*VARIANTS)


def target_population(pool, record):
    q, nc = record["questions"], record["candidates"]
    p = check_stat(record["binding"])
    check(sha(p)==record["binding"]["sha256"], f"Population file hash for {pool}")
    b = arrays(p)
    owners, labels, plan, pairs = (b[k] for k in ("owner","labels","plan","pairs"))
    check(len(b["questions"])==q and len(labels)==nc and labels.dtype==np.int8 and
          np.isin(labels,(0,1)).all() and owners.dtype==np.int32 and plan.shape==(q,50,8) and
          np.array_equal(owners[plan],np.broadcast_to(np.arange(q)[:,None,None],plan.shape)) and
          array_sha(labels)==record["labels_sha256"] and array_sha(plan)==record["group_sha256"],
          f"Frozen labels/groups do not verify: {pool}")
    check(array_sha(np.stack((b["problem_id"],b["candidate_id"]),axis=1))==record["candidate_sha256"],f"Candidate binding {pool}")
    origin = check_stat(record["canonical"])
    check(sha(origin)==record["canonical"]["sha256"],f"Canonical file hash {pool}")
    canon = read_jsonl(origin)
    check(len(canon)==nc and all(
        str(row["problem_id"])==i and str(row["candidate_index"])==j and int(row["label"])==int(y)
        for row,i,j,y in zip(canon,b["problem_id"],b["candidate_id"],labels,strict=True)), f"Canonical labels differ: {pool}")
    p, n, by = pairs.T
    positive = np.bincount(owners[labels==1],minlength=q)
    negative = np.bincount(owners[labels==0],minlength=q)
    count = positive*negative
    check(len(pairs)==record["pairs"] and np.all((count>0)) and np.array_equal(np.bincount(by,minlength=q),count) and
          np.all(labels[p]==1) and np.all(labels[n]==0) and np.all(owners[p]==by) and np.all(owners[n]==by) and
          len(np.unique(p*nc+n))==len(p),f"Frozen positive-negative pairs differ: {pool}")
    return b


def question_weights(n,seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    w = np.empty((DRAWS,n),dtype=np.int16)
    for start in range(0,DRAWS,128):
        block=w[start:start+128]
        index=rng.integers(0,n,size=block.shape)+n*np.arange(len(block))[:,None]
        block[:]=np.bincount(index.ravel(),minlength=len(block)*n).reshape(block.shape)
    check(np.all(w.sum(1)==n),"Task57 question multiplicities")
    return w


def auc_kernel(receipt):
    source=TASK57/"auc57.cpp"
    digest=receipt["frozen_files"][str(source)]["sha256"]
    check(sha(source)==digest,"Task57 AUC kernel source")
    so=ROOT/"auc57.so"
    compiled=ROOT/"AUC_BUILD.json"
    if so.exists():
        check(read_json(compiled)=={"source_sha256":digest,"binary_sha256":sha(so)},"AUC binary SHA")
    else:
        with tempfile.TemporaryDirectory(prefix=".auc-",dir=ROOT) as tmp:
            dest=Path(tmp)/so.name
            subprocess.run(["g++","-std=c++17","-O3","-DNDEBUG","-shared","-fPIC",str(source),"-o",str(dest)],check=True)
            os.link(dest,so)
        atom_json(compiled,{"source_sha256":digest,"binary_sha256":sha(so)})
    f=ctypes.CDLL(str(so)).question_auc
    ip=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    wp=np.ctypeslib.ndpointer(np.int16,flags="C_CONTIGUOUS")
    dp=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
    f.argtypes=(wp,ctypes.c_size_t,ctypes.c_size_t,ip,ctypes.c_size_t,ip,ctypes.c_size_t,ip,ip,dp)
    f.restype=None
    return f


def auc_draws(x,b,w,fn):
    y=b["labels"]==1
    pos=x[y]; neg=x[~y]
    order=np.argsort(neg,kind="stable")
    left=np.searchsorted(neg[order],pos,side="left").astype(np.int32)
    right=np.searchsorted(neg[order],pos,side="right").astype(np.int32)
    draws=np.empty(len(w),dtype=np.float64)
    point=float(np.sum(left+right,dtype=np.int64)/(2*len(pos)*len(neg)))
    check(abs(point-auroc(x,b["labels"]))<1e-15,"AUROC point and midrank disagree")
    fn(w,len(w),w.shape[1],b["owner"][y],len(pos),b["owner"][~y][order],len(neg),left,right,draws)
    check(np.isfinite(draws).all(),"Invalid bootstrap AUROC")
    return point,draws


def auc_smoke(fn):
    y=np.array([1,0,1,0,0],dtype=np.int8)
    x=np.array([4.,4.,-1.,-2.,0.])
    owners=np.array([0,0,1,1,2],dtype=np.int32)
    w=np.array([[1,1,1],[1,0,2],[0,2,1],[3,0,0]],dtype=np.int16)
    _,values=auc_draws(x,{"labels":y,"owner":owners},w,fn)
    want=[]
    for row in w:
        idx=np.repeat(np.arange(len(x)),row[owners])
        pos=x[idx][y[idx]==1]; neg=x[idx][y[idx]==0]
        want.append(float(np.mean(pos[:,None]>neg)+.5*np.mean(pos[:,None]==neg)))
    check(np.allclose(want,values,rtol=0,atol=1e-15),"Task57 AUC tie and cluster reweight fixture")


def metric_samples(s,b,pairs,w,w64,fn,with_auc):
    positive=pairs.margins(s)>0
    pm=pairs.sum_by_question(positive)/pairs.counts
    g=s[b["plan"]]
    top=g==g.max(axis=2,keepdims=True)
    y=b["labels"][b["plan"]]
    credits=(np.sum(top*y,axis=2)/top.sum(axis=2)).mean(axis=1)
    values={"pair_macro":float(pm.mean()),"best8":float(credits.mean())}
    draws={"pair_macro":(w64@pm)/len(pm),"best8":(w64@credits)/len(credits)}
    if with_auc:
        values["auroc"],draws["auroc"]=auc_draws(s,b,w,fn)
    return values,draws


def interval(point,draws,family=1,scale=100.):
    a=.05/(2*family)
    check(np.isfinite(draws).all(),"Undefined bootstrap intervals")
    return {"value":scale*float(point),"ci95":[scale*float(x) for x in np.quantile(draws,[a,1-a])]}


def streams(pool,pr,gpu):
    values={m:{} for m in METHODS}
    assets={}
    reads={}
    bundle = check_stat(pr["native_archive"])
    old = check_stat(pr["native_gpu_archive"])
    check(sha(bundle)==pr["native_archive"]["sha256"] and sha(old)==pr["native_gpu_archive"]["sha256"],"Native target score archive identity")
    for view,tag in zip(VIEWS,("F","L"),strict=True):
        keys=[f"{a}_{s}" for a in ARMS for s in SEEDS]+[f"C3_{m}_{s}" for m in DIAGNOSTICS for s in SEEDS]
        folder=ROOT/"scores"/pool/view
        receipt=read_json(folder/"receipt.json")
        check(receipt==gpu["scores"][f"{pool}/{view}"] and sha(folder/"streams.npz")==receipt["file_sha256"] and
              receipt["formal_streams"]==12 and receipt["diagnostic_streams"]==6 and receipt["lock_sha256"]==sha(LOCK),
              f"Score manifest {pool}/{view}")
        scores=arrays(folder/"streams.npz")
        check(set(scores)==set(keys) and all(x.shape==(pr["candidates"],) and x.dtype==np.float32 and np.isfinite(x).all() and
              array_sha(x)==receipt["stream_sha256"][key] for key,x in scores.items()), f"Score vector identities {pool}/{view}")
        for method in (*ARMS,*VARIANTS):
            values[method][view]={str(seed):scores[f"{method}_{seed}"] for seed in SEEDS}
        source_keys=[f"B_{tag}_Native_{s}" for s in SEEDS]
        native = subkeys(bundle,source_keys)
        direct = subkeys(old,source_keys)
        check(all(np.array_equal(native[k],direct[k]) and native[k].shape==(pr["candidates"],) and
                  native[k].dtype==np.float32 and np.isfinite(native[k]).all() for k in source_keys), f"Native score parity {pool}/{view}")
        values["native"][view]={str(s):native[f"B_{tag}_Native_{s}"] for s in SEEDS}
        assets[view]={"scores_file":str(folder/"streams.npz"),"receipt_sha256":sha(folder/"receipt.json"),
                      "scores_sha256":receipt["file_sha256"],"streams_sha256":receipt["stream_sha256"],
                      "archive_native_file_sha256":pr["native_archive"]["sha256"],
                      "archive_native_vectors":{k:array_sha(x) for k,x in native.items()}}
        reads[view] = {k:receipt[k] for k in ("seconds","allocated_peak_bytes","reserved_peak_bytes")}
    return values,assets,reads


def score_change(a,b):
    x = b.astype(np.float64)-a
    return {"signed_mean":float(x.mean()),"mae":float(np.mean(np.abs(x))),
            "rmse":float(np.sqrt(np.mean(x*x))),"max_abs":float(np.max(np.abs(x)))}


def enough_rows(pool, policy, info, gpu, fn):
    b=target_population(pool,info)
    n=len(b["questions"])
    w=question_weights(n,policy["stats"]["seed_by_pool"][pool])
    w64=w.astype(np.float64)
    ps=Pairs(b["pairs"],n)
    vals,score_keys,resources=streams(pool,info,gpu)
    order=[(a,v,str(s)) for a in METHODS for v in VIEWS for s in SEEDS]
    print("CPU_BOOTSTRAP_START",pool,len(order),flush=True)
    with ThreadPoolExecutor(max_workers=min(8,len(os.sched_getaffinity(0)))) as thread:
        jobs={key:thread.submit(metric_samples,vals[key[0]][key[1]][key[2]],b,ps,w,w64,fn,key[0] not in VARIANTS) for key in order}
        metrics={key:job.result() for key,job in jobs.items()}
    seed_rows={}
    averages={}
    points={}
    samples={}
    for a in METHODS:
        seed_rows[a]={}
        averages[a]={}
        for v in VIEWS:
            rows={str(s):metrics[a,v,str(s)] for s in SEEDS}
            met=tuple(rows[str(SEEDS[0])][0])
            seed_rows[a][v]={s:{m:interval(x[m],draw[m]) for m in met} for s,(x,draw) in rows.items()}
            for m in met:
                points[a,v,m]=np.mean([p[m] for p,_ in rows.values()])
                samples[a,v,m]=np.mean([d[m] for _,d in rows.values()],axis=0)
            averages[a][v]={m:interval(points[a,v,m],samples[a,v,m]) for m in met}

    gap_point={};gap_boot={};gaps={}
    near=policy["stats"]["gaps"]["near_zero"]
    denom=(w64@ps.counts)[:,None]
    for a in (*ARMS,"native"):
        rows={}
        draws=[]
        for seed in map(str,SEEDS):
            point,perq=gap_stats(*(vals[a][v][seed] for v in VIEWS),ps,near)
            draws.append((w64@perq)/denom)
            rows[seed]=point
        gap_point[a]=np.mean([r["disagreement"] for r in rows.values()])
        gap_boot[a]=np.mean(draws,axis=0)
        gaps[a]={"seeds":rows,"disagreement_pct":interval(gap_point[a],gap_boot[a][:,0]),
                 "huber":interval(np.mean([r["huber"] for r in rows.values()]),gap_boot[a][:,1],scale=1.)}

    def difference(a,b,v,m,family=1):
        return interval(points[a,v,m]-points[b,v,m],samples[a,v,m]-samples[b,v,m],family)
    delta=[points["C3",v,"pair_macro"]-points["C1",v,"pair_macro"] for v in VIEWS]
    draw=np.mean([samples["C3",v,"pair_macro"]-samples["C1",v,"pair_macro"] for v in VIEWS],axis=0)
    main=interval(np.mean(delta),draw,family=2)
    main["seed_effect_pp"]={str(s):50*sum(metrics["C3",v,str(s)][0]["pair_macro"]-metrics["C1",v,str(s)][0]["pair_macro"] for v in VIEWS)
                            for s in SEEDS}
    performance=[{"view":v,"metric":m,"contrast":"C3-C1",**difference("C3","C1",v,m,10)} for v in VIEWS for m in ("pair_macro","best8")]
    secondary=[*performance,{"metric":"disagreement","contrast":"C1-C3",**interval(gap_point["C1"]-gap_point["C3"],
                            gap_boot["C1"][:,0]-gap_boot["C3"][:,0],10)}]
    describe={}
    for a,z in (("C3","C1"),("C3","C0"),("C2","C0"),("C3","C2"),("C3","native")):
        met=("auroc",) if z=="C1" else METRICS
        describe[f"{a}-{z}"]={v:{m:difference(a,z,v,m) for m in met} for v in VIEWS}
    diagnostic={}
    for a in VARIANTS:
        diagnostic[a]={v:{"delta":{m:difference(a,"C3",v,m) for m in ("pair_macro","best8")},
                         "score_error":{s:score_change(vals["C3"][v][s],vals[a][v][s]) for s in map(str,SEEDS)}} for v in VIEWS}
    collapse=[f"{s}/{v}" for s,point in gaps["C3"]["seeds"].items() for v in VIEWS if point["margins"][v]["median_abs_margin"]<=near]
    print("CPU_BOOTSTRAP_COMPLETE",pool,len(order),flush=True)
    return {"main":main,"secondary":secondary,"absolute_seed":seed_rows,"absolute_mean":averages,
            "gaps":gaps,"descriptive":describe,"diagnostics":diagnostic,"collapse_screen_flags":collapse,
            "scores":score_keys,"readout_resources":resources,"bootstrap_weights_sha256":array_sha(w)}


def timing_summary(gpu,policy):
    out={}
    for pool in POOLS:
        file=ROOT/"scores"/pool/"timing.json"
        check(sha(file)==gpu["timings"][pool],f"Timing SHA for {pool}")
        raw=read_json(file)
        check(raw["lock_sha256"]==sha(LOCK),"Timing lock")
        rows=[]
        for a in policy["cost"]["arm"]:
            for view in VIEWS:
                for bs in policy["cost"]["batches"]:
                    nodes=[item for item in raw["cells"] if (item["arm"],item["view"],item["batch"])==(a,view,bs)]
                    check(sorted(i["seed"] for i in nodes)==sorted(SEEDS) and len({r["cases_sha256"] for r in nodes})==1,"Latency sampling")
                    data={"arm":a,"view":view,"batch":bs,"samples":sum(len(i["latency_pure_ms"]) for i in nodes)}
                    for m in ("pure","warm"):
                        vals=np.concatenate([x[f"latency_{m}_ms"] for x in nodes])
                        check(np.isfinite(vals).all() and np.all(vals>=0),"Invalid latency")
                        data[f"{m}_p50_p95_ms"]=[float(x) for x in np.quantile(vals,[.5,.95])]
                        data[f"{m}_incremental_peak_bytes"]=max(i[f"{m}_incremental_peak_bytes"] for i in nodes)
                    data["warm_absolute_peak_bytes"]=max(i["warm_absolute_peak_bytes"] for i in nodes)
                    rows.append(data)
        check(len(raw["cells"])==24,"Expected 24 timing panels")
        out[pool]=rows
    return out


def classify(pools):
    main={p:row["main"] for p,row in pools.items()}
    adverse=[{"pool":p,**x} for p,row in pools.items() for x in row["secondary"] if "view" in x and x["ci95"][1]<0.]
    yes=[p for p,x in main.items() if x["ci95"][0]>0.]
    if len(yes)==2 and not adverse:
        status="LOW_RANK_GENERALIZES_STRONGLY"
    elif len(yes)==1:
        other=next(p for p in pools if p not in yes)
        lo,hi=main[other]["ci95"]
        status="LOW_RANK_EVIDENCE_LIMITED" if -1.<lo<=0.<=hi else "LOW_RANK_NOT_ESTABLISHED"
    else:
        status="LOW_RANK_NOT_ESTABLISHED"
    return {"status":status,"primary_positive_pools":yes,"adverse_simultaneous_view_results":adverse}


def compute():
    policy,rec=opened()
    gpu=read_json(GPU)
    pre=read_json(PREFLIGHT)
    check(gpu["lock_sha256"]==pre["lock_sha256"]==sha(LOCK) and gpu["gpu_preflight_sha256"]==sha(PREFLIGHT) and
          gpu["status"]=="48_MAIN_24_DIAGNOSTIC_STREAMS_SEALED" and len(gpu["scores"])==4 and
          gpu["transformer_forwards"]==gpu["trained_heads"]==0 and pre["status"]=="24_PILOT_DEV_STREAMS_EXACT",
          "Complete frozen GPU evidence required")
    fn=auc_kernel(rec)
    auc_smoke(fn)
    pools={p:enough_rows(p,policy,rec["pools"][p],gpu,fn) for p in POOLS}
    gpu_sessions=[read_json(f) for f in sorted((ROOT/"gpu_sessions").glob("*.json"))]
    check(gpu_sessions and gpu_sessions[-1]["status"]=="complete","GPU session completion")
    decision=classify(pools)
    return {"status":decision["status"],"decision":decision,"pools":pools,
            "lock_sha256":sha(LOCK),"input_sha256":policy["inputs_sha256"],"gpu_sha256":sha(GPU),
            "gpu_preflight_sha256":sha(PREFLIGHT),"stats_code_sha256":sha(Path(__file__)),
            "auc_build":read_json(ROOT/"AUC_BUILD.json"),"gpu_sessions":gpu_sessions,
            "cost":timing_summary(gpu,policy),"scoring_completed_taipei":gpu["completed_taipei"],
            "gpu":pre["gpu"],"torch":pre["torch"],"cuda":pre["cuda"],"adapters":pre["adapters"]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    out=compute()
    if RESULT.exists():
        check(json.dumps(out,sort_keys=True)==json.dumps(read_json(RESULT),sort_keys=True),
              "CPU score and interval recomputation differs")
    else:
        check(not args.verify,"Missing original CPU scores")
        atom_json(RESULT,out)
    if args.verify:
        rec={"status":"CPU_REPLAY_MATCHED","lock_sha256":sha(LOCK),"results_sha256":sha(RESULT),
             "scoring_sha256":out["gpu_sha256"],"decision":out["status"],"pools":list(POOLS),
             "checks":["72 scored streams and 12 archived native streams","locked bootstrap families","latency receipts"]}
        if REPLAY.exists():
            check(read_json(REPLAY)==rec,"Earlier CPU replay receipt")
        else:
            atom_json(REPLAY,rec)
    print("CPU_REPLAY_MATCHED" if args.verify else "CPU_RESULTS_SEALED",out["status"],sha(RESULT),flush=True)


if __name__=="__main__":
    main()
