"""CPU-only stage gates and aggregation for P08-R."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from read_only import (ROOT, BASE, CFG, NUM, SEEDS, STATES, OPS, POOLS, Archive, check, sha, ref, read, table,
                       save, save_text, csv_rows, np_binding, pair_lists, load_stats, qualified,
                       scaled_check, use_cpu_torch, telemetry, output)
from distribution import run_split, measure_values, stats_for_measure, MEASURES
from fixed_margin import run_pool, margin, get_tail, tail_arrays, FACTOR_NAMES


def prelocked():
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","CPU flag")
    check(sha(ROOT/"TASK_SPEC.md")==CFG["taskbook_sha256"],"exact user attachment")
    subprocess.run(["sha256sum","--strict","--quiet","-c","PRELOCK_SHA256.txt"],cwd=ROOT,check=True)


def file_bytes():
    return sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())


def budget_check(start):
    check(time.monotonic()-start<CFG["budget"]["wall_seconds"],"CPU wall budget")
    check(file_bytes()<CFG["budget"]["new_output_bytes"],"maximum new output budget")


def r0(torch):
    start=time.monotonic()
    prelocked()
    check(not (ROOT/"R0_SEAL.json").exists(),"R0 unspent gate")
    ar=Archive()
    fingerprints=[]
    for key,record in ar.provenance["fronts"].items():
        for st,r in record.items():
            check((r["epoch"]==0)==(st=="INIT") and st in STATES and len(r["tensor_sha256"])==9,"frozen INIT/LEARNED receipt")
            p=ar.pin(r["frozen"],verify=False)
            fingerprints.append(dict(domain_seed=key,state=st,epoch=r["epoch"],frozen_path=str(p),
                                     sha256=r["frozen"]["sha256"],checkpoint_sha256=r["checkpoint"]["sha256"]))
    table("FROZEN_FRONT_IDENTITIES.csv",fingerprints)
    ar_meta=[]
    algebra=[]
    replay=[]
    r1_seconds=0.0
    r1_pairs=0
    r2_seconds=0.0
    r2_pairs=0
    train_and_dev_pairs=0
    for split in ar.splits:
        d=ar.splits[split]["domain"]
        spec=ar.splits[split]
        path=ar.summary(split,verify=split not in POOLS)
        ar_meta.append(dict(split=split,domain=d,candidates=spec["candidates"],tokens=spec["tokens"],
                            questions=ar.provenance["splits"][split]["questions"],file=str(path),
                            sha256=spec["summary"]["sha256"],field_dtype=NUM["input_dtype"]))
        if split in POOLS:
            continue
        with np.load(path,allow_pickle=False) as f:
            b=np_binding(f)
            lengths=np.diff(b["offsets"])
            take=np.unique(np.r_[np.arange(128),
                                 np.arange(len(lengths)//2,len(lengths)//2+128),
                                 np.arange(len(lengths)-128,len(lengths))])
            q,owner,groups=pair_lists(b)
            train_and_dev_pairs+=sum(len(v) for v in groups.values())
            if split.endswith("_train"):
                check(len(groups["PN"])==ar.provenance["pair_archives"][d]["counts"]["pairs"],"sealed complete TRAIN pair count")
            for st in STATES:
                for seed in SEEDS:
                    if split.endswith("_train"):
                        x=load_stats(f,st,seed,take)
                        _,diag=qualified(x,lengths[take])
                        algebra.append(dict(split=split,state=st,seed=seed,anchors=len(take),**diag))
                        continue
                    x=load_stats(f,st,seed)
                    _,diag=qualified({name:z[take] for name,z in x.items()},lengths[take])
                    algebra.append(dict(split=split,state=st,seed=seed,anchors=len(take),**diag))
                    if split=="gsm8k_val" and st=="INIT" and seed==42:
                        d0,_=qualified(x,lengths)
                        xx=measure_values(x,d0)
                        t=time.monotonic()
                        for code in ("PN","PP","NN"):
                            pairs=groups[code]
                            for m in MEASURES:
                                stats_for_measure(m,xx,d0["positive"],pairs,len(q),seed,st,split,code)
                            r1_pairs+=len(pairs)
                        r1_seconds+=time.monotonic()-t
                    for op in (*OPS,*(("P",) if st=="LEARNED" else ())):
                        r=ar.fit(d,st,seed,op)
                        norm,w=get_tail(ar,r,torch)
                        with np.load(ar.pin(r["dev_scores"]),allow_pickle=False) as nf:
                            old=nf["selected_dev"]
                        source=x[op if op!="P" else "p"]
                        ts=tail_arrays(source,norm,w,torch,old)
                        err=scaled_check(ts[-2],old.astype(float),"DEV archived FP32/F64 endpoint envelope",
                                         NUM["archive_round_atol"],NUM["archive_round_rtol"])
                        metrics={}
                        if st=="LEARNED" and op in OPS:
                            idx=np.linspace(0,len(groups["PN"])-1,512,dtype=int)
                            pairs=groups["PN"][idx]
                            selected=np.unique(pairs[:,:2])
                            small={k:v[selected] for k,v in x.items()}
                            qtips,_=qualified(small,lengths[selected])
                            anchors=np.column_stack((np.searchsorted(selected,pairs[:,:2]),pairs[:,2]))
                            sz,su,sw,sv,si,ss=ts
                            st0=(sz[selected],su[selected],sw,sv,si[selected],ss[selected])
                            t=time.monotonic()
                            _,metrics=margin(small,qtips,op,anchors,st0,norm,old[selected])
                            r2_pairs+=len(pairs)
                            r2_seconds+=time.monotonic()-t
                        replay.append(dict(stage="R0_DEV",split=split,operator=op,state=st,seed=seed,
                                           candidates=len(old),bitwise_score_replay=True,
                                           endpoint_fp64_archive_max_abs=err,**metrics))
    check(len(replay)==42 and len(algebra)==24,"all matched seeds and states in R0")
    table("ASSET_GATE_MANIFEST.csv",ar_meta)
    table("R0_ANCHORS.csv",algebra)
    table("REPLAY_CHECK.csv",replay)
    plan=CFG["budget"]
    q=sum(r["questions"] for r in ar_meta)
    n_pair=sum(c[2] for c in CFG["target_counts"].values())
    workers=plan["split_workers"]
    r1_est=r1_seconds/r1_pairs*(train_and_dev_pairs+3.5*n_pair)*6/workers
    r2_est=r2_seconds/r2_pairs*n_pair*9/workers
    storage_bound=q*6*32*(14*56+6*3)+n_pair*9*113+64*2**20
    wall_est=1.5*(r1_est+r2_est)+38.
    check(wall_est < plan["wall_seconds"] and storage_bound < plan["new_output_bytes"] and
          shutil.disk_usage(ROOT).free>plan["new_output_bytes"],"preflight forecast above allowed CPU/disk budget")
    gate={"status":"VERIFIED","p08_manifest":CFG["parent_manifest_sha256"],"archive_files_checked":ar.used,
          "archive_has_all_seven_splits":True,"frozen_identities":len(fingerprints),"dev_replayed_streams":len(replay),
          "r0_calculated_margin_pairs":r2_pairs,"r1_pilot_pair_rows":r1_pairs,"r1_pilot_seconds":r1_seconds,
          "r2_pilot_seconds":r2_seconds,"forecast_wall_seconds":wall_est,"forecast_output_envelope_bytes":storage_bound,
          "forecast_note":"CPU empirical pilot, three workers; output envelope uses full F64 aggregates plus allowance for CSV; compressed NPZ in production.",
          "disk_available_bytes":shutil.disk_usage(ROOT).free,**telemetry(start)}
    save("R0_SEAL.json",gate)
    save_text("ASSET_GATE.md","# P08-R R0 资产门槛\n\nP08 原封存索引与使用资产 SHA 均按原始归档核对。两域×三种子 INIT/LEARNED 身份、FP64 候选级摘要、原题/配对及 42 条 DEV 归档分数逐值验收。输出只写 P4-MECH-08-R。TRAIN/DEV 代数锚点、资源预估与 R2 小块积分见 R0_SEAL.json、R0_ANCHORS.csv、REPLAY_CHECK.csv。原 P08 前端身份来自封存收据及权重指纹。\n")
    print("R0_VERIFIED",len(replay),round(wall_est,2),storage_bound,flush=True)


def worker(task,key):
    path=output(f"logs/{task}_{key}.log")
    with path.open("a",encoding="utf-8") as f:
        subprocess.run([sys.executable,"-B","-u",__file__,task,key],stdout=f,stderr=subprocess.STDOUT,check=True)
    r=read(ROOT/f"parts/{key}_{task.upper()}.json")
    check(r["status"]=="VERIFIED",task+" part "+key)
    print(task.upper()+"_COMPLETE",key,round(r["wall_seconds"],3),flush=True)
    check(file_bytes()<CFG["budget"]["new_output_bytes"],"new disk budget")
    return r


def avg(rows,key):
    a=[float(x[key]) for x in rows if x[key] not in (None,"")]
    return float(np.mean(a)) if a else ""


def compact_r1(rows):
    by=defaultdict(list)
    for r in rows:
        by[tuple(r[k] for k in ("split","state","group","metric","seed"))].append(r)
    out=[]
    for k,g in by.items():
        a={name:value for name,value in zip(("split","state","group","metric","seed"),k,strict=True)}
        check(len(g)==32,"all 32 channels before equal weighting")
        out.append(dict(**a,channels_defined=sum(r["q_mean_abs"]!="" for r in g),
                        channel_pairs=int(sum(int(r["valid_pairs"]) for r in g)),**{f"channel_avg_{m}":avg(g,m) for m in
                         ("signed_q_mean","q_mean_abs","q_rms","q25","q50","q75","q_exact_equal","q_near_equal")}))
    by=defaultdict(list)
    for r in out:
        by[tuple(r[k] for k in ("split","state","group","metric"))].append(r)
    for k,g in by.items():
        check(len(g)==3,"all seeds")
        d=dict(zip(("split","state","group","metric"),k,strict=True))
        out.append(dict(**d,seed="equal_seed",channels_defined=avg(g,"channels_defined"),
                        channel_pairs=avg(g,"channel_pairs"),
                        **{m:avg(g,m) for m in g[0] if m.startswith("channel_avg_")}))
    return out


def r1_all(ar,start):
    began=time.monotonic()
    check(read(ROOT/"R0_SEAL.json")["status"]=="VERIFIED","R0 gate")
    with ThreadPoolExecutor(max_workers=CFG["budget"]["split_workers"]) as exe:
        parts=list(exe.map(lambda s:worker("r1",s),ar.splits))
    factors=[r for p in parts for r in csv_rows(p["factors"]["path"])]
    check(len(factors)==7*6*3*len(MEASURES)*32,"all channels, splits and scopes")
    counts=sum(p["training_normalizers_checked"] for p in parts)
    check(counts==42,"all 42 TRAIN-only normalizers")
    assembly={}
    for name,rows in (("FACTOR_CONSTRAINTS.csv",factors),
                      ("FACTOR_SUMMARY.csv",compact_r1(factors)),
                      ("COVERAGE.csv",[r for p in parts for r in csv_rows(p["coverage"]["path"])]),
                      ("BOUNDARY_AND_IDENTITY.csv",[r for p in parts for r in csv_rows(p["edges"]["path"])]),
                      ("P_ONLY_BOUND.csv",[r for p in parts if p["p_bound"] for r in csv_rows(p["p_bound"]["path"])])):
        assembly[name]=ref(table(name,rows))
    budget_check(start)
    save("R1_SEAL.json",dict(status="VERIFIED",parts=parts,tables=assembly,factor_rows=len(factors),
                            full_train_norm_count=counts,**telemetry(began)))
    print("R1_VERIFIED",len(factors),counts,flush=True)


def r2_all(start):
    began=time.monotonic()
    check(read(ROOT/"R1_SEAL.json")["status"]=="VERIFIED","R1 gate")
    with ThreadPoolExecutor(max_workers=CFG["budget"]["split_workers"]) as exe:
        parts=list(exe.map(lambda s:worker("r2",s),POOLS))
    scores=[r for p in parts for r in csv_rows(p["checks"]["path"])]
    qrows=[r for p in parts for r in csv_rows(p["by_question"]["path"])]
    summary=[r for p in parts for r in csv_rows(p["summary"]["path"])]
    check(len(scores)==27 and len(summary)==27*5 and len(qrows)==sum(v[0] for v in CFG["target_counts"].values())*9,
          "all original questions and fixed LEARNED tails")
    for pool in POOLS:
        for op in OPS:
            for factor in FACTOR_NAMES:
                v=[r for r in summary if r["pool"]==pool and r["operator"]==op and r["factor"]==factor and r["seed"]!="equal_seed"]
                check(len(v)==3,"3 fixed seeds for normalized share")
                summary.append(dict(pool=pool,operator=op,factor=factor,seed="equal_seed",
                    absolute_share=avg(v,"absolute_share"),same_direction=avg(v,"same_direction"),
                    cancellation_ratio=avg(v,"cancellation_ratio"),zero_denominator_questions_seed_mean=avg(v,"zero_denominator_questions"),
                    direction_pairs_seed_mean=avg(v,"direction_pairs"),direction_questions_seed_mean=avg(v,"direction_questions"),
                    factor_zero_pairs_seed_mean=avg(v,"factor_zero_pairs"),archive_ties_seed_mean=avg(v,"archive_ties")))
    paths={}
    for name,rows in (("REPLAY_CHECK.csv",csv_rows(ROOT/"REPLAY_CHECK.csv")+scores),
                      ("FIXED_MARGIN_DECOMPOSITION.csv",qrows),("FIXED_MARGIN_SUMMARY.csv",summary)):
        paths[name]=ref(table(name,rows))
    budget_check(start)
    save("R2_SEAL.json",dict(status="VERIFIED",score_streams=len(scores),question_rows=len(qrows),
                            recorded_pair_margins=sum(int(r["pairs"]) for r in scores),parts=parts,tables=paths,
                            **telemetry(began)))
    print("R2_VERIFIED",len(scores),len(qrows),flush=True)


def main():
    stage=sys.argv[1]
    if stage=="r1":
        return run_split(sys.argv[2])
    if stage=="r2":
        return run_pool(sys.argv[2],use_cpu_torch())
    if stage=="preflight":
        return r0(use_cpu_torch())
    check(stage=="full","explicit phase")
    prelocked()
    check(not (ROOT/"R2_SEAL.json").exists(),"single sealed run")
    started=time.monotonic()
    ar=Archive()
    phase="R1"
    try:
        r1_all(ar,started)
        phase="R2"
        r2_all(started)
    except (Exception, KeyboardInterrupt) as err:
        save("RUN_BLOCKER.json",dict(stage=phase,error=repr(err),elapsed_seconds=time.monotonic()-started,
                                    output_bytes=file_bytes()))
        raise
    check(sha(BASE/"SHA256SUMS.txt")==CFG["parent_manifest_sha256"],"parent seal remains intact")
    save("RUN_RECEIPT.json",dict(status="VERIFIED",wall_budget_seconds=CFG["budget"]["wall_seconds"],
                                measured_full_seconds=time.monotonic()-started,output_before_report_bytes=file_bytes(),
                                device="CPU",gpu_seconds=0,new_tail_fits=0,optimizer_steps=0,backbone_forwards=0,
                                new_frontend_computations=0,raw_state_bytes_read=0,**telemetry(started)))
    print("P408R_RESULTS_VERIFIED",flush=True)


if __name__=="__main__":
    main()
