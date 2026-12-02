import argparse
import csv
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import torch

import preflight_1p5b as pre

HERE=Path(__file__).resolve().parent
T24=HERE.parent/"AIJ-Task24-Independent-Pooling-Pilot"
T25=HERE.parent/"AIJ-Task25-Independent-Pooling-Three-Seed"
ARMS=("MS","LME","Segment")
SEEDS=(42,123,456)
METRICS=("best8","pair_macro","auroc")
check,read,sha,atomic=pre.check,pre.read,pre.sha,pre.atomic


def worker(seed):
    spec=importlib.util.spec_from_file_location(f"task27_seed_{seed}",HERE/"trainer_1p5b.py")
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    check(Path(m.raw.__file__).parent==T24 and m.HERE==T24,"Task24 trainer dependency changed")
    m.SEED=seed
    m.HERE=HERE/f"seed_{seed}"
    return m


def proof_source():
    cfg=read(T25/"frozen_configuration.json")
    result=read(T25/"result_manifest.json")
    t24=read(T24/"training_configuration.json")
    t22=read(HERE.parent/"AIJ-Task22-Pooling-Benchmark/frozen_configuration.json")
    check((result["status"],result["new_training_runs"],result["test_accessed"])==("PASS",12,False)
          and sha(T25/"frozen_configuration.json")==result["configuration_sha256"]
          and sha(T24/"train.py")==sha(HERE/"task24_train.py")==cfg["source_archives"]["task24_trainer_sha256"]
          and sha(pre.original.__file__)==t22["upstream_sha256"]["original_single_code"]
          and sha(pre.original.base.__file__)==t22["upstream_sha256"]["original_pair_code"]
          and all(t24["arms"][a]==cfg["arms"][a] for a in ARMS) and t24["recipe"]==cfg["training_recipe"],
          "Task25 training reference differs")
    return cfg,result


def get_context(dataset,w):
    evidence_path=HERE/"preflight_manifest.json"
    preflight=read(evidence_path)
    check(preflight["status"] in ("MATH_RAW_MISSING","FULL_RAW_READY") and preflight["test_accessed"] is False
          and preflight["sources"]["preflight_sha256"]==sha(pre.__file__)
          and preflight["sources"]["original_single_sha256"]==sha(pre.original.__file__),
          "Task27 preflight differs")
    groups={s:pre.identity(dataset,s,count) for s,count in pre.SCOPE[dataset].items()}
    new_path=HERE/"math_raw_manifest.json"
    new=None
    if dataset=="math" and not all(g["proof"]["present"] for g in groups.values()):
        check(new_path.is_file(),"authorized and verified MATH raw cache required")
        new=read(new_path)
        check(new["status"]=="PASS" and (new["rows"],new["test_accessed"])==(20179,False)
              and new["preflight_sha256"]==sha(evidence_path),"MATH extraction provenance differs")
    cache,proof={},{}
    for s,g in groups.items():
        previous=preflight["groups"][dataset][s]
        check(all(g["proof"][k]==previous[k] for k in ("expected_bytes","shape","offsets_sha256",
                   "candidate_meta_sha256","historical_raw_sha256","historical_manifest_sha256","historical_samples_sha256")),
              "preflight candidate or historical source hash differs")
        if g["proof"]["present"]:
            check(g["proof"]["raw_sha256"]==previous["raw_sha256"],"preflight cache digest differs")
            path=Path(g["proof"]["path"])
            h=g["proof"]["raw_sha256"]
        else:
            rec=new["groups"][s]
            path=HERE/rec["path"]
            h=rec["sha256"]
            check(rec["shape"]==previous["shape"] and rec["bytes"]==previous["expected_bytes"]
                  and rec["offsets_sha256"]==previous["offsets_sha256"]
                  and rec["candidate_meta_sha256"]==previous["candidate_meta_sha256"],
                  "new MATH raw layout differs")
        cache[s]=w.CacheData(g,path,{"bytes":previous["expected_bytes"],"sha256":h,"shape":previous["shape"],
                                    "offsets_sha256":previous["offsets_sha256"],
                                    "candidate_meta_sha256":previous["candidate_meta_sha256"]})
        proof[s]={"sha256":h,"path":str(path),"offsets_sha256":previous["offsets_sha256"],
                  "candidate_meta_sha256":previous["candidate_meta_sha256"],"rows":cache[s].n}
        print("TASK27_CACHE_TRAIN_PASS",dataset,s,cache[s].n,flush=True)
    orders,stats=pre.prior.original_pair_order(groups["train"]["rows"])
    pairs,vstats=pre.original.base.build_pairs(groups["val"]["rows"],42)
    pair_path=pre.ROOT/f"experiments/AIJ-Task09-Three-Seed-Replication/{dataset}_seed42_pairs.json"
    ref=read(pair_path)
    order_hash=[hashlib.sha256(o.numpy().tobytes()).hexdigest() for o in orders]
    check((order_hash,stats,[list(p) for p in pairs],vstats)==(ref["epoch_order_sha256"],ref["train"],
          ref["validation_identities"],ref["validation"]),"Task25 pair identities or order differs")
    r9_path=pre.ROOT/"manifests/r9_e8_validation_subsets_seed2024.json"
    check(sha(r9_path)==preflight["r9_sha256"]==pre.R9_SHA,"frozen R9 hash differs")
    spec=read(r9_path)["datasets"][dataset]
    plan=pre.r9_plan(groups["val"],spec)
    expected=189 if dataset=="gsm8k" else 158
    check(plan.shape==(expected,50,8),"R9 subset count differs")
    if dataset=="gsm8k":
        old=HERE/"gsm8k_single_historical_val_scores.npz"
        check(sha(old)==preflight["gsm8k_val_reference_sha256"],"1.5B GSM8K historical reference differs")
    else:
        check(new["historical_val_replay"]["pair_macro"]==preflight["baseline_math_historical"]["val_pair_macro"],
              "1.5B MATH historical validation replay differs")
    return {"groups":groups,"cache":cache,"orders":[o.numpy() for o in orders],"pairs":pairs,"plan":plan,
            "labels":np.asarray([k[4] for k in groups["val"]["keys"]],dtype=np.int8),
            "questions":[x["problem_key"] for x in spec["problems"]]},{
       "preflight_sha256":sha(evidence_path),"raw":proof,"pair_archive_sha256":sha(pair_path),
       "pair_order_sha256":order_hash,"r9_sha256":sha(r9_path),
       "new_raw_manifest_sha256":sha(new_path) if new is not None else None}


def summarize(rows,credits):
    lookup={(r["seed"],r["arm"]):r for r in rows}
    n=len(credits[42]["MS"])
    draw=np.random.default_rng(2025).integers(0,n,size=(10000,n))
    out={"arms":{},"contrasts":{}}
    for arm in ARMS:
        cells=[lookup[s,arm] for s in SEEDS]
        stats={}
        for key in METRICS:
            v=np.asarray([x[key] for x in cells])*100
            stats[key]={"mean_pct":float(v.mean()),"sample_sd_pp":float(v.std(ddof=1))}
        out["arms"][arm]={"metrics":stats,"params":cells[0]["params"],
                          "mean_train_seconds":float(np.mean([c["train_seconds"] for c in cells])),
                          "head_median_ms":float(np.median([c["head_median_ms"] for c in cells])),
                          "max_peak_gpu_bytes":max(c["peak_gpu_bytes"] for c in cells)}
        if arm=="MS":
            continue
        c={}
        for key in METRICS:
            v=np.asarray([lookup[s,arm][key]-lookup[s,"MS"][key] for s in SEEDS])*100
            c[key]={"mean_pp":float(v.mean()),"sample_sd_pp":float(v.std(ddof=1)),"by_seed_pp":v.tolist()}
        q=np.stack([credits[s][arm]-credits[s]["MS"] for s in SEEDS]).sum(0)
        ci=np.percentile(q[draw].sum(1),[2.5,97.5])*100/(42000*len(SEEDS)*n)
        check(abs(q.mean()*100/(42000*len(SEEDS))-c["best8"]["mean_pp"])<1e-12,"paired point difference differs")
        c["best8"]["exploratory_ci95_pp"]=ci.tolist()
        out["contrasts"][arm]=c
    return out


def train_dataset(dataset,replay):
    old,_=proof_source()
    modules={s:worker(s) for s in SEEDS}
    trainer=modules[42]
    context,source=get_context(dataset,trainer)
    check(source["pair_order_sha256"]==old["resources"]["groups"][dataset]["pair_order_sha256"],"Task25 order differs")
    init={}
    params={"MS":207329,"LME":207317,"Segment":207395}
    for seed,mod in modules.items():
        heads={arm:mod.Head(arm) for arm in ARMS}
        same={k:mod.state_hash(m) for k,m in heads["MS"].front().items()}
        pre.original.base.seed_everything(seed)
        check(mod.state_hash(pre.original.StateSetHead(1536))==mod.state_hash(heads["MS"]),
              "historical 1.5B Single initialization differs")
        for arm,head in heads.items():
            check(all(mod.state_hash(m)==same[k] for k,m in head.front().items()) and
                  sum(p.numel() for p in head.parameters())==params[arm],"1.5B front initialization or parameter budget differs")
        init[str(seed)]={"front":same,"heads":{arm:mod.state_hash(m) for arm,m in heads.items()}}
    folder=HERE/dataset
    folder.mkdir(exist_ok=True)
    cfg={"dataset":dataset,"backbone":"Qwen2.5-Math-1.5B","block28_hidden_size":1536,"scope":"train_val",
         "seeds":list(SEEDS),"arms":old["arms"],"recipe":old["training_recipe"],"initialization":init,
         "task25_result_sha256":sha(T25/"result_manifest.json"),"sources":source,"params":params,
         "test_accessed":False,"torch":str(torch.__version__),"gpu":torch.cuda.get_device_name(pre.DEVICE),
         "scripts":{name:sha(HERE/name) for name in ("replicate.py","trainer_1p5b.py","make_trainer.py",
                                                    "task24_train.py","preflight_1p5b.py","run.sh")}}
    path=folder/"frozen_configuration.json"
    result_path=folder/"result_manifest.json"
    replay=replay or result_path.exists()
    if replay or path.exists():
        check(read(path)==cfg,"1.5B training configuration differs")
    else:
        atomic(path,cfg)
    digest=sha(path)
    print("TASK27_PROTOCOL_PASS",dataset,digest,"new_runs",9,flush=True)
    rows,qrows,trace_rows,files=[],[],[],[]
    credits,runs={},{}
    for seed,tr in modules.items():
        preds,credits[seed],runs[str(seed)]={},{},{}
        tr.HERE=folder/f"seed_{seed}"
        for arm in ARMS:
            print("TASK27_CELL",dataset,seed,arm,flush=True)
            score,run=tr.train_arm(dataset,arm,context,digest,init[str(seed)]["front"],replay=replay)
            check(run["initial_head_sha256"]==init[str(seed)]["heads"][arm] and run["params"]==params[arm],
                  "1.5B checkpoint initialization differs")
            checkpoint=(tr.HERE/run["checkpoint"]).resolve()
            runs[str(seed)][arm]={**run,"checkpoint":str(checkpoint)}
            metrics,exact=tr.evaluate(score,context)
            peak=max(e["peak_gpu_bytes"] for e in run["trace"])
            rows.append({"dataset":dataset,"seed":seed,"arm":arm,**metrics,"params":run["params"],
                         "selected_epoch":run["selected_epoch"],"train_seconds":run["train_seconds"],
                         "head_median_ms":run["head_median_ms"],"peak_gpu_bytes":peak})
            preds[arm],credits[seed][arm]=score,exact
            trace_rows.extend({"dataset":dataset,"seed":seed,"arm":arm,**v} for v in run["trace"])
        for row in rows[-len(ARMS):]:
            row["best8_vs_MS_pp"]=100*(row["best8"]-rows[-len(ARMS)]["best8"])
        qrows.extend({"dataset":dataset,"seed":seed,"problem_id":q,**{a:float(z[i]/42000) for a,z in credits[seed].items()}}
                     for i,q in enumerate(context["questions"]))
        name=f"seed_{seed}_val_scores.npz"
        keys=context["groups"]["val"]["keys"]
        payload={"dataset":np.asarray(dataset),"split":np.asarray("val"),"seed":np.asarray(seed),
                 "problem_id":np.asarray([k[2] for k in keys]),"candidate_index":np.asarray([k[3] for k in keys]),
                 "label":context["labels"],**preds}
        if replay:
            with np.load(folder/name,allow_pickle=False) as z:
                check(set(z.files)==set(payload) and all(np.array_equal(z[k],v) for k,v in payload.items()),
                      "1.5B score archive differs")
        else:
            pre.assets.atomic_npz(folder/name,payload)
        files.append(name)
    check(len(rows)==9 and len(qrows)==len(context["questions"])*3,"one-dataset result coverage differs")
    result={"status":"PASS","dataset":dataset,"training_runs":9,"test_accessed":False,"configuration_sha256":digest,
            "summary":summarize(rows,credits),"runs":runs}
    if replay:
        old=read(result_path)
        check(all(old[k]==v for k,v in result.items()) and all(sha(folder/f)==sig for f,sig in old["outputs"].items()),
              "1.5B archive replay differs")
        print("TASK27_DATASET_RECALC_PASS",dataset,flush=True)
        return
    for name,table in (("per_seed.csv",rows),("per_problem.csv",qrows),("epoch_metrics.csv",trace_rows)):
        pre.prior.write_csv(folder/name,table)
        files.append(name)
    result["outputs"]={name:sha(folder/name) for name in files}
    atomic(result_path,result)
    print("TASK27_DATASET_COMPLETE",dataset,9,flush=True)


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def publish(replay):
    _,seven=proof_source()
    stages={}
    for dataset in pre.SCOPE:
        folder=HERE/dataset
        p=folder/"result_manifest.json"
        if p.is_file():
            r=read(p)
            check((r["status"],r["dataset"],r["training_runs"],r["test_accessed"])==("PASS",dataset,9,False)
                  and sha(folder/"frozen_configuration.json")==r["configuration_sha256"]
                  and all(sha(folder/f)==h for f,h in r["outputs"].items()),"1.5B stage artifact changed")
            stages[dataset]=r
    check(stages,"no completed 1.5B stage")
    files=("per_seed.csv","per_problem.csv","epoch_metrics.csv")
    if not replay:
        for name in files:
            pre.prior.write_csv(HERE/name,[r for dataset in stages for r in rows(HERE/dataset/name)])
        lines=["# Task27｜1.5B 独立前端池化复核","",
               "只有完整缓存且历史回放通过的数据集进入训练。所有评分头以相同的 Task25 协议独立训练，"
               "仅输入宽度按模型规模调整为 1,536。各规模与各 seed 的完整前端独立。",""]
        for dataset,r in stages.items():
            lines.extend([f"## {dataset.upper()}","",
                          "| 方法 | Best@8 均值 ± SD | Pair-Macro 均值 ± SD | AUROC 均值 ± SD | 参数 | 训练均值秒 | 池化＋评分 ms | 峰值 GiB |",
                          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
            for arm,val in r["summary"]["arms"].items():
                x=" | ".join(f"{val['metrics'][k]['mean_pct']:.3f} ± {val['metrics'][k]['sample_sd_pp']:.3f}" for k in METRICS)
                lines.append(f"| {arm} | {x} | {val['params']:,} | {val['mean_train_seconds']:.1f} | "
                             f"{val['head_median_ms']:.3f} | {val['max_peak_gpu_bytes']/2**30:.2f} |")
            lines.extend(["","| 相对 MS | 1.5B seed 42／123／456 差 | 1.5B Best@8 平均差 ± SD | 95% 探索性 CI | 7B Task25 平均差 |",
                          "| --- | --- | ---: | --- | ---: |"])
            for arm,c in r["summary"]["contrasts"].items():
                v=c["best8"]
                s="／".join(f"{a:+.3f}" for a in v["by_seed_pp"])
                a,b=v["exploratory_ci95_pp"]
                old=seven["summary"][dataset]["comparisons"][arm]["best8"]["mean_pp"]
                lines.append(f"| {arm} | {s} | {v['mean_pp']:+.3f} ± {v['sample_sd_pp']:.3f} | [{a:+.3f}, {b:+.3f}] | {old:+.3f} |")
            lines.append("")
        if "math" not in stages:
            lines.extend(["MATH 全量缓存提取等待资源授权，本报告覆盖已完成的 GSM8K。",""])
        lines.extend(["Best@8 使用冻结 R9，每题 50 个八候选子集，最高分并列取期望正确率，原题等权。"
                      "区间以三 seed 的同题平均差为单位重采样 10,000 次。差值和 SD 单位为百分点。"
                      "池化加评分延迟从现有 token 表示起计，独立于 backbone 开销。"
                      "验证题已反复用作探索，区间跨零不足以判定等效。测试访问为零。",""])
        dest=HERE/"REPORT.md"
        temp=dest.with_suffix(".md.pending")
        temp.write_text("\n".join(lines),encoding="utf-8")
        temp.replace(dest)
    result={"status":"PASS" if len(stages)==2 else "GSM8K_COMPLETE_MATH_PENDING","test_accessed":False,
            "training_runs":sum(r["training_runs"] for r in stages.values()),
            "stage_sha256":{d:sha(HERE/d/"result_manifest.json") for d in stages},
            "outputs":{name:sha(HERE/name) for name in (*files,"REPORT.md")}}
    path=HERE/"result_manifest.json"
    if replay:
        check(read(path)==result,"combined result manifest differs")
        print("TASK27_OFFLINE_RECALC_PASS",result["training_runs"],flush=True)
    else:
        atomic(path,result)
        print("TASK27_REPORT_READY",result["status"],flush=True)
        if len(stages)==2:
            print("AIJ_TASK27_COMPLETE",18,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("gsm8k","math","report"))
    p.add_argument("--scores-only",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if args.phase=="report":
        publish(args.scores_only)
    else:
        check(torch.cuda.is_available(),"CUDA unavailable")
        train_dataset(args.phase,args.scores_only)


if __name__=="__main__":
    main()
