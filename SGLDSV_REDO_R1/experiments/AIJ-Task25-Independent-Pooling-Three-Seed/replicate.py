import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch

import raw_cache

HERE = Path(__file__).resolve().parent
T24 = HERE.parent / "AIJ-Task24-Independent-Pooling-Pilot"
T23 = HERE.parent / "AIJ-Task23-Pooling-Multiseed-MATH"
COPY = HERE / "task24_train.py"
SEEDS = (42,123,456)
ARMS = ("MS","LME","Segment")
DATASETS = ("gsm8k","math")
METRICS = ("best8","pair_macro","auroc")
check,read,sha,atomic = raw_cache.check,raw_cache.read,raw_cache.sha,raw_cache.atomic


def load_trainer(name):
    spec=importlib.util.spec_from_file_location(name,COPY)
    trainer=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    check(trainer.HERE==T24 and Path(trainer.raw.__file__).parent==T24, "Task24 code dependency path differs")
    return trainer


def initialize(trainer,seed,old):
    trainer.SEED=seed
    heads={arm:trainer.Head(arm) for arm in ARMS}
    fronts={k:trainer.state_hash(v) for k,v in heads["MS"].front().items()}
    checks={arm:trainer.state_hash(m) for arm,m in heads.items()}
    components={}
    for arm,m in heads.items():
        check(all(trainer.state_hash(v)==fronts[k] for k,v in m.front().items()),"shared modules initialize differently")
        modules={**m.front(),"rho":m.rho}
        components[arm]={k:sum(param.numel() for param in v.parameters()) for k,v in modules.items()}
        check(components[arm]==old["records"]["gsm8k"][arm]["components"], "module parameter counts differ")
    return {"front":fronts,"heads":checks,"components":components}


def upstream():
    cf,rf=T24/"training_configuration.json",T24/"result_manifest.json"
    old,result=read(cf),read(rf)
    check((result["status"],result["training_runs"],result["test_accessed"],old["seed"])==("PASS",8,False,42)
          and result["configuration_sha256"]==sha(cf) and sha(COPY)==sha(T24/"train.py")==old["script_hashes"]["train.py"]
          and all(sha(T24/f)==sig for f,sig in old["script_hashes"].items())
          and all(sha(T24/f)==sig for f,sig in result["outputs"].items()),"Task24 archival identity differs")
    rf23=T23/"result_manifest.json"
    result23=read(rf23)
    check((result23["status"],result23["new_training_runs"],result23["test_accessed"])==("PASS",20,False),
          "Task23 context result differs")
    signs={}
    for path,dataset in (("phase_a","gsm8k"),("phase_b","math")):
        stage=T23/path/"result_manifest.json"
        check(sha(stage)==result23["phase_results"][path[-1]],"Task23 stage identity differs")
        data=read(stage)["summary"]["comparisons"]
        signs[dataset]={a:data[a]["best8"]["mean_pp"] for a in ARMS[1:]}
    proof={"task24_configuration_sha256":sha(cf),"task24_result_sha256":sha(rf),"task24_trainer_sha256":sha(COPY),
           "task23_result_sha256":sha(rf23),"task23_frozen_front_comparison_pp":signs}
    return old,result,proof


def verified_seed42(source,contexts,old,original,init):
    check(init["front"]==old["common_front_initial_sha256"]
          and all(init["heads"][a]==old["head_initial_sha256"][a] for a in ARMS),
          "archived seed42 initialization differs")
    reused={}
    expected={(r["dataset"],r["arm"]):r for r in original["rows"]}
    for dataset,context in contexts.items():
        with np.load(T24/f"{dataset}_val_scores.npz",allow_pickle=False) as z:
            reused[dataset]={}
            for arm in ARMS:
                pred,run=source.train_arm(dataset,arm,context,original["configuration_sha256"],init["front"],replay=True)
                metrics,_=source.evaluate(pred,context)
                check(np.array_equal(pred,z[arm]) and run==original["records"][dataset][arm]
                      and all(expected[dataset,arm][k]==v for k,v in metrics.items()),
                      f"{dataset}/{arm} seed42 original replay differs")
                reused[dataset][arm]=(pred,run)
    print("TASK25_TASK24_SEED42_REUSE_PASS",6,"exact",flush=True)
    return reused


def sign_counts(values):
    v=np.asarray(values)
    return [int((v>1e-12).sum()),int((np.abs(v)<=1e-12).sum()),int((v < -1e-12).sum())]


def summarize(rows,all_credit):
    indexed={(r["dataset"],r["seed"],r["arm"]):r for r in rows}
    check(len(rows)==len(indexed)==18,"expected 18 result cells")
    result={}
    for dataset in DATASETS:
        credit=all_credit[dataset]
        n=len(credit[42]["MS"])
        draw=np.random.default_rng(2025).integers(0,n,size=(10000,n))
        methods,comparisons={},{}
        for arm in ARMS:
            cells=[indexed[dataset,seed,arm] for seed in SEEDS]
            metrics={}
            for k in METRICS:
                values=np.asarray([r[k] for r in cells])*100
                metrics[k]={"mean_pct":float(values.mean()),"sample_sd_pp":float(values.std(ddof=1))}
            methods[arm]={"metrics":metrics,"params":cells[0]["params"],
                          "mean_train_seconds":float(np.mean([r["train_seconds"] for r in cells])),
                          "median_pool_rho_ms":float(np.median([r["head_median_ms"] for r in cells]))}
            if arm=="MS":
                continue
            comparisons[arm]={}
            for k in METRICS:
                v=np.asarray([r[k]-indexed[dataset,seed,"MS"][k] for r,seed in zip(cells,SEEDS,strict=True)])*100
                comparisons[arm][k]={"seed_delta_pp":v.tolist(),"mean_pp":float(v.mean()),
                                     "sample_sd_pp":float(v.std(ddof=1)),"sign_counts":sign_counts(v)}
            ints=np.stack([credit[seed][arm]-credit[seed]["MS"] for seed in SEEDS])
            summed=ints.sum(axis=0)
            bounds=np.percentile(summed[draw].sum(axis=1),[2.5,97.5])*100/(n*42000*len(SEEDS))
            delta=comparisons[arm]["best8"]
            check(abs(float(summed.mean())*100/(42000*len(SEEDS))-delta["mean_pp"])<1e-12,
                  "exact three-seed Best@8 reduction differs")
            delta["exploratory_ci95_pp"]=bounds.tolist()
        result[dataset]={"metrics":methods,"comparisons":comparisons}
    return result


def tabulate(source,contexts,reused,trainers,inits,digest,replay):
    rows,by_problem,epochs,files=[],[],[],[]
    proofs,all_credit={},{}
    new=0
    for dataset,context in contexts.items():
        keys=context["groups"]["val"]["keys"]
        proofs[dataset],all_credit[dataset]={},{}
        for seed in SEEDS:
            pred_by_arm,credit={},{}
            proofs[dataset][str(seed)]={}
            for arm in ARMS:
                print("TASK25_CELL",dataset,"full_head_seed",seed,arm,"archive" if seed==42 else "new",flush=True)
                if seed==42:
                    pred,run=reused[dataset][arm]
                    folder=T24
                else:
                    new+=1
                    worker=trainers[seed]
                    folder=worker.HERE
                    pred,run=worker.train_arm(dataset,arm,context,digest,inits[str(seed)]["front"],replay=replay)
                check(run["initial_head_sha256"]==inits[str(seed)]["heads"][arm]
                      and run["components"]==inits[str(seed)]["components"][arm], "run initialization or parameter count differs")
                metrics,exact=source.evaluate(pred,context)
                pred_by_arm[arm],credit[arm]=pred,exact
                path=(folder/run["checkpoint"]).resolve()
                check(sha(path)==run["checkpoint_sha256"],"selected checkpoint changed")
                proofs[dataset][str(seed)][arm]={**run,"checkpoint":str(path)}
                rows.append({"dataset":dataset,"seed":seed,"arm":arm,"source":"task24_reused" if seed==42 else "task25_trained",
                             **metrics,**{k:run[k] for k in ("params","selected_epoch","updates","train_seconds",
                                                            "head_median_ms","head_p90_ms")},
                             **{f"params_{k}":v for k,v in run["components"].items()}})
                epochs.extend({"dataset":dataset,"seed":seed,"arm":arm,**row} for row in run["trace"])
            baseline=rows[-len(ARMS)]
            for r in rows[-len(ARMS):]:
                r.update({f"{k}_vs_MS_pp":100*(r[k]-baseline[k]) for k in METRICS})
            all_credit[dataset][seed]=credit
            by_problem.extend({"dataset":dataset,"seed":seed,"problem_id":q,
                               **{arm:float(v[i]/42000) for arm,v in credit.items()}}
                              for i,q in enumerate(context["questions"]))
            name=f"{dataset}_seed_{seed}_val_scores.npz"
            payload={"dataset":np.asarray(dataset),"split":np.asarray("val"),"seed":np.asarray(seed),
                     "problem_id":np.asarray([k[2] for k in keys]),"candidate_index":np.asarray([k[3] for k in keys]),
                     "label":context["labels"],**pred_by_arm}
            if replay:
                with np.load(HERE/name,allow_pickle=False) as z:
                    check(set(z.files)==set(payload) and all(np.array_equal(z[k],v) for k,v in payload.items()),
                          "final score archive differs")
            else:
                source.SOURCE.atomic_npz(HERE/name,payload)
            files.append(name)
    check(new==12 and len(by_problem)==1041,"authorized result coverage differs")
    return rows,by_problem,epochs,files,proofs,all_credit


def report(summary,upstream):
    names={"best8":"Best@8","pair_macro":"Pair-Macro","auroc":"AUROC"}
    lines=[
        "# Task25｜7B 独立前端的三 seed 池化复核","",
        "GSM8K 与 MATH 各用原始 block28 输入独立训练完整 W／LayerNorm／φ／ρ。"
        "复用 Task24 相关的六个 seed 42 运行，新训练仅为 seed 123、456 的 12 个验证头。"
        "同一 seed 的共享模块初始张量、候选和配对一致。","",
        "| 数据集 | 读出 | 验证 Best@8 | 验证 Pair-Macro | 验证 AUROC | 完整参数 | 平均训练秒 | 池化＋评分 ms |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dataset,record in summary.items():
        for arm,m in record["metrics"].items():
            txt=" | ".join(f"{m['metrics'][k]['mean_pct']:.3f} ± {m['metrics'][k]['sample_sd_pp']:.3f}" for k in METRICS)
            lines.append(f"| {dataset.upper()} | {arm} | {txt} | {m['params']:,} | "
                         f"{m['mean_train_seconds']:.1f} | {m['median_pool_rho_ms']:.3f} |")
    lines.extend(["","指标为三 seed 均值（%）± 样本 SD（百分点）。耗时为三 seed 的头部延迟中位数，计入池化和 ρ。",
                  "","| 数据集 | 对比 | 指标 | 42／123／456 差值 | 平均差 ± SD | 正／零／负 | 95% 探索性 CI |",
                  "| --- | --- | --- | --- | ---: | --- | --- |"])
    for dataset,value in summary.items():
        for arm,c in value["comparisons"].items():
            for metric,v in c.items():
                dirs="／".join(str(x) for x in v["sign_counts"])
                seeds="／".join(f"{x:+.3f}" for x in v["seed_delta_pp"])
                ci="—"
                if metric=="best8":
                    lo,hi=v["exploratory_ci95_pp"]
                    ci=f"[{lo:+.3f}, {hi:+.3f}]"
                lines.append(f"| {dataset.upper()} | {arm}−MS | {names[metric]} | {seeds} | "
                             f"{v['mean_pp']:+.3f} ± {v['sample_sd_pp']:.3f} | {dirs} | {ci} |")
    lines.extend(["","差值与区间单位为百分点。区间用同题三个 seed 的平均差，对原题配对重采样 10,000 次。"
                  "验证使用冻结 R9 八候选子集，每题 50 个，同分取期望正确率、题等权。","",
                  "## 与 Task23 的关系",""])
    for arm in ARMS[1:]:
        then=upstream["task23_frozen_front_comparison_pp"]
        now={d:summary[d]["comparisons"][arm]["best8"]["mean_pp"] for d in DATASETS}
        lines.append(f"- {arm}−MS 的 Best@8，Task23 冻结前端加评分头 seed 为 GSM8K {then['gsm8k'][arm]:+.3f}、"
                     f"MATH {then['math'][arm]:+.3f}。Task25 独立完整前端 seed 为 GSM8K {now['gsm8k']:+.3f}、"
                     f"MATH {now['math']:+.3f}。")
    lines.extend(["","两轮训练条件分别解释。验证池已反复使用，探索性区间跨零不足以判定等效。"
                  "本轮主干前向、新缓存提取和测试访问均为零。","",
                  f"原始数据来源、逐 epoch 指标、逐题分数、检查点与来源哈希见实验目录。复算为 `bash {HERE}/run.sh --scores-only`。",""])
    p=HERE/"REPORT.md"
    temp=p.with_suffix(".md.pending")
    temp.write_text("\n".join(lines),encoding="utf-8")
    temp.replace(p)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--scores-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    check(torch.cuda.is_available(),"CUDA unavailable")
    old,original,proof=upstream()
    check((old["torch"],old["gpu"])==(str(torch.__version__),torch.cuda.get_device_name(raw_cache.DEVICE)),
          "Task24 CUDA runtime differs")
    modules={s:load_trainer(f"task25_frozen_trainer_seed_{s}") for s in SEEDS}
    source=modules[42]
    contexts,cache_proof=source.prepare_data()
    check(tuple(contexts)==DATASETS and cache_proof==old["sources"],"Task24 raw cache or pair evidence differs")
    inits={str(s):initialize(modules[s],s,original) for s in SEEDS}
    check(all(len({v["front"][k] for v in inits.values()})==len(SEEDS)
              for k in ("projection","phi")),"new full front seeds did not change initialization")
    reused=verified_seed42(source,contexts,old,original,inits["42"])
    for s in SEEDS[1:]:
        modules[s].HERE=HERE/f"seed_{s}"
    cfg={"scope":"Qwen2.5-Math-7B_GSM8K_MATH_train_val","seed_type":"independent_full_front_and_rho",
         "dataset_scope":list(DATASETS),"new_head_seeds":[123,456],"archived_seed":42,"arms":{a:old["arms"][a] for a in ARMS},
         "training_recipe":old["recipe"],"bootstrap":old["bootstrap"],"readout":old["readout"],"timing":old["timing"],
         "resources":cache_proof,"source_archives":proof,"initializations":inits,
         "test_accessed":False,"backbone_forwards":0,"scripts":{n:sha(HERE/n) for n in
                                                               ("replicate.py","task24_train.py","run.sh")}}
    cfg_path=HERE/"frozen_configuration.json"
    result_path=HERE/"result_manifest.json"
    replay=args.scores_only or result_path.exists()
    if replay or cfg_path.exists():
        check(read(cfg_path)==cfg,"frozen Task25 configuration differs")
    else:
        atomic(cfg_path,cfg)
    digest=sha(cfg_path)
    print("TASK25_PROTOCOL_PASS",digest,"new_runs",12,flush=True)
    rows,by_problem,epochs,files,proofs,credits=tabulate(source,contexts,reused,modules,inits,digest,replay)
    aggregate=summarize(rows,credits)
    result={"status":"PASS","configuration_sha256":digest,"new_training_runs":12,"reused_training_runs":6,
            "backbone_forwards":0,"test_accessed":False,"summary":aggregate,"runs":proofs}
    if replay:
        saved=read(result_path)
        check(all(saved[k]==v for k,v in result.items()) and all(sha(HERE/f)==h for f,h in saved["outputs"].items()),
              "Task25 replay differs")
        print("TASK25_OFFLINE_RECALC_PASS",flush=True)
        return
    for name,values in (("per_seed.csv",rows),("per_problem.csv",by_problem),("epoch_metrics.csv",epochs)):
        source.prior.write_csv(HERE/name,values)
        files.append(name)
    report(aggregate,proof)
    files.append("REPORT.md")
    result["outputs"]={name:sha(HERE/name) for name in files}
    atomic(result_path,result)
    print("AIJ_TASK25_COMPLETE",12,flush=True)


if __name__=="__main__":
    main()
