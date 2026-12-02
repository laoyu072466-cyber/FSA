import argparse
import re
import shutil
from pathlib import Path

import preflight_1p5b as pre

HERE=Path(__file__).resolve().parent
T25=HERE.parent/"AIJ-Task25-Independent-Pooling-Three-Seed"
GSM_SHA="08abf0c1dfab04aaaae75200aac80b61eebf4118bff1e70a4e9b67da6b00f3fd"
ARM=("MS","LME","Segment")
METRICS=("best8","pair_macro","auroc")
check,read,sha,atomic=pre.check,pre.read,pre.sha,pre.atomic


def write(path,text):
    temp=path.with_name("."+path.name+".pending")
    temp.write_text(text,encoding="utf-8")
    temp.replace(path)


def blocker(phase,exit_code):
    logs=(HERE/"run.log").read_text(errors="replace").splitlines()
    errors=[s for s in logs[-30:] if re.search(r"Error:|BUSY|BLOCKED|failed|missing|differs",s)]
    phase_result=HERE/"math/result_manifest.json"
    state=f"当前失败阶段为 `{phase}`，退出码 {exit_code}。"
    if not phase_result.is_file():
        state+=" 原 GSM8K 阶段保持已验收的 9 次，MATH 的完整九头报告尚未发布。"
    plan=HERE/"math_resource_plan.json"
    more=""
    if plan.exists():
        r=read(plan)
        more=f"缓存预算 {r['expected_new_bytes']:,} 字节，最近一次预检可用磁盘 {r['available_disk_bytes']:,} 字节。"
    write(HERE/"BLOCKER_MATH.md","\n".join(["# Task27｜MATH 续跑阻断","",state,more,"",
                                             "```",*errors[-8:],"```",""]))


def mean_sd(m):
    return f"{m['mean_pct']:.3f} ± {m['sample_sd_pp']:.3f}"


def publish(replay):
    out=read(HERE/"result_manifest.json")
    check((out["status"],out["training_runs"],out["test_accessed"])==("PASS",18,False),
          "both 1.5B dataset stages must be complete")
    check(all(sha(HERE/f)==h for f,h in out["outputs"].items()),"Task27 combined output mismatch")
    stages={d:read(HERE/d/"result_manifest.json") for d in ("gsm8k","math")}
    check(sha(HERE/"gsm8k/result_manifest.json")==GSM_SHA==out["stage_sha256"]["gsm8k"],"GSM8K archive changed")
    for d,r in stages.items():
        check(r["status"]=="PASS" and r["training_runs"]==9 and not r["test_accessed"]
              and sha(HERE/d/"result_manifest.json")==out["stage_sha256"][d]
              and all(sha(HERE/d/f)==h for f,h in r["outputs"].items()),f"{d} stage outputs differ")
    orig=read(T25/"result_manifest.json")
    cfg=read(HERE/"math/frozen_configuration.json")
    raw=read(HERE/"math_raw_manifest.json")
    check(cfg["task25_result_sha256"]==sha(T25/"result_manifest.json") and orig["status"]=="PASS"
          and cfg["sources"]["new_raw_manifest_sha256"]==sha(HERE/"math_raw_manifest.json")
          and (raw["rows"],raw["test_accessed"],raw["status"])==(20179,False,"PASS"),
          "MATH raw or 7B reference differs")

    names=("REPORT_MATH.md","per_seed_math.csv","per_problem_math.csv")
    previous=HERE/"math_publication.json"
    result={"status":"PASS","task27_combined_sha256":sha(HERE/"result_manifest.json"),
            "math_stage_sha256":out["stage_sha256"]["math"],"gsm8k_stage_sha256":GSM_SHA,
            "task25_result_sha256":sha(T25/"result_manifest.json"),"cache_sha256":sha(HERE/"math_raw_manifest.json"),
            "publication_script_sha256":sha(__file__),"test_accessed":False}
    if replay or previous.exists():
        result["outputs"]={f:sha(HERE/f) for f in names}
        check(read(previous)==result,"MATH publication hashes differ")
        print("TASK27_MATH_PUBLICATION_CHECK_PASS",flush=True)
        return
    for f,outname in (("per_seed.csv","per_seed_math.csv"),("per_problem.csv","per_problem_math.csv")):
        dst=HERE/outname
        tmp=dst.with_name("."+dst.name+".pending")
        shutil.copyfile(HERE/"math"/f,tmp)
        tmp.replace(dst)

    h=raw["historical_val_replay"]
    comparisons={d:r["summary"]["contrasts"] for d,r in stages.items()}
    lines=["# Task27｜1.5B MATH 池化复核与跨规模汇总","",
           "MATH 的 MS、LME、Segment 各三个 seed 共九次独立训练完成。两任务合计 18 次。"
           "GSM8K 原结果原样保留。各规模、各方法从相同 seed 的独立前端初始化，沿用 Pair-Macro 选模。",
           "",f"MATH 原始缓存 {raw['rows']:,} 条、{raw['bytes']/2**30:.2f} GiB，提取与核验 {raw['seconds']:.1f} 秒，"
           f"峰值显存 {raw['peak_gpu_bytes']/2**30:.2f} GiB。历史 Single 的验证 Pair-Macro "
           f"{h['pair_macro']:.3%} 与 Pair-Micro {h['pair_micro']:.3%} 精确复现。","",
           "| 规模 | 任务 | 方法 | 验证 Best@8 | 验证 Pair-Macro | 验证 AUROC |",
           "| --- | --- | --- | ---: | ---: | ---: |"]
    for d in ("gsm8k","math"):
        for size,table in (("1.5B",stages[d]["summary"]["arms"]),("7B",orig["summary"][d]["metrics"])):
            for arm in ARM:
                m=table[arm]["metrics"]
                lines.append(f"| {size} | {d.upper()} | {arm} | "+" | ".join(mean_sd(m[k]) for k in METRICS)+" |")
    lines.extend(["","三 seed 均值以百分比表示，样本 SD、差值及区间用百分点。","",
                  "| 1.5B 任务 | 对比 | Best@8 逐 seed 42／123／456 | 平均差 | 探索性 95% CI | 7B 平均差 |",
                  "| --- | --- | --- | ---: | --- | ---: |"])
    for d,arms in comparisons.items():
        for arm in ARM[1:]:
            z=arms[arm]["best8"]
            lo,hi=z["exploratory_ci95_pp"]
            v="／".join(f"{x:+.3f}" for x in z["by_seed_pp"])
            base=orig["summary"][d]["comparisons"][arm]["best8"]["mean_pp"]
            lines.append(f"| {d.upper()} | {arm}−MS | {v} | {z['mean_pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {base:+.3f} |")
    lines.extend(["","| 任务 | 1.5B 方法 | 参数 | 平均训练秒 | 池化＋ρ ms | 训练峰值 GiB |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"])
    for d,r in stages.items():
        for arm in ARM:
            v=r["summary"]["arms"][arm]
            lines.append(f"| {d.upper()} | {arm} | {v['params']:,} | {v['mean_train_seconds']:.1f} | "
                         f"{v['head_median_ms']:.3f} | {v['max_peak_gpu_bytes']/2**30:.2f} |")
    lm,sg=(comparisons["math"][arm] for arm in ("LME","Segment"))
    m=stages["math"]["summary"]["arms"]
    ratio=m["Segment"]["head_median_ms"]/m["MS"]["head_median_ms"]
    lines.extend(["","## 跨规模观察","",
                  f"- 1.5B 的 LME−MS 在 GSM8K 的 Best@8 差为 {comparisons['gsm8k']['LME']['best8']['mean_pp']:+.3f}，"
                  f"在 MATH 为 {lm['best8']['mean_pp']:+.3f}。7B 的相应点估计为 +1.129、+0.743。",
                  f"- 1.5B 的 Segment−MS 在 MATH 的 Best@8／Pair-Macro／AUROC 平均差为 "
                  f"{sg['best8']['mean_pp']:+.3f}／{sg['pair_macro']['mean_pp']:+.3f}／{sg['auroc']['mean_pp']:+.3f}。"
                  f"MATH 的池化后读出延迟约为 MS 的 {ratio:.2f} 倍。",
                  "- 两规模分别训练和解释。沿用原 R9 每题 50 个子集，同分按期望正确率，题等权。"
                  "先平均同题三个 seed 的配对差，再按题重采样 10,000 次。"
                  "验证池已反复使用，区间跨零不足以认定等效。测试访问为零。","",
                  "池化加评分从已有 token 表示计时。训练峰值为 PyTorch 已分配显存的最大观测值。"
                  "各 seed 三项指标、逐题分数和 checkpoint 来源见同目录。",
                  "",f"复算入口为 `bash {HERE}/run.sh --scores-only`。",""])
    write(HERE/"REPORT_MATH.md","\n".join(lines))
    result["outputs"]={f:sha(HERE/f) for f in names}
    atomic(previous,result)
    print("TASK27_MATH_PUBLICATION_PASS",sha(HERE/"REPORT_MATH.md"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--blocker",nargs=2)
    args=p.parse_args()
    if args.blocker:
        blocker(*args.blocker)
    else:
        publish(args.check)
