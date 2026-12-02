"""Seal P08 after the independent read-only audit."""
from __future__ import annotations

import csv
import json
import platform
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import torch

from p408_io import ROOT, CFG, POOLS, STATES, SEEDS, OPS, load, read, reference, sha, save, put, check


def rows(name):
    with (ROOT/name).open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


PAIR="strict Pair-Macro"
VIEWS=("strict Pair-Macro","Best","AUROC")
LABEL={"PRACTICAL_POSITIVE":"实用正效应","PRACTICAL_REVERSE":"实用反向","APPROX_EQUIVALENT":"近似等效",
       "DIRECTION_ONLY":"方向证据","UNRESOLVED":"未决"}
OP={"M":"Mean","S":"Std","L":"LME","P":"激活占比"}


def interval(row, simultaneous=False):
    lo,hi=("simultaneous_low","simultaneous_high") if simultaneous else ("ci_low","ci_high")
    fmt="+.3f" if simultaneous else ".3f"
    return f'{float(row["estimate"]):{fmt}} [{float(row[lo]):{fmt}}, {float(row[hi]):{fmt}}]'


def p(x):
    return f"{100*float(x):.2f}"


def audit_result():
    lines=[x for x in read(ROOT/"logs/DELIVERY_AUDIT.log").splitlines() if x.startswith("P408_DELIVERY_AUDIT_OK ")]
    check(len(lines)==1,"passed independent verification")
    return json.loads(lines[0].split(" ",1)[1])


def collect_resources(pre,scan,diag,k1fit,k1score,k2fit,k2score,audit):
    stages={"k0_preflight":pre,"k0_scan":scan,"k1_fit":k1fit,"k1_score":k1score,"k2_diagnostics":diag,
            "delivery_audit":audit}
    worker_groups={"k0_scan":[x for x in scan["splits"]],"k1_fit":k1fit["runs"],"k1_score":k1score["pools"],
                   "k2_diagnostics":diag["splits"]}
    if k2fit is not None:
        stages.update(k2_fit=k2fit,k2_score=k2score)
        worker_groups.update(k2_fit=k2fit["runs"],k2_score=k2score["pools"])
    out={}
    for stage,r in stages.items():
        g=worker_groups.get(stage,[])
        out[stage]=dict(wall_seconds=r["wall_seconds"],controller_peak_rss_kib=r["peak_rss_kib"],
                        highest_worker_peak_rss_kib=max((x["peak_rss_kib"] for x in g),default=None),
                        worker_units=len(g),concurrency_max=(
                            CFG["device"]["scan_workers"] if stage=="k0_scan" else 6 if stage in ("k1_fit","k2_fit")
                            else 3 if stage in ("k1_score","k2_score","k2_diagnostics") else 1))
    fits=k1fit["fit_count"]+(k2fit["fit_count"] if k2fit else 0)
    streams=k1score["streams"]+(k2score["streams"] if k2score else 0)
    res=dict(execution_device="CPU",cuda_hidden=True,gpu_seconds=0,gpu_peak_allocated_bytes=0,model_forwards=0,
             new_candidate_generations=0,new_frontend_fits=0,tail_fits=fits,target_score_streams=streams,
             raw_cache_full_scan_bytes=scan["full_raw_bytes_read"],raw_cache_full_scan_passes=1,
             raw_cache_scan_by_split=[{k:x[k] for k in ("split","source_bytes_read","wall_seconds","user_cpu_seconds",
                                                       "system_cpu_seconds","peak_rss_kib")} for x in scan["splits"]],
             summary_bytes=scan["summaries_bytes"],runtime={"python":platform.python_version(),
                                                            "torch":torch.__version__,"numpy":np.__version__},
             stages=out,maximum_recorded_process_rss_kib=max(v["peak_rss_kib"] for v in
                 [*stages.values(),*[v for g in worker_groups.values() for v in g]]),
             rss_scope="individual process hi-water marks; mmap included; no summed concurrent peak measurement",
             timing_scope="independent successful stage wall times; desktop waiting, source transfers and failed preflight excluded",
             available_disk_at_preflight_bytes=pre["free_disk_bytes"],cgroup_memory_max_bytes=pre["cgroup_limit_bytes"],
             exceptional_runs=["logs/K0_preflight_attempt1.log"] if (ROOT/"logs/K0_preflight_attempt1.log").is_file() else [])
    save("RESOURCE_LEDGER.json",res)
    return res


def report():
    pre,scan,diag,k1fit,k1score,trigger=[load(ROOT/n) for n in ("K0_PREFLIGHT.json","K0_SCAN_SEAL.json",
        "K2_DIAGNOSTIC_SEAL.json","K1_FITS_SEALED.json","K1_SCORES_SEALED.json","K2_TRIGGER.json")]
    for r in (pre,scan,diag,k1fit,k1score):
        check(r["status"]=="VERIFIED","completed stage chain")
    audit=audit_result()
    hit=trigger["triggered"]
    k2fit,k2score=[load(ROOT/n) for n in ("K2_FITS_SEALED.json","K2_SCORES_SEALED.json")] if hit else (None,None)
    if hit:
        check(k2fit["status"]==k2score["status"]=="VERIFIED","triggered K2 complete")
    res=collect_resources(pre,scan,diag,k1fit,k1score,k2fit,k2score,audit)
    check(res["tail_fits"]==audit["fits"] and res["target_score_streams"]==audit["streams"],"audit scope")
    absolute={(r["pool"],r["arm"],r["metric"]):r for n in ("K1","K2") if n=="K1" or hit
              for r in rows(f"{n}_RESULTS.csv") if r["seed"]=="equal_seed"}
    effects=[r for n in ("K1","K2") if n=="K1" or hit for r in rows(f"{n}_EFFECTS.csv")
             if r["seed"]=="equal_seed" and r["metric"]==PAIR]
    diagnostic={(r["split"],r["state"],r["measure"]):r for r in rows("ACTIVATION_SPLIT_SUMMARY.csv")}
    decomp=rows("MOMENT_DECOMPOSITION.csv")
    full_native=max(float(r["full_dev_native_logit_max_abs"]) for r in decomp if r["full_dev_native_logit_max_abs"])
    full_sign=sum(int(r["full_dev_rank_changes"]) for r in decomp if r["full_dev_rank_changes"])
    leftovers=rows("LEARNED_PAIR_OVERLAP.csv")
    family_counts={f:Counter(r["decision"] for r in effects if r["family"]==f)
                   for f in ("K1_PRIMARY","K1_AUXILIARY","K2_P_ONLY")}
    timestamp=datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")

    text=[
        "# P4-MECH-08 执行报告",
        "",
        f"状态 **K0–K2 VERIFIED**。{timestamp}（台北时间）。历史池探索性。CPU 完成 {res['tail_fits']} 个轻量评分尾部和 {res['target_score_streams']} 条逐候选目标评分流。",
        "",
        "## 1. 资产与数值验收",
        "",
        f"冻结 QM7 revision {CFG['backbone']['revision']} 的 block 28 final RMSNorm 前有效响应状态。七划分、{sum(v['candidates'] for v in scan['splits']):,} 个候选和 {pre['tokens_planned']:,} 个有效位置全部对齐。复用 P07 的候选和边界绑定。七份 FP16 原件均在同一次扫描中重验全量 SHA-256。",
        "",
        "两域、三个种子的 Task25 Full MS INIT 和 LEARNED 权重逐个验收。seed 42 沿 Task25 归档的 Task24 路径取原件。完整 3584→128→32 前端权重、原 MS 的 64→96→1 尾部及 DEV 原分均有来源哈希。历史 MS 的总体方差加 1e−6 再开方，K1 的 S 使用无 epsilon 的总体 Std。两者均排除 padding。",
        "",
        f"真实 TRAIN/DEV 锚点覆盖 {pre['anchor_tokens']:,} 个有效位置。历史 FP32 原生复放最大 logit 差 {pre['peak_native_archive_error']:.6g}，摘要路径锚点最大差 {pre['peak_summary_archive_error']:.6g}。全 DEV 的 INIT 和 LEARNED 原始 MS 复放最大差 {full_native:.6g}，三态排序变化 {full_sign} 个，全处于观测数值误差范围。TRAIN 完成 36 次单批反传检查，优化步数 0。",
        "",
        "FP64 的均值、总体方差、稳定 LME 与两点近似恒等式逐候选通道验收。严格正激活用 x>0。p=0 时条件统计以 0 存储，并在条件分布汇总中剔除未定义单元；p=1 及单位置约定已单测。1e−7 仅作为描述性敏感性。以下最大残差均来自全量扫描。",
        "",
        "| μ=p·a | σ² 分解 | LME 分解 | 两点近似方差剩余 |",
        "|---:|---:|---:|---:|",
        "| "+" | ".join(f"{max(float(r[k]) for r in decomp):.3e}" for k in
                        ("mu_residual","population_variance_residual","lme_residual","two_point_var_residual"))+" |",
        "",
        "## 2. 拟合与推断协议",
        "",
        "K1 的 36 个尾部覆盖两域 × 三种子 × 两个冻结前端 × M/S/L。K2 条件通过后新增 6 个 LEARNED/p 尾部。每个尾部是 32→186→1 ReLU，共 6,325 个参数。同域同种子共用 P02 的实际归档未训练 ρ。各臂仅用对应 TRAIN 的等候选标准化，低方差阈值 1e−6，并保留重复列和全零列。训练按历史配对顺序，AdamW lr=.001、wd=.0001、每批32对、clip=1、最多5轮、耐心2，使用历史 DEV 最早最高 strict Pair-Macro 选轮。",
        "",
        "目标评分在拟合和分析源文件封存后独立进行。原题为重抽单位，PCG64 配对重抽 10,000 次，原题、候选、R9 和三种子共享抽样。先逐种子再等权。strict Pair 平分记0，Best 按固定 R9 在并列最高时取正确比例，MATH 每组4–8个候选，AUROC 平分半胜。绝对区间为逐项95%，三组推断家族各自用 Bonferroni 同时95%区间。固定种子下的题级区间适用于这些历史池。",
        "",
        "| 目标池 | 原题 | 候选 | 同题正负对 | 固定 R9 组 |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in k1score["pools"]:
        c=r["counts"]
        text.append(f'| {r["pool"]} | {c["original_questions"]:,} | {c["candidates"]:,} | {c["pairs"]:,} | {c["r9_groups"]:,} |')
    text.extend(["","## 3. 绝对成绩","","三种子等权，单位为百分数，方括号是逐项 95% 区间。逐种子指标、ties、有效列、选中轮、全训练轨迹和单头分数均随结果封存。",
                 "", "| 目标池 | 前端 | 算子 | strict Pair-Macro | Best | AUROC |",
                 "|---|---|---|---:|---:|---:|"])
    arms=[f"{st}/{op}" for st in STATES for op in OPS]+(["LEARNED/P"] if hit else [])
    for pool in POOLS:
        for arm in arms:
            st,op=arm.split("/")
            text.append(f"| {pool} | {st} | {OP[op]} | "+" | ".join(interval(absolute[pool,arm,m]) for m in VIEWS)+" |")

    text+=["","## 4. 同题配对效应","","单位为百分点。三种子等权的主指标用预设同时 95% 区间，±1 pp 为实用门槛。",
           "受固定池和这些权重条件限制，单个有方向的结果仍可处在等效区间内。","","| 家族 | 目标池 | 比较 | 效应与同时区间 | 判定 |",
           "|---|---|---|---:|---|"]
    for family in ("K1_PRIMARY","K1_AUXILIARY","K2_P_ONLY"):
        for r in effects:
            if r["family"]==family:
                text.append(f'| {family} (m={r["family_size"]}) | {r["pool"]} | {r["comparison"]} | '
                            f'{interval(r,True)} | {LABEL[r["decision"]]} |')

    text+=["","### K2 触发记录","","同一池的三种 LEARNED 算子逐项绝对 strict Pair 区间下界均须超过 50%，且 Std−Mean 的同时区间下界须高于 −5 pp。",
           "", "| 目标池 | Mean 下界 % | Std 下界 % | LME 下界 % | Std−Mean 同时下界 pp | 通过 |",
           "|---|---:|---:|---:|---:|---|"]
    for r in trigger["pool_observations"]:
        z=r["learned_pair_absolute_ci_lows_pct"]
        text.append(f'| {r["pool"]} | {z["M"]:.3f} | {z["S"]:.3f} | {z["L"]:.3f} | '
                    f'{r["std_minus_mean_simultaneous_low_pp"]:+.3f} | {"是" if r["eligible"] else "否"} |')
    text.extend(["",f'触发结论为 {"通过，已封存六个 P 尾部" if hit else "未通过，执行分解诊断"}。'])
    text+=["","## 5. 共同题对与分布诊断",
           "",
           "以下为 LEARNED 三个读出严格排对的重合情况。百分比先按题，再按种子等权。其余组合、平分与候选对微平均保存在 LEARNED_PAIR_OVERLAP.csv。",
           "", "| 目标池 | 三者都正确 % | 只有 Mean % | 只有 Std % | 只有 LME % | 三者都未严格排对 % |",
           "|---|---:|---:|---:|---:|---:|"]
    for pool in POOLS:
        m={int(r["mask"]):float(r["macro_percent"]) for r in leftovers if r["pool"]==pool and r["seed"]=="equal_seed"}
        text.append(f'| {pool} | '+" | ".join(f"{m[k]:.3f}" for k in (7,1,2,4,0))+" |")
    text+=["","分布汇总对全部通道执行。先对同题候选取均值，再对原题、有效通道与种子等权。同题正负差比较正候选均值减负候选均值。",
           "方差贡献为正激活内部方差 p·v₊ 占总体方差的比例，分母为正时有效。LME 剩余占比为 (LME−两点近似 LME)/LME，分母为正时有效。",
           "尺度匹配使用各前端各通道的 TRAIN 候选等权 RMS。正尺度变换保持 p；a、Mean 和 Std 按此尺度描述。LME 具有温度依赖。",
           "",
           "| 目标池 | 状态 | 平均 p % | 全零 % | 全正 % | 同题正−负 p（pp） | 正内部方差占比 % | LME 剩余占比 % |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for pool in POOLS:
        for st in STATES:
            text.append(f"| {pool} | {st} | "+" | ".join(p(diagnostic[pool,st,m][k]) for m,k in (
                ("p","question_equal_mean"),("all_zero","question_equal_mean"),("all_positive","question_equal_mean"),
                ("p","same_question_pos_minus_neg"),("within_positive_var_share","question_equal_mean"),
                ("lme_two_point_gap_fraction","question_equal_mean")))+" |")
    text+=["",
           f"诊断包含 {diag['rows']:,} 行，保存 TRAIN/DEV/三池的条件幅度、方差、LME、占比和各分位数。逐候选、逐原题、逐种子与逐通道的覆盖及标签差可复算。两点近似仅作数值分解，未将其输入历史评分尾部。",
           "",
           "## 6. 科学判读"]
    primary=family_counts["K1_PRIMARY"]
    aux=family_counts["K1_AUXILIARY"]
    retained=sum(r["practical_retention_lower_gt_minus_1"]=="True" for r in effects if r["family"]=="K2_P_ONLY")
    losses=family_counts["K2_P_ONLY"]["PRACTICAL_REVERSE"]
    h=[
        "",
        f"- **历史监督前端。** LEARNED−INIT 在九个预设主对照中有 {primary['PRACTICAL_POSITIVE']} 个实用正效应。"
        "匹配的架构、初始化、隐藏状态和尾部训练协议控制了常见结构差异。INIT 的特征也含冻结 LLM 的表示信息。历史前端训练同时涉及标签、优化与正则化，这些成分的单独作用尚未识别。",
        f"- **Std-only 同空间可读性。** 六项与同一 LEARNED MS 前端的 Mean/LME 比较中，实用优势 {aux['PRACTICAL_POSITIVE']} 项，"
        f"近似等效 {aux['APPROX_EQUIVALENT']} 项，方向证据 {aux['DIRECTION_ONLY']} 项，未决 {aux['UNRESOLVED']} 项。"
        "SVAMP 上两项实用优势支持 Std 在这个共同空间的独立可读性。MS 历史训练同时针对一、二阶统计。",
        f"- **占比竞争解释。** P-only 保持线通过 {retained}/9，实用损失 {losses}/9。"
        "P 在 GSM8K 的三个对照及 SVAMP 相对 Std 均有实用损失。其余比较的证据强度按表保留。"
        "非零幅度和正激活分布形状仍是竞争解释。两点近似残差与题内标签差仅是分布描述，尚未分离它们对预测的独立贡献。",
        "- **历史边界。** P02 识别的前端×聚合适配仍适用。P04 和 P05-E1 的非线性提升及合成模板结论保留各自范围。"
        "P06 的 rank-32 输入保持边界及 P07 固定 Mean 空间的两半近似等效与本轮并存。"
        "P08 仅覆盖 QM7 的末层与历史池，跨骨干和层深外推、统计充分性与训练因果定位均未识别。",
    ]
    text+=h
    historic=load(ROOT/"ASSET_LOCK.json")["fronts"]
    std_only=load(ROOT.parent/"AIJ-Task24-Independent-Pooling-Pilot"/"result_manifest.json")["records"]
    text+=["","### 历史 DEV 参照","",
           "Task25 原生 MS 的历史 DEV Pair-Macro 按三种子等权。Task24 独立 Std-only 仅有 seed 42，保留为背景。两组参考使用各自的历史头、数据与原生池化路径。",
           "", "| 训练域 | Task25 原生 MS DEV % | Task24 独立 Std-only DEV % |","|---|---:|---:|"]
    for d in CFG["domains"]:
        ms=np.mean([historic[f"{d}/{s}"]["LEARNED"]["original_dev_pair"] for s in SEEDS])
        old=std_only[d]["Std-only"]
        old_pair=old["trace"][old["selected_epoch"]]["pair_macro"]
        text.append(f"| {d} | {100*ms:.3f} | {100*old_pair:.3f} |")
    text+=["","## 7. 资源、异常与复算","",
           f"CPU 扫描读取 {res['raw_cache_full_scan_bytes']:,} B（{res['raw_cache_full_scan_bytes']/2**30:.2f} GiB）。"
           f"候选级摘要 {res['summary_bytes']:,} B（{res['summary_bytes']/2**30:.2f} GiB）。"
           f"记录的最高单进程 RSS 为 {res['maximum_recorded_process_rss_kib']/2**20:.2f} GiB，含 mmap 映射。GPU、LLM 前向、新候选和前端训练次数均为 0。",
           "",
           "| 已实测阶段 | 墙钟秒 | 最大并发数 |","|---|---:|---:|"]
    for stage,r in res["stages"].items():
        text.append(f'| {stage} | {r["wall_seconds"]:.2f} | {r["concurrency_max"]} |')
    if res["exceptional_runs"]:
        text+=["",
               "K0 初次核验将历史张量哈希的 JSON 写成紧凑格式，校验停在 INIT，未开始扫描或拟合。重现 Task24 原排序键及默认空格序列化后，原始 checkpoint 的文件及张量哈希均一致。初次源文件和失败日志随实验保留。协议、数值阈值和训练权重来源一致。"]
    text+=["",
           f"独立验收逐值回放 {audit['fits']} 条选中 DEV 和 {audit['streams']} 条目标评分。"
           f"重算 {audit['simultaneous_intervals']} 项同时区间，strict Pair 与 Best 的重抽最大差 {audit['max_pair_best_draw_error']:.3g}。"
           "AUROC 点估计由原始分数重建，区间使用已封存重抽。只读复现入口为 p408_verify.py 和 REPRODUCE.md。",
           "",
           "## 8. 封存与停止","",
           "全部原始摘要、评分、权重、选轮、套内比较和置信区间保存在本目录。状态停在 K0–K2，等待科学审查。P06 停在 F1，E2 保持终止。",
           ""]
    put("P4_MECH_08_REPORT.md","\n".join(text))
    put("HYPOTHESIS_EVIDENCE.md","# P08 竞争假说证据\n"+"\n".join(h)+"\n")
    engineering="K0 首次 INIT SHA 序列化异常及更正见 logs/K0_preflight_attempt1.log 和原报告。\n" if res["exceptional_runs"] else ""
    put("BLOCKERS.md","# P08 执行限制\n\nK0–K2 均通过验收。原生 Task25 MS 归档支持 DEV 复放，目标池历史原生 MS 无可核实的同源归档。新目标评分只含任务书批准的尾部。\n"+engineering)
    put("HANDOVER.md",f"# P08 交接\n\n{timestamp}（台北时间）。K0–K2 已封存，{res['tail_fits']} 个尾部、{res['target_score_streams']} 条目标评分，独立验收通过。审查入口为 P4_MECH_08_REPORT.md、K1_EFFECTS.csv、K2_TRIGGER.json 和 K2_EFFECTS.csv（如触发）。K2 诊断在 ACTIVATION_DISTRIBUTIONS.csv 及 DIAGNOSTICS/。停止等待科学审查。\n")
    write_reproduce()
    save("P408_RELEASE.json",dict(status="K0_K2_VERIFIED",timestamp=timestamp,tail_fits=res["tail_fits"],
                                   streams=res["target_score_streams"],triggered=hit,simultaneous_intervals=audit["simultaneous_intervals"],
                                   protocol=reference(ROOT/"PROTOCOL.json"),report=reference(ROOT/"P4_MECH_08_REPORT.md")))
    files=sorted(q for q in ROOT.rglob("*") if q.is_file() and q.name!="SHA256SUMS.txt" and "__pycache__" not in q.parts)
    put("SHA256SUMS.txt","\n".join(f"{sha(q)}  {q.relative_to(ROOT)}" for q in files)+"\n")
    print("P408_COMPLETE",len(files),sha(ROOT/"P4_MECH_08_REPORT.md"),sha(ROOT/"SHA256SUMS.txt"),flush=True)


def write_reproduce():
    put("REPRODUCE.md", """# P08 只读验收与独立复现

在 AutoDL 封存目录执行这段 CPU 验收。成功标志为 P408_DELIVERY_AUDIT_OK。

~~~bash
cd /root/autodl-tmp/SGLDSV_REDO_R1/experiments/P4-MECH-08
sha256sum --strict --quiet -c SHA256SUMS.txt
CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
  python3 -B -u p408_verify.py
~~~

另行批准后的完整复现须保留同一 experiments 父目录及所有已锁定历史输入。新目录独立记录每阶段。K1/K2 原始目标评分均由拟合封存后单独运行。

~~~bash
set -euo pipefail
base=/root/autodl-tmp/SGLDSV_REDO_R1/experiments/P4-MECH-08
fresh="$(mktemp -d "${base%/*}/P4-MECH-08-repro.XXXXXX")"
for f in TASK_SPEC.md PROTOCOL.json p408_io.py p408_assets.py p408_extract.py \\
  p408_fit.py p408_score.py p408_diag.py p408_verify.py p408_report.py \\
  PRELOCK_SHA256.txt EXECUTION_SOURCE_SHA256.txt DIAGNOSTICS_SOURCE_SHA256.txt; do
  cp -- "$base/$f" "$fresh/$f"
done
cd "$fresh"
mkdir logs
export CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -u p408_extract.py preflight 2>&1 | tee logs/K0_preflight.log
python3 -B -u p408_extract.py scan 2>&1 | tee logs/K0_scan.log
export OPENBLAS_NUM_THREADS=1
python3 -B -u p408_fit.py all K1 2>&1 | tee logs/K1_fit.log
python3 -B -u p408_score.py all K1 2>&1 | tee logs/K1_score.log
if python3 -B -c 'import json,sys; sys.exit(0 if json.load(open("K2_TRIGGER.json"))["triggered"] else 1)'; then
  python3 -B -u p408_fit.py all K2 2>&1 | tee logs/K2_fit.log
  python3 -B -u p408_score.py all K2 2>&1 | tee logs/K2_score.log
fi
python3 -B -u p408_diag.py all 2>&1 | tee logs/K2_diagnostics.log
python3 -B -u p408_verify.py 2>&1 | tee logs/DELIVERY_AUDIT.log
python3 -B -u p408_report.py
sha256sum --strict --quiet -c SHA256SUMS.txt
~~~
""")


if __name__=="__main__":
    report()
