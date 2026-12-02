"""Audit the already generated diagnostics, report, and seal the new tree."""
from __future__ import annotations

import platform
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from read_only import (ROOT, BASE, CFG, NUM, POOLS, OPS, SEEDS, Archive, read, ref, sha, check,
                       save, save_text, table, csv_rows, scaled_check, telemetry)
from fixed_margin import FACTOR_NAMES


NAMES={"M":"Mean","S":"Std","L":"LME","p":"占比","a":"幅度","res":"余项","boundary":"边界","numeric":"数值"}


def mean(rows,key):
    v=[float(r[key]) for r in rows if r[key] not in ("",None)]
    return float(np.mean(v)) if v else None


def pct(x,n=2):
    return "—" if x in (None,"") else f"{100*float(x):.{n}f}"


def magnitude(x):
    return "—" if x in ("",None) else f"{float(x):.5g}"


def verify_saved(ar,r1,r2,margins):
    started=time.monotonic()
    r=[]
    for p in r1["parts"]:
        with np.load(p["qpayload"]["path"],allow_pickle=False) as data:
            for v in csv_rows(p["coverage"]["path"]):
                k=f'{v["state"]}/{v["seed"]}/{v["group"]}'
                x,z=data[k+"/q_count_total"],data[k+"/q_count_both_positive"]
                check(int(x.sum())==int(v["pairs"]) and int(z.sum())==int(v["both_positive_cells"]),
                      "full per-question R1 coverage persists")
                check((z<=x[:,None]).all(),"conditional count <= full count")
    worst=0.
    for part in r2["parts"]:
        pool=part["pool"]
        with np.load(part["pair_payload"]["path"],allow_pickle=False) as f,np.load(ar.score_file("K1",pool),
                                                                                 allow_pickle=False) as old:
            pairs=f["pairs"]
            check(np.array_equal(pairs,old["pairs"]) and np.array_equal(f["problem_id"],old["problem_id"]),
                  "original identification in pair payload")
            i,j,g=pairs.T
            n=len(f["questions"])
            den=np.bincount(g,minlength=n)
            use=den>0
            for seed in SEEDS:
                for op in OPS:
                    k=f"{op}/{seed}"
                    scores=f[k+"/archive_score"]
                    check(np.array_equal(scores.view(np.uint32),old[f"LEARNED/{op}/{seed}"].view(np.uint32)),"saved archive score")
                    delta=scores[i].astype(np.float64)-scores[j].astype(np.float64)
                    d=np.column_stack([f[k+f"/D_{key}"] for key in FACTOR_NAMES])
                    check(np.array_equal(delta,f[k+"/stored_delta"]),"persisted native margins")
                    replay=d[:,:4].sum(axis=1)+d[:,4]
                    er=scaled_check(replay,delta,"saved pair-margins independently recombined",
                                    NUM["integral_atol"],NUM["integral_rtol"])
                    check(np.array_equal(np.sign(replay),np.sign(delta)),"audit signs before rounding changes")
                    mag=np.asarray([(np.bincount(g,weights=abs(col),minlength=n)[use]/den[use]).mean() for col in d.T])
                    true_abs=np.sum(np.bincount(g,weights=abs(delta),minlength=n)[use]/den[use])/use.sum()
                    refs=[x for x in margins if x["pool"]==pool and x["operator"]==op and x["seed"]==str(seed)]
                    shares=np.asarray([float(next(x["absolute_share"] for x in refs if x["factor"]==z)) for z in FACTOR_NAMES])
                    check(mag.sum()>0 and (shares.sum()-1.)**2<1e-24,"per-seed normalized absolute shares")
                    scaled_check(mag/mag.sum(),shares,"normalized share assay")
                    pred_cancel=1.-true_abs/mag.sum()
                    scaled_check(np.array([pred_cancel]),np.array([float(refs[0]["cancellation_ratio"])]),"cancellation assay")
                    worst=max(worst,er)
                    r.append(dict(pool=pool,seed=seed,operator=op,pairs=len(i),questions=n,archive_ties=int((delta==0).sum()),
                                  recombination_abs_error=er,strict_rank_changes=0))
    check(len(r)==27,"all pair streams checked")
    table("PAIR_PAYLOAD_AUDIT.csv",r)
    return dict(streams=len(r),pairs=sum(x["pairs"] for x in r),max_recombined_error=worst,
                strict_rank_changes=0,**telemetry(started))


def scientific_text(summary):
    learned=[r for r in summary if r["seed"]=="equal_seed"]
    def span(operator,factor,column):
        values=[float(r[column]) for r in learned if r["operator"]==operator and r["factor"]==factor]
        return f"{100*min(values):.2f}%–{100*max(values):.2f}%"
    rows={(r["pool"],r["operator"],r["factor"]):r for r in learned}
    big={(pool,op):max(FACTOR_NAMES,key=lambda f:float(rows[pool,op,f]["absolute_share"]))
         for pool in POOLS for op in OPS}
    s=[
        "- **严格尺度族。** 固定经验形状的正比例缩放使 p 向量保持不变，相同 p 由确定尾部得到同分。归档 P-only 的同题正确排序限制这种强版本在全部同题候选上成立。有限采样、近似尺度或部分通道尺度仍可能存在。",
        "- **固定条件分布的纯占比族。** 两端均正时，条件幅度、相对离散度与条件 LME 可变化。正类对和负类对也有波动。两点近似保留零位置，其剩余量用于描述原统计的变化。LME 余项依赖尺度与温度。",
        "- **评分级共同因素。** p 与条件幅度在各算子均贡献同题分差，也与其他分量抵消。P08 的 P-only 比较有四项实用损失，九项均未达到保持门槛。",
        f"- **平均池化。** p 的绝对记账占比为 {span('M','p','absolute_share')}，幅度为 {span('M','a','absolute_share')}。边界占 {span('M','boundary','absolute_share')}，在 GSM8K 与 SVAMP 的方向一致率高于 p。",
        f"- **标准差池化。** 幅度占 {span('S','a','absolute_share')}。相对离散度 k 占 {span('S','res','absolute_share')}，方向一致率为 {span('S','res','same_direction')}。MATH 上 p 的方向一致率高于幅度。",
        f"- **LME 池化。** Jensen 缺口 j 占 {span('L','res','absolute_share')}，方向一致率为 {span('L','res','same_direction')}。幅度也占 {span('L','a','absolute_share')}。",
        "- **解释边界。** 因子贡献依赖 p/a/k 或 p/a/j 坐标与对称替换规则。Std 的 k 是尺度不变的相对离散度，LME 的 j 是受幅度和正激活形状共同影响的 Jensen 缺口。两种余项留在各自坐标和算子内。",
        "- **研究范围。** 这是 P08 封存之后的探索性诊断，范围为三组历史池、QM7 block 28、固定 MS 前端和有限尾部。保持 P08 的九项主效应和 P-only 原保持结论。独立预测贡献、条件充分性与跨域泛化仍待识别。",
    ]
    signatures={tuple(big[p,op] for op in OPS) for p in POOLS}
    if len(signatures)==1:
        sig=next(iter(signatures))
        d="、".join(f"{NAMES[op]} 为{NAMES[f]}" for op,f in zip(OPS,sig,strict=True))
        s.insert(6,f"- **跨池模式。** 三池的最大绝对记账分量均为 {d}。不同算子对分布因素的响应不同。")
    else:
        s.insert(6,"- **跨池模式。** 各格绝对记账最高的分量见表。结果支持保留多因素与算子特异解释。")
    return s


def make():
    started=time.monotonic()
    ar=Archive()
    r0,r1,r2,run=[read(ROOT/n) for n in ("R0_SEAL.json","R1_SEAL.json","R2_SEAL.json","RUN_RECEIPT.json")]
    check(all(x["status"]=="VERIFIED" for x in (r0,r1,r2,run)),"all three stage seals")
    check(not (ROOT/"DELIVERY_RECEIPT.json").exists(),"fresh report")
    replay=csv_rows(ROOT/"REPLAY_CHECK.csv")
    cov=csv_rows(ROOT/"COVERAGE.csv")
    edge=csv_rows(ROOT/"BOUNDARY_AND_IDENTITY.csv")
    bnd=csv_rows(ROOT/"P_ONLY_BOUND.csv")
    marg=csv_rows(ROOT/"FIXED_MARGIN_SUMMARY.csv")
    compact=csv_rows(ROOT/"FACTOR_SUMMARY.csv")
    audit=verify_saved(ar,r1,r2,marg)
    saved_sources={"SHA256SUMS.txt":CFG["parent_manifest_sha256"],**r0["archive_files_checked"]}
    for part in [*r1["parts"],*r2["parts"]]:
        for key,h in part["source_hashes"].items():
            check(key not in saved_sources or saved_sources[key]==h,"source union hash")
            saved_sources[key]=h
    save_text("SOURCE_SHA256.txt","".join(f"{h}  {n}\n" for n,h in sorted(saved_sources.items())))
    source_count=len(saved_sources)
    max_m=lambda rows,k:max(float(r[k]) for r in rows if r[k]!="")
    sum_col=lambda rows,k:sum(int(r[k]) for r in rows if r[k]!="")
    r0scores=[r for r in replay if r["stage"]=="R0_DEV"]
    r2scores=[r for r in replay if r["stage"]=="R2_POOL"]
    normed={(r["pool"],r["operator"],r["factor"]):r for r in marg if r["seed"]=="equal_seed"}
    agg={(r["split"],r["state"],r["group"],r["metric"]):r for r in compact if r["seed"]=="equal_seed"}
    p_replay={(pool,st):[r for r in cov if r["split"]==pool and r["state"]==st and r["group"]=="PN"]
              for pool in POOLS for st in CFG["states"]}
    timestamp=datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")
    summary_text=[
        "# P4-MECH-08-R 只读机制诊断报告","",
        f"**R0–R2 VERIFIED**。{timestamp}（台北时间）。P08 后事后探索。只读使用封存的候选级摘要、TRAIN 归一化、尾部、原题和原评分。CPU 完成，新增拟合、GPU 时间、原始隐藏状态读取、前端计算及 LLM 前向均为零。",
        "",
        "## 1. 资产、统计单位和验收",
        "",
        f"P08 的 {source_count} 项使用来源（含清单）均记录 SHA。沿用 QM7 revision {CFG['backbone_revision']}、block 28、两域、三个种子、INIT/LEARNED 各 32 通道。源为 FP64 摘要，Std 为无 epsilon 总体标准差，LME 温度 1。TRAIN 配对按封存题 ID 与标签重建全交叉并复核原计数，目标与 DEV 严格保留原配对。R1 的三组为同题 PN、PP、NN。PP/NN 各保留全部无序同标签对。",
        "",
        f"R0 的 {len(r0scores)} 条 DEV 归档 FP32 分数逐值一致，LEARNED 算术锚点 {r0['r0_calculated_margin_pairs']:,} 对次。R1 全量精确复核 42 组 TRAIN 标准化，包括原有低方差分母规则。旧分数及 R2 的严格三态比较均采用存储值。零因子和归档平分单列。",
        "",
        "| 全量检查 | 最大绝对误差 |",
        "|---|---:|",
        f"| μ 与 p·a | {max_m(edge,'mean_error'):.3e} |",
        f"| 总体方差分解 | {max_m(edge,'var_error'):.3e} |",
        f"| logaddexp LME 分解 | {max_m(edge,'lme_error'):.3e} |",
        f"| CV² 与 (1+k)/p−1 | {max_m(edge,'cv2_abs_error'):.3e} |",
        f"| Δlog μ 与 Δlog p+Δlog a | {max_m(cov,'max_log_delta_identity_error'):.3e} |",
        "",
        f"全量 42 个划分×前端×种子单元合计 {sum_col(edge,'cells'):,} 个候选通道。p=0 {sum_col(edge,'p0'):,}，"
        f"p=1 {sum_col(edge,'p1'):,}，Std=0 {sum_col(edge,'zero_std'):,}，p>0 且 a≤1e−7 {sum_col(edge,'positive_near_zero'):,}，"
        f"非有限值 {sum_col(edge,'nonfinite')}。单位置候选保留，共 {sum_col(edge,'singletons'):,} 行次。"
        "p=0 条件矩占位 0 并排除出条件分布，p=1 使用显式稳定边界。"
        f"允许范围内的负 v₊ 与负 Jensen 缺口分别为 {sum_col(edge,'v_small_negative'):,} 和 {sum_col(edge,'j_small_negative'):,} 个，"
        f"最大负值幅度分别 {max_m(edge,'max_negative_variance'):.3e}、{max_m(edge,'max_negative_jensen'):.3e}。"
        "R1 保留实存条件矩和原缺口，R2 仅在混合坐标把此类负数映射至可行零点，其差归入数值项。",
        "",
        "## 2. R1 同题分布约束",
        "",
        "表中每池题数及对数对所有种子相同。覆盖率对 LEARNED 的两端 p>0 通道统计，原题分母在 COVERAGE.csv。"
        "各定义量先按题内配对等权，再按原题等权。逐通道保留分位数、RMS、绝对差和稳定率，合并时等权通道及种子。"
        "同标签差使用无方向的绝对差，近零正幅度保留原对数。",
        "",
        "| 目标池 | 原题 | PN | PP | NN | PN 双正通道覆盖 % | PN 近零幅度的双正通道单元（种子总计） |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for pool in POOLS:
        x=p_replay[pool,"LEARNED"]
        z={group:next(r for r in cov if r["split"]==pool and r["group"]==group and r["state"]=="LEARNED") for group in ("PN","PP","NN")}
        ratio=int(sum(int(r["both_positive_cells"]) for r in x))/sum(int(r["channel_cells"]) for r in x)
        summary_text.append(f'| {pool} | {int(x[0]["questions"]):,} | {int(z["PN"]["pairs"]):,} | {int(z["PP"]["pairs"]):,} | '
                            f'{int(z["NN"]["pairs"]):,} | {pct(ratio)} | {sum_col(x,"both_positive_near_zero_a_cells"):,} |')
    summary_text+=["","### 占比必要条件","",
                   "p 向量精确相等采用 FP64 归档值。敏感性要求 32 个坐标均相差不超过 1e−7。百分比按题、种子等权。"
                   "确定性 P-only 相同输入必同分。三池没有观察到 LEARNED 精确相同向量。下界核对逐 seed 在 P_ONLY_BOUND.csv。",
                   "", "| 目标池 | INIT 精确相同 % | LEARNED 精确相同 % | LEARNED 容忍相同 % | LEARNED 不同 % | 归档 P-only Pair-Macro % |",
                   "|---|---:|---:|---:|---:|---:|"]
    for pool in POOLS:
        x=p_replay[pool,"INIT"]
        y=p_replay[pool,"LEARNED"]
        z=[r for r in bnd if r["split"]==pool]
        summary_text.append(f'| {pool} | {pct(mean(x,"q_exact_equal_p_vector"),5)} | {pct(mean(y,"q_exact_equal_p_vector"),5)} | '
                            f'{pct(mean(y,"q_near_equal_p_vector"),5)} | {pct(mean(z,"q_nonidentical_p_fraction"),5)} | {pct(mean(z,"pair_macro"),3)} |')
    summary_text+=["","### 条件因素变化","",
                   "单元格为各通道的题等权平均绝对差再等权。端点两点余项的均值统计采用原尺度，完整逐通道分位数另表。",
                   "", "| 目标池 | 状态 | Δp | Δlog p | Δlog a | Δlog μ | Δk | ΔCV | Δell₊ | LME 两点余项端点均值 |",
                   "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for pool in POOLS:
        for st in CFG["states"]:
            v=[agg[pool,st,"PN",m]["channel_avg_q_mean_abs"] for m in
               ("p","log_p","log_a","log_M","k","CV","ell_plus","lme_end_mean")]
            summary_text.append(f"| {pool} | {st} | "+" | ".join(magnitude(x) for x in v)+" |")
    summary_text+=["",
                   "正负对与同标签对的覆盖并不总相同。下面是各组独立覆盖下的幅度差与相对离散度差描述。"
                   "每行依次为 PN、PP、NN，分位数与条件覆盖见 FACTOR_CONSTRAINTS.csv 和 QUESTION_FACTORS。",
                   "", "| 目标池 | LEARNED 平均绝对 Δlog a | LEARNED 平均绝对 Δk |",
                   "|---|---:|---:|"]
    for pool in POOLS:
        v=[" / ".join(magnitude(agg[pool,"LEARNED",g,m]["channel_avg_q_mean_abs"]) for g in ("PN","PP","NN")) for m in ("log_a","k")]
        summary_text.append(f"| {pool} | "+" | ".join(v)+" |")
    summary_text+=["","## 3. R2 固定尾部分差记账","",
                   "对 LEARNED 的 M/S/L，沿候选的归档标准化端点求 ReLU 线段激活占比和积分斜率。"
                   "M 使用两因素对称公式，S/L 平均全部六个因素替换顺序。任一端 p=0 的通道完整记入边界。"
                   "单独记录摘要余差、标准化 FP32 转换、积分算术和 FP32 尾部余差。存储的数值项由这四项独立验收。",
                   "",
                   f"{len(r2scores)} 条目标 FP32 分数逐值复放，{audit['pairs']:,} 个同题配对分差逐项封存。"
                   f"最大的 FP64 积分误差 {max_m(r2scores,'integral_error'):.3e}，"
                   f"最大数值项绝对值 {max_m(r2scores,'archive_numeric_max_abs'):.3e}，"
                   f"相对非零原分差最大值 {max_m(r2scores,'archive_numeric_max_relative_on_nonzero'):.3e}，"
                   f"最终重建误差 {audit['max_recombined_error']:.3e}。"
                   f"原评分平分 {sum_col(r2scores,'exact_archive_ties'):,} 对次，"
                   f"计入数值项前的三态变化 {sum_col(r2scores,'subtotal_three_state_changes'):,}，"
                   f"最终三态变化 {audit['strict_rank_changes']}。无平分容忍重标。",
                   "",
                   "每个尾部在其题等权平均绝对分差内归一化，分母为各分量绝对幅度之和。"
                   "各种子归一化后再等权，下表不跨尾部平均原始 logit。抵消率取 1 减题等权绝对原分差除以相同分母。"
                   "该表衡量同一分数的代数记账。准确率、方差解释率和单因子读出性能需要各自定义。",
                   "", "| 目标池 | 算子 | p % | a % | k/j % | 边界 % | 数值 % | 抵消 % |",
                   "|---|---|---:|---:|---:|---:|---:|---:|"]
    for pool in POOLS:
        for op in OPS:
            rows=[normed[pool,op,f] for f in FACTOR_NAMES]
            summary_text.append(f"| {pool} | {NAMES[op]} | "+
                                " | ".join(pct(r["absolute_share"],4 if r["factor"]=="numeric" else 2) for r in rows)+
                                f' | {pct(rows[0]["cancellation_ratio"])} |')
    summary_text+=["","方向一致率在因素贡献与归档总分差均非零的配对上计算。表中先按题再按可定义的种子等权。"
                   "归档平分、因素为零的配对、有效题数和零归一化分母在 FIXED_MARGIN_SUMMARY.csv 及逐题表保留。",
                   "", "| 目标池 | 算子 | p 方向一致 % | a 方向一致 % | k/j 方向一致 % | 边界方向一致 % | 数值方向一致 % |",
                   "|---|---|---:|---:|---:|---:|---:|"]
    for pool in POOLS:
        for op in OPS:
            v=[pct(normed[pool,op,f]["same_direction"]) for f in FACTOR_NAMES]
            summary_text.append(f"| {pool} | {NAMES[op]} | "+" | ".join(v)+" |")
    evidence=scientific_text(marg)
    summary_text+=["","## 4. 竞争解释","",*evidence,"",
                   "## 5. 资源和交付","",
                   f"预检 {r0['wall_seconds']:.2f} 秒，R1 {r1['wall_seconds']:.2f} 秒，R2 {r2['wall_seconds']:.2f} 秒。"
                   "资源和来源校验均在独立 CPU 目录内。R1/R2 采用固定分块与三并发。"
                   f"逐通道和种子表 {r1['factor_rows']:,} 行，固定边际逐题表 {r2['question_rows']:,} 行，"
                   f"必要配对文件 {audit['pairs']:,} 条分差。"
                   "REPLAY_CHECK.csv 记录所有误差与平分，PAIR_PAYLOAD_AUDIT.csv 保存独立重算。",
                   "",
                   "已完成 R0–R2。独立目录含源码、锁定协议、来源校验与复现入口。P08 保持原有封存。停在本轮，等待科学审查。",""]
    save_text("P4_MECH_08_R_REPORT.md","\n".join(summary_text))
    save_text("HYPOTHESIS_EVIDENCE.md","# 竞争解释证据\n\n"+"\n".join(evidence)+"\n")
    save_text("BLOCKERS.md","# 执行边界\n\nR0、R1、R2 均验收。封存摘要为 ReLU 后坐标，缺少带符号的前激活均值，纯平移族没有可核实资产。其他必要资产齐全。\n")
    save_text("HANDOVER.md",f"# P08-R 交接\n\n{timestamp}（台北时间）R0–R2 验收。42 条 DEV 和 27 条目标评分逐值一致，"
              f"保存 {audit['pairs']:,} 个配对分差和 {r2['question_rows']:,} 个逐题汇总。"
              "现有 P08 试验结论原样封存。本轮为探索性，全部输出见主报告、复算表和 SHA256SUMS.txt。等待科学审查。\n")
    save_reproduce()
    collected=[r0,r1,r2,run,audit,*r1["parts"],*r2["parts"]]
    resource=dict(device="CPU",gpu_seconds=0,new_fits=0,optimizer_steps=0,backbone_forwards=0,frontend_computations=0,
                  generated_candidates=0,raw_state_bytes_read=0,cpu_runtime=platform.python_version(),
                  budget_wall_seconds=CFG["budget"]["wall_seconds"],budget_output_bytes=CFG["budget"]["new_output_bytes"],
                  r0_wall_seconds=r0["wall_seconds"],successful_r1_r2_wall_seconds=run["measured_full_seconds"],
                  r1_wall_seconds=r1["wall_seconds"],r2_wall_seconds=r2["wall_seconds"],
                  verification_and_report_seconds=time.monotonic()-started,audit=audit,
                  maximum_recorded_per_process_rss_kib=max(x["peak_rss_kib"] for x in collected),
                  measured_output_before_ledger_and_seal_bytes=sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()),
                  scope="RSS includes individual process lifetime, not concurrent sum. Wall excludes source transfers and process queueing.")
    check(resource["r0_wall_seconds"]+resource["successful_r1_r2_wall_seconds"]+resource["verification_and_report_seconds"]
          <resource["budget_wall_seconds"],"end-to-end CPU wall budget")
    save("RESOURCE_LEDGER.json",resource)
    save("DELIVERY_RECEIPT.json",dict(status="R0_R2_VERIFIED",date=timestamp,replays_dev=len(r0scores),
           replays_target=len(r2scores),pairs=audit["pairs"],qrows=r2["question_rows"],
           report=ref(ROOT/"P4_MECH_08_R_REPORT.md"),source_files=source_count))
    full=sorted(p for p in ROOT.rglob("*") if p.is_file() and p.name!="SHA256SUMS.txt" and "__pycache__" not in p.parts)
    save_text("SHA256SUMS.txt","".join(f"{sha(p)}  {p.relative_to(ROOT)}\n" for p in full))
    total=sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
    check(total<CFG["budget"]["new_output_bytes"] and sha(BASE/"SHA256SUMS.txt")==CFG["parent_manifest_sha256"],
          "final output budget and original parent seal")
    print("P408R_COMPLETE",len(full),total,sha(ROOT/"P4_MECH_08_R_REPORT.md"),sha(ROOT/"SHA256SUMS.txt"),flush=True)


def save_reproduce():
    save_text("REPRODUCE.md","""# P08-R 复现

使用同一 AutoDL 父目录中的 P08 封存结果。归档核验命令如下。

~~~bash
cd /root/autodl-tmp/SGLDSV_REDO_R1/experiments/P4-MECH-08-R
sha256sum --strict --quiet -c SHA256SUMS.txt
(cd ../P4-MECH-08 && sha256sum --strict --quiet -c ../P4-MECH-08-R/SOURCE_SHA256.txt)
~~~

下面命令在同一父目录建立独立只读诊断副本。

~~~bash
set -euo pipefail
cd /root/autodl-tmp/SGLDSV_REDO_R1/experiments
base="$PWD/P4-MECH-08-R"
copy="$(mktemp -d "$PWD/P4-MECH-08-R-repro.XXXXXX")"
for f in TASK_SPEC.md PROTOCOL.json read_only.py distribution.py fixed_margin.py run_diagnosis.py make_report.py PRELOCK_SHA256.txt; do
  cp -- "$base/$f" "$copy/$f"
done
cd "$copy"
mkdir logs
export CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -u run_diagnosis.py preflight 2>&1 | tee logs/R0.log
timeout -k 5s 600s python3 -B -u run_diagnosis.py full 2>&1 | tee logs/RUN.log
python3 -B -u make_report.py
sha256sum --strict --quiet -c SHA256SUMS.txt
~~~
""")


if __name__=="__main__":
    make()
