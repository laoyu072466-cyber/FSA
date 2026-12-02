"""Create the Chinese engineering and scientific record strictly from verified outputs."""
import csv
from pathlib import Path
from common_c import ROOT,OLD,OPS,POOLS,SEEDS,check,check_lock,csvrows,digest,load


def tab(lines,cols,body):
    lines += ["", "| "+" | ".join(cols)+" |", "| "+" | ".join("---" for _ in cols)+" |"]
    lines += ["| "+" | ".join(map(str,r))+" |" for r in body]
    lines.append("")


def interval(row,key=""):
    return f"[{float(row[key+'lo']):+.3f}, {float(row[key+'hi']):+.3f}]"


def main():
    check_lock()
    c=load(ROOT/"C0_GATE.json");t=load(ROOT/"TARGET_SEAL.json");fit=load(ROOT/"C1_SELECTION_LOCK.json")
    primary=csvrows(ROOT/"PRIMARY_SIM6.csv");absrows=csvrows(ROOT/"ABSOLUTE_METRICS.csv")
    a={(r["pool"],r["operator"],r["seed"],r["metric"]):r for r in absrows}
    alg=csvrows(ROOT/"C0_NUMERICS.csv");cov=csvrows(ROOT/"C0_COVERAGE.csv");state=csvrows(ROOT/"THREE_STATES.csv")
    sm=csvrows(ROOT/"SELECTION.csv");runtime=load(ROOT/"RESOURCE_LEDGER.json")
    def total(k):return sum(int(r[k]) for r in alg)
    def mx(k):return max(float(r[k]) for r in alg)
    def span(tag):
        return [int(r["effective_columns"]) for r in sm if r["operator"]==tag]
    retention=sum(r["noninferior"]=="True" for r in primary);loss=sum(r["loss"]=="True" for r in primary)
    equiv=sum(r["approx_equivalent"]=="True" for r in primary);ad=sum(r["practical_advantage"]=="True" for r in primary)
    lines=["# P4-MECH-08-C｜两点分布压缩机制检验","",
           f"六项事前锁定的 strict Pair-Macro 对照中，{retention} 项达到 1 个百分点非劣界，{loss} 项确认实用损失，"
           f"{6-retention-loss} 项未决。其中 {equiv} 项的同时区间完全位于 ±1 个百分点内，{ad} 项的下界高于 +1 个百分点。"
           "所有裁决使用未舍入值。","",
           "## 主结果","",
           "每行先按种子分别计算 strict Pair-Macro，再对 42、123、456 等权平均。点估计列单位为 %，"
           "差值为压缩减原版，区间与差值单位均为百分点。三池两种压缩构成同一六项家族。"]
    tab(lines,["目标池","比较","原版","压缩","差值","Bonferroni 同时 95% 区间","预锁判断"],
        [(r["pool"],r["contrast"],f"{float(a[r['pool'],r['contrast'][-1],'equal_seed','strict Pair-Macro']['estimate']):.3f}",
          f"{float(a[r['pool'],r['contrast'][:2],'equal_seed','strict Pair-Macro']['estimate']):.3f}",
          f"{float(r['estimate']):+.3f}",interval(r,"sim_"),r["outcome"]+("；近似等效" if r["approx_equivalent"]=="True" else "")+
          ("；实用优势" if r["practical_advantage"]=="True" else "")) for r in primary])
    for op0,op in OPS.items():
        vals=[r for r in primary if r["contrast"]==op0+"-"+op]
        negative=[r["pool"] for r in vals if float(r["estimate"])<0]
        lines.extend([f"{op0}−{op} 的负点差出现于 {len(negative)}/3 个池"+("（"+"、".join(negative)+"）" if negative else "")+
                      "。该计数用于核对事前的方向预测。",""])
    if loss:
        lines.extend(["至少一个实用损失限制了双算子跨三池统一保持的解释。这一结论限于冻结 QM7 前端、指定 32 维压缩坐标及相同的有限尾部训练。",""])
    elif retention==6:
        lines.extend(["六格全部通过非劣，支持这两种压缩坐标在指定前端、训练协议和评价池中保持原算子的实用排序性能。",""])
    else:
        lines.extend(["统一保持假说仍未决。达到非劣的格可支持相应算子和池，未决格仍容许超过 1 个百分点的损失。",""])
    lines.extend(["## 设计、来源和 C0 验收","",
        "按 v43 固定 QM7 block 28（hook 27）Task25 Full MS 已学习前端。对每个候选、每个非负通道，用零点与正值均值两点表示其经验分布。"
        "令正值比例为 $p$，其条件均值为 $a$。压缩后的 Mean、Std 为 $pa$、$a\\sqrt{p(1-p)}$，LME 为 "
        "$\\log[(1-p)+p\\exp(a)]$。LME 对混合通道使用 logaddexp，并对 $p=0,1$ 显式取极限。"
        "采用 FP64 摘要、总体标准差（无 epsilon）、温度 1 和原 P08 的 TRAIN 标准化后 FP32 转换。","",
        f"七个划分共 {sum(int(r['candidates']) for r in cov):,} 个候选，六个固定前端覆盖两个训练域的三个种子。"
        f"逐一核对 {c['cells']:,} 个候选×通道×种子单元，$p=0$ 为 {total('p0'):,}，$p=1$ 为 {total('p1'):,}，非有限值为 {total('nonfinite')}。"
        f"Mean0 与原 Mean 直接转换 FP32 后有 {total('mean_fp32_changed')} 个逐位差异（最大绝对差 {mx('mean_fp32_max_abs'):.3e}）；用同一原 Mean 的 TRAIN 标准化后有 "
        f"{total('mean_standardized_fp32_changed')} 个差异（最大 {mx('mean_standardized_fp32_max_abs'):.3e}）。",
        "", "容忍度预锁为绝对 1e−10 加相对 1e−10。下表为跨划分、前端及通道的最大绝对残差。"])
    tab(lines,["核验量","最大绝对残差"],[(name,f"{mx(key):.3e}") for name,key in
        [("原 Mean 重构","mean_max_abs"),("原总体方差重构","var_max_abs"),("原 LME 重构","lme_max_abs"),
         ("压缩 Std 对归档 S_two","S0_max_abs"),("压缩 LME 对归档 L_two","L0_max_abs"),("方差差对 p·v+","var_gap_max_abs"),
         ("方差不等式的最大反向余差","variance_lower_violation_max"),("LME 不等式的最大反向余差","lme_lower_violation_max")]])
    tab(lines,["划分","候选","原题","同题正负对","固定 R9 组","每组有效候选"],
        [(r["split"],f"{int(r['candidates']):,}",f"{int(r['questions']):,}",f"{int(r['pairs']):,}",f"{int(r['r9_groups']):,}",
          f"{r['r9_valid_min']}–{r['r9_valid_max']}" if int(r["r9_groups"]) else "训练配对") for r in cov])
    lines.extend(["每个划分均核实题、候选、标签和行序。对训练组核对五轮逐对顺序，对 DEV、目标池核对固定 R9 组及同题正负对。"
                  "三目标池合计 118,250 个 R9 组。原 S/L 选中尾部的 12 条 DEV 流与归档 FP32 分数逐位相同，"
                  "冻结全部新权重后独立复放的 18 条原版目标流也逐位相同。","",
                  "## C1 训练与选点","",
                  "每个训练域、历史种子使用相同的原始未训练 ρ 权重，S0 和 L0 各拟合一次。架构为 32→186→ReLU→1，共 6,325 个名义参数。"
                  "按训练候选等权求列均值和总体标准差，低于 1e−6 的列分母取 1。沿用 P08 历史训练循环、原始轮次配对、成对 softplus 损失、"
                  "AdamW 学习率 0.001、权重衰减 0.0001、每批 32 对、梯度范数裁剪 1、最多 5 轮、耐心 2。DEV strict Pair-Macro 首次达到最高的轮次入选。"
                  f"S0 的有效列数为 {min(span('S0'))}–{max(span('S0'))}，L0 为 {min(span('L0'))}–{max(span('L0'))}。"
                  "有效列、零列、梯度极值、裁剪次数、损失及全部 DEV 轮次详见 SELECTION.csv 与 TRAINING_TRACE.csv。"])
    tab(lines,["域","种子","尾部","选中/已训轮","有效列","更新次数","选中 DEV Pair %"],
        [(r["domain"],r["seed"],r["operator"],r["selected_epoch"]+"/"+r["trained_epochs"],r["effective_columns"],
          r["update_count"],f"{float(r['dev_pair_pct']):.3f}") for r in sm])
    lines.extend(["## 逐池、逐种子绝对分数","",
        "每格依次为 strict Pair-Macro / Best / AUROC（%）。Best 在固定 R9 内对最高分并列者的标签等权，MATH 使用每组实际 4–8 个候选。"
        "Pair 同分计 0，AUROC 同分按半胜。三种子先分别计算，再等权。全量绝对值与逐项 95% 区间见 ABSOLUTE_METRICS.csv。"])
    def trio(p,op,s):
        return " / ".join(f"{float(a[p,op,s,m]['estimate']):.3f}" for m in ("strict Pair-Macro","Best","AUROC"))
    tab(lines,["目标池","种子","原 Std","压缩 S0","原 LME","压缩 L0"],
        [(p,s if s!="equal_seed" else "等权",*[trio(p,op,s) for op in ("S","S0","L","L0")]) for p in POOLS for s in ("42","123","456","equal_seed")])
    lines.extend(["## 统计、覆盖与解释边界","",
       "每池共用 10,000 次原题配对 PCG64 重抽，并同时携带题内候选、固定 R9 分组和三个种子。GSM8K、SVAMP、MATH 的种子分别为 102025、202025、302025。"
       "主家族以双侧 Bonferroni 百分位区间判断。下界严格大于 −1 pp 为非劣，上界严格小于 −1 pp 为实用损失；其余保留未决。"
       "整个区间落在闭区间 [−1,+1] pp 时另记近似等效，下界严格高于 +1 pp 时另记实用优势。"
       "辅助指标及逐种子的逐项区间与全部配对差值见 CONTRASTS.csv。","",
       "三态依次为同题正例严格胜、同分、严格负。下表为原题宏平均后再对三个种子等权的占比（%）。"
       "逐种子微平均、宏平均和原始计数见 THREE_STATES.csv。每个评分对照的严格负／同分／严格胜 3×3 转移计数保存在 BOOTSTRAP 的对应文件中。"])
    forstate=lambda p,o,k:sum(float(r[k+"_macro_pct"]) for r in state if r["pool"]==p and r["operator"]==o)/3
    tab(lines,["池","算子","严格胜 %","同分 %","严格负 %"],[(p,o,*[f"{forstate(p,o,k):.3f}" for k in ("strict_win","tie","strict_loss")])
                for p in POOLS for o in ("S","S0","L","L0")])
    lines.extend(["本轮使用已访问的历史池。结果适用于所检验的 QM7 末层、候选分布、坐标和有限读出训练。"
       "完整 $(p,a)$ 的条件信息量、因果贡献及高阶统计的普遍必要性仍未识别。坐标和标准化变化、有限模型与优化仍是可能解释。"
       "Mean0 的恒等性仅作工程阳性对照。原版 S/L 直接复用封存，p-only 引用 P08 既有结果。","",
       "## 资源与复算","",
       f"AutoDL 无卡实例的 CPU 配额为 {runtime['cpu_quota_cores']:.1f} 核，内存上限 {runtime['memory_limit_bytes']/2**30:.1f} GiB。"
       f"数值执行各阶段合计墙钟 {runtime['compute_wall_seconds']:.2f} 秒，最高单阶段进程 RSS {runtime['max_stage_rss_kib']/1024:.1f} MiB，"
       f"截至数值封存，新增文件 {runtime['bytes_before_report']:,} 字节。完整含报告的墙钟与输出大小另记 COMPLETE.json。"
       "三阶段均使用 CPU，GPU 时间、原始隐藏状态读取量、LLM 前向、前端拟合与新候选数均为 0。"
       "监督程序限制总墙钟 600 秒和新增输出 1 GiB。","",
       "AutoDL 目录为 `"+str(ROOT)+"`。TASK_v43.md、PRELOCK.json、CODE_LOCK.json、C0_GATE.json 和 C1_SELECTION_LOCK.json "
       "分别保存任务原件、预锁协议、执行代码、资产验收与权重选择。C0 和 C1、分数、统计量、题级重抽、运行日志和复现入口都在同一目录。"
       "复算可按 REPRODUCE.md 执行，逐文件哈希以 SHA256SUMS.txt 为准。"])
    tab(lines,["来源或封存文件","SHA-256"],[(k,v["sha256"]) for k,v in c["archives"].items()]+[(f,digest(ROOT/f)) for f in
        ("TASK_v43.md","PRELOCK.json","CODE_LOCK.json","C0_GATE.json","C1_SELECTION_LOCK.json","TARGET_SEAL.json","PRIMARY_SIM6.csv","RESOURCE_LEDGER.json")])
    lines.extend(["本轮已停在 C1，等待科研审查。",""])
    (ROOT/"P4_MECH_08_C_REPORT.md").write_text("\n".join(lines))


if __name__=="__main__":
    main()
