"""Render the locked decisions without choosing any further experiments."""
from common_f import *
import datetime

def md(headers,records):
    return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join("---" for _ in headers)+" |"]+["| "+" | ".join(map(str,r))+" |" for r in records])+"\n"
def dec(r):
    tags=[label for key,label in (("noninferior","非劣"),("equivalent","近似等效"),("advantage","实用优势"),("loss","实用损失")) if r[key]=="True"]
    if r["direction"]=="positive":tags.append("正向")
    if r["direction"]=="negative":tags.append("负向")
    if r["practical_status"]=="unresolved":tags.append("实用阈值未决")
    return "、".join(tags) or "未决"
def f(x):return f"{float(x):.3f}"
def ds(x):return f"{float(x):+.3f}"
def span(r,sim=False):
    a,b=("sim_lo","sim_hi") if sim else ("lo","hi")
    return f"{ds(r['estimate'])} [{ds(r[a])}, {ds(r[b])}]"
def main():
    check_lock()
    audit=load(ROOT/"AUDIT.json"); check(audit["status"]=="PASS","independent audit required")
    g=load(ROOT/"F0_GATE.json");res=load(ROOT/"RESOURCE_LEDGER.json")
    p=rows(ROOT/"PRIMARY_SIM15.csv");a=rows(ROOT/"ABSOLUTE_METRICS.csv");sel=rows(ROOT/"SELECTION.csv")
    tr=rows(ROOT/"THREE_STATE_TRANSITIONS.csv");qs=rows(ROOT/"QUESTION_EFFECT_DISTRIBUTION.csv")
    source=rows(ROOT/"ARITHMETIC.csv");prec=rows(ROOT/"PRECISION.csv");dup=rows(ROOT/"DUPLICATES.csv")
    ab={(r["pool"],r["arm"],r["seed"],r["metric"]):r for r in a}
    expected=len(p)==15 and len(a)==216 and len(sel)==36;check(expected,"complete report inputs")
    by=lambda k:[r for r in p if r["contrast"]=="F-"+k]
    ni=lambda rr:sum(r["noninferior"]=="True" for r in rr)
    adv=lambda rr:sum(r["advantage"]=="True" for r in rr)
    loss=lambda rr:sum(r["loss"]=="True" for r in rr)
    base=by("MS")+by("ML");ar=by("A")
    adopt=ni(base)==6 and adv(base)>0 and ni(ar)==3 and loss(ar)==0
    conclusion=("达到 v46 的有希望方法证据门槛，推断仍限于本骨干及三个历史池。" if adopt else
       "常规联合统计六格均达到非劣，但没有实用优势。本轮仅支持将 F 作为简约统计读出与机制证据。" if ni(base)==6 and not adv(base)
       else "F 未达到 v46 的方法采用门槛。各池的保持、损失与未决限制了跨池性能主张。")
    clean=f"对 MS/ML，{ni(base)}/6 格非劣、{adv(base)}/6 格有实用优势、{loss(base)}/6 格有实用损失。对 A，{ni(ar)}/3 格非劣、{loss(ar)}/3 格有实用损失。"
    sv=next(r for r in by("MS") if r["pool"]=="SVAMP_OOD")
    pred1=("命中" if adv(by("E"))<3 else "反例");pred2=("命中" if float(sv["estimate"])<0 else "反例")
    pred=f"预测一{pred1}，F−E 有 {adv(by('E'))}/3 个同时区间下界超过 +1 pp。预测二{pred2}，SVAMP 的 F−MS 点差为 {ds(sv['estimate'])} pp。"
    report=["# P4-FDR-01｜因子化统计读出的一次性公平验证",conclusion+" "+clean,pred,
      "## 1　输入、封存与公平性",
      "QM7 使用 Qwen/Qwen2.5-Math-7B 修订 b101308fe89651ea5ce025f25317fea6fc07e96e，第 28 个 block（hook 27、最终 RMSNorm 前）。在同一冻结 Task25 Full MS 的 32 个 ReLU 通道上比较。种子 42 复用 Task24 原件，其余沿用 Task25。三个父项目的清单逐文件验收，七划分共 86,174 个候选，三目标池共 118,250 组。",
      md(["父封存","文件数","SHA-256"],[(k,v["files"],v["sha256"]) for k,v in g["parent_release"].items()]),
      md(["划分","原题","候选","正负对／训练配对","R9 组","组内有效候选"],[(r["split"],r["questions"],r["candidates"],r["pairs"],r["r9_groups"],f"{r['r9_valid_min']}–{r['r9_valid_max']}" if r["r9_groups"] else "—") for r in g["coverage"]]),
      "F=[μ,p]，E=[μ,S₀]，A=[a,p]，M=[μ,0]，MS=[μ,S]，ML=[μ,L]。p 为正激活占比，a 为正值条件均值。p=0 时 a 的零值是存储约定。S 是无 ε 的总体标准差，L 是温度 1 的稳定 LogMeanExp。S₀=a√(p(1−p))，L₀ 按 logaddexp 及两端显式公式计算。F、E、A 在精确算术的可行域上等信息。",
      "六个域×种子均从有哈希的真实历史 epoch0 checkpoint 和冻结副本逐张量核对。每组六臂共用同一套 64→96→ReLU→1 权重（6,337 参数）。TRAIN 等候选均值及总体标准差，低于 1e−6 时分母取 1。共享 μ 与共享 p 在对应臂的 TRAIN 归一化及七划分 FP32 输入逐位一致。M 的后 32 列恒为零，对应第一层的 3,072 个权重没有数据梯度；每臂实际有效列见训练明细。",
      md(["域/种子","历史 epoch0 SHA-256","共用 rho 文件 SHA-256"],[(k,v["origin"]["checkpoint"]["sha256"],v["frozen"]["sha256"]) for k,v in g["common_init"].items()]),
      "## 2　数学及有限精度验收",
      "下表合并七划分 × 三种子，每个候选通道统计一次。各个 FP64 关系逐值满足 1e−10 绝对加 1e−10 相对容差。对非零通道用 hypot(μ,S₀) 恢复 p 与 a，保留了所有极端样本。",
      md(["量","覆盖合计或全体最大绝对残差"],[(k,sum(int(r[k]) for r in source)) for k in ("values","p0","p1","nonfinite","near_positive_a_le_1e7")]+
      [(k,format(max(float(r[k]) for r in source),".6g")) for k in ("mu_pa","S0_C","L0_C","S0_P08","L0_P08","E_to_p","E_to_a","F_to_a")]),
      f"最小实测正幅度 {min(float(r['min_positive_a']) for r in source):.8g}。把 0<a≤10⁻⁷ 仅作为数值描述。FP32 反标准化后，F 与 E 的逆映射在真实正支持上分别有 {sum(int(r['F_invalid_active']) for r in source):,}、{sum(int(r['E_invalid_active']) for r in source):,} 个条目超出相应可行域，另有 {sum(int(r['p0_roundtrip_nonzero']) for r in source):,} 个 p=0 条目及 {sum(int(r['p1_roundtrip_nonunit']) for r in source):,} 个 p=1 条目未回到精确端点。它们全部保留在训练和评价中。",
      md(["FP32 反标准化／逆映射","各划分×种子中最大绝对误差","各格 P99 的最大值"],[(k,format(max(float(r["max_abs"]) for r in prec if r["diagnostic"]==k),".6g"),format(max(float(r["q99"]) for r in prec if r["diagnostic"]==k),".6g")) for k in dict.fromkeys(r["diagnostic"] for r in prec)]),
      md(["臂","各划分重复行合计 FP64→FP32","零列数范围","重复列数范围"],[(k,str(sum(int(r["duplicated_rows_fp64"]) for r in dup if r["arm"]==k))+" → "+str(sum(int(r["duplicated_rows_fp32"]) for r in dup if r["arm"]==k)),
         "–".join(str(fn(int(r["zero_cols"]) for r in dup if r["arm"]==k)) for fn in (min,max)),"–".join(str(fn(int(r["duplicate_cols"]) for r in dup if r["arm"]==k)) for fn in (min,max))) for k in ARMS]),
      "重复行数按行数减独特行数计算。PRECISION.csv 给出每个划分和种子的分位数及定义域；ARITHMETIC.csv、DUPLICATES.csv 给出端点与碰撞。有限精度、归一化和优化路径均可能影响等信息坐标的测得表现。",
      "## 3　36 次拟合与 54 条目标流",
      "真实 TRAIN 首批各 32 个正负对，36 次前后向验收均无优化步。正式拟合沿用历史五轮独立配对次序、pair softplus、AdamW（学习率 .001，权重衰减 .0001）、每批 32 对、梯度裁剪 1、最多五轮、耐心两轮。在已训练轮次中选取最早的最高 DEV strict Pair-Macro。所有权重和评价代码锁定后才计算目标分数。",
      md(["训练域","种子","臂","选中轮／训练轮","DEV 严格配对 %","有效列","更新步"],[(r["domain"],r["seed"],r["arm"],r["selected_epoch"]+"/"+r["trained_epochs"],f(r["dev_pair_pct"]),r["effective_columns"],r["updates"]) for r in sel]),
      "## 4　三池绝对表现与唯一主家族",
      "下表为先逐种子计算后等权的百分数，方括号为逐项 95% 区间。主指标按题内全部正负对计严格胜、平分计 0，再对混合标签原题等权。Best 按固定 R9 同分最高者中的正确比例计，MATH 每组 4–8 个候选。AUROC 汇总候选并按半胜处理平分。"]
    def pairedabs(pool,arm,s,m):
        r=ab[pool,arm,s,m];return f"{f(r['estimate'])} [{f(r['lo'])}, {f(r['hi'])}]"
    report.extend([md(["目标池","臂","strict Pair-Macro %","Best %","AUROC %"],[(pool,arm,*[pairedabs(pool,arm,"equal_seed",m) for m in METRICS]) for pool in POOLS for arm in ARMS]),
      "主比较固定为 F 相对其他五臂 × 三池。10,000 次 PCG64 原题配对重抽，所有臂、种子及 R9 成员共享同次抽样。下表单位为百分点，区间按 15 项 Bonferroni 双侧百分位数计算。标记按未舍入端点，可重叠；区间跨零仍可能满足非劣界。",
      md(["目标池","比较","差值 [同时 95% 区间] pp","按预锁界线判读"],[(r["pool"],r["contrast"],span(r,True),dec(r)) for r in p]),
      "## 5　事前预测、支持与反对证据",pred,clean+" "+conclusion])
    for k,meaning in [("M","F−M 衡量相同结构、固定训练预算下新增 p 的可读增量。M 的有效列更少；该对照不识别条件互信息。"),
       ("E","F−E 比较等信息的不同坐标。有限尾部和优化轨迹限定了结论。"),("A","F−A 直接比较 [a,p] 坐标，其统计量与 PPV/MPV 相近，A 未实现完整 MultiRocket。"),
       ("MS","F−MS 给出相对均值与总体标准差联合读出的域边界。"),("ML","F−ML 给出相对均值与指数矩联合读出的域边界。")]:
        report.append(meaning+" "+"；".join(r["pool"]+" "+ds(r["estimate"])+" pp（"+dec(r)+"）" for r in by(k))+"。")
    report.extend(["F 逐通道统计正值次数与总和。S 额外需要二阶统计，L 需要指数统计，三者均为 O(Td)。本轮没有读出时延或显存基准。结论限定 QM7、两个训练域、三个历史池及三颗固定种子，尚无独立未访问池或跨骨干验证。历史 P08-C 的 S₀/L₀ 六格非劣是本次设计依据，两轮尾部结构不同。",
      "## 6　逐种子表现、原题效应与三态",
      md(["目标池","种子","臂","strict Pair-Macro %","Best %","AUROC %"],[(pool,s,arm,*[pairedabs(pool,arm,str(s),m) for m in METRICS]) for pool in POOLS for s in SEEDS for arm in ARMS]),
      md(["目标池","比较","42 / 123 / 456 的差值 pp","题级 − / 0 / +","题级 P25 / 中位 / P75 pp"],[(r["pool"],r["contrast"],
       " / ".join(ds(next(t["mean"] for t in qs if t["pool"]==r["pool"] and t["contrast"]==r["contrast"] and t["seed"]==str(s))) for s in SEEDS),
       " / ".join(r[k] for k in ("negative","zero","positive"))," / ".join(ds(r[k]) for k in ("q25","median","q75"))) for r in qs if r["seed"]=="equal_seed"]),
      "三态按同题正负候选分差的负、零、正取值。下表为原题宏平均等权种子的百分比；行对应对照臂的原状态，每行三个数依次为 F 严格错、平分、严格对。每个矩阵九格合计 100%。原始对数、候选对微平均、逐种子转移在 THREE_STATE_TRANSITIONS.csv。DETAILS 下封存逐对分差及其差、题级差与连接键。",
      md(["目标池","比较","对照严格错 → F 错 / 平 / 对","对照平 → F 错 / 平 / 对","对照严格对 → F 错 / 平 / 对"],
         [(pool,"F-"+k,*[" / ".join(f(next(t["macro_pct"] for t in tr if t["pool"]==pool and t["contrast"]=="F-"+k and t["seed"]=="equal_seed" and t["comparator_state"]==b and t["F_state"]==j)) for j in ("loss","tie","win")) for b in ("loss","tie","win")]) for pool in POOLS for k in COMPS]),
      "## 7　独立复算、资源与封存",
      f"独立进程从父级摘要重建输入及 TRAIN 归一化，再从选中权重重算全部 {audit['streams']} 条流、{audit['score_values']:,} 个 FP32 分数，逐位差异为 0。从逐对严格胜与新生成的 PCG64 原题抽样独立复算 15 个主区间，各次抽样差的最大偏差 {audit['max_bootstrap_discrepancy_pp']:.3g} pp，点值或区间端点最大偏差 {audit['max_point_or_interval_discrepancy_pp']:.3g} pp。判定标签全部一致。",
      f"CPU 配额 {res['cpu_quota_cores']} 核，物理内存配额 {res['memory_limit_bytes']/2**30:.2f} GiB。数值阶段用时 {res['compute_wall_seconds']:.1f} 秒，子进程最高 RSS {res['max_stage_rss_kib']/1024:.1f} MiB，生成报告前占用 {res['bytes_before_report']/2**20:.2f} MiB。完整封存耗时与最终字节数见 COMPLETE.json。GPU 时间、LLM 前向、原始状态读取、新候选和前端拟合均为 0。运行日志逐阶段保留。工程事件见 RESOURCE_LEDGER.json。",
      "代码、配置、历史源引用以及产出的 SHA-256 清单与复现入口均在同一目录。已完成一次性授权范围，停止。"])
    out("P4_FDR_01_REPORT.md").write_text("\n\n".join(report)+"\n")
    hand=["# 第四篇论文交接｜P4-FDR-01",conclusion+" "+clean,pred,
          "## 本轮已完成","v46 的 F0 验收、36 次固定前端轻量尾部拟合、54 条评分流、15 项同时区间均已完成。54 条流逐位复放、15 项区间独立复算均通过。",
          md(["比较","GSM8K_FIXED","SVAMP_OOD","MATH_FIXED"],[("F−"+k,*[span(next(r for r in by(k) if r["pool"]==pool),True) for pool in POOLS]) for k in COMPS]),
          "## 交接边界","前序 P08-C 验证了六格两点压缩非劣。本轮共享真实初始权重，坐标和普通联合统计在同一 6,337 参数结构下直接比较。所有历史池、种子和正负发现均保留。完整限制、三态以及逐种子区间见报告。",
          "## 资产与停止状态",str(ROOT)+"。报告 P4_FDR_01_REPORT.md；数据表 PRIMARY_SIM15.csv、ABSOLUTE_METRICS.csv；审核 AUDIT.json、SHA256SUMS.txt、COMPLETE.json。P05-E2、P06-F2 与额外扫描保持终止。本次一次性验收结束。"]
    out("HANDOVER.md").write_text("\n\n".join(hand)+"\n")
if __name__=="__main__":main()
