"""Render the complete Chinese scientific report from sealed tables and independent receipts."""
import csv,json,math,platform,statistics,sys
from collections import Counter
from pathlib import Path
from phase import HERE,G0,check,load,save,path,sha

POOLS=("GSM8K_FIXED","SVAMP_OOD","MATH_FIXED")
ARMS=("R","Q","MS","SetMLP")
SRC=("42","123","456")
PERF=("R-Q","R-MS","R-SetMLP")
MECH=("T-Z","T-D")
MET=("Best","full_pair","mixed_R9_pair")
def rows(n):
    with (HERE/(n+".csv")).open(newline="") as f:return list(csv.DictReader(f))
def ix(r,keys):return {tuple(v[k] for k in keys):v for v in r}
def txt(n,body):
    f=path(n);tmp=f.with_suffix(".partial.md");tmp.write_text("\n".join(body)+"\n");tmp.replace(f)
def fmt(v,sign=False):
    if v is None or v=="":return "—"
    return format(float(v),"+.3f" if sign else ".3f")
def ci(v,sim=False,positive=False):
    kk=("sim_lo","sim_hi") if sim else ("lo95","hi95")
    return fmt(v["estimate_pp"],positive)+" ["+fmt(v[kk[0]],positive)+", "+fmt(v[kk[1]],positive)+"]"
def tab(doc,header,body):
    doc.extend(["","| "+" | ".join(header)+" |","| "+" | ".join(["---"]*len(header))+" |"])
    doc.extend("| "+" | ".join(map(str,v))+" |" for v in body);doc.append("")
def h(doc,t):doc.extend(["","## "+t,""])
def yes(b):return "通过" if b else "未通过"
def effect(row):
    vals=[]
    if row["noninferior"]=="True":vals.append("非劣")
    if row["practical_advantage"]=="True":vals.append("实用优势")
    if row["equivalent"]=="True":vals.append("近似等效")
    if row["practical_loss"]=="True":vals.append("实用损失")
    vals.append({"positive":"正向","negative":"负向","unresolved":"方向未决"}[row["direction"]])
    return "、".join(vals)
def main():
    train=load(HERE/"TRAINING_COMPLETE.json");target=load(HERE/"TARGET_SEAL.json");replay=load(HERE/"INDEPENDENT_REPLAY.json");ledger=load(HERE/"RESOURCE_LEDGER.json");gate=load(HERE/"RESUME_GATE.json")
    check(replay["status"]=="PASS","independent audit before interpretation")
    fits=train["runs"];pm=rows("PRIMARY_SIM9");mm=rows("MECH_SIM6");allc=ix(pm+mm,("pool","contrast"))
    cov=rows("COVERAGE");abd=ix(rows("ABSOLUTE_METRICS"),("pool","arm","source","metric"))
    dom=lambda pool:"math" if pool=="MATH_FIXED" else "gsm8k"
    decisions={}
    for p in POOLS:
        pf=[allc[p,k] for k in PERF];mc=[allc[p,k] for k in MECH]
        v=dict(performance_bounds=all(float(r["sim_lo"])>1 for r in pf),mechanism_bounds=all(float(r["sim_lo"])>0 for r in mc),
               R_technical=all(r["technical_pass"] for r in fits if r["domain"]==dom(p) and r["arm"]=="R"),
               all_technical=all(r["technical_pass"] for r in fits if r["domain"]==dom(p)))
        v["adopt"]=v["performance_bounds"] and v["mechanism_bounds"] and v["all_technical"];decisions[p]=v
    adopted=[p for p in POOLS if decisions[p]["adopt"]];ni=sum(r["noninferior"]=="True" for r in pm);adv=sum(r["practical_advantage"]=="True" for r in pm)
    loss=sum(r["practical_loss"]=="True" for r in pm);equ=sum(r["equivalent"]=="True" for r in pm);mechpos=sum(float(r["sim_lo"])>0 for r in mm)
    pred1=any(float(allc[p,"R-Q"]["estimate_pp"])>0 for p in POOLS[:2]);pred2=float(allc[POOLS[1],"T-Z"]["estimate_pp"])>0
    fail=[r for r in fits if not r["technical_pass"]];cv=[r for r in fits if r["arm"] in ("R","Q")];nets=[r for r in fits if r["arm"] in ("MS","SetMLP")]
    ncv=sum(r["technical_pass"] for r in cv);nnet=sum(r["technical_pass"] for r in nets);ended=ledger["numeric_end"]
    de=dict(adopted=adopted,by_pool=decisions,numerical_primary_noninferior=ni,numerical_primary_practical_advantage=adv,
            numerical_primary_practical_loss=loss,numerical_primary_equivalent=equ,numerical_mechanism_positive=mechpos,
            cross_benchmark_practical=bool(adopted) and ni==9,SVAMP_domain_adoption=decisions["SVAMP_OOD"]["adopt"],
            weak_predictions_point_sign_only={"GSM_or_SVAMP_R_minus_Q_positive":pred1,"SVAMP_T_minus_Z_positive":pred2},
            technical={"convex_pass":ncv,"convex_total":len(cv),"MLP_pass":nnet,"MLP_total":len(nets),"failed_fit_ids":train["failed_technical"]},
            primary=pm,mechanism=mm)
    save("DECISIONS.json",de)
    ruling="、".join(adopted)+" 达到预锁采用门槛。" if adopted else "三个正式基准均未达到 v51 的方法采用门槛。"
    cross="满足" if de["cross_benchmark_practical"] else "未满足"
    report=["# P4-SCCR-01｜同题其他候选能否改善数学验证？", "",f"v51 正式实验 · QM7 固定前端 · G0 已审查，G1/G2 完成 · {ended[:10]}（台北）","",f"**{ruling}** 在 9 项 R9 Best 主要比较中，{ni} 项的同时区间下界超过 −1 个百分点，{adv} 项超过 +1，{loss} 项的上界低于 −1，{equ} 项区间完整位于 [−1,+1]。在独立校正的 6 项机制比较中，{mechpos} 项的同时区间下界超过 0。表中判定按未舍入值计算。","",f"**优化验收。** 两个训练域各完成 12 次拟合。凸头按预锁梯度门槛通过 {ncv}/12，MLP 按既定协议完成并通过 {nnet}/12；独立进程复算了全部 15 项预锁比较。跨三基准实用主张{cross}。"]
    if fail:
        report+=["",f"{len(fail)} 个已封存尾部未满足技术门槛。所有涉及这些权重的指标均作描述性结果。技术未通过的位置保留末次已接受权重，未执行补训或重新选轮；可从附表逐一核对。"]
    h(report,"1　数据与构组审查")
    report+=["数据沿用原 GSM8K_FIXED、SVAMP_OOD、MATH_FIXED。训练域为 GSM8K 与 MATH；GSM 头同时评 GSM8K 和 SVAMP，MATH 头评 MATH。固定 QM7（Qwen/Qwen2.5-Math-7B，提交 b101308fe89651ea5ce025f25317fea6fc07e96e），block 28 / hook 27 / final RMSNorm 前。复用 P08 Task25 Full MS LEARNED 前端的 32 通道均值与 32 通道总体标准差（无 epsilon）。仅用同来源 TRAIN 候选对 64 列等权标准化，标准差小于 1e−6 的分母取 1。",
             "",f"G0 原有 {gate['hashed_G0_files']} 个文件经 SHA 核验。三个池共 {target['R9_groups']:,} 个 R9，均已独立重建成员、槽位顺序及预锁捐赠者。每题 50 组；GSM8K/SVAMP 每组 8 条，MATH 每组实际 4–8 条。标签用于锁定后的评价。"]
    tab(report,["正式测试池","原题","候选（正例）","R9","混合组（覆盖题数）","全对 / 全错组","混合组正负对出现次数","全题正负对"],[
        [v["pool"],v["questions"],v["candidates"]+"（"+v["positive_candidates"]+"）",v["r9_groups"],v["mixed_R9"]+"（"+v["mixed_group_questions"]+"）",v["all_correct_groups"]+" / "+v["all_wrong_groups"],v["R9_pair_occurrences"],v["full_pairs"]] for v in cov])
    report+=["R9 在已入池题目内部按候选编号抽样。上游保留了有对有错的整题。MATH 有完整回执：500 题留下 340 题，剔除 29 道全对与 131 道全错题。GSM8K 最终 1,142/1,319 题，前 500 题中有直接筛选证据；SVAMP 最终 883/1,000 题，缺少逐步筛选回执。结论限于获批的既有评价池及可见组。每一组的全对、全错情况都已纳入 Best。G0 原报告、原题成员表和保留证据保存在同级父目录。"]
    h(report,"2　固定方法、评价与统计")
    report+=["R（SCCR，4,224 参数）先算候选自身项 $q_i=w^\\top z_i+z_i^\\top C z_i$，再加 $z_i^\\top A m_{-i}$。$m_{-i}$ 为该组其他候选的标准化摘要均值；$A,C$ 各自对称，K=1 时只用自身项。Q（2,144 参数）独立拟合同一自身项；MS（6,337 参数）为 64→96→ReLU→1，SetMLP（6,241 参数）对 [候选；全组均值] 用 128→48→ReLU→1。",
        "","R/Q 为 FP64、零初始化，按题、组、正负对依次等权的 softplus 排序损失，加 λ/2 倍参数范数平方，λ=1e−4，上三角用保 Frobenius 范数的坐标。L-BFGS 使用 100 个历史修正、强 Wolfe 线搜索；含线搜索在内最多 200 次全训练目标及梯度调用，终止阈值为梯度无穷范数 ≤1e−6。MS/SetMLP 用相同 FP64 标准化结果转 FP32，按题 batch=32，AdamW 学习率 0.001、权重衰减 0.0001、梯度裁剪 1，最多 20 轮、耐心 5。DEV R9 Best 最高的最早已训练轮入选；逐步记录所有 DEV 全题 Pair。MS 起点为对应历史 rho，SetMLP 为同种子的 PyTorch Linear 默认初始化。来源 42/123/456 对应冻结前端。",
        "","每个 R9 独立评分，组内最高并列按其中正确比例计；先每题 50 组等权，再原题等权、三来源等权。全题 strict Pair 在每题完整候选集合重新算组摘要，正负同分计 0。混合 R9 Pair 先平均组内所有正负对，再平均同题混合组，再平均有效题与来源。多数答案只用预存规范答案键；票数并列时取各最高票答案中候选编号最小者，解析失败各自独立。",
        "","每池独立执行 10,000 次 PCG64 原题配对 bootstrap，GSM/SVAMP/MATH 种子为 102025/202025/302025。保留题内组、臂、三个来源及机制对照的配对。各家族单独构造双侧 Bonferroni 95% 百分位区间。绝对成绩和辅助比较为逐项 95% 区间。百分点差值使用未舍入数据；下界 >−1 为非劣，上界 <−1 为实用损失，整个区间在 [−1,+1] 为近似等效，下界 >+1 为实用优势。"]
    h(report,"3　绝对成绩与两组预设比较")
    report+=["绝对成绩为百分数，方括号内是逐项 95% 区间。第一列为 R9 Best@8，MATH 按实际大小计 Best@4–8。"]
    tab(report,["池","方法","R9 Best（%）","全题 strict Pair-Macro（%）","混合 R9 strict Pair（%）"],[[p,a,*[ci(abd[p,a,"mean",m]) for m in MET]] for p in POOLS for a in ARMS])
    tab(report,["池","固定多数答案 Best（%）","未解析候选","最高票答案并列组"],[[v["pool"],ci(abd[v["pool"],"Majority","fixed","Best"]),v["unparsed_answers"],v["tied_majority_groups"]] for v in cov])
    report+=["**9 项主要比较。** 正值表示 SCCR 的 R9 Best 更高，单位为百分点。"]
    tab(report,["池","比较","点估计 [家族同时 95%]","逐项 95%","区间判定"],[[p,k,ci(allc[p,k],True,True),fmt(allc[p,k]["lo95"],True)+" 至 "+fmt(allc[p,k]["hi95"],True),effect(allc[p,k])] for p in POOLS for k in PERF])
    report+=["**6 项机制比较。** 三个对照共用已训练 R 的权重和同一对目标候选。T 使用实际可见同题伴随候选，Z 将伴随项置零，D 将 K−2 个伴随候选换成封存的异题 TRAIN 捐赠者，均保留原分母 K−1。独立 Q 则有自己拟合的参数。正值表示真实同题上下文获得更高的组内 strict Pair。"]
    tab(report,["池","比较","点估计 [家族同时 95%]（pp）","逐项 95%（pp）","方向"],[[p,k,ci(allc[p,k],True,True),fmt(allc[p,k]["lo95"],True)+" 至 "+fmt(allc[p,k]["hi95"],True),effect(allc[p,k]).split("、")[-1]] for p in POOLS for k in MECH])
    report+=["R 的对称矩阵使两个目标候选自身之间的交叉项相消，真正进入分差的是余下 K−2 条。K=2 恒等式只作工程验收。G0 通过目标题及组 ID 的预锁哈希选异题捐赠库，全部 R9 均有合格捐赠者；没有候选级独立生成配置 ID，匹配限于已保存的运行级配置。SVAMP 的 D 来自 GSM8K TRAIN，T−D 同时受潜在域差影响。区间条件于该捐赠库、固定组与三个前端来源。"]
    h(report,"4　采用门槛、方向预测与边界")
    tab(report,["池","三项 Best 下界均 >+1 pp","两项机制下界均 >0","R 来源技术验收","四臂技术验收","正式采用"],[[p,*[yes(decisions[p][key]) for key in ("performance_bounds","mechanism_bounds","R_technical","all_technical","adopt")]] for p in POOLS])
    report+=[f"1. 预先提出的弱预测一为 GSM8K 或 SVAMP 至少一池 R−Q Best 点差为正。两池分别为 {fmt(allc[POOLS[0],'R-Q']['estimate_pp'],True)} 与 {fmt(allc[POOLS[1],'R-Q']['estimate_pp'],True)} pp，符号{'符合' if pred1 else '未符合'}。",
        f"2. 弱预测二为 SVAMP 的 T−Z 点差为正；实测 {fmt(allc[POOLS[1],'T-Z']['estimate_pp'],True)} pp，符号{'符合' if pred2 else '未符合'}。",
        "","方向预测只要求点差符号。预锁采用要求同一池三项 Best 下界均大于 +1 pp、两项机制下界均大于 0 且相关技术验收通过。跨数据集主张还要求全部九项 Best 建立非劣。区间跨零的格子保留方向未决。非劣、方向、实用优势和方法采用分别判定。R/Q 的容量与优化不同于 MLP，单独的 R−Q 或 T−D 差异都不能证明同题语义的因果作用。单骨干结果仅覆盖本轮条件。"]
    h(report,"5　24 次拟合、开发集选点与计算成本")
    report+=["凸头栏为接受迭代 / 含线搜索的全训练调用次数，MLP 栏为选中轮 / 实际轮数。DEV 结果来自最终封存权重。MLP 的梯度只作记录。"]
    out=[]
    for r in fits:
        v=r["arm"] in ("Q","R");step=str(r["selected"])+"/"+str(r["objective_calls"] if v else r["trained_epochs"])
        out.append([r["domain"],r["seed"],r["arm"],step,r["stop_reason"],format(r["selected_objective"],".7f"),format(r["gradient_inf"],".3e"),
            fmt(100*r["dev_best"]),fmt(100*r["dev_full_pair"]),fmt(r["wall_s"]),yes(r["technical_pass"])])
    tab(report,["训练域","来源","臂","选择 / 调用或轮数","停止原因","训练目标","梯度 ∞ 范数","DEV Best %","DEV 全题 Pair %","秒","技术门槛"],out)
    tab(report,["训练域","臂","三来源训练总秒","单来源中位秒","MLP 三来源实际更新数"],[[d,a,fmt(sum(r["wall_s"] for r in fits if r["arm"]==a and r["domain"]==d)),fmt(statistics.median(r["wall_s"] for r in fits if r["arm"]==a and r["domain"]==d)),sum(r.get("updates",0) for r in fits if r["arm"]==a and r["domain"]==d) if a in ("MS","SetMLP") else "—"] for d in ("gsm8k","math") for a in ARMS])
    report+=["TRAIN_TRACE.csv 和每个 FITS 子目录记录初值、正则项、逐次目标/梯度、每个接受迭代或训练轮的 DEV 轨迹，以及终止依据和权重 SHA。两类优化器的更新次数和每步成本不同。本轮没有按 FLOP 匹配。"]
    h(report,"6　逐来源与题级分布")
    report+=["逐来源指标为百分数及逐项 95% 区间。三来源来自不同的冻结前端；全部保留。"]
    tab(report,["池","来源","臂","R9 Best","全题 strict Pair","混合 R9 strict Pair"],[[p,s,a,*[ci(abd[p,a,s,m]) for m in MET]] for p in POOLS for s in SRC for a in ARMS])
    tab(report,["池","机制臂","42 点估计 %","123 点估计 %","456 点估计 %","等权 % [逐项 95%]"],[[p,a,*[fmt(abd[p,a,s,"mixed_R9_pair"]["estimate_pp"]) for s in SRC],ci(abd[p,a,"mean","mixed_R9_pair"])] for p in POOLS for a in ("T","Z","D")])
    qrows=ix(rows("QUESTION_DISTRIBUTIONS"),("pool","contrast","source","metric"))
    tab(report,["池","比较","有效题","负 / 零 / 正题数","第25 / 50 / 75 百分位（pp）"],[[p,k,r["valid_questions"]," / ".join(r[t] for t in ("negative","zero","positive"))," / ".join(fmt(r[t],True) for t in ("p25","median","p75"))] for p in POOLS for k in (*PERF,*MECH) for r in [qrows[p,k,"mean","Best" if k in PERF else "mixed_R9_pair"]]])
    h(report,"7　固定正负对的三态变化与分层")
    report+=["下表为原题宏平均的转移占比（%），在混合 R9 组内对同一正负候选对比较，表示来源等权后的实际比例。其余三态及逐来源、微平均和原始计数均见 THREE_STATE_TRANSITIONS.csv。"]
    trans=ix(rows("THREE_STATE_TRANSITIONS"),("pool","source","comparator","comparator_state","R_true_state"))
    tab(report,["池","参照→R/T","错→对","对→错","对→对","错→错","任一端平分"],[[p,a+"→"+("T" if a in ("Z","D") else "R"),*[fmt(trans[p,"mean",a,i,j]["question_macro_pct"]) for i,j in (("loss","win"),("win","loss"),("win","win"),("loss","loss"))],fmt(sum(float(trans[p,"mean",a,i,j]["question_macro_pct"]) for i in ("loss","tie","win") for j in ("loss","tie","win") if i=="tie" or j=="tie"))] for p in POOLS for a in ("Q","MS","SetMLP","Z","D")])
    st=[r for r in rows("STRATA") if r["source"]=="mean" and r["contrast"] in MECH and r["stratum"]!="all"]
    si=ix(st,("pool","stratum","value","contrast"));order=list(dict.fromkeys((r["pool"],r["stratum"],r["value"]) for r in st))
    tab(report,["池","分层","取值","全部组 / 混合组 / 有效题","T−Z（pp）","T−D（pp）"],[[p,{"K":"组大小","answer_repeat":"有重复规范答案","correct_fraction":"组内正确比例"}[axis],v,r["groups"]+" / "+r["mixed_groups"]+" / "+r["valid_questions"],fmt(r["estimate_pp"],True),fmt(si[p,axis,v,"T-D"]["estimate_pp"],True)] for p,axis,v in order for r in [si[p,axis,v,"T-Z"]]])
    report+=["整组全对或全错缺少组内正负对，表中相应格为不可计算。分层只在分数封存后使用标签。小层的点估计仅作描述；原题可出现在多个层。STRATA.csv 同时保留性能比较分层及逐来源结果，QUESTION_RESULTS/ 保留逐题数值，QUESTION_DISTRIBUTIONS.csv 保留各辅助指标分布。"]
    h(report,"8　独立复算、资源与封存")
    report+=[f"独立进程核查 24 份选中权重与训练收据，重新构造 TRAIN 标准化、名单、全题范围、R9 和多数答案。原生核对 {replay['native_scopes']} 条评分流（含 R9 与全题），另加 {replay['additional_native_ZD_streams']} 条 Z/D，逐位差异 {replay['score_bit_mismatches']}。第二种 NumPy 实现显式枚举 K−2 个真实伴随位置，对全部固定正负对 T/Z/D 分差复算，最大绝对差 {replay['max_margin_error']:.3e}，严格符号差异 {replay['independent_margin_sign_discrepancies']} 次。FP64 和 FP32 核验分别采用绝对加相对容差 1e−10 和 2e−5。",
        "",f"独立重建了 {replay['all_absolute_intervals']} 项绝对成绩与逐项区间，以及 9+6 项差值和同时区间。各预设区间端点或点估计的最大差为 {replay['max_simultaneous_endpoint_or_point_error_pp']:.3e} pp，所有 bootstrap 抽样差值的最大差为 {replay['max_draw_error_pp']:.3e} pp，阈值判定逐项一致。复算结果见 AUDIT_*.csv 与 INDEPENDENT_REPLAY.json。"]
    tab(report,["计算阶段","墙钟秒","进程峰值 RSS（MiB）"],[[r["script"],fmt(r["wall_seconds"]),fmt(r["process_peak_rss_kib"]/1024)] for r in ledger["stages"]])
    report+=[f"资源限制为 0.5 CPU 核、2 GiB 容器内存、全项目新增产物上限 1 GiB，无 CPU 墙钟上限。G1/G2 数值阶段累计墙钟 {ledger['stage_wall_seconds']/60:.2f} 分钟，子进程峰值 RSS {ledger['peak_child_rss_kib']/1024:.1f} MiB；包含父级 G0 的项目文件在生成报告前为 {ledger['project_tree_bytes_before_report']/2**20:.2f} MiB。GPU 使用、骨干前向、新候选和前端拟合均为零。G0 自身另有独立资源账本。","",
        "核验链为 G0/SHA256SUMS.txt → RESUME_GATE.json → G1_CODE_LOCK.json / CODE_LOCK.json → FIT_SEAL.json → TARGET_SEAL.json → STATISTICS_SEAL.json → INDEPENDENT_REPLAY.json → COMPLETE.json。RAW/ 为原始评分，MARGINS/ 为正负对分差，BOOTSTRAP/ 为抽样重数与分布。所有选中权重、来源、初值、更新梯度、DEV 轨迹和运行日志已保留。复算命令见 REPRODUCE.md。"]
    tab(report,["核心文件","SHA-256"],[[v,sha(HERE/v)] for v in ("TASK_v51.md","PRELOCK.json","G1_CODE_LOCK.json","CODE_LOCK.json","FIT_SEAL.json","TARGET_SEAL.json","STATISTICS_SEAL.json","PRIMARY_SIM9.csv","MECH_SIM6.csv","INDEPENDENT_REPLAY.json","DECISIONS.json","RESOURCE_LEDGER.json")])
    txt("P4_SCCR_01_REPORT.md",report)
    ho=["# P4-SCCR-01 中文交接｜v51 正式实验完成","",f"更新于 {ended}。{ruling} 跨三基准实用主张{cross}。","",
        f"经科研负责人审查上游整题入池条件后，三个池及 118,250 组固定 R9 保持原样。G0 的 {gate['hashed_G0_files']} 个封存文件完成逐项核验。本轮完成 24 次尾部拟合、9 项 Best 和 6 项机制比较，以及独立重算。G0 收据、原候选、原前端与数据不变。","",
        f"凸头梯度达标 {ncv}/12，MLP 协议完成 {nnet}/12。Best 同时区间达到非劣 {ni}/9、达到 +1 pp 实用优势 {adv}/9；同题伴随优于对照的正向机制区间 {mechpos}/6。"]
    tab(ho,["正式池","R−Q Best（pp，同时 95%）","T−Z Pair（pp，同时 95%）","T−D Pair（pp，同时 95%）","采用"],[[p,ci(allc[p,"R-Q"],True,True),ci(allc[p,"T-Z"],True,True),ci(allc[p,"T-D"],True,True),yes(decisions[p]["adopt"])] for p in POOLS])
    ho+=["两项弱方向预测的点差符号分别"+("符合" if pred1 else "未符合")+"、"+("符合" if pred2 else "未符合")+"。单池正式采用另受完整性能、机制与优化技术门槛约束。","",
        f"独立复算逐位核查 72 条臂评分流与 18 条机制流，183 个绝对区间及全部 15 项同时区间。CPU 数值阶段 {ledger['stage_wall_seconds']/60:.2f} 分钟，峰值 RSS {ledger['peak_child_rss_kib']/1024:.1f} MiB，GPU 0。","",
        "AutoDL 正式目录为 "+str(HERE)+"。P4_SCCR_01_REPORT.md 给出方法、拟合、性能、机制、来源与分层；PRIMARY_SIM9.csv、MECH_SIM6.csv、DECISIONS.json 是快速审查入口。FITS/、RAW/、MARGINS/、BOOTSTRAP/、AUDIT_*.csv 和 SHA256SUMS.txt 用于追溯。父目录保存 G0 历史。完整性终点为本目录 COMPLETE.json，状态 SCCR_V51_G1_G2_COMPLETE_STOP。","",
        "正式工作在 G2 独立复算后停止。"]
    txt("HANDOVER.md",ho)
    print("FORMAL_REPORT_AND_HANDOVER",flush=True)
if __name__=="__main__":main()
