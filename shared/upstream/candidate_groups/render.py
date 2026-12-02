from shared import *
def md(names,rows):
    return "\n".join(["| "+" | ".join(names)+" |","| "+" | ".join("---" for _ in names)+" |"]+["| "+" | ".join(map(str,r))+" |" for r in rows])
def num(n):return f"{int(n):,}"
def counts(v):return "、".join(f"{k} 人 × {num(n)} 组" for k,n in sorted(v.items(),key=lambda z:int(z[0])))
def main():
    cfg=locked();gm=load(ROOT/"GROUP_MANIFEST.json");gi=gm["records"];don=load(ROOT/"DONOR_MANIFEST.json");ev=load(ROOT/"RETENTION_EVIDENCE.json")
    rep=load(ROOT/"G0_REPLAY.json");full=csvrows(ROOT/"FULL_TRAIN_OBJECTIVE.csv");units=csvrows(ROOT/"ALGEBRA_TESTS.csv");dups=csvrows(ROOT/"DUPLICATE_COVERAGE.csv")
    norm=csvrows(ROOT/"NORMALIZATION_PRECISION.csv");cc=load(ROOT/"TRAIN_COVERAGE.json");fore=load(ROOT/"RESOURCE_FORECAST.json");led=load(ROOT/"RESOURCE_LEDGER.json")
    strata=csvrows(ROOT/"RETENTION_STRATA.csv");per=ev["observed_retention"];fmt=csvrows(ROOT/"RETENTION_FORMAT.csv")
    delta=max(float(v["max_abs_error"]) for v in units if "MS" not in v["check"] and "SetMLP" not in v["check"])
    delta32=max(float(v["max_abs_error"]) for v in units if "MS" in v["check"] or "SetMLP" in v["check"])
    mismatch=sum(p["unresolved_final_questions"] for p in per)
    observed="；".join(f"{v['pool']} {num(v['matched_questions'])}/{num(v['raw_questions'])} 题进入最终池" for v in per)
    report=["# P4-SCCR-01｜G0 构组证据与资源验收",
      "**按科研负责人裁决，G0 完成即停。正式测试的 118,250 个 R9 组均可仅用题号、候选编号和冻结种子逐位置精确重放。上游 MATH 准备记录明确用正确性决定哪些整题能入池。两个事实分别限定组内可见性与结论的适用人群。**",
      "本次只使用历史候选、冻结的 [μ,S] 候选摘要及其元数据，完成资产、构组、数值和资源核查。优化步数、拟合的尾部、DEV/TEST 模型评分、GPU、LLM 前向、前端拟合和新增候选均为 0。后续方法是否通过、伴随候选是否带来增益均待定。",
      "## 一、原始生成、历史保留与固定 R9",
      "原始生成按每题 16 个候选留档。生成模型与提取模型是不同角色。GSM/SVAMP 的生成配置记为 Qwen2-1.5B，采样种子 42、温度 1、top-p 0.95、最多 512 个新 token；MATH 为 Qwen2-7B、相同种子与抽样参数、最多 1,024 个新 token。三池用于本研究的表示均来自 QM7 第 28 个 block（hook 27，final RMSNorm 前），修订 b101308fe89651ea5ce025f25317fea6fc07e96e，以及 Task25 Full MS LEARNED 冻结前端。",
      md(["基准","原始题／候选","最终题／候选","原题整体未入池","保留题内少于原始的候选总数","最终池内混合标签题"],[
          (v["pool"],num(v["raw_questions"])+" / "+num(v["raw_candidates"]),num(v["final_questions"])+" / "+num(v["final_candidates"]),
          num(v["removed_questions"]),num(v["matched_question_dropped_candidates"]),num(v["retained_mixed_questions"])) for v in per]),
      "通过原题文本 SHA、完整答复文本的多重集和固定题内顺序，将正式预处理文件接到 canonical 文件及 P08 行索引。相同文本保留原始重数。匹配未读取标签，构组及捐赠清单先封存。随后独立进程只为追溯既有保留结果、核对标签身份，检查已锁成员的归档标签；这些标签从未进入构组、捐赠、归一化或模型输入。"
        +f" 未能唯一连接到生成记录的最终题共 {mismatch} 道。重复文本仅部分保留时的生成序号歧义见 RETENTION_COUNTS.csv。",
      "**MATH 有原始准备收据。** 去除缺少 boxed 格式的 2,034 条测试候选后，500 道原题中，340 道有对有错，29 道全对、131 道全错。历史 mixed_filter 保留 340 道混合题和 4,174 个候选。文件、来源 SHA 与副本 SHA 均已核对。",
      "**GSM8K 需区分原始 500 题与后续扩充。** 初始准备收据记录 500 题、8,000 条候选，清理 165 条；此时 428 道混合题、4 道全对、68 道全错。保留 428 题、6,737 条候选。本轮另核对完整生成文件与最终 1,142 题的对应关系。首批收据仅直接证明其覆盖的 500 题使用了该历史筛选。",
      "**SVAMP 可追溯原始与保留成员。** 历史生成统计、原始 1,000 题与最终 883 题均在，已对齐成员与顺序。当前可定位的原始目录没有逐步准备收据。成员吻合或最终池全部混合，不能单独证明当时执行的确切代码路径。",
      "下表按已有最终成员回看原始生成标签，记录原题全对、全错或有对有错。原始标签先于格式清理，与 MATH 准备记录中的清理后计数口径不同。",
      md(["基准","原题层","原始全对","原始全错","原始混合"],[(pool,"最终保留" if kept else "最终未保留",*[num(sum(int(r["questions"]) for r in strata if r["pool"]==pool and r["retained_question"]==str(kept) and r["all_raw_label_status"]==t)) for t in ("all_correct","all_wrong","mixed")]) for pool in POOLS for kept in (True,False)]),
      "RETENTION_FORMAT.csv 另列原始答复中的字面格式（数值任务 ####，MATH 反斜线 boxed 后接左花括号）与历史成员身份。该描述不把格式与淘汰之间的关联追认为原实现规则。完整逐题证据见 RETENTION_BY_QUESTION.csv。正式测试基准维持原定义和原成绩。构组裁决所涉及的是 SCCR 结果日后可外推到何种候选集合。",
      "## 二、来源 SHA、成员重建与可见性",
      md(["父封存","逐文件验收数量","清单 SHA-256"],[(k,v["files"],v["index"]["sha256"]) for k,v in gm["parent_seals"].items()]),
      "七划分共 86,174 个候选。每个输入的 FP64 摘要、题号、候选编号、偏移及标签均与封存来源核对。每个 seed 的已训练前端和 MS 原始初始尾部收据在 FROZEN_FRONTS.json。实际使用资产的路径、大小与 SHA 在 ASSET_MANIFEST.csv 和 LINEAGE_SOURCES.csv。",
      "既有 DEV 和 TEST R9 按原题整数 ID、8 和种子 2024 生成随机数流，在每题本地候选编号中无放回抽取，每题 50 组。逐组复核源码算法、历史 JSON、P08 位置和重复抽样顺序。TRAIN 使用 v51 的 SHA256 排序，n<8 每题一个完整组，n≥8 每题八次；重复组保留。",
      md(["划分","题数","候选数","组数","K 分布","重复成员集合的额外组数"],[(k,num(v["questions"]),num(v["candidates"]),num(v["groups"]),counts(v["K"]),num(v["duplicated_groups_retained"])) for k,v in gi.items()]),
      f"独立进程按候选编号而非父打分数组重建 {num(rep['groups'])} 组，含 {num(rep['test_R9_groups'])} 个 TEST R9。原 R9 成员及位置全匹配。组内重复 ID、越界和跨题成员均为 0。组间重合与组内同文本的不同候选均原样保留。",
      md(["划分","含重复答复文本的题／组","含重复规范答案的题／组","无法解析的答案条数"],[(v["split"],num(v["tx_questions_with_repeat"])+" / "+num(v["tx_groups_with_repeat"]),num(v["ans_questions_with_repeat"])+" / "+num(v["ans_groups_with_repeat"]),num(v["unparsed_answers"])) for v in dups]),
      "规范答案来自候选答复或其历史生成提取字段；重复统计使用封存 answer_key，解析失败按题号、候选编号唯一编码。未用参考答案投票，也未评价多数答案。",
      "## 三、训练监督和捐赠者清单",
      md(["训练域","全部／有效原题","全部／混合组","有监督正负对出现次数","唯一正负对数"],[(k,num(v["all_questions"])+" / "+num(v["active_questions"]),num(v["all_groups"])+" / "+num(v["mixed_groups"]),num(v["pair_occurrences"]),num(v["distinct_ordered_candidate_pairs"])) for k,v in cc.items()]),
      "四臂与三个前端来源共用成员和监督权重。固定组后才读取 TRAIN 标签。仅混合组进入损失，组均值包括该组全部成员。数值核对每个有效原题的总权重相同。",
      md(["目标池","源域 TRAIN","已匹配／全部 R9","无合格捐赠者","不同捐赠原题"],[(r["pool"],r["source_domain"],num(r["covered"])+" / "+num(r["groups"]),r["missing"],num(r["distinct_donor_questions"])) for r in don["pools"]]),
      "捐赠的 K−2 条记录取自同一个训练题，训练题号与目标题号不同，完整题干 SHA 也不同。资格按 K−2、来源训练域及已存运行级生成配置核对，用预锁哈希选择题和候选，同组所有 pair、三个来源共用成员。每条候选缺少独立的生成配置 ID，已声明匹配限于运行级。SVAMP 借用 GSM 源域，领域差异仍存在。独立进程重建捐赠 ID。本轮未计算任何 T/Z/D 目标分差。",
      "## 四、数学验收与精度",
      f"测试合成张量与两个域三个来源的真实 TRAIN 同题候选，涵盖 K=1、2、3、5、8、16。核对矩阵对称、Frobenius 等距、K=1 定义、K=2 分差恒等、任意 K 的分差分解、A=0 回退、组内排列、直接与分块计算、FP32 MLP 屏蔽填充，以及凸目标的配对梯度。FP64 最大绝对差 {delta:.3g}，通过 1e−10 绝对加相对容差。FP32 MLP 最大绝对差 {delta32:.3g}，通过预锁 2e−5 绝对加相对容差。",
      f"每套 TRAIN 的 64 维归一化逐列复用相同规则。七划分 FP32 转换与历史 FDR MS 输入逐位相符；FP64 与 FP32 的最大实测绝对差为 {max(float(r['fp32_abs_max']) for r in norm):.6g}。这些比较没有验证实际训练或目标排名表现。",
      "R、Q、MS、SetMLP 的实际可训练参数数分别为 4,224、2,144、6,337、6,241。R、Q 从零向量计算；MS 复用历史初始 rho；SetMLP 按种子使用 PyTorch Linear 初始化。下表逐项实际计算完整 TRAIN 的目标及梯度，各次计算前后参数 SHA 完全一致。",
      md(["域","前端来源","臂","完整目标","梯度无穷范数","墙钟秒"],[(r["domain"],r["seed"],r["arm"],f"{float(r['objective']):.6f}",f"{float(r['gradient_inf']):.6g}",f"{float(r['wall_s']):.3f}") for r in full]),
      "凸头零点的损失为 log(2)，正则项为零；MLP 的 AdamW 衰减属于后续更新规则，本次没有优化器更新。G0 验证的是前向、目标和梯度，L-BFGS 能否在 200 次调用内收敛、MLP 是否达到合理 DEV 收敛仍待正式拟合。",
      "## 五、资源实测、预算和停止回执",
      f"AutoDL 为 0.5 核 CPU、2 GiB cgroup。G0 从启动至全部数值和独立组重放共 {led['numeric_wall_s']:.1f} 秒，阶段子进程峰值 RSS {led['peak_rss_kib']/1024:.1f} MiB。封存前数据 {led['bytes_before_report']/2**20:.2f} MiB。负责人已取消 CPU 墙钟硬上限；1 GiB 新产物和实例内存约束继续适用。",
      f"基于 24 次零更新实测、TRAIN 组的推理代理和合成原题重抽吞吐量，按凸头均用满 200 次调用、MLP 均用满 20 轮估算，后续计算约 {fore['modeled_total_s']/60:.1f} 分钟，加工程余量约 {fore['planning_estimate_with_margin_s']/60:.1f} 分钟。两数均为预算估计。包括原 R9、全题 Pair、机制对照、bootstrap 和另进程复算。预计新增产物上界按分项预算合计 {fore['conservative_output_bytes']/2**20:.1f} MiB；含其他进程及系统预留的保守内存预算为 {fore['conservative_nonfile_memory_bytes']/2**30:.2f} GiB。详见 RESOURCE_FORECAST.json。",
      md(["后续估算分项","秒（估计）"],[(k,f"{v:.2f}") for k,v in fore["stage_time_estimates_s"].items()]),
      "阶段状态为 G0_COMPLETE_HOLD_FOR_GROUP_REVIEW。FIT_SEAL、TARGET_SEAL、正式成绩和同时区间只在对应阶段执行后才成立。此次没有运行 G1/G2。交接、复算命令、锁定配置、各级机器收据及 SHA 清单均在同一目录。"]
    report="\n\n".join(report)+"\n"
    out("P4_SCCR_01_REPORT.md").write_text(report)
    hand=["# P4-SCCR-01 中文交接｜G0 完成后暂停",
      "**已按科研负责人裁决停在 G0。** 组内 R9 抽样逐位置复放通过；历史上游确有按整题对错构成决定是否入池的环节。拟合 0 个，正式测试评分 0 条，GPU 使用 0。",
      "## 负责人审阅所需的证据",observed+"。MATH 有直接的 mixed_filter 收据，清理后 29 道全对与 131 道全错题被剔除。GSM 的历史规则收据直接覆盖初始 500 题。SVAMP 目前能直接证明原始与最终成员对应关系，逐步过滤实现缺少独立历史回执。",
      f"三池共 118,250 个 R9 的成员与顺序已分别重放。训练组、DEV 与捐赠清单均已封存，与同以上游筛选分开记录。数学及资源验收完成，24 次全训练目标/梯度测量均为零优化步。G0 数值墙钟 {led['numeric_wall_s']:.1f} 秒，峰值 RSS {led['peak_rss_kib']/1024:.1f} MiB。",
      "## 已封存",str(ROOT)+"。P4_SCCR_01_REPORT.md 含分层证据、24 项实测、三池构组复核与资源预估。RETENTION_EVIDENCE.json、RETENTION_BY_QUESTION.csv、GROUP_MANIFEST.json、DONOR_MANIFEST.json、G0_REPLAY.json 和 COMPLETE.json 提供审阅入口。上一阶段 P4-FDR-01 已封存，未达到其预设方法采用门槛。",
      "## 决策状态","等待负责人审阅整题入池限制以及各池证据强弱。G0 本身没有方法性能或机制效应成绩。"]
    out("HANDOVER.md").write_text("\n\n".join(hand)+"\n")
if __name__=="__main__":main()
