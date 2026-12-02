"""Chinese markdown for the paper table, scoped contrasts and reproducibility ledger."""
from pathlib import Path

from preflight import MODELS, POOLS, ROOT, SEEDS, read, sha
from measures import METRICS, NAMES
from references import METHODS

DISPLAY = {"QM7":"Qwen2.5-Math-7B","LM3":"FineMath-Llama-3B","QM1.5":"Qwen2.5-Math-1.5B"}
MSHORT = ("Best","strict Pair-Macro","AUROC")


def table(out, labels, rows):
    out.extend(["","| " + " | ".join(labels) + " |","| " + " | ".join(["---"]*len(labels)) + " |"])
    out.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    out.append("")


def triple(record):
    return " / ".join(f"{record[k.replace('_pct','_delta_pp')]:+.3f}" for k in METRICS)


def write_report(gate, heads, seeds, means, comp, l21, wins, joint, streams, csvs):
    ledger = read(ROOT/"STATISTICS_AUDIT.json")
    batching = read(ROOT/"SCORE_BATCH_AUDIT.json")["records"]
    runtime = read(ROOT/"RUNTIME_LOCK.json")
    per = {(r["model"],r["pool"],r["method"]):r for r in comp+l21}
    victory = {(r["comparator"],r["metric"]):r for r in wins}
    hlookup = {(r["model"],r["domain"],r["seed"]):r for r in heads}
    maxdiff = max(r["checks"]["64"]["max_abs"] for r in batching)
    changed = sum(r["checks"]["64"]["changed_values"] for r in batching)
    nscore = sum(r["candidate_rows"] for r in streams)
    lines = ["# SWIFT-L28（Full）外部基线｜Table 3 数据包","",
             f"3 个数学骨干的 9 个设定均已验收。18 个读出头独立训练并按 DEV 选点，27 条逐候选评分流共 {nscore:,} 个分数。"
             "本轮只读取既有 block-28 响应状态，使用全部有效响应 token，骨干前向次数为 0。",
             "",
             "## 1. 实现、参数与评价口径","",
             "历史实现来自 WO-03/WO-06 的 `vfrm/heads.py` 中的 `SWIFTL21Head`。"
             "对第 $t$ 个有效响应状态 $h_t$，两个带偏置的仿射映射分别输出 reward 和 gate 的输入。"
             "布尔掩码 $m_t$ 取 1 时计入该位置，右侧填充取 0。",
             "",
             r"$$r_t=w_r^\top h_t+b_r,\qquad g_t=\sigma(w_g^\top h_t+b_g),\qquad s=\frac{\sum_t m_tg_tr_t}{\max(10^{-6},\sum_t m_tg_t)}.$$",
             "",
             "读出头共有 $2d+2$ 个可训练参数。下表的层编号从 1 开始，hook 索引从 0 开始。三个骨干均取末块输出、final norm 之前的状态。"]
    table(lines,["简称","骨干","块 / hook","隐藏维度 $d$","每头参数量","冻结模型 revision"],
          [(m,DISPLAY[m],"28 / 27",d,f"{2*d+2:,}","`"+gate["models"][m]["revision"]+"`") for m,d in MODELS.items()])
    lines.extend(["**训练及选点。** 复用历史 `train.py` 与 `train_7b.py` 的训练循环、AdamW、初始化、配对及 DEV 选点。"
                  "每一步取 32 个正负候选对，先排列正例再排列负例。目标为 "
                  r"$\operatorname{mean}\,\operatorname{softplus}[-(s_+-s_-)]$。学习率 0.001，权重衰减 0.0001，"
                  r"AdamW 的 $(\beta_1,\beta_2)=(0.9,0.999)$、$\epsilon=10^{-8}$，全局梯度范数裁剪 1.0。"
                  "每个训练域保留 42、123、456 三种子。最多 5 轮，连续 2 轮无严格提高即早停。"
                  "DEV 每批 64 个候选，以混合标签原题上的 strict Pair-Macro 选轮，精确并列取最早轮次。","",
                  "原题内正负组合上限为 256。超限时使用历史题键及种子的 SHA-256 从固定组合中采样。"
                  "每轮以 `seed + epoch × 1,000,003` 打乱配对。每个种子均核对了训练与 DEV 的配对统计并保存实际配对序列哈希。"
                  "全部 18 个 DEV 选点先封存，之后才评分目标池。","",
                  "训练和目标评分沿用原生 FP32 读出。磁盘 FP16 缓存可装入显存时按需索引并转 FP32。"
                  "每份缓存均用原生拼批函数在长短响应、重复行及固定抽样上核对填充张量与布尔掩码，要求位级一致。"
                  f"运行设备为 {runtime['gpu']}，PyTorch {runtime['torch']}。",
                  ""])
    table(lines,["训练域","TRAIN 候选","TRAIN 配对 / 种子","DEV 候选","DEV 配对 / 种子","目标池"],
          [(ds.upper(),f"{gate['specs']['QM7/'+ds+'_train']['candidates']:,}",
            f"{gate['pairs']['QM7/'+ds+'_train']['42']['pairs']:,}",f"{gate['specs']['QM7/'+ds+'_val']['candidates']:,}",
            f"{gate['pairs']['QM7/'+ds+'_val']['42']['pairs']:,}",
            "GSM8K_FIXED、SVAMP_OOD" if ds=="gsm8k" else "MATH_FIXED") for ds in ("gsm8k","math")])
    lines.extend(["**评分批次的历史可追溯性。** 7B 的原生评分入口 `17_score_7b.py` 明定默认每批 32 个候选，本轮三个骨干均用 32。"
                  "1.5B 原评分函数和原始分数已核验，历史 WO-04 的同名启动脚本后来由 WO-04A 替换，历史收据未单列该次调用的推理批量。"
                  f"在 1.5B 的三个目标池与三个种子上，逐池取固定行 0–95，原生拼批 32 的 {sum(r['rows'] for r in batching)} 个复核分数与正式评分逐位相同。"
                  f"改为 64 个候选拼批时，{changed} 个值有浮点差异，最大绝对差为 {maxdiff:.3e}。该复核只读已选权重。","",
                  "**评价。** 三池共 118,250 个固定 R9 组，逐组核对题 ID、候选 ID 与顺序。"
                  "Best 先在组内找最高分，精确并列时对并列者的标签取均值，再平均 50 个组和各原题。"
                  "strict Pair-Macro 只在同题正负候选均存在时计入该题，正例严格高于负例计 1，同分计 0。"
                  "AUROC 在各池候选上计算，正负同分取 0.5。三个种子分别算指标后等权平均。","",
                  "历史 SWIFT 目标评测器的 Pair 分支对同分给 0.5，历史训练选点使用严格计分。"
                  f"本表按任务书采用 strict Pair-Macro。27 条新流共检测到 {ledger['opposite_label_tied_pairs_across_formal_streams']:,} 个同题异标签同分对"
                  "（跨骨干、种子累计）。逐流对照原评测函数计算 Best、AUROC，并用题内同分率换算复核两种 Pair 定义。"])
    table(lines,["目标池","原题","可算 Pair 的原题","候选","R9 组","每组有效候选"],
          [(r["pool"],f"{r['questions']:,}",f"{r['mixed_questions']:,}",f"{r['candidates']:,}",f"{r['r9_groups']:,}",
            "4–8" if r["pool"]=="MATH_FIXED" else "8") for r in means if r["model"]=="QM7"])
    lines.extend(["## 2. Table 3 主表","",
                  "SWIFT-L28（Full），三种子等权均值，单位为 %。GSM8K 与 SVAMP 列用 Best@8，MATH 列用 Best@≤8。"
                  "SVAMP 全部复用 GSM8K 训练头。"])
    table(lines,["数学骨干","目标池","Best@8 / ≤8","strict Pair-Macro","AUROC"],
          [(r["model"],r["pool"],*[f"{r[k]:.3f}" for k in METRICS]) for r in means])
    lines.extend(["### 附表 A　逐种子结果","",
                  "每行对应一条独立的逐候选评分流。DEV 列为该种子在选中轮次的训练域 strict Pair-Macro（%）。"])
    table(lines,["骨干","目标池","种子","选中轮","DEV Pair","Best@8 / ≤8","strict Pair-Macro","AUROC"],
          [(r["model"],r["pool"],r["seed"],r["selected_epoch"],f"{100*hlookup[r['model'],r['train_domain'],r['seed']]['dev_pair']:.3f}",
            *[f"{r[k]:.3f}" for k in METRICS]) for r in seeds])
    lines.extend(["## 3. 描述性胜负核对","",
                  "每格依次给出 **Best / strict Pair-Macro / AUROC** 的差值，单位为百分点。正值表示 SWIFT-L28 较高。"
                  "所有差值与胜场均从未舍入的三种子均值计算。Full-LME 同样读取 Full，C1-H 与 C1-T 分别读取约 25% 的 Head 或 Tail 位置。"])
    table(lines,["骨干","目标池","L28 − Full-LME","L28 − C1-H","L28 − C1-T"],
          [(r["model"],r["pool"],*[triple(per[r["model"],r["pool"],m]) for m in METHODS]) for r in means])
    def count_line(m):
        tally=[victory[m,k] for k in METRICS]
        return "、".join(f"{key} {r['wins']} 胜 {r['ties']} 平 {r['losses']} 负" for key,r in zip(MSHORT,tally,strict=True))
    lines.append("**9 个设定的胜场。**")
    lines.append("")
    lines.extend([f"- 对 {m}，{count_line(m)}。" for m in METHODS])
    lines.extend(["", "同时高于上述三个对照的设定数（分母均为 9）为 " +
                  "、".join(f"{key} {joint[k]['strict_first']}" for k,key in zip(METRICS,MSHORT,strict=True))+
                  "。以上均为点估计计数。","",
                  "**层位对照。** 两个 Qwen 骨干的 L21 和 L28 均使用 Full、相同训练域、三个相同种子和同一 R9。"
                  "下表同时列出历史 L21 的绝对百分数和 L28 − L21 的百分点。"])
    table(lines,["骨干","目标池","L21 Best","L21 Pair","L21 AUROC","Δ Best","Δ Pair","Δ AUROC"],
          [(r["model"],r["pool"],*[f"{r['comparator_'+k]:.3f}" for k in METRICS],
            *[f"{r[k.replace('_pct','_delta_pp')]:+.3f}" for k in METRICS]) for r in l21])
    lines.extend([f"六个同骨干层位对照中，{count_line('SWIFT-L21')}。LM3 只进入 L28 主表。"
                  "这些结果限于历史固定池；层位的胜负以这六个已配对的设定为范围。","",
                  "## 4. 封存、校验与中文交接","",
                  f"交付目录为 `{ROOT}`。18 个选中权重在 `checkpoints/<骨干>/<训练域>/seed_<种子>.pt`，"
                  "27 条原始评分在 `scores/<骨干>/<目标池简称>/seed_<种子>.jsonl`，旁侧收据记录输入、候选顺序及权重 SHA-256。"
                  "每次拟合的逐轮日志与最佳轮结果保留在 `native_runs/`；相同拟合的断点快照单独留在服务器。","",
                  "已从旧流重算 Full-LME、C1-H、C1-T 共 81 个种子单元，并从历史 L21 原始流重算 18 个种子单元。"
                  "这 33 个三种子均值的三项指标均与历史封存表核对。"
                  "`REFERENCE_AUDIT.json` 记录旧文件绝对路径与 SHA-256。新实验的完整清单为 `SHA256SUMS.txt`。","",
                  "### 核心文件 SHA-256",""])
    core = ["PREFLIGHT.json","PROTOCOL.json","RUNTIME_LOCK.json","TRAINING_LOCK.json","SCORE_BATCH_LOCK.json",
            "SCORE_BATCH_AUDIT.json","REFERENCE_AUDIT.json","STATISTICS_AUDIT.json",*csvs]
    table(lines,["核心文件","SHA-256"],[(f"`{p}`",f"`{sha(ROOT/p)}`") for p in core])
    lines.append("**18 个 DEV 选中 checkpoint。**")
    table(lines,["骨干","训练域","种子","选中轮 / 已训轮数","SHA-256"],
          [(r["model"],r["domain"],r["seed"],f"{r['epoch']} / {r['epochs_trained']}","`"+r["sha256"]+"`") for r in heads])
    lines.append("**27 条原始评分流。**")
    table(lines,["骨干","目标池","种子","候选数","JSONL 的 SHA-256"],
          [(r["model"],r["pool"],r["seed"],f"{r['candidate_rows']:,}","`"+r["sha256"]+"`") for r in streams])
    lines.extend(["### 交接记录","",
                  "论文 Table 3 可直接抄录第 2 节九行，各种子的结果保留在附表 A。第 3 节保留所有正负差值，"
                  "并给出外部基线相对三个指定对照的逐指标胜、平、负场数。此次历史表核验补齐了 LM3 的末层 SWIFT 格。"
                  "历史 L21 的六项设定保留原件供层位对照。","",
                  "`TAI_SWIFT_L28_ARTIFACTS.zip` 包含选中权重、全部原始分数及其收据、汇总 CSV、逐轮日志、代码与本报告。"
                  "在解压目录中运行下列命令即可逐文件核验。报告自身、校验清单及 ZIP 的 SHA-256 分别记入服务器的 `COMPLETE.json`。","",
                  "```bash","sha256sum -c SHA256SUMS.txt","```",""])
    (ROOT/"TAI_SWIFT_L28_PACK.md").write_text("\n".join(lines),encoding="utf-8")
