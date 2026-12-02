from common import *
import platform,zipfile
from itertools import chain
def md(name,txt):path(name).write_text(txt.rstrip()+'\n')
def fmt(x,d=3):return '—' if x is None or x=='' else f'{float(x):.{d}f}'
def sign(x):return f'{float(x):+.3f}'
def mtable(header,rows):
    return '\n'.join(['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |',*['| '+' | '.join(map(str,r))+' |' for r in rows]])
def asmean(rows,k):return float(np.mean([float(r[k]) for r in rows]))
def main():
    setup();ind=js(ROOT/'INDEPENDENT.json');check(ind['status']=='PASS','independent audit');a=assets();g0=js(ROOT/'G0_GATE.json');maths=js(ROOT/'G0_MATH.json');fits=js(ROOT/'ALL_FITS.json');ev=js(ROOT/'G2_RESULTS.json');raw=js(ROOT/'PREDICTIONS_SEALED.json')
    met=readrows(ROOT/'ABSOLUTE_METRICS.csv');ab=readrows(ROOT/'BUDGET_ABSOLUTES.csv');ef=readrows(ROOT/'AUX_BUDGET_EFFECTS.csv');pr=readrows(ROOT/'PRIMARY_SIM6.csv');tr=readrows(ROOT/'R9_TRANSITIONS.csv');ma=readrows(ROOT/'R9_MARGIN_STRATA.csv');variance=readrows(ROOT/'MC_VARIANCE.csv');old=readrows(ROOT/'DONOR_BUDGET.csv');rank=readrows(ROOT/'DONOR_RANK_WEIGHTS.csv')
    for pool in POOLS:
        a0=readz(a['splits'][pool]['binding']['path'],'labels');pack(f'REVIEW_INPUT/{pool}.npz',labels=a0['labels'])
    ft=fits['selected'];armnames={'P':'P · 普通正负对','T':'T · 最高负例','L':'L · 多正例列表','MC':'MC · 32 组抽样','FSA':'FSA · 精确期望','Majority':'多数答案'}
    def find_abs(p,form,k,scope,arm):return next(r for r in ab if (r['pool'],r['form'],r['k'],r['scope'],r['arm'],r['source'])==(p,form,k,scope,arm,'equal'))
    def effect(p,form,k,scope='all'):return next(r for r in ef if (r['pool'],r['form'],r['k'],r['scope'],r['contrast'],r['field'])==(p,form,k,scope,'FSA-P','Best'))
    def rowpr(r):return [r['pool'],r['contrast'].replace('Majority','多数答案'),r['q'],sign(r['delta_pp']),f"[{sign(r['lo_pp'])}, {sign(r['hi_pp'])}]"]
    primary=mtable(['正式基准','Best@8 比较','原题数','差值（pp）','同时 95% 区间（pp）'],[rowpr(r) for r in pr])
    abstable=[]
    for p in POOLS:
        for arm in (*ARMS,'Majority'):
            row=next(r for r in met if r['pool']==p and r['arm']==arm and r['source']==('shared' if arm=='Majority' else 'equal'));abstable.append([p,armnames[arm],fmt(row['Best']),fmt(row['Pair_Macro']),fmt(row['AUROC'])])
    source=[]
    for s in SEEDS:
        for arm in ARMS:
            v=next(r for r in ft if r['source']==s and r['arm']==arm);g,b=[next(r for r in met if r['pool']==p and r['source']==str(s) and r['arm']==arm) for p in POOLS]
            source.append([s,arm,v['selected_epoch'],fmt(100*v['dev_best']),*[fmt(r[k]) for r in (g,b) for k in ('Best','Pair_Macro','AUROC')]])
    def vec_section(scope):
        t=[]
        for p in POOLS:
            for form in ('A','B'):
                for k in (('1','2','4','8','All') if scope=='all' else ('1','2','4','8','16')):
                    r=find_abs(p,form,k,scope,'FSA');v=effect(p,form,k,scope);z=find_abs(p,form,k,scope,'P');m=find_abs(p,form,k,scope,'Majority') if form=='A' else {}
                    t.append([p.replace('_FIXED','').replace('_OOD',''),form,k,fmt(z['Best']),fmt(r['Best']),fmt(m.get('Best')),fmt(r['Oracle']),fmt(r['Loss']),f"{sign(v['delta_pp'])} [{sign(v['lo_pp'])}, {sign(v['hi_pp'])}]"])
        return mtable(['基准','口径','K','P Best %','FSA Best %','多数 Best %','Oracle %','FSA 选择损失 pp','FSA−P pp [逐项 95%]'],t)
    mix=[];shifts=[];heat=[]
    for pool in POOLS:
        for form in ('A','B'):
            r=find_abs(pool,form,'8','all','FSA');q=find_abs(pool,form,'8','all','P');mix.append([pool,form,*[fmt(r[k]) for k in ('AllCorrect','AllWrong','Mixed','BestMixed')],fmt(q['BestMixed']),r['mixed_q']])
        for f,t in [('wrong','correct'),('correct','wrong'),('wrong','wrong'),('correct','correct')]:
            rows=[r for r in tr if r['pool']==pool and r['P_state']==f and r['FSA_state']==t];shifts.append([pool,f+' → '+t,fmt(asmean(rows,'macro_pct'))])
        rows=[r for r in readrows(ROOT/'RANK_WEIGHTS.csv') if r['pool']==pool and r['positive_rank']=='1' and r['negative_rank']=='1'];heat.append([pool,fmt(100*asmean(rows,'mean_weight')),fmt(asmean(rows,'mean_HHI'))])
    donor=[]
    for sp in SPLITS[:2]:
        for k in ('1','2','4','8','All','16'):
            scope='n16' if k=='16' else 'all';r=[v for v in old if v['split']==sp and v['k']==k and v['scope']==scope]
            w=[v for v in rank if v['split']==sp and v['k']==k and v['positive_rank']=='1' and v['negative_rank']=='1']
            donor.append([sp.replace('gsm8k_','GSM '),k,r[0]['q'],fmt(100*asmean(r,'Best')),fmt(100*asmean(r,'Oracle')),fmt(100*asmean(r,'Loss')),fmt(100*asmean(w,'mean_weight')) if w else '—',fmt(asmean(w,'mean_HHI')) if w else '—'])
    variance_row=[[r['source'],r['checkpoint_arm'],fmt(r['exact_loss'],6),fmt(r['single_draw_variance'],6),fmt(r['expected_variance_mean32'],6),fmt(r['realized_rmse'],6)] for r in variance]
    resources=dict(cpu_quota=g0['cpu'],memory_limit_GiB=g0['ram_bytes']/2**30,free_at_G0_GiB=g0['free_bytes']/2**30,device='CPU',torch=torch.__version__,numpy=np.__version__,python=platform.python_version(),cpu_model=next((r.split(':',1)[1].strip() for r in Path('/proc/cpuinfo').read_text().splitlines() if r.startswith('model name')),'unknown'),workers=3,threads_each=1,flat_parameters=6337,train_updates_each=4260,epochs_per_fit=20,train_workers_wall_seconds=fits['elapsed'],predict_seconds=raw['elapsed'],evaluate_seconds=ev['elapsed_s'],independent_seconds=ind['elapsed_s'],G0_real_seconds=g0['elapsed_s'],worker_peak_rss_MiB=[js(ROOT/f'TRAIN_SOURCE/{s}.json')['peak_rss_kib']/1024 for s in SEEDS],G0_rss_MiB=g0['peak_rss_kib']/1024,eval_rss_MiB=ev['peak_rss_kib']/1024,independent_rss_MiB=ind['peak_rss_kib']/1024,arm_train_loop_wall_seconds_mean={arm:asmean([r for r in ft if r['arm']==arm],'training_cpu_wall_s') for arm in ARMS},cpu_wall_budget_preflight_s=[g0['estimated_training_wall_range_s'],g0['estimated_eval_and_recompute_wall_range_s']],disk_projection_MiB=g0['estimated_increment_disk_MiB'],stage_times={'asset_validation':a['end'],'g0_pass':g0['end'],'training_start':fits['start'],'training_end':fits['end'],'predictions_sealed':raw['end'],'evaluation_done':ev['end'],'independent_pass':ind['end']},elapsed_unit='per-stage wall seconds, not billed core-hours')
    save('RESOURCE_LEDGER.json',resources);torchv=resources['torch'];primsha=sha(ROOT/'PRIMARY_SIM6.csv');ish=sha(ROOT/'INDEPENDENT.json')
    rep=['# P4-FSA-01 v62 正式实验报告','2026-11-30（台北） · 冻结 Qwen2.5-Math-7B 表示 · GSM8K_FIXED 与 SVAMP_OOD',
    '## 1. 裁决','**FSA 通过预锁的相对普通 Pair 采用门槛。** SVAMP_OOD 的官方 Best@8 从 71.265% 升到 73.425%，提高 2.160 pp，同时区间下界 +1.433 pp 高于 +1 pp。GSM8K_FIXED 从 76.183% 到 76.282%，点差 +0.099 pp，下界 −0.341 pp 高于 −1 pp。GSM8K 的区间跨零，支持预定非劣判断，增益方向仍不确定。',
    'SVAMP 上，FSA 对 T 和 L 的同时区间均全正，两项下界分别为 +0.392 和 +0.356 pp，都通过 −1 pp 保持门槛，均未达到 +1 pp 的实用优势门槛。FSA 与同一目标的抽样版 MC 相差 +0.064 pp，区间跨零。多数答案得 75.271%，FSA 的点估计低 1.846 pp，对多数答案的预设非劣门槛未通过。结果支持把训练损失对齐八选一作为本设定下相对于 P 的改进；精确求和的独有性能优势与跨方法最优性均未建立。',
    primary,'pp 表示百分点。每个基准内按原题做 10,000 次配对 bootstrap，保留题内 50 个组、全部训练臂及三个来源的相关结构，六项使用双侧 Bonferroni 同时区间。GSM8K 与 SVAMP 的抽样种子分别为 102025、202025。裁决使用未舍入数值。关于 SVAMP 上 FSA−P 点差为正的预锁弱预测与结果一致；其余方向事先未指定。',
    '## 2. 数据、模型和训练','Qwen/Qwen2.5-Math-7B，版本 `b101308fe89651ea5ce025f25317fea6fc07e96e`。提取层为第 28 个 block（hook 27，隐藏维度 3584）。分别固定 Task25 Full-MS 的三个训练来源；42 沿用 Task24 选中第 3 轮，123、456 各用第 1 轮。每个来源对应同一真实 epoch 0 的尾部初始化。每个候选输入为有效位置上的 32 维均值与 32 维总体标准差。新训练直接使用无 epsilon 的标准差，只在 TRAIN 候选上以 FP64 计算列均值与总体标准差，对小于 1e−6 的标准差用 1 作分母，随后转 FP32。',
    mtable(['数据划分','原题','候选','固定 R9 组','每题候选数区间','恰有 16 个候选的题'],[[sp,r['questions'],r['candidates'],r.get('r9_groups','—'),f"{r['min_n']}–{r['max_n']}",r['count_n16']] for sp,r in a['splits'].items()]),
    'TRAIN 全部 1,701 题为正负混合，含 78,404 个同题正负对。各臂使用相同的 64→96→ReLU→1 尾部，共 6,337 个可训练参数。P 优化均匀正负对 softplus，T 让每个正确候选与全题最高分错误候选比较，L 优化混合组多正例列表损失。MC 与 FSA 均优化混合组内最高分错误与最高分正确候选的 softplus 分差，K=min(8,n)。MC 和 L 共享每题每轮 32 个封存的无放回混合子集抽样，跨抽样允许同组重复。FSA 按当前分数重排两类候选，以组合计数精确求期望。排序平分用候选 ID 稳定确定训练次梯度。推断阶段所有学习臂都只对单候选产生一个标量。',
    '每来源 20 个固定题序，各臂逐位共用；每批 8 题，末批 5 题仍除以 8。每次更新内所有真实候选各前向一次。AdamW 学习率 0.001、权重衰减 0.0001、β=(0.9,0.999)、ε=1e−8、梯度裁剪 1。五臂 × 三来源共 15 次拟合，各 20 轮、4,260 次更新。按 DEV 原固定 R9 Best 的最早最高轮选点。全部权重和评价代码先封存，再产生 30 条正式逐候选分数流和两份多数答案选择记录，随后进行标签统计。',
    '## 3. 绝对成绩和逐来源成绩','官方 R9 最高分并列按其中正确比例计分，每题 50 组取均值，然后对原题及三个固定来源等权。strict Pair-Macro 先求同题正负对的严格胜率，平分记 0；AUROC 在候选层计分，平分记半胜。多数答案只产生组内选择，Pair-Macro 和 AUROC 不适用。',
    mtable(['正式基准','训练臂或参照','Best@8 %','strict Pair-Macro %','AUROC %'],abstable),
    'GSM8K 上 T 的 Best@8 最高；FSA 相对 P 的 strict Pair-Macro 从 87.021% 到 86.951%。SVAMP 上 FSA 相对 P 的 strict Pair-Macro 从 77.741% 到 79.041%。这些辅助指标的变化按原定义分别解读。',
    mtable(['来源','臂','选中轮','DEV Best %','GSM Best %','GSM Pair %','GSM AUC %','SVAMP Best %','SVAMP Pair %','SVAMP AUC %'],source),
    '## 4. 候选预算、覆盖与选择损失','A 使用原固定 R9 随机槽位的嵌套前 1、2、4、8 个成员。已逐组复现原抽取顺序和多数投票并列裁决。B 使用全部均匀无放回 K 子集的精确期望，最高分并列块按抽中的正确成员比例计。多数答案仅参加共同成员的 A 口径。All 取每题全部有效候选。Oracle 是组内至少有一个正确候选的概率，Oracle−Best 是有正确候选却未选中的损失。本节区间均为逐项 95%，未作跨 K 校正。',
    vec_section('all'),
    '在 SVAMP 上，固定前缀的 FSA−P 随本次预算增加。'+ '、'.join(f"K={k} 时为 {sign(effect(POOLS[1],'A',k)['delta_pp'])} pp" for k in ('2','4','8','All'))+f"。精确子集口径的 K=8 差值为 {sign(effect(POOLS[1],'B','8')['delta_pp'])} pp。GSM8K 的差值随预算在零附近变化。两域的 K=1 均逐题通过所有评分臂与多数选择一致、选择损失为零的检验。",
    '### 恰有 16 个候选的题','GSM8K 有 916 题、14,656 个候选，SVAMP 有 744 题、11,904 个候选。下表每个预算均使用同一批题。此子集的 16 与 All 逐题相同，两域均无超过 16 个候选的题。',
    vec_section('n16'),
    '完整的 P/T/L/MC/FSA/多数绝对曲线、Oracle 及损失见 `BUDGET_ABSOLUTES.csv`。全部同口径对照、原题覆盖和逐项区间见 `AUX_BUDGET_EFFECTS.csv`。随包附全题曲线、16 候选题曲线及名次权重热图。',
    '## 5. 哪些组贡献了选择变化','下表在固定预算 K=8 下拆分全对、全错和混合组。条件 Best 先在每题有支持的混合组内求均值，再对这些题等权；纯错误组本身没有可选的正确答案。',
    mtable(['正式基准','口径','全对组 %','全错组 %','混合组 %','混合组 FSA Best %','混合组 P Best %','支持混合统计的题'],mix),
    '官方八候选组的 P → FSA 转移按原题及来源等权。原始逐题数组和完整九格表另列，保留正确、错误与并列产生的分数性得分。',
    mtable(['正式基准','P → FSA','组占比 %'],shifts),
    '组合权重对同一题的两类名次由标签数、K 和相对名次决定，高分候选身份随当前打分而变。下表是每题混合子集条件分布的第一正、第一负组合的平均权重，以及所有名次组合权重平方和 HHI。',
    mtable(['正式基准','正 1 × 负 1 权重 %','平均 HHI'],heat),
    '每组正确候选数 0–8 的 Best、混合组类最大负分减正分的均值和中位数、softplus 损失均在 `R9_MARGIN_STRATA.csv` 中保留，均为权重封存后的描述。不同模型的绝对 logit 尺度随拟合而变。',
    '### 精确期望与同目标抽样','以下数据在各自选中权重、相同 TRAIN 题和相同候选分数上计算。单抽方差来自精确名次分布；32 抽均值方差为其 1/32。实现的 32 抽均值使用第 20 轮封存的抽样计划，RMSE 对 1,701 题汇总。精确求和的子集抽样方差为零。FSA 和 MC 的最终正式成绩差仍有统计不确定性。',
    mtable(['来源','固定头','精确损失','单抽方差','32 抽均值方差','32 抽实现 RMSE'],variance_row),
    '## 6. G0 数学验收与冻结评分诊断',
    f"枚举 n≤12 的 {maths['n_p_k']} 个 (n, 正例数, K) 设定，检查 {maths['uniform_bijections']} 个混合子集编号空间的双射，完成 {maths['gradient_checks']} 次直接枚举与解析计算图梯度对照。覆盖纯标签、部分或全部同分、重复文本的独立候选 ID、排列、K=2 与 K=n 极限、错误界和精确 Best。最大 FP64 梯度差 {maths['max_abs_error']['grad64']:.3g}，FP32 梯度差 {maths['max_abs_error']['grad32']:.3g}，均通过 1e−10、2e−5 的预锁容差。真实 TRAIN 八题小批对三来源和五个臂均验证了有限梯度且参数哈希不变。",
    '既有 Full-MS 的 DEV 直接读取封存分数，同时以旧评分头回放校对，最大 logit 绝对误差 7.63×10⁻⁶。TRAIN 由相同冻结摘要与原评分头复放。此处原头沿用 sqrt(S²+1e−6)，新训练各臂均用任务书规定的 S。下表为冻结评分器的三个来源等权精确期望；GSM TRAIN 中固定 K=8 时仅纳入候选数达到 8 的题。',
    mtable(['划分','K','题数','Best %','Oracle %','损失 pp','正 1 × 负 1 权重 %','平均 HHI'],donor),
    '错误最高分的全局名次及类内名次、所有组与混合组错误质量分别记录在 `DONOR_WRONG_RANK.csv`；混合组错胜的无条件概率逐题汇总等于选择损失。各 K 的权重矩阵、HHI、有效对数和首对权重见 `DONOR_RANK_WEIGHTS.csv`。',
    '## 7. 独立复算、资源和封存',
    f"独立进程从封存输入重算 TRAIN 定标、逐候选分数、R9 及全部预算的题级向量，重新从候选 answer_key 复原多数答案。30 条正式分数流逐位相同，全部 300 次 DEV 选轮记录通过核验。两个基准共 402 个题级数组，最大绝对误差 1.12×10⁻¹⁶；六项同时区间端点完全一致，1,350 项辅助区间的最大端点误差 3.56×10⁻¹⁵ pp。每个基准的 10,000 行原题抽样索引、全部 R9 前缀成员和多数选择也逐位相同。",
    f"本次使用 CPU，容器配额 25 核、90 GiB；训练同时运行三个单线程来源进程。三个来源的 15 次拟合合计墙钟 {fits['elapsed']:.2f} 秒，正式两域预测 {raw['elapsed']:.2f} 秒，统计评价 {ev['elapsed_s']:.2f} 秒，独立复算 {ind['elapsed_s']:.2f} 秒。评价进程峰值 RSS {resources['eval_rss_MiB']:.1f} MiB。单臂训练循环均值为 "+'、'.join(f"{arm} {resources['arm_train_loop_wall_seconds_mean'][arm]:.3f} 秒" for arm in ARMS)+'。这些耗时只涵盖冻结摘要之后的评分头和统计计算。设备与阶段记录详见 `RESOURCE_LEDGER.json`。',
    '首次 G0 在写出诊断数组时遇到 Python 参数重名并退出。当时执行的是零更新检查，参数哈希未变。保留第一份 G0 日志，修正输出字段名后，从真实 TRAIN 小批重新完成验收。科学输入、算法、数值容忍度和统计门槛沿用预锁值。',
    '结果限于本次 QM7 冻结表示、三个固定来源和两个正式基准。训练输入没有位置级新信息。条件于混合组的目标按原题等权，与全组风险按混合概率加权的目标有区别。精确期望对给定分数和给定有限候选成立；泛化、跨骨干以及更换前端的结果仍待独立证据。',
    f"服务器归档目录为 `{ROOT}`。`SHA256SUMS.txt` 覆盖全部核心代码、逐轮权重和优化器、原始评分、成员、题级向量、bootstrap、报告与收据。主要表 SHA-256 为 `{primsha}`，独立复算收据为 `{ish}`。便携包提供完整正式评分流、选中权重、逐来源表、图、脚本及六项独立复算入口；逐轮优化器和完整抽样索引保存在服务器归档。项目以 `COMPLETE.json` 为结束标志。"]
    md('P4_FSA_01_REPORT.md','\n\n'.join(rep))
    hand=f"""# P4-FSA-01 中文交接

2026-11-30（台北）。v62 的 G0、G1、G2 及独立复算已完成，本轮停在正式封存。

## 本轮完成

先前已定位四份冻结 Full-MS 摘要。本轮按正式授权核验了实际文件哈希、模型版本、候选身份及三个来源的 epoch 0 权重。每个候选使用 64 维摘要。原随机过程逐槽还原 DEV 和两个正式基准全部 R9 组。G0 数学验收通过后，仅用 CPU 完成 15 次 20 轮尾部拟合，封存 15 个入选头和 30 条正式逐候选评分流。GSM8K_FIXED 覆盖 1,142 题，SVAMP_OOD 覆盖 883 题。

## 科学结论

FSA 相对 P 的 SVAMP Best@8 提高 2.160 pp，同时 95% 区间 [+1.433,+2.898]。GSM8K 提高 0.099 pp，区间 [−0.341,+0.523]，满足预设非劣下界。两项共同通过采用门槛。

SVAMP 上对 T 和 L 的下界超过 0，但均低于实用优势门槛 +1 pp；对 MC 的区间跨零。多数答案为 75.271%，FSA 为 73.425%，未建立对多数答案的非劣性。SVAMP 的 FSA−P 在精确 K=8 子集口径为 {sign(effect(POOLS[1],'B','8')['delta_pp'])} pp，在官方固定组口径为 +2.160 pp。全体题和恰有 16 个候选的同题预算曲线已分别保留。

## 复核与工程记录

独立进程复算了 300 个 DEV 轮次、30 条分数流、402 个题级数组、六项同时区间和 1,350 项逐项区间。分数和主要区间端点完全一致。首次 G0 写表参数名冲突，首轮日志保留；零更新重做后通过，正式训练每臂仅执行一次。服务器根目录为 `{ROOT}`。完整日志、逐轮结果、抽样、SHA-256 与 `COMPLETE.json` 均在该目录。

完整结论见 `P4_FSA_01_REPORT.md`。下载包内解压后执行 `python verify_six.py` 可从原始分数复算六项主要结果，成功标志为 `PASS: 6/6`。"""
    md('P4_FSA_01_HANDOVER.md',hand)
    md('REPRODUCE.md',f"""# P4-FSA-01 v62 复算

## 便携复算

解压当前结果包，进入含 `verify_six.py` 的目录，使用 Python 3.10 以上及 NumPy 执行下列命令。脚本从原题 ID、候选 ID、原始 logits 与标签重新构造原 R9，复核六项主要区间。压缩包的每个文件可按 `SHA256SUMS_PORTABLE.txt` 验证。

```bash
sha256sum -c SHA256SUMS_PORTABLE.txt
python verify_six.py
```

## AutoDL 完整核验

服务器上从下列目录可核对全量文件。建议将独立复算输出写在研究目录的可再生工作副本；归档目录已封存。独立核对入口会验证摘要、候选、模型、每个选点、原 R9、全部 K 的题级向量以及 bootstrap 区间。运行环境见 `RESOURCE_LEDGER.json`。

```bash
cd {ROOT}
sha256sum -c SHA256SUMS.txt
env CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /root/miniconda3/bin/python -B verify_six.py
```

原始执行次序为 `bind.py`、`math_gate.py`、`g0_real.py`、`train.py`、`predict.py`、`evaluate.py`、`independent.py`、`figures.py`、`report.py`、`finalize.py`。按上述顺序可在与父实验同级的新工作副本复现，指定相同 CPU 环境。父资产路径和哈希在 `ASSETS.json`，所用外部父实验必须在副本的同级目录。所有流和程序均已结束。

## 文件索引

- `ABSOLUTE_METRICS.csv` 和 `PRIMARY_SIM6.csv` 提供官方 R9 绝对成绩及唯一主要家族。后者以百分点计。
- `BUDGET_ABSOLUTES.csv` 和 `AUX_BUDGET_EFFECTS.csv` 提供 A/B 两套候选预算结果。绝对数字为百分数，Loss 与差值为百分点。scope=n16 的每一个预算均限定于恰有 16 个候选的相同原题集合。BestMixed 每题按该题混合组条件计算，再对有支持原题取均值。
- `GROUPS/`、`QUESTION/`、`BOOTSTRAP/`、`DRAWS/`、`FIT/`、`G0_DONOR_QUESTION/`、`TRANSITIONS/` 和 `MC_VARIANCE/` 的全量文件见服务器。`RAW/` 包含两域各 15 条正式 logits、行键和多数答案选择，已收入便携包。`REVIEW_INPUT/` 含与分数按行对齐的标签。
- `R9_MARGIN_STRATA.csv`、`R9_TRANSITIONS.csv`、`RANK_WEIGHTS.csv`、`MC_VARIANCE.csv` 以及以 `DONOR_` 开头的 CSV 是原机制和 G0 输入诊断。所有图位于 `FIGURES/`。
""")
    log('REPORT_RENDERED')
if __name__=='__main__':main()
