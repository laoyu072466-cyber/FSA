"""Generate the final report and checksum manifests from sealed numeric receipts."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import csv,json,hashlib,zipfile,os,shutil,statistics as stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
PORT='P4_CAP_01_RESULTS.zip';FULL='P4_CAP_01_FULL.zip'
CONDS=['P96','F96','P384','F384'];POOLS=['GSM8K_FIXED','SVAMP_OOD'];S=[42,123,456]
def js(p):return json.loads((P/p).read_text())
def rows(n):
    with (P/n).open() as f:return list(csv.DictReader(f))
def save(n,d):(P/n).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def write(n,sections):(P/n).write_text('\n\n'.join(sections)+'\n')
def sha(n):
    with (P/n).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(n):return dict(path=str(P/n),bytes=(P/n).stat().st_size,sha256=sha(n))
def fmt(x,d=3):return f'{float(x):.{d}f}'
def signed(x):return f'{float(x):+.3f}'.replace('-','−')
def ci(r):return '['+signed(r['pp_lo'])+', '+signed(r['pp_hi'])+']'
def table(head,r):return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join('---' for _ in head)+' |',*['| '+' | '.join(str(x) for x in row)+' |' for row in r]])
def now():return datetime.now(ZoneInfo('Asia/Taipei')).isoformat(timespec='seconds')
def verdict(r):
    lo,hi=float(r['pp_lo']),float(r['pp_hi']);e=r['effect']
    if e=='J':
        if hi< -1:return '相对优势实用幅度缩小'
        if hi<0:return '相对优势缩小'
        if lo>1:return '相对优势实用幅度扩大'
        if lo>0:return '相对优势扩大'
        if lo>=-1 and hi<=1:return '相对收益变化在 ±1 内近似等效'
        return '交互方向未决'
    result=[]
    if lo>1:return '实用优势' if e=='Delta_384' else '扩宽有实用增益'
    if hi< -1:return '实用劣势' if e=='Delta_384' else '扩宽有实用损失'
    if lo>=-1 and hi<=1:result.append('在 ±1 内近似等效')
    if lo>0:result.append('方向为正')
    elif hi<0:result.append('方向为负')
    if lo> -1:result.append('达到保持门槛')
    if not result:result.append('未达保持，方向与实用差异未决')
    return '，'.join(result)
def plot_curves(budget,epochs):
    out=P/'FIGURES';out.mkdir(exist_ok=True);plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
    colors={'P96':'#2a5b91','F96':'#ad5c18','P384':'#156c74','F384':'#a13151'}
    for scope in ['all','n16']:
        fig,axes=plt.subplots(2,2,figsize=(8.8,6.0),sharey='row',constrained_layout=True)
        for i,pool in enumerate(POOLS):
            for j,form in enumerate(('A','B')):
                ax=axes[i,j];ks=['1','2','4','8','All'] if scope=='all' else ['1','2','4','8','16']
                for c in CONDS:
                    v=[float(next(r['Best'] for r in budget if (r['pool'],r['source'],r['condition'],r['scope'],r['form'],r['k'])==(pool,'equal',c,scope,form,k))) for k in ks]
                    ax.plot(ks,v,label=c,color=colors[c],ls='--' if c.endswith('96') else '-',marker={'P96':'o','F96':'s','P384':'^','F384':'D'}[c],ms=3.8)
                ax.set_title(pool+'  ·  '+('A / fixed R9 prefixes' if form=='A' else 'B / exact uniform subsets'));ax.set_xlabel('Candidate budget');ax.grid(axis='y',alpha=.22)
                if j==0:ax.set_ylabel('Best (%)')
        axes[0,0].legend(loc='lower right',ncol=2,frameon=False,fontsize=8);fig.savefig(out/f'budget_{scope}.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(8.8,6),constrained_layout=True)
    for i,spl in enumerate(('TRAIN','DEV')):
        for j,loss in enumerate(('L2','L8')):
            ax=axes[i,j]
            for c in CONDS:
                vals=[stats.mean(float(r[f'{spl}_fixed_{loss}']) for r in epochs if r['condition']==c and int(r['epoch'])==e) for e in range(1,21)]
                ax.plot(range(1,21),vals,color=colors[c],ls='--' if c.endswith('96') else '-',label=c)
            ax.set_title(spl+' / '+loss);ax.set_xlabel('Frozen epoch');ax.set_ylabel('Mean risk');ax.set_xticks([1,5,10,15,20]);ax.grid(axis='y',alpha=.22)
    axes[0,0].legend(frameon=False,ncol=2);fig.savefig(out/'common_risks.png',dpi=160);plt.close(fig)
def manifest(n,files):
    (P/n).write_text(''.join(f'{sha(k)}  {k}\n' for k in files))
def archive(n,files):
    with zipfile.ZipFile(P/n,'x',zipfile.ZIP_DEFLATED,compresslevel=4,allowZip64=True) as z:
        for k in files:z.write(P/k,k)
    with zipfile.ZipFile(P/n) as z:assert z.testzip() is None and z.namelist()==files
def build():
    assert js('NUMERIC_DONE.json')['status']=='PASS' and js('STOP_RESOLVED.json')['status']=='RESOLVED_WITH_FROZEN_SCORES'
    ind=js('INDEPENDENT_REPLAY.json');assert ind['status']=='PASS' and 'PASS 8/8' in (P/'G2_PORTABLE.log').read_text()
    result=js('G2_RESULTS.json');g0=js('G0_GATE.json');sinfo=js('STAGES_FINAL.json');fits=js('ALL_FITS.json')['conditions'];pi=rows('PRIMARY_SIM8.csv');official=rows('OFFICIAL_ABSOLUTES.csv');budget=rows('BUDGET_ABSOLUTES.csv');diag=rows('TRAIN_DEV_DIAGNOSTICS.csv');ec=rows('EPOCH_CURVES.csv');base=rows('DELTA96_REFERENCE.csv');dry=rows('G0_DRY.csv');rawreplay=js('NARROW_TARGET_REPLAY.json')['records'];a=js('ASSETS.json')
    narrow=[r for r in fits if r['width']==96];wide=[r for r in fits if r['width']==384];stages=sinfo['stages'];trainlogs=[q for s in S for c in CONDS[2:] for q in rows(f'FITS/{s}/{c}/TRAJECTORY.csv')]
    usable=int(g0['cpu_quota'].split()[0])/int(g0['cpu_quota'].split()[1])
    peak=max(r['peak_process_group_rss_kib'] for r in stages);elapsed=js('NUMERIC_DONE.json')['seconds'];core_before=js('NUMERIC_DONE.json')['new_bytes']
    ledger=dict(as_of=now(),device='AutoDL existing CPU',quota_cores=usable,container_memory_bytes=g0['memory_limit'],free_bytes_at_gate=g0['disk_free'],parallel_training_workers=3,torch_threads_each=1,max_process_group_rss_kib=peak,peak_note='Sampled /proc process-group RSS. Shared pages can count in each process.',G0_single_peak_kib=g0['peak_rss_kib'],preflight_forecast_numeric_s=g0['forecast_numeric_seconds'],preflight_forecast_bytes=g0['forecast_increment_bytes'],observed_numeric_wall_s=elapsed,numeric_seconds_limit=1800,additional_bytes_limit=2**30,numeric_phase_bytes=core_before,stages=stages,measured_core_loop_s={'P96':sum(r['train_loop_seconds'] for r in narrow if r['condition']=='P96'),'F96':sum(r['train_loop_seconds'] for r in narrow if r['condition']=='F96'),'P384':sum(r['train_loop_seconds'] for r in wide if r['condition']=='P384'),'F384':sum(r['train_loop_seconds'] for r in wide if r['condition']=='F384')},candidate_forwards_new=sum(int(r['candidates']) for r in trainlogs),training_dense_forward_flops=sum(int(r['forward_matmul_flops']) for r in trainlogs),training_dense_backward_flops=sum(int(r['backward_matmul_flops']) for r in trainlogs),flops_scope='Exact leading dense GEMM arithmetic inferred from logged actual candidate counts, one multiply and one add per MAC; no bias, sort, ReLU, optimizer or monitoring operations.',active_numeric_wall_s=js('NUMERIC_DONE.json')['active_seconds'],core_anomalies=['G2 archive writer keyword name collision; resolved from the original sealed raw streams via positional destination. Original STOP.json, failure log, source code lock, and weights retained.','Independent audit originally assumed a questions member in the TRAIN candidate binding. Read original question order from the group archive and verify candidate-question IDs/indices. Primary results unchanged.'])
    save('RESOURCE_LEDGER.json',ledger);plot_curves(budget,ec)
    pname={'G_P':'普通 Pair 扩宽','G_F':'FSA 扩宽','Delta_384':'宽头 FSA 减 Pair','J':'交互（差中差）'}
    primtab=table(['正式基准','比较','Best@8 差值（百分点）','八项同时 95% 区间','预锁判读'],[(r['pool'],pname[r['effect']],signed(r['pp']),ci(r),verdict(r)) for r in pi])
    dby={(r['pool'],r['effect']):r for r in pi}
    def perpool(pool):
        gp=dby[pool,'G_P'];gf=dby[pool,'G_F'];j=dby[pool,'J'];dw=dby[pool,'Delta_384'];prev=next(float(r['pp']) for r in base if r['pool']==pool and r['source']=='equal')
        strong=result['decision'][pool]['strong_capacity_competition']
        return f"{pool} 的普通 Pair 扩宽 {signed(gp['pp'])} 个百分点，FSA 扩宽 {signed(gf['pp'])} 个百分点。FSA 相对 Pair 的差值从窄头的 {signed(prev)} 变为宽头的 {signed(dw['pp'])} 个百分点，交互为 {signed(j['pp'])}，区间 {ci(j)}。"+('达到同一基准上普通 Pair 实用增益且相对优势收缩的联立条件。' if strong else '此次数据未达到“普通 Pair 扩宽下界高于 +1 且交互上界低于 0”的联立条件。')
    conclusion=[perpool(pool) for pool in POOLS]
    gsm=result['decision'][POOLS[0]];sv=result['decision'][POOLS[1]]
    if all(gsm[k]['equivalent'] for k in ('G_P','G_F','Delta_384','J')):
        conclusion.append('GSM8K_FIXED 四项同时区间都落在 ±1 个百分点内，两种目标的扩宽变化、宽头方法差和两者交互均达到预设近似等效标准。')
    if sv['G_P']['positive'] and not sv['G_P']['practical_positive'] and sv['J']['negative'] and not sv['J']['practical_negative'] and sv['Delta_384']['positive'] and not sv['Delta_384']['practical_positive'] and sv['G_F']['equivalent']:
        conclusion.append('SVAMP_OOD 出现了事前预测的两个方向。普通 Pair 的改善与相对优势的收缩均有方向证据，区间尚不能确认任一变化超过 1 个百分点。宽头 FSA 仍优于宽头 Pair，其同时区间下界低于 +1。FSA 自身扩宽达到 ±1 个百分点的近似等效。')
    ab=[]
    for pool in POOLS:
        for src in ['equal',*map(str,S)]:
            for c in CONDS:
                r=next(r for r in official if (r['pool'],r['source'],r['condition'])==(pool,src,c));ab.append([pool,'三来源等权' if src=='equal' else src,c,*[fmt(r[k]) for k in ('Best','Pair','AUROC')]])
    selected=[]
    for s in S:
        selected.append([s,*[next(r['selected_epoch'] for r in fits if (r['source'],r['condition'])==(s,c)) for c in CONDS]])
    training_means={};dtab=[]
    for spl in ('TRAIN','DEV'):
        for tag in ('selected','last'):
            for c in CONDS:
                zz=[r for r in diag if (r['split'],r['point'],r['condition'])==(spl,tag,c)]
                means={k:stats.mean(float(r[k]) for r in zz) for k in ['L2','L8','Best_pct','Pair_pct','AUROC_pct','Oracle_pct','loss_pp']};training_means[spl,tag,c]=means
                dtab.append([spl,'选中' if tag=='selected' else '第 20 轮',c,fmt(means['L2'],5),fmt(means['L8'],5),*[fmt(means[k]) for k in ('Best_pct','Pair_pct','AUROC_pct','Oracle_pct','loss_pp')]])
    risknotes=[]
    for comp,loss in [('P','L2'),('F','L8')]:
        n=training_means['TRAIN','last',comp+'96'][loss];w=training_means['TRAIN','last',comp+'384'][loss];dsn=training_means['DEV','last',comp+'96'][loss];dsw=training_means['DEV','last',comp+'384'][loss]
        risknotes.append(f"{'普通 Pair' if comp=='P' else 'FSA'} 的第 20 轮同目标 {loss} 在 TRAIN 从 {fmt(n,5)} 变为 {fmt(w,5)}，在 DEV 从 {fmt(dsn,5)} 变为 {fmt(dsw,5)}。")
    def budget_rows(scope):
        out=[]
        for pool in POOLS:
            for form in ('A','B'):
                for k in (['1','2','4','8','All'] if scope=='all' else ['1','2','4','8','16','All']):
                    recs=[next(r for r in budget if (r['pool'],r['scope'],r['source'],r['form'],r['k'],r['condition'])==(pool,scope,'equal',form,k,c)) for c in CONDS]
                    mr=next((r for r in budget if (r['pool'],r['scope'],r['source'],r['form'],r['k'],r['condition'])==(pool,scope,'shared',form,k,'Majority')),None)
                    out.append([pool,form,recs[0]['q'],k,*[fmt(r['Best']) for r in recs],fmt(recs[0]['Oracle']),fmt(mr['Best']) if mr else '—'])
        return out
    rates=[]
    for c in CONDS:rates.append([c,fmt(ledger['measured_core_loop_s'][c],2),'历史逐轮日志' if c.endswith('96') else '本轮逐轮日志'])
    cover=[[r['split'],r['questions'],r['candidates'],r['pairs'],r['groups']] for r in rows('INPUT_IDENTITY.csv')]
    widthtab=table(['条件','尾部参数','前端与尾部合计','新增拟合'],[[c,('6,337' if c.endswith('96') else '25,345'),('469,473' if c.endswith('96') else '488,481'),(0 if c.endswith('96') else 3)] for c in CONDS])
    dheads=['划分','检查点','条件','L2','L8','Best %','Pair %','AUROC %','Oracle %','选择损失（百分点）']
    bheads=['基准','口径','原题','K','P96 %','F96 %','P384 %','F384 %','Oracle %','多数答案 %']
    tr=ind['training'];replay_max=max(r['max_abs_score'] for r in rawreplay);tiechanges=sum(r['changed_ties'] for r in rawreplay);nties=sum(r['parent_tied_candidate_pairs'] for r in rawreplay)
    per=ind['per_pool'];sharp=max(v['maximum_interval_errors_pp']['primary'] for v in per.values());maxaux=max(v['maximum_interval_errors_pp']['aux'] for v in per.values());qerr=max(v['max_abs_question'] for v in per.values())
    source_notes=[]
    for pool in POOLS:
        lines=[]
        for s in S:
            row={c:next(float(r['Best']) for r in official if (r['pool'],r['source'],r['condition'])==(pool,str(s),c)) for c in CONDS}
            gp=row['P384']-row['P96'];gf=row['F384']-row['F96'];lines.append([pool,s,signed(gp),signed(gf),signed(row['F384']-row['P384']),signed(gf-gp)])
        source_notes.extend(lines)
    root=str(P)
    repro=['# 复算 P4-CAP-01 v70','便携包解压后，在含 PRIMARY_SIM8.csv 的目录运行下列命令。只依赖 Python 标准库和 NumPy。脚本从逐候选分数、正确性和候选行号重建 R9，再进行题级配对重抽。','```sh\nsha256sum -c SHA256SUMS_PORTABLE.txt\npython -B verify_eight.py\n```','成功标志为 `PASS 8/8`。两个测试池分别使用 PCG64 种子 102025 和 202025。','在 AutoDL 已完成的原目录中可以只读验证整个封存。','```sh\ncd '+root+'\nsha256sum -c SHA256SUMS.txt\nsha256sum -c DELIVERY_SHA256.txt\n/root/miniconda3/bin/python -B verify_eight.py\n```','完整包保留预锁、封存代码、每轮权重与优化器、初值、60 个原题顺序、固定评分、辅助题级数组、原 bootstrap 索引、阶段日志和独立收据。ASSETS.json 指向同一实例上以 SHA-256 绑定的父级候选、摘要、来源检查点。DELIVERY_SHA256.txt 记录最终交付件身份。']
    write('REPRODUCE.md',repro)
    coverage=result['coverage']
    errors='首次统计在序列化第一个题级表时，保存函数的路径参数 n 与候选数列 n 重名，尚未产生任何主区间。修复仅把保存路径改为位置专用参数，并沿用相同的 NumPy 压缩写入。原评价脚本、代码哈希、选中权重和 24 条逐候选分数均保留。恢复过程新增拟合为 0，重新生成正式分数为 0。随后独立复算发现 TRAIN 的绑定文件只含题目行标识、候选 ID、标签及偏移，原题顺序实际存于分组表。读取封存分组表前逐行核对了题目与候选 ID、题数和 SHA。主表在这项修复前已封存。两次中断、变更与最终验收均保留于记录中，见 STOP.json、CONTINUATION_STOP.json、EVALUATION_CONTINUATION.json、INDEPENDENT_INPUT_FIX.json、STOP_RESOLVED.json。'
    bb=ind['per_pool']
    cg='；'.join(f"{pool} {coverage[pool]['n16']} 题" for pool in POOLS).replace('；','，')
    dt='F 表示 FSA 组合损失训练，P 表示普通正负对损失训练。三个来源的已训练前端分别固定，宽度表示 64 维候选摘要之后隐藏层的单元数。'
    scope='结论条件于 QM7、三个固定训练来源和 96 至 384 这一次尾部扩宽。宽度同时改变参数空间、优化动态及隐式正则化。训练或测试平台仍可受样本量、选轮和泛化影响，64 维摘要的信息极限在本实验中不可辨识。'
    qtable=table(['阶段','墙钟（秒）','记录峰值进程组 RSS（GiB）','状态'],[[r['stage'],fmt(r['seconds'],2),fmt(r['peak_process_group_rss_kib']/2**20,3),r['status']] for r in stages])
    errq=max(max(float(r[k]) for k in ['score_abs','loss_abs','old_grad_abs']) for r in dry if r['dtype']=='torch.float32')
    err64=max(max(float(r[k]) for k in ['score_abs','loss_abs','old_grad_abs']) for r in dry if r['dtype']=='torch.float64')
    bench_eval=['# P4-CAP-01｜尾部扩宽与选择目标的交互','v70 · 2026-11-30（台北）','## 八项主比较与交互判断',
        '结局为固定 R9 的 Best@8。普通 Pair 与 FSA 各自从 96 扩至 384 个尾部单元。J 是同一原题上“宽头 FSA 减 Pair”与“窄头 FSA 减 Pair”的差。',primtab,*conclusion,
        '旧窄头差值只用于配对参照。区间由原题的 10,000 次配对重抽得到，同题的 50 组、所有条件、三个来源共同进入每次重抽。两池分别复用父封存 PCG64 种子 102025、202025 的索引。八项一次 Bonferroni 校正，双侧取 0.3125% 与 99.6875% 分位数，以未舍入端点判读。±1 个百分点为预先规定的实用界。',scope,
        '## 正式绝对表现与来源差异',dt,'Best 为同组最高分并列候选中正确比例，经组、原题、来源等权汇总。Pair 是同题正负对严格胜率的题均值，平分计零。AUROC 按整个候选池计算，平分计半。',
        table(['基准','来源','条件','官方 Best@8 %','strict Pair %','候选 AUROC %'],ab),
        table(['基准','来源','Pair 扩宽（百分点）','FSA 扩宽','宽头 FSA 减 Pair','交互'],source_notes),
        '各来源单列用于观察训练来源差异。配对区间见 AUX_EFFECTS.csv 的 A、K=8、全体、Best 各行。',
        '## 训练、选点与泛化',widthtab,table(['来源','P96 轮','F96 轮','P384 轮','F384 轮'],selected),
        '三来源共享各自真实 epoch 0 窄头，顶部扩宽时复制 96 条原路径。新增 288 个单元用确定种子的 PyTorch Linear 初始化，新增输出权重置零。每来源两种训练目标宽头的初始权重、标准化输入与逐轮题序逐位相同。20 轮均使用 1,701 题，批量 8，末 5 题仍除以 8。AdamW 学习率 0.001、权重衰减 0.0001、β=(0.9,0.999)、ε=1e−8、裁剪 1。每个拟合做 4,260 次更新，按原 DEV 固定 R9 最早达到最高 Best 的已训练轮选点。',
        table(dheads,dtab),*risknotes,
        '上表三来源等权。L2 和 L8 是同一冻结权重下题等权的完整经验风险，不含权重衰减。TRAIN 缺少官方 R9，Best 与 Oracle 使用每题均匀无放回的精确 min(8,n) 期望。DEV 保留官方 50 组。逐来源、选中及末轮的 48 行详见 TRAIN_DEV_DIAGNOSTICS.csv。四条件的 240 个逐轮检查点另有共同风险和在线训练损失，见 EPOCH_CURVES.csv。',
        '![选中前后各轮的固定权重经验风险](FIGURES/common_risks.png)',
        '## 多候选预算与覆盖',
        'A 取每道题原 50 个 R9 组的有序前缀。B 对全部均匀无放回子集按并列块精确求期望。All 为该题全体候选。多数答案仅用于 A，答案票数并列时由最小候选 ID 决定。Oracle 为组内有正确候选的比例，选择损失等于 Oracle 减 Best。表中百分数三来源等权，所有绝对值、Oracle、选择损失及逐项区间在 BUDGET_ABSOLUTES.csv。',
        '### 全体正式原题',table(bheads,budget_rows('all')),'![全体原题的两种候选预算曲线](FIGURES/budget_all.png)',
        '### 恰有 16 个候选的同一批原题',f'{cg}。该子集的 All 与固定 16 逐题相同。',table(bheads,budget_rows('n16')),'![固定十六候选子集的预算曲线](FIGURES/budget_n16.png)',
        f"各 K 的 G_P、G_F、Delta_384、J 和百分点区间详见 AUX_EFFECTS.csv，共 {result['aux_rows']:,} 行。每个预算报告逐项 95% 原题配对区间，主要八项的同时区间单列。A 的 K=1 使用已抽到的首槽，B 的 K=1 逐题精确等于正确候选比例，四种评分头分别在各自口径内一致。",
        '## 原件身份与 G0',table(['划分','原题','候选','题内正负对','固定 R9 组'],cover),
        '前端为 Qwen/Qwen2.5-Math-7B，revision b101308fe89651ea5ce025f25317fea6fc07e96e，block 28、hook 27、最终 RMSNorm 前。42 使用 Task24 GSM 第 3 轮，123 和 456 使用 Task25 GSM 第 1 轮。候选采用 32 维均值加 32 维总体标准差。按 TRAIN 全部候选 FP64 逐列定标，低于 1e−6 的分母设为 1，再转 FP32。',
        f"G0 核验父清单 {a['cap_parent']['files']:,} 项及 {a['cap_parent']['external_refs']} 组外部文件引用，复放了窄头的 120 个 DEV 检查点。零更新小批含 8 题、{g0['dry_candidates']} 个候选。窄宽初始分数、两个损失及原梯度切片的最大绝对差为 FP64 {err64:.3g}、FP32 {errq:.3g}。所有来源均观察到新增输出权重的数据梯度，新增输入权重的初始数据梯度为零。每个来源的哈希、RNG、激活和抽取题号见 INIT_IDENTITY.json、G0_DRY.csv 与 G0_GATE.json。",
        '## 独立复算与资源',
        f"独立进程从冻结的 64 维摘要重新定标，由权重得到全部 {tr['dev_epochs']} 个 DEV 检查点和 {tr['train_dev_rows']} 个选中/末轮诊断，后者各字段最大绝对差 {tr['max_diagnostic_error']:.3g}。共重建 24 条正式逐候选评分流，逐位相同。与父项目比较的 12 条窄头分数最大绝对差 {replay_max:.3g}，观察到 {nties} 个题内并列候选对，严格顺序和并列关系变化 {tiechanges} 个，变化的 R9 最高分集合 {sum(r['changed_R9_top_sets'] for r in rawreplay)} 组。",
        f"原题级数组最大绝对差 {qerr:.3g}，主区间端点最大误差 {sharp:.3g} 个百分点，辅助效应区间端点最大误差 {maxaux:.3g} 个百分点。两个池的原始 bootstrap 索引、每个 R9 槽位和多数答案选择完全一致。便携复算通过八项主比较。",
        f"原有 CPU 配额 {usable:g} 核，容器内存 {g0['memory_limit']/2**30:.0f} GiB，G0 可用盘 {g0['disk_free']/2**30:.1f} GiB。训练最多 3 个单线程进程。G0 估计数值时间 {g0['forecast_numeric_seconds']:.1f} 秒，新增盘预算估计 {g0['forecast_increment_bytes']/2**20:.1f} MiB。实际数值墙钟（含统计修复间隔）{elapsed:.1f} 秒，各数值阶段运行合计 {ledger['active_numeric_wall_s']:.1f} 秒。采样进程组峰值 RSS {peak/2**20:.2f} GiB，共享页可被各进程重复计算。数值阶段结束时项目占用 {core_before/2**20:.1f} MiB。",qtable,
        table(['条件','三来源训练循环合计秒','来源'],rates),
        f"按实际累计 {ledger['candidate_forwards_new']:,} 个宽头训练候选前向计算，六次拟合的稠密矩阵乘法前向 {ledger['training_dense_forward_flops']:,} FLOPs，反向 {ledger['training_dense_backward_flops']:,} FLOPs。每个乘加按 2 FLOPs；排序、激活、偏置、优化器及 I/O 开销未作硬件计数。窄宽匹配更新次数和输入，各自实际耗时按来源留存。".replace('；','。'),
        '### 技术异常及处理',errors,
        '## 复现与封存',f'AutoDL 完整目录为 `{root}`。便携结果包附逐候选原始分数、标签、选中权重、表格和图。完整包另含 120 份新逐轮权重及对应优化器、全部题序、两个池的原 bootstrap 索引与独立复算凭证。窄头完整历史检查点按 ASSETS.json 与父目录 SHA 引用。',*repro[1:5]]
    write('P4_CAP_01_REPORT.md',bench_eval)
    hand=['# P4-CAP-01｜v70 交接','2026-11-30（台北）。在原 AutoDL 实例完成六次宽头拟合与独立复算。','## 结论',*conclusion,primtab,*risknotes,scope,
          '## 执行与复核',f"三来源各复用 P96、F96，只新增 P384、F384。实际 6 次拟合、120 轮、25,560 次更新。独立复算在 240 个 DEV 检查点、48 个 TRAIN/DEV 诊断、24 条正式评分流及八项主区间上通过。两个基准分别覆盖 1,142 与 883 道原题，窄头对父封存的正式分数最大绝对差 {replay_max:.3g}，R9 最高分集合变化 0。",table(['来源','P96 轮','F96 轮','P384 轮','F384 轮'],selected),errors,
          f"数值阶段总墙钟 {elapsed:.1f} 秒（含中断与修复），峰值进程组 RSS {peak/2**20:.2f} GiB。完整原件在 `{root}`，主要结果为 PRIMARY_SIM8.csv，报告为 P4_CAP_01_REPORT.md，复算收据为 INDEPENDENT_REPLAY.json。便携复算命令为 `python -B verify_eight.py`，通过标志为 `PASS 8/8`。本轮收尾，原 FSA-01/02 采用裁决沿用。"]
    write('P4_CAP_01_HANDOVER.md',hand)
    basefiles=['TASK_v70.md','P4_CAP_01_REPORT.md','P4_CAP_01_HANDOVER.md','REPRODUCE.md','verify_eight.py','PRELOCK.json','CODE_LOCK.json','ASSETS.json','INIT_IDENTITY.json','ALL_FITS.json','TARGET_SEAL.json','PREDICTIONS_SEALED.json','NARROW_TARGET_REPLAY.json','INPUT_IDENTITY.csv','NARROW_G0_REPLAY.csv','G0_DRY.csv','G0_GATE.json','G0_MATH.json','PRIMARY_SIM8.csv','DELTA96_REFERENCE.csv','OFFICIAL_ABSOLUTES.csv','BUDGET_ABSOLUTES.csv','AUX_EFFECTS.csv','TRAIN_DEV_DIAGNOSTICS.csv','EPOCH_CURVES.csv','RESOURCE_LEDGER.json','INDEPENDENT_REPLAY.json','G2_RESULTS.json','G2_PORTABLE.log','STOP.json','STOP_RESOLVED.json','EVALUATION_CONTINUATION.json','G2_STATISTICS.log','STAGES_COMPLETE.json','STAGES_FINAL.json','CONTINUATION_STOP.json','G2_INDEPENDENT.log','INDEPENDENT_INPUT_FIX.json']
    for folder in ('RAW','REVIEW_INPUT','SELECTED','FIGURES'):
        basefiles.extend(sorted(f.relative_to(P).as_posix() for f in (P/folder).rglob('*') if f.is_file()))
    manifest('SHA256SUMS_PORTABLE.txt',basefiles);archive(PORT,basefiles+['SHA256SUMS_PORTABLE.txt'])
    excluded={'SHA256SUMS.txt','DELIVERY_SHA256.txt','COMPLETE.json',FULL,'RELEASE.log'}
    files=sorted(p.relative_to(P).as_posix() for p in P.rglob('*') if p.is_file() and p.name not in excluded)
    manifest('SHA256SUMS.txt',files)
    receipt=dict(status='COMPLETE_AND_STOP',date=now(),version='v70',independent='PASS',portable_verify='PASS 8/8',fits_new=6,epochs_new=120,updates_new=25560,official_score_streams=24,new_streams=12,primary_intervals=8,reused_conditions=6,technical_incident='Resolved G2 export and independent TRAIN order lookup; both retained with receipts. No refitting or changes to original formal scores or scientific definitions.',full_manifest_entries=len(files),primary=ref('PRIMARY_SIM8.csv'),independent_receipt=ref('INDEPENDENT_REPLAY.json'),portable=ref(PORT),report=ref('P4_CAP_01_REPORT.md'),handover=ref('P4_CAP_01_HANDOVER.md'),sha256_manifest=ref('SHA256SUMS.txt'),portable_members=len(basefiles)+1,numeric_wall_seconds=elapsed)
    save('COMPLETE.json',receipt);archive(FULL,files+['SHA256SUMS.txt','COMPLETE.json'])
    manifest('DELIVERY_SHA256.txt',[FULL,PORT,'COMPLETE.json','SHA256SUMS.txt','P4_CAP_01_REPORT.md'])
    for name in ['SHA256SUMS.txt','DELIVERY_SHA256.txt','SHA256SUMS_PORTABLE.txt']:
        for line in (P/name).read_text().splitlines():
            h,n=line.split('  ',1);assert sha(n)==h
    total=sum(p.stat().st_size for p in P.rglob('*') if p.is_file());assert total<2**30
    print(json.dumps(dict(status='COMPLETE_AND_STOP',project_bytes=total,full=ref(FULL),portable=ref(PORT),report=ref('P4_CAP_01_REPORT.md'),manifest=len(files)),ensure_ascii=False),flush=True)
if __name__=='__main__':build()
