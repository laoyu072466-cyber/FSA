"""Release-only reporting and verification of a completed, single-use MATH run."""
from pathlib import Path
import csv, hashlib, json, os, platform, subprocess, sys, zipfile
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
P=Path(__file__).resolve().parent
PORTABLE='P4_FSA_02_RESULTS.zip'
FULL='P4_FSA_02_FULL.zip'
def js(p):return json.loads((P/p).read_text())
def rows(p):
    with (P/p).open() as f:return list(csv.DictReader(f))
def save(p,o):(P/p).write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(p):
    p=P/p;return dict(path=str(p),bytes=p.stat().st_size,sha256=digest(p))
def time_now():return datetime.now(ZoneInfo('Asia/Taipei')).isoformat(timespec='seconds')
def number(x,digits=3):return '—' if x in ('',None) else f'{float(x):.{digits}f}'
def signed(x):return f'{float(x):+.3f}'
def table(header,rr):
    return '\n'.join(['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |',*['| '+' | '.join(map(str,r))+' |' for r in rr]])
def write_review(a):
    rec=a['splits']['MATH_FIXED'];keys={};codes=[]
    with Path(rec['canonical']['path']).open() as f:
        for line in f:
            q=json.loads(line);key=q.get('answer_key')
            key=('answer',str(key)) if key is not None and str(key).strip() else ('unparsed',str(q['problem_id']),int(q['candidate_index']))
            if key not in keys:keys[key]=len(keys)
            codes.append(keys[key])
    with np.load(rec['binding']['path'],allow_pickle=False) as z:labels=z['labels']
    d=P/'REVIEW_INPUT';d.mkdir(exist_ok=True)
    np.savez_compressed(d/'MATH_FIXED.npz',labels=labels,answer_code=np.asarray(codes,dtype=np.int32))
    verify=subprocess.run([sys.executable,'-B',str(P/'verify_five.py')],cwd=P,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (P/'VERIFY_FIVE.log').write_text(verify.stdout)
    if verify.returncode or 'PASS: 5/5' not in verify.stdout:raise RuntimeError('portable review failed')
def render(a,stages,ind,result,fit):
    p=rows('PRIMARY_SIM5.csv');metrics=rows('ABSOLUTE_METRICS.csv');ab=rows('BUDGET_ABSOLUTES.csv');aux=rows('AUX_BUDGET_EFFECTS.csv');r9=rows('R9_MARGIN_STRATA.csv');weights=rows('RANK_WEIGHTS.csv');mcv=rows('MC_VARIANCE.csv');changes=rows('R9_TRANSITIONS.csv')
    F=next(r for r in metrics if r['source']=='equal' and r['arm']=='FSA')
    baseline=next(r for r in metrics if r['source']=='equal' and r['arm']=='P')
    label={'FSA-P':'普通 Pair（P）','FSA-T':'最高负例（T）','FSA-L':'列表损失（L）','FSA-MC':'同目标抽样（MC）','FSA-Majority':'多数答案'}
    primary=[]
    for r in p:
        d=result['decision'][r['contrast']]
        words=['实用优势' if d['practical_gain'] else '保持' if d['retained'] else '实用损失' if d['practical_loss'] else '未决']
        if d['positive'] and not d['practical_gain']:words.append('区间全正')
        if d['near_equivalent']:words.append('在 ±1 内近似等效')
        primary.append([label[r['contrast']],signed(r['delta_pp']),f"[{signed(r['lo_pp'])}, {signed(r['hi_pp'])}]",'，'.join(words)])
    official=[[r['arm'],number(r['Best']),number(r['Pair_Macro']),number(r['AUROC'])] for r in metrics if r['source'] in ('equal','shared')]
    coverage=[['TRAIN',1418,18133,38611,'—','5–16'],['DEV',158,2046,4607,7900,'8–16'],['MATH_FIXED',340,4174,8541,17000,'4–16']]
    budget=[]
    for scope,caption in [('all','全体'),('n_ge8','候选 ≥8'),('n16','恰有 16')]:
        for form in ['A','B']:
            for k in (['1','2','4','8','16'] if scope=='n16' else ['1','2','4','8','All']):
                v=next(row for row in ab if row['scope']==scope and row['form']==form and row['k']==k and row['arm']=='FSA' and row['source']=='equal')
                z=next(row for row in aux if row['scope']==scope and row['form']==form and row['k']==k and row['contrast']=='FSA-P' and row['field']=='Best' and row['source']=='equal')
                majority=next((row['Best'] for row in ab if row['scope']==scope and row['form']==form and row['k']==k and row['arm']=='Majority' and row['source']=='shared'),None)
                budget.append([caption,v['q'],form,k,number(v['Best']),number(v['Oracle']),number(v['Loss']),number(majority),f"{signed(z['delta_pp'])} [{signed(z['lo_pp'])}, {signed(z['hi_pp'])}]"])
    counts={}
    for r in r9:
        if r['source']=='42' and r['arm']=='P':
            k=int(r['actual_k']);h=int(r['positive_count']);counts.setdefault(k,[0,0,0]);counts[k][0 if h==0 else 2 if h==k else 1]+=int(r['groups'])
    group_rows=[[k,*v,sum(v)] for k,v in sorted(counts.items())]
    picks=[[s,*[next(x['selected_epoch'] for x in fit if x['source']==s and x['arm']==arm) for arm in ('P','T','L','MC','FSA')]] for s in (42,123,456)]
    trans=[[s,*[next(x['groups'] for x in changes if x['source']==s and x['P_state']==l and x['FSA_state']==h) for l,h in [('wrong','correct'),('correct','wrong'),('wrong','wrong'),('correct','correct')]]] for s in ('42','123','456')]
    diag=[[s,number(next(x['mean_first_pair_weight'] for x in weights if x['source']==s),5),number(next(x['mean_HHI'] for x in weights if x['source']==s),5)] for s in ('42','123','456')]
    vm=[[x['source'],x['checkpoint_arm'],number(x['single_draw_variance'],6),number(x['expected_variance_mean32'],6),number(x['realized_rmse'],6)] for x in mcv]
    g0=js('G0_GATE.json');gmath=js('G0_MATH.json');gp=js('G0_MATH_PROFILES.json');x=ind['per_pool']['MATH_FIXED'];rs=js('RESOURCE_LEDGER.json')
    parts=['# P4-FSA-02｜MATH 锁定复现实验报告','2026-11-30（台北） · Qwen2.5-Math-7B · 任务书 v63',
        '## 结论',
        f"在 340 道 MATH_FIXED 原题、17,000 个固定候选组上，FSA 的官方 Best 为 {number(F['Best'])}%，普通 Pair 为 {number(baseline['Best'])}%。FSA−P 为 {primary[0][1]} 个百分点，五项同时 95% 区间为 {primary[0][2]}。下界高于事前的 −1 个百分点保持门槛，点估计符合低信心的正向预测，区间仍涵盖零。MATH 结果支持在第二个训练域保持普通 Pair 的表现。SVAMP 上相对 P 的实用优势在本次 MATH 实验中未获复现。",
        '### 五项主要比较',
        table(['对照','FSA 减对照（百分点）','五项同时 95% 区间','按未舍入端点裁决'],primary),
        '对 MC 的区间整体落在 ±1 个百分点内。两种训练优化相同的混合组目标。对多数答案的区间下界高于零、低于 +1 个百分点。v62 的六项家族和本次五项家族各自进行多重比较校正。',
        '## G0 与数据来源',
        table(['划分','原题','候选','题内正负对','固定 R9 组','每题候选数'],coverage),
        '表示来自 Qwen/Qwen2.5-Math-7B 修订 b101308fe89651ea5ce025f25317fea6fc07e96e，第 28 个 block、hook 27、最终 RMSNorm 前。复用 P4-MECH-08 的冻结 MATH Full-MS 摘要和候选绑定。种子 42 的已训练前端来自 Task24 第 1 轮，123、456 来自 Task25 第 2、1 轮。三个尾部逐张量绑定各自真实 epoch 0。候选输入为 32 维均值与 32 维无 epsilon 总体标准差。只用 TRAIN 候选以 FP64 定标，低于 1e−6 的分母置 1，转为 FP32。',
        f"G0 核对了原题、候选、offset、标签、父封存 SHA 和 DEV/TEST 原 R9 每个随机槽位。原 v62 数学测试和 {gp['real_profiles']} 种实际 MATH 候选数组合通过枚举检查。FP64 原测试梯度最大绝对误差 {gmath['max_abs_error']['grad64']:.3g}，FP32 为 {gmath['max_abs_error']['grad32']:.3g}。三个来源、五种损失共通过 15 次真实小批前后向检查，优化步数为零，参数哈希逐次一致。",
        '正式测试最短 4 个、最长 16 个候选。330 题有至少 8 个候选，16 题恰有 16 个候选，超过 16 个的题数为 0。官方请求 8 的分组保留原槽位及实际 4–8 个有效成员。数值 −1 是补齐标记，评分、计数和多数投票均跳过该位置。',
        '## G1 训练与选择',
        '每个候选只前向一次。P 均匀使用全部正负对，T 将各正例与全题最高负例比较，L 使用多正例列表损失。MC 与 FSA 都优化混合组内最高负例与最高正例的 softplus 分差。L 和 MC 使用逐题逐轮完全相同的 32 个均匀无放回混合子集，FSA 按当前分数逐批重排并精确求和。五臂共用逐位一致的输入、初始化与 20 个题序。排序并列用候选 ID 确定训练次梯度。',
        '有效批量 8 题，末批也除以 8。AdamW 学习率 0.001、权重衰减 0.0001、β=(0.9,0.999)、ε=1e−8、梯度裁剪 1。全部 1,418 道训练题均为正负混合题。每臂 20 轮、每轮 178 批、每次拟合 3,560 次更新。15 次拟合共 300 轮、53,400 次更新。按固定 DEV R9 最早最高 Best 选轮，全部权重与评价代码封存后产生正式逐候选分数。',
        table(['来源','P 选中轮','T','L','MC','FSA'],picks),
        '## G2 正式评估',
        '每道原题的 50 组等权，每题和每个训练来源再分别等权。最高分并列按其中正确比例计。strict Pair-Macro 在同题全部正负对上计算，平分计零。候选 AUROC 平分计半。多数答案按归档 answer_key 计票，票数并列取最小候选 ID 所属答案。多数答案只有组内选择。',
        table(['方法','官方 Best %','strict Pair-Macro %','候选 AUROC %'],official),
        '主要区间以原题为单位，使用种子 302025 的 PCG64 生成 10,000 次配对 bootstrap，每次同步保留同题的三个来源、全部方法和 50 组。五项 Bonferroni 双侧区间取 0.5% 与 99.5% 分位数。下列所有辅助区间均为逐项 95%。',
        '### 候选预算与覆盖',
        'A 取同一组原 R9 的有序前缀，B 对给定候选数的全部无放回子集精确求期望。All 取每题全部候选。全体题的请求 8 取实际 min(8,n)。固定八选一单列在“候选 ≥8”行。Oracle 为组内至少一个正确候选的比例，损失为 Oracle 减 Best。各方法、各来源、各预算的绝对值及区间见 BUDGET_ABSOLUTES.csv，配对差和区间见 AUX_BUDGET_EFFECTS.csv。',
        table(['题目范围','题数','口径','预算','FSA Best %','Oracle %','损失（百分点）','多数 Best %','FSA−P（百分点）及逐项区间'],budget),
        '### 分组、转移与抽样',
        table(['组内实际 K','全错组','有对有错组','全对组','总组数'],group_rows),
        '下表为相同 R9 组上 P 到 FSA 的主要转移次数。并列导致的部分正确另列在 R9_TRANSITIONS.csv，逐来源共九种转移。各类 R9 成分与混合组条件 Best 可查 R9_MARGIN_STRATA.csv 和 BUDGET_ABSOLUTES.csv。',
        table(['来源','错→对','对→错','错→错','对→对'],trans),
        'FSA 按测试题汇总的正负类第一名配对权重与集中度 HHI 如下。逐类名次矩阵见 RANK_WEIGHTS.csv。',
        table(['来源','首对平均权重','平均 HHI'],diag),
        '在选中检查点的 TRAIN 分数上，以封存的第 20 轮采样核对方差和实际 RMSE。精确求和消除了给定候选和分数时的子集抽样误差。权重更新、选点和训练来源仍有差异，损失或方差大小也受分数尺度影响。',
        table(['来源','检查点','单抽方差','32 抽均值方差','实际抽样 RMSE'],vm),
        '## 独立复算、资源与文件',
        f"独立进程从 TRAIN 摘要重算定标，用逐轮权重重新产生全部 300 条 DEV 分数向量并复核选轮。15 条正式逐候选分数逐位一致，{x['question_arrays']} 个题级数组的最大绝对误差为 {x['max_abs_question']:.3g}。原 R9、前缀及多数选择全部一致。五项主区间的最大端点差为 {x['max_interval_error_pp']['primary']:.3g} 个百分点。另核对 {x['absolute_rows']} 行预算绝对结果和 {x['auxiliary_rows']} 行辅助比较，以及转移、类内名次、HHI 和 MC 方差。无支持的条件指标在 CSV 中留空。",
        f"CPU 配额 {rs['cpu_quota_cores']:.0f} 核，容器内存上限 {rs['container_memory_GiB']:.0f} GiB，G0 时数据盘可用 {rs['free_disk_GiB_at_gate']:.1f} GiB。正式训练最多 3 个单线程 CPU 工作进程，训练阶段实测用时 {stages['G1']['wall_s']:.2f} 秒。各阶段抽样记录的最高进程树 RSS 为 {rs['observed_tree_peak_GiB']:.2f} GiB。批准的增量磁盘上限为 1 GiB。最终包大小与 SHA 见 COMPLETE.json 和 DELIVERY_SHA256.txt。",
        '全部原件位于 /root/autodl-tmp/SGLDSV_REDO_R1/experiments/P4-FSA-02。初值、逐轮权重与优化器、选中权重、抽样、题序、原始分数、原题 bootstrap 行和原始日志分别见 INITIAL、FIT、SELECTED、DRAWS、ORDERS、RAW、BOOTSTRAP 及各阶段 .log。ASSETS.json 登记冻结输入及其 SHA，G0_CODE_LOCK.json 与 EVAL_CODE_WEIGHTS_LOCK.json 保存代码和权重锁。复算入口见 REPRODUCE.md。']
    (P/'P4_FSA_02_REPORT.md').write_text('\n\n'.join(parts)+'\n')
    hand=['# P4-FSA-02 交接','2026-11-30（台北）。MATH v63 已完成一次正式运行及独立复算。','在 MATH TRAIN/DEV 训练与选点后，于 340 题的 MATH_FIXED 上比较。FSA 相对 P 达到预设性能保持门槛。'+f"FSA {number(F['Best'])}%，P {number(baseline['Best'])}%。",table(['比较','差值（百分点）','同时 95% 区间','裁决'],primary),'G0、15 次拟合、300 轮、53,400 次更新、15 条正式评分流及五项主要区间均有封存收据。330 题支持固定八选一，16 题支持同题十六候选预算曲线。完整结果见 P4_FSA_02_REPORT.md，便携复算 python -B verify_five.py，成功标志为 PASS: 5/5。']
    (P/'P4_FSA_02_HANDOVER.md').write_text('\n\n'.join(hand)+'\n')
if __name__=='__main__':
    if (P/'COMPLETE.json').exists():raise RuntimeError('already released')
    if js('INDEPENDENT.json')['status']!='PASS' or js('G0_GATE.json')['status']!='PASS':raise RuntimeError('release prerequisite')
    a=js('ASSETS.json');st=js('STAGES.json');ind=js('INDEPENDENT.json');res=js('G2_RESULTS.json');fits=js('ALL_FITS.json')['selected']
    assert len(fits)==15 and sum(i['epochs'] for i in fits)==300 and sum(i['updates'] for i in fits)==53400
    assert len(list((P/'FIT').glob('*/*/e??.npz')))==300 and len(list((P/'FIT').glob('*/*/e??.pt')))==300
    assert len(list((P/'SELECTED').glob('*.npz')))==15
    for lock in ('G0_CODE_LOCK.json','TRAIN_CODE_LOCK.json','EVAL_CODE_WEIGHTS_LOCK.json'):
        assert all(digest(P/k)==v for k,v in js(lock).items())
    for stage,entry in st.items():assert entry['returncode']==0 and digest(P/(stage+'.log'))==entry['log_sha256']
    write_review(a)
    gate=js('G0_GATE.json');q,per=map(int,gate['cpu_quota'].split())
    save('RESOURCE_LEDGER.json',dict(device='CPU',cpu_quota_cores=q/per,container_memory_GiB=gate['ram_limit_bytes']/2**30,free_disk_GiB_at_gate=gate['free_disk_bytes']/2**30,workers=3,threads_per_worker=1,disk_ceiling_GiB=1,projected_increment_MiB=gate['forecast_increment_MiB'],observed_tree_peak_GiB=max(v['tree_peak_rss_kib'] for v in st.values())/2**20,python=platform.python_version(),numpy=np.__version__,optimizer_updates=53400,stages=st,first_bind_log=ref('bind.log'),first_math_log=ref('math_gate.log'),scope='Timed compute stages record wall time and sampled process-tree RSS; binding and original math tests have separate logs.'))
    render(a,st,ind,res,fits)
    (P/'REPRODUCE.md').write_text('# P4-FSA-02 v63 复算\n\n便携结果包解压后，在含 verify_five.py 的目录用 Python 3.10 以上及 NumPy 执行。\n\n```bash\nsha256sum -c SHA256SUMS_PORTABLE.txt\npython -B verify_five.py\n```\n\n成功输出 PASS: 5/5。复算从逐候选原始 logits、题号、候选 ID、标签及答案等价类重建全部官方组，包括不足八个候选的题，然后从头重做五项配对区间。完整包解压后可用 sha256sum -c SHA256SUMS.txt 核对全部研究原件。独立复算源为 independent.py 和 aux_audit.py，需要保持 ASSETS.json 所指的父实验和路径。逐轮权重、优化器及采样在完整包中。正式运行按 v63 在一次独立复算后结束。\n')
    pkg_names=['TASK_v63.md','P4_FSA_02_REPORT.md','P4_FSA_02_HANDOVER.md','REPRODUCE.md','verify_five.py','VERIFY_FIVE.log','RAW/MATH_FIXED.npz','REVIEW_INPUT/MATH_FIXED.npz','PRIMARY_SIM5.csv','AUX_BUDGET_EFFECTS.csv','BUDGET_ABSOLUTES.csv','ABSOLUTE_METRICS.csv','R9_TRANSITIONS.csv','R9_MARGIN_STRATA.csv','RANK_WEIGHTS.csv','MC_VARIANCE.csv','G0_GATE.json','G0_MATH.json','G0_MATH_PROFILES.json','G2_RESULTS.json','INDEPENDENT.json','RESOURCE_LEDGER.json','ASSETS.json','PRELOCK.json','SUBSET_COVERAGE.csv','G0_DRY.csv','ALL_FITS.json']+[x.relative_to(P).as_posix() for x in sorted((P/'SELECTED').glob('*.npz'))]
    def manifest(file,files):(P/file).write_text(''.join(digest(P/k)+'  '+k+'\n' for k in files))
    def archive(name,files):
        out=P/name
        with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for f in files:z.write(P/f,f)
        with zipfile.ZipFile(out) as z:assert z.testzip() is None and len(z.namelist())==len(files)
    manifest('SHA256SUMS_PORTABLE.txt',pkg_names);archive(PORTABLE,[*pkg_names,'SHA256SUMS_PORTABLE.txt'])
    excluded={'SHA256SUMS.txt','COMPLETE.json',FULL,'DELIVERY_SHA256.txt','RELEASE.log'}
    files=sorted(f.relative_to(P).as_posix() for f in P.rglob('*') if f.is_file() and f.name not in excluded)
    manifest('SHA256SUMS.txt',files)
    for k in files:assert (P/k).is_file()
    receipt=dict(status='COMPLETE_AND_STOP',completed=time_now(),task_version='v63',cpu_only=True,g0='PASS',fits=15,epochs=300,updates=53400,target_streams=15,primary=5,independent='PASS',portable_verify='PASS: 5/5',decision=res['decision'],report=ref('P4_FSA_02_REPORT.md'),handover=ref('P4_FSA_02_HANDOVER.md'),portable=ref(PORTABLE),sha256_manifest=ref('SHA256SUMS.txt'),manifest_entries=len(files),portable_members=len(pkg_names)+1,core_bytes=sum((P/f).stat().st_size for f in files),archive_note='SHA256SUMS covers the research files, including the portable ZIP. COMPLETE and the full ZIP are externally indexed by DELIVERY_SHA256.txt.')
    save('COMPLETE.json',receipt)
    archive(FULL,[*files,'SHA256SUMS.txt','COMPLETE.json'])
    manifest('DELIVERY_SHA256.txt',[FULL,PORTABLE,'COMPLETE.json','SHA256SUMS.txt','P4_FSA_02_REPORT.md'])
    total=sum(f.stat().st_size for f in P.rglob('*') if f.is_file());assert total<2**30
    print('COMPLETE_AND_STOP',len(files),'source entries','total bytes',total,'full zip',ref(FULL),'portable',ref(PORTABLE),'report',ref('P4_FSA_02_REPORT.md'),flush=True)
