from metrics93 import *
import datetime as dt,shutil,resource,platform
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
L={POOLS[0]:'GSM8K',POOLS[1]:'SVAMP OOD',POOLS[2]:'MATH'};TABLES=['GSM8K_FIXED','SVAMP_OOD','MATH_FIXED']
EN={'E':'Endpoint','Majority':'SC','CL':'CLUE-last','CA':'CLUE-all','OC':'CLUE WO03/06','HS':'HSRM','SW21':'SWIFT L21','SW28':'SWIFT L28','LiLaVe':'LiLaVe','SG28':'SG-LDSV L28','SG21':'SG-LDSV L21','FSA96':'FSA-K8','QM15_FSA':'FSA-K8','Oracle':'Oracle','Intern':'InternLM2 1.8B','Skywork':'Skywork 8B','Eurus':'Eurus 7B'}
def tab(h,rows):
    fmt=lambda v:str(v).replace('|','／').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(fmt,h))+' |','| '+' | '.join(['---']*len(h))+' |']+['| '+' | '.join(map(fmt,r))+' |' for r in rows])
def f(v,fmt='.3f'):
    try:return format(float(v),fmt)
    except (ValueError,TypeError):return 'NA'
def ci(r,old=False):
    k=('QM7_point','QM7_lo','QM7_hi') if old else ('point','lo','hi')
    return f(r[k[0]],'+.3f')+' ['+f(r[k[1]],'+.3f')+', '+f(r[k[2]],'+.3f')+']'
def rows(n):return readcsv(R/(n+'.csv'))
def md(n,seq):dest(n).write_text('\n\n'.join(seq)+'\n')
def param(r):
    v=r['parameters']
    if v and v[0].isdigit():return f'{int(v):,} · '+r['resource']
    return ('NA' if r['missing'] else '树模型' if 'LiLaVe' in r['method'] else '标量数未记录')+('' if r['missing'] or 'LiLaVe' in r['method'] else ' · '+r['resource'])
def sortrow(r):
    key=r['method_id'].split('__')[0]
    if key=='QM15_FSA':key='FSA96'
    return list(EXT).index(key) if key in EXT else 20
def figs():
    b=rows('NATIVE_BUDGETS_A_B');it=rows('INTERNAL_BUDGETS');plt.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42});palette=plt.get_cmap('tab20')
    def draw(rr,keys,scope,form,name,title,ps=POOLS):
        fig,axs=plt.subplots(1,len(ps),figsize=(11.5,4.9) if len(ps)>1 else (6.2,4.8),squeeze=False,sharey=True);handles=[]
        ticks=['1','2','4','8']+(['16'] if scope=='n16' else []);extra=scope!='n_ge8';marks=ticks+(['All'] if extra else []);xend=len(ticks)+.35
        for k,(mid_,label) in enumerate(keys):
            color=('#101820' if 'FSA-K8'==label else '#707070' if mid_=='Oracle' else palette((k*2)%20) if k<10 else palette((k*2+1)%20));linestyle='--' if mid_=='Oracle' or k>=10 else '-';weight=2.3 if label=='FSA-K8' else 1.1;has=False
            for i,p in enumerate(ps):
                a=axs[0,i];m={v['k']:v['Best'] for v in rr if v['pool']==p and v['scope']==scope and v['method_id']==mid_ and v['form']==form}
                if not m or all(m.get(j,'NA')=='NA' for j in marks):continue
                has=True;yy=[float(m[j]) if m.get(j,'NA')!='NA' else np.nan for j in ticks];a.plot(np.arange(len(ticks)),yy,linestyle=linestyle,color=color,lw=weight,marker='o',ms=2.8)
                if extra and m.get('All','NA')!='NA':a.plot(xend,float(m['All']),color=color,marker='s',ms=3)
            if has:handles.append(Line2D([0],[0],color=color,linestyle=linestyle,lw=weight,label=label))
        for i,p in enumerate(ps):
            ax=axs[0,i];n=next(v['questions'] for v in rr if v['pool']==p and v['scope']==scope and v['form']==form);ax.set_title(f'{L[p]}  (n={n})');ax.set_xticks(list(range(len(ticks)))+([xend] if extra else []),ticks+(['All'] if extra else []));ax.set_ylim(27,103);ax.grid(axis='y',alpha=.2)
            if i==0:ax.set_ylabel('Best (%)')
        fig.suptitle(title,fontsize=13);fig.legend(handles=handles,loc='lower center',ncol=min(5,len(handles)),frameon=False,fontsize=8);fig.tight_layout(rect=(0,.20,1,.93))
        for ext in ('pdf','png'):fig.savefig(dest(f'FIGURES/{name}.{ext}'),dpi=145,bbox_inches='tight')
        plt.close(fig)
    for bb,short in zip(BBS,('QM7','QM15')):
        rr=[v for v in b if v['backbone']==bb];keys=[(mid(bb,k),EN[k]) for k in EXT]+[(v,EN[v]) for v in (('Eurus','Skywork') if short=='QM7' else ('Intern',))]
        for form in ('A','B'):
            for scope,caption,ps in [('all','all questions',POOLS),('n16','exactly 16 candidates',POOLS),('n_ge8','at least 8 candidates',(POOLS[2],))]:
                draw(rr,keys,scope,form,short+'_'+form+'_'+scope,bb+' native methods / '+('R9 prefixes' if form=='A' else 'uniform exact subsets')+' / '+caption,ps)
    for form in ('A','B'):
        draw(it,[(k,k) for k in ('F/P','F/FSA','H0/P','H0/FSA')],'all',form,'QM15_BRIDGE_'+form,'QM1.5 fixed-head compression / '+('R9 prefixes' if form=='A' else 'uniform exact subsets'))
def write():
    assert J(R/'INDEPENDENT.json')['status']==J(R/'SUPPLEMENTAL_VERIFY.json')['status']=='PASS';fit=J(R/'FITS_DONE.json');g=J(R/'G0.json');ind=J(R/'INDEPENDENT.json');sup=J(R/'SUPPLEMENTAL_VERIFY.json');inp=J(R/'INPUTS.json');pro=J(R/'G0_PROFILE.json');sc=[J(v) for v in (R/'SCAN').glob('*.json')];workers=[J(v) for v in (R/'WORKERS').glob('*.json')];pred=pro['scan_estimate_s'];disk=sum(f0.stat().st_size for f0 in R.rglob('*') if f0.is_file());qcheck=rows('NATIVE_DEV_REPLAY');sourceheads=fit['fits'];probes=[v for v in sourceheads if v['arm'] not in HEADS];size=1024**3
    tic=time.perf_counter();cpu=time.process_time();xi=npz(R/'FEATURES/gsm8k_val/42_LEARNED.npz','M','V');profile_sum=float(np.linalg.norm(np.concatenate([xi['M'],np.sqrt(xi['V'])],1),axis=1).sum());cput=time.process_time()-cpu;wallt=time.perf_counter()-tic
    res=dict(cpu_quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),ram_cgroup_bytes=int(Path('/sys/fs/cgroup/memory.max').read_text()),cpu_model=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in s),'CPU'),scan_threads=pro['cpu_threads'],parallel_fit_workers=len(workers),threads_per_fit_worker=1,one_pass_raw_bytes=sum(z['raw_bytes'] for z in sc),G0_sample_bytes=pro['sample_bytes'],G0_sample_s=pro['sample_seconds'],estimated_scan_s=pred,actual_scan_wall_sum_s=sum(z['elapsed_s'] for z in sc),scan_peak_RSS_KiB=max(z['peak_rss_kib'] for z in sc),training_process_RSS_peak_max_KiB=max(v['peak_kib'] for v in workers),six_worker_RSS_sum_upper_bound_KiB=sum(v['peak_kib'] for v in workers),fit_wall_s=fit['elapsed_s'],G0_audit_after_scan_s=g['elapsed_s'],analysis_s=J(R/'EVAL_DONE.json')['seconds'],independent_s=ind['seconds'],current_disk_bytes=disk,projected_disk_with_package_upper_bound_bytes=disk+80*1024**2,free_bytes_pre=inp['space_free'],CPU_summary_probe_seconds=cput,CPU_summary_probe_wall_seconds=wallt,CPU_summary_probe_value=profile_sum,new_gpu_calls=0,new_lm_forwards=0,new_candidates=0,formal_fits=len(sourceheads),probe_epochs=sum(v['epochs'] for v in probes),probe_updates=sum(v['updates'] for v in probes),fsa_epochs=240,fsa_updates=46920)
    res['numeric_active_sum_s']=sum(res[k] for k in ('actual_scan_wall_sum_s','G0_audit_after_scan_s','fit_wall_s','analysis_s','independent_s'));save('RESOURCE_LEDGER.json',res);ck(res['projected_disk_with_package_upper_bound_bytes']<2*size and res['numeric_active_sum_s']<3600,'budget')
    g0=['# P4-SCALE-01 G0 与数值验收','G0 通过后启动 36 个尾部。六个 Task27 原生 MS 前端均配对到同域同来源的 epoch 0。MS 的 64 维初始尾部和 LME 的 32 维初始尾部均来自 Task27 原 checkpoint。四个探针逐位共享该域该来源的 32→186→1 初值。',tab(['域','种子','学习轮','归档 DEV Best','CPU DEV Best','CPU strict Pair','CPU AUROC','最大 logit 误差'],[[z['domain'],z['source'],z['selected_epoch'],f(z['original_report_Best']),f(z['official_R9']),f(z['Pair']),f(z['AUROC']),f(z['max_cpu_score_abs'],'.2e')] for z in qcheck if z['method']=='cpu' and z['state']=='LEARNED']),
    '七个划分的原题、候选、正负对和 R9 归属逐项核对。候选由原题 ID 和候选号唯一定位，原文本、响应、答案键、标签、有效响应 token 位置、offset 及原掩码均有 SHA。训练或开发题文本与三个目标池的 12 组交集均为零。每个正式组按原槽位复原，保留纯标签抽样组。',tab(['划分','原题','候选','同题正负对','R9 组','有效 token','一次读入 GiB'],[[p,v['questions'],v['candidates'],v['pairs'],50*v['questions'] if not p.endswith('_train') else '—',v['tokens'],f(v['raw']['bytes']/size)] for p,v in inp['splits'].items()]),
    f"缓存为 FP16 的末层 RMSNorm 前有效响应状态。分块转 FP32，原投影、仿射 LayerNorm（ε=10⁻⁵）、仿射 128→32 与 ReLU 保持冻结。原 MS 复放采用 sqrt(V+10⁻⁶)，新统计和探针采用 FP64 总体 Std。逐候选 μ=p·a、V=S0²+p·v+ 和 S≥S0 的最大残差分别为 {max(z['FP64_mean_abs'] for z in sc):.3e}、{max(z['FP64_variance_abs'] for z in sc):.3e}、{max(z['FP64_dominance'] for z in sc):.3e}。真实抽样 FP32 均值及 Std 对 FP64 的最大差分别为 {max(z['sampled_FP32_mean_abs'] for z in sc):.3e} 和 {max(z['sampled_FP32_std_abs'] for z in sc):.3e}。单 token、全零、常量、p=0 及 p=1 均已检查。",
    f"在 n≤12 的 {g['mathematics']['enumerated_n_p_K']} 个规模、标签数和 K 组合逐一枚举，含 K=2、K=n、并列稳定次梯度和纯组零梯度。FP64 损失或梯度最大误差 {g['mathematics']['FP64_max_abs']:.3e}，FP32 为 {g['mathematics']['FP32_max_abs']:.3e}。36 个真实 TRAIN 小批完成零更新前反向；各臂初始张量 SHA 和标准化输入随 DRY.csv 保存。补充独立枚举复核实际训练标签组合 {sup['real_label_profiles']} 项，精确预算并列算例最大误差 {sup['tied_subset_error']:.3e}。",
    f"单次从原缓存读 {res['one_pass_raw_bytes']:,} 字节（{res['one_pass_raw_bytes']/size:.2f} GiB），读取中逐文件验证 SHA。G0 实测样本 {pro['sample_bytes']:,} 字节 / {pro['sample_seconds']:.2f} 秒，预测扫描 {pred:.1f} 秒，七份扫描合计 {res['actual_scan_wall_sum_s']:.1f} 秒。扫描用 6 个 CPU 线程，实测峰值 RSS {res['scan_peak_RSS_KiB']/1024**2:.2f} GiB。6 个单线程拟合 worker 并行，最大单进程 {res['training_process_RSS_peak_max_KiB']/1024**2:.2f} GiB，各进程各自峰值之和上界 {res['six_worker_RSS_sum_upper_bound_KiB']/1024**2:.2f} GiB。系统限额 {res['cpu_quota']}，可用内存上限 {res['ram_cgroup_bytes']/size:.1f} GiB。G0 预估未压缩摘要 {pro['predicted_persistent_features_bytes']/size:.2f} GiB，额外文件预留 {pro['extra_reserved_bytes']/size:.2f} GiB。正式训练 {res['fit_wall_s']:.1f} 秒，数值阶段活跃用时合计 {res['numeric_active_sum_s']/60:.2f} 分钟。独立复核前后使用的新磁盘、包含便携包后的实测增量见 COMPLETE.json。"]
    md('G0_REPORT.md',g0)
    out=['# P4-SCALE-01 跨规模关键复现与原生算法对照','2026-11-30 · Qwen2.5-Math-1.5B 与 Qwen2.5-Math-7B · 三个冻结候选池。所有主表成绩为百分数，差值和区间为百分点。','## 主要结果',
    'QM1.5 上，FSA-K8 相对 Pair-MS 在 SVAMP 的提升为 +1.770 pp，同时 95% 区间 [+1.210, +2.363]，达到预注册跨域标准。GSM8K 提升 +1.903 pp，MATH 提升 +0.463 pp，后者区间 [−0.562, +1.524] 支持第二训练域保持。两种统计量的 LEARNED 探针在三个基准的 strict Pair 均超过 INIT，六项同时区间的下界均高于 +1 pp。',
    '固定 FSA 头换入 S0 后，三池都达到预定的 −1 pp 非劣界。SVAMP 压缩下的 FSA−P 为 +1.274 pp，区间 [+0.658, +1.933]。交互 J0 为 −0.496 pp，区间 [−1.167, +0.137] 跨过零并越出 −1 pp 等效边界。QM7 已有的正向交互证据在 QM1.5 上未复现。结论限于同一 Qwen2.5-Math 家族、现有生成候选和三组真实来源。','## 两种骨干的六张原生主表',
    'A 的 1、2、4、8 均使用同一官方 R9 槽位前缀，每题 50 组。MATH 请求 8 时实际 4–8。All 每题用全部有效候选。最高分并列按正确比例，严格 Pair 同分计 0，候选级 AUROC 同分计半。SC 对答案键计票，最高票并列取最小候选号所属答案；SC 和 Oracle 的 Pair/AUROC 无逐候选排序。Oracle 用到了组内真实标签，单列为上限。所有训练方法先题等权，再按来源等权；确定性方法只有一份得分。']
    main=rows('NATIVE_MAIN_A');rms=rows('NATIVE_RM_A')
    for bb in BBS:
        for p in POOLS:
            pool=[r for r in main if r['backbone']==bb and r['pool']==p];mrm=[r for r in rms if r['backbone']==bb and r['pool']==p];h=['方法','Best@1','@2','@4','@≤8' if p==POOLS[2] else '@8','All','严格 Pair','AUROC','参数与资源口径'];ls=sorted(pool,key=sortrow)
            def show(rr):return tab(h,[[r['method']]+[f(r[key]) for key in ('Best1','Best2','Best4','Best8','BestAll','Pair','AUROC')]+[param(r)] for r in rr])
            out.extend([f'### {bb} · {p}（{ls[0]["questions"]} 题，{ls[0]["candidates"]} 个候选）',show(ls),'同期近规模独立奖励模型，共享该池的候选和抽样组。',show(mrm)])
    out.extend(['QM1.5 的 CLUE-all 与 SG-LDSV 同层 L28 各在三池缺少可核原生评分，六个单元保留 NA。SG-LDSV 是团队发表于 Neurocomputing 的既有方法。QM1.5 SWIFT L28 原件明确为 block 28、hook 27、全响应 token，L21 另有原生归档。QM7 MATH SWIFT L28 的 Best、Pair、AUROC 分别为 62.147、57.852、67.163；旧表星号含义未定位。CLUE WO03/06 为补充版本。LiLaVe 使用树模型，资源台账记录可追溯的树数、节点和字节。独立 RM 采用同期、相近规模预定名单，Skywork 为 8B。Eurus 的 MATH 旧舍入表 59.990/69.060/76.090 保留在原档，主表沿用封存统一复算值。','## QM1.5 新训练与固定头四条件'])
    for file,title in [('QM15_FSA_MAIN','固定同一已学习前端，比较两种损失'),('QM15_READABILITY','前端状态与统计可读性'),('QM15_BRIDGE','分别固定已选权重和完整 F 的 TRAIN 定标')]:
        rr=rows(file);out.extend(['### '+title,tab(['基准','条件','Best@1','@2','@4','@8／≤8','All','严格 Pair','AUROC'],[[L[r['pool']],r['method']]+[f(r[k]) for k in ('Best1','Best2','Best4','Best8','BestAll','Pair','AUROC')] for r in rr])])
    out.append('## 同题配对主家族与 QM7 原档')
    for n,title in [('A3','A · FSA−P，官方请求 8 Best'),('B6','B · 各统计量 LEARNED−INIT，strict Pair-Macro'),('C5','C · 固定头两点压缩，官方请求 8 Best')]:
        rr=rows('PRIMARY_'+n);out.extend(['### '+title,tab(['基准','预定比较','QM1.5 点值 [同时 95% 区间]','按预定阈值裁决','QM7 原点值 [原同时区间]','QM7 原家族'],[[L[z['pool']],z['contrast'],ci(z),z['decision'],ci(z,True),z['QM7_source']] for z in rr])])
    out.extend(['A、B、C 独立使用各自 m=3、6、5。三池复用 PCG64 的 102025、202025、302025 与父档 10,000 行索引，按原题配对，取 0.025/m 与 1−0.025/m 分位数。裁决基于未舍入端点。表内 QM7 的区间按各父档原家族引用，特别是 V72 为同时 97.5%。','### 两种规模的净增益差',
    tab(['基准','(FSA−P)QM1.5 − (FSA−P)QM7 [逐项 95%]'],[[L[z['pool']],ci(z)] for z in rows('CROSS_SCALE')]),'两种骨干虽共用原题和候选，表示层、宽度、前端学习历程同时变化。跨规模差异只作同题配对的描述。监督前端同时受优化、标签及正则化影响。', '## QM7 原六臂消融与预算'])
    six=rows('QM7_SIX_ARMS');out.append(tab(['基准','训练臂','Best@8／≤8','严格 Pair','AUROC'],[[L[z['pool']],z['arm'],f(z['Best']),f(z['Pair']),f(z['AUROC'])] for z in six]));mat=rows('TRAIN_EVAL_K_MATRIX_QM7')
    out.append('训练预算 × 推断预算矩阵使用原封存 A 口径，全题集；四个 K 臂共有一个 64→96→1 结构。')
    for p in POOLS:
        out.extend(['### '+L[p],tab(['训练臂','@1','@2','@4','@8／≤8','All'],[[k]+[f(next(v['Best'] for v in mat if v['pool']==p and v['scope']=='all' and v['form']=='A' and v['arm']==k and v['k']==j)) for j in ('1','2','4','8','All')] for k in ('K2','K4','K8','KAll')])])
    out.append('### 完整 F 与两点 H0 的 FSA−P 预算增益（pp）')
    qb=rows('QM7_BRIDGE_BUDGETS');ib=rows('INTERNAL_BUDGETS');effects=[]
    for bb,p in product(BBS,POOLS):
        for inp_ in ('F','H0'):
            zz=[]
            for k in ('1','2','4','8','All'):
                if bb=='QM7':vv={r['head']:float(r['point']) for r in qb if r['pool']==p and r['scope']=='all' and r['source']=='equal' and r['form']=='A' and r['metric']=='Best' and r['k']==k and r['input']==inp_}
                else:vv={r['method'].split('/')[1]:float(r['Best']) for r in ib if r['pool']==p and r['scope']=='all' and r['form']=='A' and r['k']==k and r['method'].startswith(inp_+'/')}
                zz.append(vv['FSA']-vv['P'])
            effects.append([bb,L[p],inp_]+[f(z,'+.3f') for z in zz])
    out.append(tab(['骨干','基准','输入','@1','@2','@4','@8／≤8','All'],effects))
    out.append('## 压缩改变了哪些选择')
    tx=rows('TRANSITIONS');sel=['net','abs_change','wrong_to_correct','correct_to_wrong','same_label_new_unique','tie_either','original_cross_gap','relative_actual'];out.append(tab(['基准','头','净变 pp','绝对变 pp','错→对 %','对→错 %','同标签换唯一赢家 %','任一并列 %','原跨标签间隔','相对分差变化'],[[L[p],arm]+[f(float(next(v['point'] for v in tx if v['pool']==p and v['source']=='equal' and v['arm']==arm and v['metric']==k))*(100 if i<6 else 1)) for i,k in enumerate(sel)] for p,arm in product(POOLS,HEADS)]));out.append('组内净变取 b_H0−b_F，绝对变取其绝对值，并列以最高分集合中正确候选的比例计。赢家与原最高异标签候选的相对分差变化使用实际 FP32 评分。混合组按原协议先在有值组内归约；逐题向量、原组赢家、D=p·v+、(S−S0)/训练分母、实际分数位移和路径积分恒等式均可在服务器核验。')
    out.extend(['## 数据血缘、训练与复核', 'GSM8K 与 SVAMP 用 Qwen2-1.5B 生成，上限 512 token；MATH 用 Qwen2-7B 生成，上限 1024。每题原请求 16 个候选，seed 42、temperature 1、top-p 0.95。表示取 Qwen2.5-Math。GSM 训练头评价 GSM8K_FIXED 与跨域 SVAMP_OOD，MATH 使用本域训练头。固定 16 候选交集依次为 916、744、16 题，MATH 另在 330 道至少八候选题比较固定 1/2/4/8；主曲线与子集曲线分别作图。',
    'QM1.5 revision 4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2，28 层、hook 27、1536 维、最终 RMSNorm 前响应。六个 Task27 MS 的学习轮按原 DEV strict Pair 最早最优选择；两域种子均为 42、123、456，GSM 为 1/1/1，MATH 为 1/3/1。64 维尾部初值来自该 MS 的 epoch 0，32 维探针来自同域同种子的 Task27 LME epoch 0。QM1.5 前端 200,992，主读出合计 207,329，新增头 6,337；单探针头 6,325。QM7 主读出 469,473，冻结主干另计。',
    '每臂自行以 TRAIN 候选均值及总体 Std 定标，分母 <10⁻⁶ 换成 1。F/P 与 F/FSA 输入、题序和初值逐位一致。主头 AdamW lr 0.001、wd 0.0001、clip 1、20 轮，每批 8 题，末批除以 8。FSA 在每次评分后按类内分数排序并依组合数加权，K=min(8,n)，同分按稳定候选号。每轮只以 DEV 官方 R9 Best@8 最早最高选轮。探针每批 32 个真实题内正负对，按 P08 原五套顺序，最多五轮、patience 2，用 DEV strict Pair 最早最高选轮。H0 共 18 条目标评分，仅替换后 32 列；每个头复用其原定标和已选权重。',g0[4],g0[5],g0[-2],g0[-1],
    f"独立进程逐位复算 {ind['selected_heads']} 个已选头、{ind['epoch_dev_replays']} 条逐轮 DEV 流、{ind['new_target_streams']} 条正式候选评分，并核对 {ind['external_source_streams']} 条原生外部来源流。逐题前缀与精确无放回排名公式的最大差为 {ind['max_per_question_error']:.3e}。三组主区间 14 项及三个跨规模逐项区间均独立复算。v93 明示的 {sup['rounded_anchors']} 个外部显示锚点在原舍入精度内一致。",
    '### 同期独立奖励模型的历史成本'])
    cc=[z for z in rows('PARAMETERS_AND_COSTS') if z['method_id'] in RMS];out.extend([tab(['模型','池','完整参数','候选聚合','原测设备','原池秒'],[[z['method'],L[z['pool']],f"{int(z['deployment_parameters']):,}",z['reward_readout'],z['hardware'],f(z['historical_cost'],'.1f')] for z in cc]),'三个 RM 均使用外部偏好监督，并在项目中冻结。按完整候选的原生标量取最高分，各只计算一份归档评价。无法定位的原测硬件或墙钟写 NA；训练中心标量、树模型字节和神经网络参数分别记账。所有多预算外部差的区间均为逐项 95%。',
    '### 交付与审查边界','NATIVE_MAIN_A.csv 和 NATIVE_RM_A.csv 为上述六表和奖励模型对照。FIXED16.csv、MATH_FIXED8.csv 和 NATIVE_BUDGETS_A_B.csv 保存共同题子集与精确 B；COVERAGE.csv 保存实际组大小及纯组计数。其余表覆盖模型、来源、初始化、逐轮训练、压缩诊断、缺口及逐项区间。PDF 和 PNG 分别绘制 A、B、两个骨干、固定 16 及 MATH 固定八候选。原逐题、逐组、逐候选与权重在 P4-SCALE-01 服务器目录，SHA256SUMS 给出可核引用。'])
    md('P4_SCALE_01_REPORT.md',out);md('PAPER_TABLES.md',['# P4-SCALE-01 中文论文数值表','主表、预定主区间与消融表的单位和比较口径随表保留。']+out[6:out.index('## 数据血缘、训练与复核')])
    md('REPRODUCE.md',['# P4-SCALE-01 复核说明','正式目录为 /root/autodl-tmp/SGLDSV_REDO_R1/experiments/P4-SCALE-01。根目录的 INPUTS.json、ASSETS_LINEAGE.csv、SOURCE_REPLAY.csv 与 COMPLETE.json 指定原件、SHA 和发布状态。原始缓存仅扫描一次。','在正式目录执行 `sha256sum -c SHA256SUMS`。便携包解压后执行 `sha256sum -c PORTABLE_SHA256SUMS`。完整复核使用现有服务器摘要、已训练权重和原归档，以 CUDA_VISIBLE_DEVICES=-1 及 OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1 的环境运行 verify93.py。对已封存数据做再次复核时在独立目录引用其只读副本。','计算顺序为 scan93.py → train93.py（含 G0 和六个独立单线程 worker）→ metrics93.py、eval93.py → verify93.py → supp93.py → publish93.py → seal93.py。metrics93.py 仅复放旧流，可提前执行。包内不含大缓存和题目文本。G0.json 锁定原任务、输入、训练代码和所有 36 次拟合；TRAIN_DEV_DIAGNOSTICS.csv、FIT、SELECTED、NORMS 复现 DEV 选轮；SCORES、QUESTION、GROUP_DETAIL 保存可审查的正式结果。','G0 数值路径按真实任务资产确定。A 使用固定 R9；B 按候选最高分并列块精确计算均匀无放回子集的期望。A@1 对全部方法逐题严格相同，All 的 A/B 一致。SC 仅有组级选择。主家族独立校正。数值比较的公差、真实枚举与逐项原始误差见 G0_REPORT.md 和 INDEPENDENT.json。'])
    md('FAILURE_LOG.md',['# 运行与修复记录','原始缓存扫描一次成功，六个实际训练单元合计 36 次拟合。独立复核首次启动时，服务器 Python 环境没有 SciPy。随后将 AUROC 的独立实现改为 NumPy 平均秩，对同分求平均；第二次独立复核通过。此修订只涉及复核器，没有重复拟合或扫描原缓存。G0 前微调的原生 DEV 容差与所有旧脚本保存在 AMENDMENTS，下属日志记录实际执行。'])
    figs()
if __name__=='__main__':
    from itertools import product
    write()
