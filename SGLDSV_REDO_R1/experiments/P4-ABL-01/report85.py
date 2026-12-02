from paper85 import *
import shutil
def main():
    ab=readcsv(R/'ABLATION_MAIN.csv');pr=readcsv(R/'PRIMARY_SIM9.csv');bud=readcsv(R/'BUDGET_ABSOLUTES.csv');fit=J(R/'FITS_DONE.json');ig=J(R/'INDEPENDENT_REPLAY.json');g0=J(R/'G0.json');require=ig['status']=='PASS';assert require
    arms=['K2','K4','K8','KAll','AllPos','MC'];names=dict(K2='FSA-K2 / P96',K4='FSA-K4',K8='FSA-K8 / FSA96',KAll='FSA-KAll',AllPos='FSA-AllPos',MC='FSA-MC');methods=[(m,m) for m in arms]
    drawcurves(bud,methods,'all','Best','budget_A','Official nested group prefixes and full pools');drawcurves(bud,methods,'n16','Best','budget_fixed16','Common questions with 16 valid candidates')
    ks=['1','2','4','8','All'];fig,axs=plt.subplots(1,3,figsize=(12,3.3));use=['K2','K4','K8','KAll']
    for ax,p in zip(axs,POOLS):
        vals=np.array([[float(next(r['Best'] for r in bud if (r['pool'],r['scope'],r['arm'],r['form'],r['k'])==(p,'all',m,'A',k))) for k in ks] for m in use]);ax.imshow(vals,aspect='auto',vmin=35,vmax=85,cmap='Blues')
        for i,j in np.ndindex(vals.shape):ax.text(j,i,f'{vals[i,j]:.1f}',ha='center',va='center',color='white' if vals[i,j]>64 else '#17212b',fontsize=8)
        ax.set_xticks(range(len(ks)),ks);ax.set_yticks(range(4),use);ax.set_title(p.replace('_FIXED',''));ax.set_xlabel('Inference budget')
    axs[0].set_ylabel('Training objective');fig.tight_layout();fig.savefig(dest('FIGURES/train_eval_heatmap.pdf'),bbox_inches='tight');plt.close(fig)
    cc=readcsv(R/'TRAIN_DEV_DIAGNOSTICS.csv');cost=readcsv(R/'RANK_WEIGHT_DIAGNOSTICS.csv')
    def lookup(pool,arm):return next(q for q in ab if q['pool']==pool and q['arm']==arm)
    def mean(rows,field):return np.mean([float(x[field]) for x in rows])
    tab=mdtable(['训练目标','GSM8K','SVAMP OOD','MATH'],[[names[a]]+[' / '.join(num(lookup(p,a)[m]) for m in ['Best','Pair','AUROC']) for p in POOLS] for a in arms])
    main9=mdtable(['基准','K8 减去','差值及同时 95% 区间，百分点','按未舍入端点判读'],[[v['pool'],v['right'],interval(v),mark(v)] for v in pr])
    dr=[]
    for a in arms:
        for ds in ['gsm8k','math']:
            tr=[v for v in cc if v['domain']==ds and v['arm']==a and v['split']=='train'];dv=[v for v in cc if v['domain']==ds and v['arm']==a and v['split']=='val']
            dr.append([ds,names[a]]+[num(mean([v for v in tr if v['state']==s],'loss_K8'),4) for s in ['selected','last']]+[num(mean([v for v in dv if v['state']==s],'official_DEV_Best')) for s in ['selected','last']])
    hh=[]
    for ds in ['gsm8k','math']:
        for a in ['K2','K4','K8','KAll','AllPos']:
            rows=[v for v in cost if v['domain']==ds and v['arm']==a];cnt=[int(v['questions']) for v in rows]
            hh.append([ds,a]+[num(np.average([float(v[f]) for v in rows],weights=cnt),3) for f in ['pair_HHI','pos_top','neg_top','effective_pairs']])
    chosen=mdtable(['域','新臂','42','123','456'],[[ds,a]+[next(r['selected_epoch'] for r in fit['fits'] if (r['domain'],r['arm'],r['source'])==(ds,a,s)) for s in SEEDS] for ds in ['gsm8k','math'] for a in ['K4','KAll','AllPos']])
    parent=[r for r in readcsv(R/'PARENT_INTERVALS.csv') if r.get('field')=='Best' and r.get('source','equal') in ('','equal') and r['contrast'] in ('FSA-P','FSA-MC','MC-FSA')];partext=mdtable(['原家族文件','基准','原对比方向','差值及原同时区间，百分点'],[[v['original_family'],v['pool'],v['contrast'],f"{float(v['delta_pp']):+.3f} [{num(v['lo_pp'])}, {num(v['hi_pp'])}]"] for v in parent])
    comp=[r for r in readcsv(EX/'P4-EXT-01/BENCHMARK_MAIN.csv') if r['method_id'] in ('T','L')];table('COMPETING_OBJECTIVES.csv',comp)
    ful=mdtable(['基准','原题','完整 16 候选题','严格 ≥8 的 MATH 题'],[[p,SIZE[p][0],n,330 if p==POOLS[-1] else '—'] for p,n in zip(POOLS,[916,744,16])])
    rep=['# P4-ABL-01　FSA 训练预算与正例竞争消融','两训练域采用同一个 QM7 冻结表示，每域三个固定来源。SVAMP 上，K8 相对 K4 和 AllPos 均有正向差异，两个同时区间的下界都低于 +1 个百分点。GSM8K 的 K4 与 K8 落在预设 ±1 个百分点等效带内。三个基准没有建立 K8 相对 KAll 的实用优势，也没有支持更换固定主方法。','## 官方请求 8 的原生结果','每格依次为 Best、严格 Pair-Macro 和候选级 AUROC，单位为百分数。三来源先分别计分再等权。每题 50 组内最高分并列按正确比例，每题等权，Pair 同分得 0，AUROC 同分得半分。MATH 由本域头评估。',tab,'## 九项预锁比较','每池沿用父文件的 10,000 次原题配对重抽。种子分别为 102025、202025、302025。双侧分位点为 0.025/9 和 1−0.025/9。结论以未舍入区间判断。',main9,'GSM8K 的 K8−AllPos 仍容许超过 1 个百分点的反向效应。MATH 的三个区间均跨零。SVAMP 的 K8−KAll 在等效带内，K8−AllPos 的正向差异支持在该池使用组内最高正例。K8 特异性的证据随数据池变化。','## 已封存的原比较',partext,'原 FSA-01 与 FSA-02 的家族分开保留。T 与 L 属于其他竞争损失，另见 COMPETING_OBJECTIVES.csv。','## 候选预算与选轮','A 取同一 R9 原槽位前 1、2、4、8，All 取每题全部有效候选。B 对均匀无放回子集按同分块精确边缘化。@1 每种口径的选择损失为零。单独 SC 见 SC_REFERENCE.csv。完整候选均为混合题，All 的 Oracle 为 100%。MATH 的 16 题子集仅作辅助。',ful,'TRAIN_EVAL_K_MATRIX.csv 和 FIGURES/train_eval_heatmap.pdf 分开给出训练预算与推断预算；FIGURES/budget_A.pdf 和 budget_fixed16.pdf 给出所有六臂的曲线。AUX_BUDGET_EFFECTS.csv 含相对 K8、P96 的逐项 95% 区间，未作跨预算同时校正。子集以相同种子在其原题内重抽。',chosen,'## 训练与梯度诊断','两域每个新臂均训练 20 轮，保留原始 AdamW、有效批量 8、末批除以 8、真实初值与题序。每轮以固定 DEV Best@8 选取最早最高轮，所有头均有 6,337 个尾部参数；加冻结前端为 469,473 个读出参数。各臂的实际损失计算量不同。',mdtable(['训练域','训练目标','选中轮 TRAIN L8','末轮 TRAIN L8','选中轮 DEV Best','末轮 DEV Best'],dr),'TRAIN_DEV_DIAGNOSTICS.csv 同时提供五种共同损失、TRAIN/DEV 均匀 Best@8、DEV 官方 R9 Best、梯度范数和分数尺度。TRAIN 没有官方 50 组 R9，均匀期望给出可重复的训练诊断。下表按训练题等权汇总组合权重。有效正负对数为每题 1/HHI 后求均值。',mdtable(['域','臂','对权重 HHI','首正权重','首负权重','有效对数'],hh),'KAll 每题仅一个正负对直接参与，AllPos 与 K8 保留相同负例边际，同时令所有正例等权。RANK_WEIGHT_DIAGNOSTICS.csv 列出所有实际题型、混合数与梯度支持。组合权重描述损失本身。','## 验收与复现',f"零更新 G0 检查 {g0['math']['enumerated_n_p_K']} 个合成设定、{g0['profiles']} 个真实候选规模/标签数/预算组合和 18 个真实训练小批。FP64 最大绝对误差 {g0['math']['FP64_max_abs']:.2g}，FP32 为 {g0['math']['FP32_max_abs']:.2g}。18 次新拟合共 360 轮、70,380 次更新。独立进程重建定标与头部，逐位核对 54 条目标分数流、720 条 DEV 逐轮分数流，复算九项区间。题级向量最大绝对误差 {ig['maximum_question_vector_error']:.2g}。",'完整逐轮权重、优化器、分数及批次日志在 AutoDL 的 P4-ABL-01/FIT。结果包包含所有汇总、逐题多预算向量、图表、核验程序与 SHA 清单。原题 bootstrap 索引与父归档按哈希引用。']
    dest('P4_ABL_01_REPORT.md').write_text('\n\n'.join(rep)+'\n')
if __name__=='__main__':main()
