from extcore85 import *
from paper85 import num,mdtable,interval,mark,drawcurves
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt,shutil
NAME={'FSA96':'FSA96','P96':'Pair-MS / P96','Majority':'SC（多数答案）','E__QM':'Endpoint','CL__QM':'CLUE-last','CA__QM':'CLUE-all','OC__QM':'CLUE WO03/06','HS__QM':'HSRM 步骤边界','SW21__QM':'SWIFT / ELHSR L21','SW28__QM':'SWIFT L28 Full','LiLaVe__QM':'LiLaVe 论文重实现','SG21__QM':'SG-LDSV 原生 L21','SG28__QM':'SG-LDSV 同层 L28','QwenPRM':'Qwen2.5-Math-PRM-7B','Flux7':'ReasonFlux-PRM-7B','Flux15':'ReasonFlux-PRM-1.5B','Eurus':'Eurus-RM-7B','Intern':'InternLM2-1.8B-Reward','DeepSeek':'RLHFlow DeepSeek 8B ORM','Mistral':'RLHFlow Mistral 8B ORM','Skywork':'Skywork-Reward-Llama-3.1-8B','FsfairX':'FsfairX-LLaMA3-RM-v0.1','HMR':'HMR','WRF':'WRF'}
def make_figures(rows):
    methods=[('FSA96','FSA'),('FSA96+SC','FSA + SC'),('Majority','SC'),('E__QM','Endpoint'),('HS__QM+SC','HSRM + SC'),('QwenPRM','Qwen PRM')]
    for scope,tag in [('all','all'),('n16','fixed16')]:
        for metric in ('Best','selection_loss'):drawcurves(rows,methods,scope,metric,'budget_'+tag+'_'+metric,'Nested prefixes / '+scope)
    groups=[['FSA96','P96','Majority','E__QM','CL__QM','CA__QM','OC__QM'],['HS__QM','SW21__QM','SW28__QM','LiLaVe__QM','SG21__QM','SG28__QM'],list(RM[:5]),[*RM[5:],'HMR','WRF']]
    with PdfPages(dest('FIGURES/all_methods_by_resource.pdf')) as pdf:
        for scope in ['all','n16']:
            for metric in ['Best','selection_loss']:
                for g in groups:
                    fig,axes=plt.subplots(2,3,figsize=(13.2,6.2),sharey=True);ks=['1','2','4','8','16' if scope=='n16' else 'All'];handles={};short={'Majority':'SC','DeepSeek':'RLHFlow DeepSeek','Mistral':'RLHFlow Mistral'}
                    for row,mode in enumerate(['native','fusion']):
                        for j,p in enumerate(POOLS):
                            ax=axes[row,j]
                            for i,m in enumerate(g):
                                key=m if mode=='native' else m+'+SC';s={r['k']:r[metric] for r in rows if (r['pool'],r['scope'],r['method'],r['form'])==(p,scope,key,'A')};v=[float(s[k]) if k in s and s[k]!='NA' else np.nan for k in ks]
                                if not np.isfinite(v).any():continue
                                label=short.get(m,m.replace('__QM',''));line,=ax.plot(range(5),v,'o-',ms=3,lw=1.6,color=plt.cm.tab10(i),label=label);handles[label]=line
                            ax.set_xticks(range(5),ks);ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
                            if row==0:ax.set_title(p.replace('_FIXED',''))
                            if j==0:ax.set_ylabel(mode+' '+('Best (%)' if metric=='Best' else 'loss (pp)'))
                    fig.suptitle('Official A / '+scope+' / '+('Best' if metric=='Best' else 'Oracle minus Best'));fig.legend(handles.values(),handles.keys(),loc='lower center',ncol=7,frameon=False);fig.tight_layout(rect=(0,.09,1,.94));pdf.savefig(fig);plt.close(fig)
def main():
    rows=readcsv(R/'FUSION_MAIN.csv');pr=readcsv(R/'FUSION_PRIMARY_SIM9.csv');ext=readcsv(R/'FUSED_EXTERNAL_CONTRASTS.csv');bud=readcsv(R/'FUSION_BUDGET_ABSOLUTES.csv');param=[r for r in readcsv(E/'PARAMETERS_AND_COSTS.csv') if r['method_id'] in ALL];table('PARAMETERS_AND_COSTS.csv',param);inv=readcsv(E/'INVENTORY.csv');gens=J(R/'GENERATION_IDENTITY.json');stream=[]
    for r in inv:
        if r.get('method_id') not in ALL or r.get('pool') not in POOLS:continue
        ds={'GSM8K_FIXED':'gsm8k','SVAMP_OOD':'svamp','MATH_FIXED':'math'}[r['pool']];r=dict(r);r.update(generator=gens[ds]['generator'],generator_revision='原生成收据仅记模型目录',generator_evidence=gens[ds]['evidence']['path'],generator_sha=gens[ds]['evidence']['sha256']);stream.append(r)
    table('NATIVE_SOURCE_LINEAGE.csv',stream);other=[r for r in readcsv(E/'BENCHMARK_MAIN.csv') if any(r['method_id'].endswith('__'+b) for b in ['LM','QB','Q15','LB'])];table('OTHER_BACKBONES_NATIVE_AND_LEGACY.csv',other)
    table('HMR_WRF_PUBLISHED_NATIVE_GROUPS.csv',[dict(pool=p,**v) for p in POOLS for v in readcsv(E/f'NATIVE/{p}_published.csv')])
    truth=J(R/'TARGET_BINDINGS.json');geo=[]
    for p in POOLS:
        bound=npz(E/f'BINDINGS/{p}.npz','questions','question','candidate_id','labels','answer_code','groups','n');pack('GROUPS/'+p+'.npz',**bound)
        q=npz(R/f'QUESTION/{p}.npz');pack('OFFICIAL_Q/'+p+'.npz',**{k:v for k,v in q.items() if k=='questions' or k.endswith('/A/8')})
    groups={m:next((r['deployment_parameters'] for r in param if r['method_id']==m and r['deployment_parameters'] not in ['','NA']), 'NA') for m in ALL}
    grp=lambda m:'独立 RM/PRM' if m in RM else '原生组选择' if m in ('HMR','WRF','Majority') else '本文读出' if m=='FSA96' else '内部 Pair' if m=='P96' else '既有 SG-LDSV' if m.startswith('SG') else '同骨干或原指定层'
    def get(m,p):return next(v for v in rows if (v['method'],v['pool'])==(m,p))
    def trip(m,p):return ' / '.join(num(get(m,p)[v]) for v in ('native_Best','native_Pair','native_AUROC'))
    def fulltable(ms):return mdtable(['配置','资源类别','GSM8K','SVAMP OOD','MATH'],[[NAME[m],grp(m)]+[trip(m,p) for p in POOLS] for m in ms])
    def ft(ms):return mdtable(['配置','源域 α，GSM / MATH','GSM8K','SVAMP OOD','MATH'],[[NAME[m],num(get(m,POOLS[0])['alpha'],1)+' / '+num(get(m,POOLS[2])['alpha'],1)]+[' / '.join([num(get(m,p)['native_Best']),num(get(m,p)['fused_Best'])]) for p in POOLS] for m in ms])
    outex=[]
    for r in ext:outex.append([r['pool'],NAME[r['right'][:-3]],interval(r),mark(r)])
    pd=[v for v in readcsv(R/'FUSION_AUX_EFFECTS.csv') if v['k']=='8' and v['scope']=='all' and v['left']=='FSA96+SC' and v['right'][:-3] in RM];table('RM_FUSION_CONTRASTS_POINTWISE.csv',pd);be=[dict(resource_category=grp(m),parameters=groups[m],**get(m,p)) for m in ALL for p in POOLS];table('PAPER_NATIVE_AND_FUSION.csv',be)
    ind=J(R/'INDEPENDENT_REPLAY.json');make_figures(bud)
    rr=mdtable(['数据池','比较对象','FSA+SC 减去比较对象，百分点 [同时 95% 区间]','判读'],[[v['pool'],{'FSA96':'FSA','Majority':'SC','P96+SC':'P96+SC'}[v['right']],interval(v),mark(v)] for v in pr])
    text=['# P4-EXT-02　外部算法的多候选预算与答案共识融合','采用同批候选及原 HSRM 的答案共识规则后，FSA 的官方 Best 在 GSM8K 从 76.282% 升至 78.546%，在 SVAMP 从 73.425% 升至 77.447%。两个数据池的增益均通过预设 +1 个百分点实用门槛。MATH 从 71.567% 到 72.467%，相对原生 FSA 的同时区间跨零。三池的融合均高于单独多数答案。独立 QwenPRM 三池的原生与融合点估计均高于 FSA+SC。','## 原生验证','每格依次为官方 Best@8、严格 Pair-Macro、候选级 AUROC（%）。GSM8K、SVAMP 固定 8 个候选。MATH 340 道题按原有 4–8 个候选评价。每题 50 组等权、题等权、真实来源等权。组方法的 Pair/AUROC 无定义。',fulltable(['FSA96','Majority',*LIGHT]),'独立奖励模型使用整个附加模型权重与外部监督。HMR 和 WRF 使用原组选择输出。',fulltable([*RM,'HMR','WRF']),'## 源域系数与融合','下表是原生 Best / 融合 Best（%）。每个方法在 GSM 和 MATH 各用 11 个候选系数，三来源方法共享一个系数，确定性方法只有一条原始分数流。GSM 所选值原样用于 SVAMP。',ft(['FSA96',*LIGHT]),'### 内部 Pair 对照',ft(['P96']),'### 独立资源参照',ft(RM),'QwenPRM 在 GSM 域选择 α=1，GSM8K 与 SVAMP 的融合分数复现原生。MATH 的 QwenPRM 从 77.912% 到 77.253%。在同一规则下融合也可能降分。RM_FUSION_CONTRASTS_POINTWISE.csv 分开给出与合格独立 RM+SC 的逐项 95% 区间。','## 预锁家族','主家族与外部竞争家族分别采用每池 100,000 次原题配对 bootstrap，PCG64 种子依次为 102025、202025、302025。各池前 10,000 次与原索引逐位相同。9 项与 21 项分别用 0.025/m 和 1−0.025/m 百分位。辅助比较用前 10,000 次或同种子子集原题，给逐项区间。',rr,'在相同共识规则下，FSA 比 Pair 的增量在 GSM8K 为正、在 SVAMP 达到实用优势、在 MATH 仍未定向。',mdtable(['数据池','外部或既有对照 + SC','FSA+SC 点差与 21 项同时区间','判读'],outex),'对七个合格轻量或既有读出，GSM8K 的七个同时区间均为正。SVAMP 的 LiLaVe+SC 点估计略高于 FSA+SC，两者区间跨零。MATH 的 CLUE-last 和 CLUE-all 均选 α=0，输出相同；其入族配置的原评分不同，两个预锁项均保留。','## SC 规则、旧结果与缺口','先在当前组内分别对原分数、规范答案票数占比做 min–max 归一化，常数列记零。融合分为 α×原分数项＋(1−α)×票数项。最高分并列取正确比例。独立 SC 在最高票答案并列时取最小候选 ID 所属答案，所以 α=0 与独立 SC 可不同。未解析答案保留独立 ID。GSM8K、SVAMP、MATH 分别有 3、0、2 个同答案键但标签有冲突的题内答案组，全数按原规则计分。','源域 DEV 逐候选分数确认的配置共 14 个，包括 FSA、P96、七个轻量或既有对照、五个独立 RM。SWIFT L21/L28、WO03/06 原适配 CLUE、两种 RLHFlow ORM、Skywork、FsfairX 均缺可核对的完整源域标量。HMR/WRF 为组方法。FsfairX 额外缺 SVAMP 原生分数。原 CLUE+SC 对应 WO03/06，冻结的 Best 为 68.643 / 61.934 / 67.107；原 HSRM+SC 为 76.766 / 73.297 / 70.037。两组旧结果均按来源与原题向量复放。旧 CLUE 的 DEV 网格可引用，其余预算的新统一融合保留 NA。','原 SWIFT L28 正式报告和数值表中，QM7 的 MATH 正式 Best 为 62.147%，Pair 为 57.852%，AUROC 为 67.163%。原数值行无星号，也未找到用户旧表星号的对应注释。建议稿件引用数值并将星号含义留为未核实。','## 多预算与资源','A 在相同的原随机槽位上取前 1、2、4、8 个有效候选，All 使用该题全部候选。每次重新计算投票和归一化。B 对单候选读出按分数并列块精确计算。所有可用方法的 @1 选择损失均为零。HMR、WRF 只使用成员一致的 A@8 和 All，旧原生独立抽样另表。完整 16 候选子集分别有 916、744、16 题，MATH 有 330 题满足 n≥8。GROUP_COVERAGE.csv 给出每个预算的纯组与混合组数量。All 的 Oracle=100% 适用于已保留的混合题。','预算绝对值、Oracle−Best、跨预算点差和逐项区间见 FUSION_BUDGET_ABSOLUTES.csv、CROSS_K_EFFECTS.csv。GROUP_TRANSITIONS.csv 列出各来源组的完全纠错、完全失误、分数并列下的正负正确率变化。FIN​AL'.replace('FIN​AL','FIGURES/all_methods_by_resource.pdf 按资源类别给出全体与固定 16 子集的完整曲线，缺值留空。'),'FSA 拟合尾部有 6,337 个权重，包含已有学习前端的部署读出为 469,473，另计冻结 QM7 骨干。独立 PRM/RM 要加载额外模型。SC 使用既有答案，不增加学习参数，仍有投票、归一化和 DEV 选参开销。PARAMETERS_AND_COSTS.csv 给出可回溯的逐来源参数与原始测量。本轮没有进行跨硬件速度换算。','## 数据来源与独立复核','原始生成收据确认 GSM8K、SVAMP 使用 Qwen2-1.5B（生成上限 512 token），MATH 使用 Qwen2-7B（1,024 token）。三池均按每题 16 个候选、种子 42、温度 1、top-p 0.95 生成。QM7 是提取表示的 Qwen2.5-Math-7B。这更正了 v71 的生成器栏，同一批候选的比较数值不变。其余骨干历史成绩单独保留。',f"独立进程从原封存输入重算了 {ind['DEV_source_grid_cells']} 个逐来源 DEV 网格点、{ind['source_question_vectors']} 条来源层面的预算题向量、{ind['absolute_budget_rows']} 个非缺失预算汇总行，以及全部 30 个主要区间。GSM 头及其系数用于 GSM8K 和 SVAMP。MATH 使用本域独立选定的头和系数。原始成员、答案键、系数、数值程序、签收与 SHA 清单随包或按服务器原件引用。"]
    note=R/'LEGACY/SWIFT_WO06/REPORT_SECTION.md'
    if note.is_file():text.insert(text.index('## 多预算与资源'),note.read_text().strip())
    dest('P4_EXT_02_REPORT.md').write_text('\n\n'.join(text)+'\n')
if __name__=='__main__':main()
