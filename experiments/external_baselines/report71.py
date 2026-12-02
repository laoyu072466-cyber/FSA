"""Produce publication tables, figures and a Chinese report from sealed evaluations."""
from extcore import *
import itertools,platform,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
G=J(P/'G0_ASSETS.json');LOCK=J(P/'FAMILY_LOCK.json');M=LOCK['count']
ROWS=csvrows(P/'BENCHMARK_MAIN.csv');INV=csvrows(P/'INVENTORY.csv');CT=csvrows(P/'FSA_EXTERNAL_CONTRASTS.csv');BD=csvrows(P/'BUDGET_ABSOLUTES.csv')
ix={(r['pool'],r['method_id']):r for r in ROWS}
case={(r['pool'],r['method_id']):r for r in LOCK['cases']}
ci={(r['pool'],r['external_id']):r for r in CT}
budget={(r['pool'],r['method_id'],r['form'],r['k'],r['scope']):r for r in BD}
def ff(x,prec=3):
    try:return f'{float(x):.{prec}f}'
    except (ValueError,TypeError):return '—'
def pm(x):return f'{float(x):+.3f}'.replace('-','−')
def val(x):return str(x).replace('|','／').replace('\n',' ')
def tab(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(val(x) for x in row)+' |' for row in rows])
def fmtbd(m,k,scope='all',form='A'):
    return [ff(budget[p,m,form,k,scope]['Best']) for p in POOLS]
def label(k):
    base={'FSA96':'FSA96','P96':'P96','Majority':'Majority','HS':'HSRM','OH':'HSRM WO03/06','CL':'CLUE last','CA':'CLUE all','OC':'CLUE WO03/06','SW21':'SWIFT L21','SW28':'SWIFT L28','LiLaVe':'LiLaVe','Flux7':'ReasonFlux-7B','Flux15':'ReasonFlux-1.5B','QwenPRM':'Qwen Math PRM','Eurus':'Eurus','Intern':'InternLM2','DeepSeek':'RLHFlow DeepSeek','Mistral':'RLHFlow Mistral','Skywork':'Skywork','FsfairX':'FsfairX','HMR':'HMR','WRF':'WRF'}
    x=k.split('__');return base.get(x[0],x[0])+(' / '+x[1] if len(x)>1 else '')
def display(k):
    return next((ix[p,k]['method'] for p in POOLS if (p,k) in ix and ix[p,k]['grade']=='A'),k)
STANDARD=['FSA96','P96','Majority','HS__QM','CL__QM','CA__QM','OC__QM','SW21__QM','SW28__QM','LiLaVe__QM','QwenPRM','Flux7','Flux15','Eurus','Intern','DeepSeek','Mistral','Skywork','FsfairX','HMR','WRF']
def wide(keys):
    result=[]
    for k in keys:
        row={'method_id':k,'方法或配置':display(k)}
        pretty=[]
        for p in POOLS:
            e=ix.get((p,k),{});ok=e.get('grade')=='A'
            for met in ['Best','Pair','AUROC']:row[p+'_'+met]=e[met] if ok else NA
            pretty.append(' / '.join(ff(e[met]) for met in ('Best','Pair','AUROC')) if ok else ('D' if e.get('grade')=='D' else '—'))
        result.append((row,[display(k),*pretty]))
    return result
def aliases():
    return [r for r in LOCK['cases'] if r['alias']]
def papers():
    groups=['正文 FSA 与外部方法','其他外部骨干及原件','历史项目融合（事后）','FSA 协议与项目参照','容量辅助']
    ids=[r['method_id'] for r in LOCK['cases']]
    external={r['method_id'] for r in LOCK['cases'] if r['category'] in ('外部读出','独立奖励模型','组依赖方法')}
    fusion={r['method_id'] for r in LOCK['cases'] if r['category']=='项目历史融合'}
    cap={'FSA384','P384'}
    parts=[STANDARD,sorted(external-set(STANDARD)),sorted(fusion),sorted(set(ids)-set(STANDARD)-external-fusion-cap),['P384','FSA384']]
    allrows=[];tables={}
    for grp,keys in zip(groups,parts):
        material=wide(keys);tables[grp]=tab(['方法与表示骨干','GSM8K · B / P / U','SVAMP · B / P / U','MATH · B / P / U'],[x[1] for x in material])
        allrows.extend([dict(表组=grp,**x[0]) for x in material])
    table('PAPER_TABLE.csv',allrows);table('PAPER_MAIN_TABLE.csv',[r for r in allrows if r['表组']==groups[0]])
    return groups,tables
def figures():
    cols=['#1F415A','#BC5C39','#007F87','#7D54A2','#C28D1E','#58834C','#CC6D91','#646974']
    markers=['o','s','^','D','v','P','X','h'];ks=('1','2','4','8','All')
    def plot(form,keys,scope='all',title=''):
        fig,axs=plt.subplots(1,3,figsize=(13.2,4.15),sharey=True)
        for ax,p in zip(axs,POOLS):
            for i,k in enumerate(keys):
                ys=[]
                for kk in ks:
                    rr=budget.get((p,k,form,kk,scope),{});y=rr.get('Best',NA);ys.append(np.nan if y==NA else float(y))
                if np.isfinite(ys).any():
                    ax.plot(range(5),ys,lw=2.4 if k=='FSA96' else 1.45,marker=markers[i%8],ms=4.2,color=cols[i%8],label=label(k))
            ax.set_title(p.replace('_',' '),fontsize=10.5,fontweight='bold',loc='left')
            ax.set_ylim(20,100);ax.set_yticks(range(20,101,20));ax.set_xticks(range(5),ks);ax.grid(axis='y',c='#d6dee0',lw=.75);ax.set_xlabel('Candidate budget')
            ax.spines[['right','top']].set_visible(False)
        axs[0].set_ylabel('Best selection accuracy (%)');fig.suptitle(title,fontsize=14,fontweight='bold',x=.064,ha='left',y=.985)
        handles={}
        for ax in axs:
            for h,l in zip(*ax.get_legend_handles_labels()):handles.setdefault(l,h)
        fig.legend(handles.values(),handles.keys(),loc='lower center',bbox_to_anchor=(.5,.016),ncol=min(8,max(1,len(handles))),frameon=False,fontsize=8)
        fig.subplots_adjust(left=.061,right=.985,bottom=.24,top=.83,wspace=.13);return fig
    figdir=dest('FIGURES/tmp').parent
    focus=['FSA96','HS__QM','CL__QM','SW21__QM','SW28__QM','LiLaVe__QM','QwenPRM']
    for mode,name in [('A','Ordered R9 prefixes'),('B','All subsets, exact expectation')]:
        fig=plot(mode,focus,title=name);fig.savefig(figdir/f'budgets_{mode}.png',dpi=195,bbox_inches='tight');plt.close(fig)
    external={r['method_id'] for r in LOCK['cases'] if r['category'] in ('外部读出','独立奖励模型','组依赖方法')};remaining=external.copy();pages=[]
    for typ,roots in [('HSRM',('HS','OH')),('CLUE response-span',('CL','CA')),('CLUE original',('OC',)),('SWIFT / ELHSR',('SW21','SW28')),('LiLaVe',('LiLaVe',)),('Independent reward models',tuple(sorted([k for k in external if '__' not in k and k not in ('HMR','WRF')]))),('Native group outputs',('HMR','WRF'))]:
        sel=sorted(k for k in remaining if k.split('__')[0] in roots);remaining-=set(sel)
        for start in range(0,len(sel),6):pages.append((typ,sel[start:start+6]))
    assert not remaining,remaining
    with PdfPages(figdir/'all_external_budgets.pdf') as pdf:
        for scope in ('all','n16'):
            for mode in ('A','B'):
                for name,keys in pages:
                    if mode=='B' and name=='Native group outputs':continue
                    suffix='full formal pool' if scope=='all' else 'questions with exactly 16 candidates'
                    fig=plot(mode,['FSA96',*keys],scope,title=f'{name}   |   {mode}   |   {suffix}');pdf.savefig(fig);plt.close(fig)
def evidence():
    files=[one('AIJ-Task52*/TASK52_RESOURCE_AND_ACCESS.csv'),one('AIJ-Task52*/added/audit/ADDED_POOL_COST_AND_ACCESS.csv'),one('AIJ-Task52*/added/audit/ADDED_MODEL_PARAMETERS.csv'),one('TPAMI3-C1-*/C_NATIVE_TIMING_SUMMARY.csv'),one('TPAMI3-LILAVE*/TABLE_LILAVE_1P5B_COST.csv'),one('TPAMI3-LM3-LIL*/R1/COST_LEDGER.csv'),one('TAI-SWIFT*/CHECKPOINTS.csv'),EX/'P4-FSA-01/RESOURCE_LEDGER.json',EX/'P4-FSA-02/RESOURCE_LEDGER.json',EX/'P4-CAP-01/RESOURCE_LEDGER.json']
    paths=[R1/'CL_LDSV_EXT2_PROTOCOL.md',R1/'CL_LDSV_EXTERNAL_METHODS_PROTOCOL.md',R1/'reports/CLUE_SC_SUPPLEMENT.md',R1/'reports/HSRM_SC_SUPPLEMENT.md']
    for z in paths:
        if z.exists():files.append(z)
    out=[]
    for i,f in enumerate(files):
        target=dest('EVIDENCE/'+str(i+1).zfill(2)+'_'+f.name);shutil.copyfile(f,target);out.append(dict(source=str(f),sha256=digest(f),copy=str(target.relative_to(P))))
    table('EVIDENCE/INDEX.csv',out)
def costs():
    vals=[]
    for r in INV:
        if r['grade']!='A':continue
        p,k,s=r['pool'],r['method_id'],r['source'];family=r['family'];bb=r['backbone_code']
        costs={f:r.get(f,NA) for f in ('added_training_parameters','deployment_parameters','parameter_scope','historical_cost','cost_scope','hardware','warm_batch8_archived_ms','warm_scope','checkpoint_or_source','cost_and_parameter_evidence')};costs['score_evidence']=r['sha256']
        if family in ('FSA96','P96','T','L','MC','FSA384','P384'):
            fh=(EX/'P4-CAP-01' if family in ('FSA384','P384') else parent(p))/'ALL_FITS.json';z=J(fh);arm={'FSA96':'FSA','P96':'P','FSA384':'F384'}.get(family,family);fit=next(q for q in z.get('conditions',z.get('selected',[])) if str(q['source'])==s and q.get('arm',q.get('condition'))==arm)
            costs.update(historical_cost=fit.get('train_loop_seconds',fit.get('training_cpu_wall_s')),cost_scope='单来源原 20 轮 CPU 尾部训练核心墙钟（秒），排除预先训练的前端',hardware='CPU · '+str(J(EX/'P4-FSA-01/RESOURCE_LEDGER.json').get('cpu_model')) if p!=POOLS[2] else 'CPU · 见 P4-FSA-02/RESOURCE_LEDGER.json',cost_and_parameter_evidence=str(fh),selected_epoch=fit['selected_epoch'])
        if family=='LiLaVe' and bb in ('QM','QB'):
            f=Path(r['source_file']).parent/'RECEIPT.json';z=J(f);row=next(q for q in z['by_seed'] if str(q['seed'])==s);w=row['weights']
            costs.update(historical_cost=row['score_cpu_s'],cost_scope='该来源目标池树预测 CPU 秒；特征准备另计',hardware='CPU · XGBoost',checkpoint_or_source=w['sha256'],tree_model_bytes=w['bytes'],feature_pack_cpu_s=row['feature_pack_cpu_s'],cost_and_parameter_evidence=str(f))
            train=Path(w['path']).parent;record=train/'RECEIPT.json'
            if record.exists():
                c=J(record);rows=c.get('by_seed',[])
                if isinstance(rows,list):
                    q=next((q for q in rows if str(q.get('seed'))==s),{});costs.update({n:q[n] for n in ('trees','nodes','leaves') if n in q})
        if family=='LiLaVe' and bb=='Q15':
            f=one('TPAMI3-LILAVE*/TABLE_LILAVE_1P5B_COST.csv');items=csvrows(f);q=next((x for x in items if x['pool']==p and x['seed']==s and x['predict_cpu_seconds'] not in ('NA','')),None)
            if q:costs.update(historical_cost=q['predict_cpu_seconds'],cost_scope='原池单来源树预测 CPU 秒；状态提取和打包另计',hardware='CPU / XGBoost',cost_and_parameter_evidence=str(f))
            t=next((x for x in items if x['seed']==s and x['train_domain']==('math' if p==POOLS[2] else 'gsm8k') and x['trees'] not in ('','NA')),None)
            if t:costs.update(tree_model_bytes=t['model_bytes'],trees=t['trees'],nodes=t['nodes'],checkpoint_or_source=t['model_sha256'])
        if family=='LiLaVe' and bb=='LM':
            f=one('TPAMI3-LM3-LIL*/R1/COST_LEDGER.csv');allr=csvrows(f);q=next((a for a in allr if a['case']==p and a['seed']==s and a['cpu_boost_or_predict_s'] not in ('','NA')),None)
            if q:costs.update(historical_cost=q['cpu_boost_or_predict_s'],cost_scope='原池单来源 CPU 树预测（秒）',hardware='CPU / XGBoost',cost_and_parameter_evidence=str(f))
        if family in ('DeepSeek','Mistral'):
            z=J(one('BASELINE-FINAL*/PROTOCOL_LOCK.json'));g=z.get('hardware',{})
            if isinstance(g,str) and g:costs['hardware']=g
        vals.append(dict(pool=p,method_id=k,method=r['method'],source=s,**costs))
    table('PARAMETERS_AND_COSTS.csv',vals);return vals
def main():
    rep=J(P/'INDEPENDENT_REPLAY.json');portable=J(P/'PORTABLE_VERIFICATION.json');assert rep['status']==portable['status']=='PASS'
    groups,tabs=papers();evidence();res=costs();figures()
    current=J(P/'NUMERIC_RESOURCE.json');t=J(P/'STATISTICS_DONE.json');missing=csvrows(P/'MISSING_ASSETS.csv')
    external=set(r['external_id'] for r in CT);dec=Counter(r['decision'] for r in CT);graded=Counter(r['grade'] for r in ROWS)
    hdr=['GSM8K_FIXED','SVAMP_OOD','MATH_FIXED']
    parts=['# 同一候选池上的外部算法比较','P4-EXT-01 · v71 · 2026 年 11 月 30 日（台北）',
    '## 主要结果',
    f'FSA96 在 GSM8K、SVAMP 和 MATH 的官方 R9 Best 分别为 {", ".join(ff(ix[p,"FSA96"]["Best"])+"%" for p in POOLS)}。对 QM7 上的 HSRM 和 CLUE 末层响应跨度实现，三个基准的同时区间下界均超过 +1 个百分点。对 SWIFT L21，仅 GSM8K 达到这一门槛。Qwen2.5-Math-PRM-7B 在三个基准均超过 FSA96，且差距同时区间的上界均低于 −1 个百分点。',
    f'正式家族包含 {M} 个方法配置与基准的组合，覆盖 {len(external)} 个不同的外部配置标识。按互斥展示顺序，有 {dec["实用优势"]} 项实用优势、{dec["实用损失"]} 项实用损失、{dec["近似等效"]} 项近似等效、{dec["非劣"]} 项其余非劣、{dec["未决"]} 项未决。多个配置共享数据、方法与训练来源，计数不可解释为独立算法的胜率。此家族是 v71 的追加分析。',
    '## 正文表 · 同题同候选的统一评价','每格依次给出官方 R9 Best、同题 strict Pair-Macro、候选 AUROC，单位均为 %，保留三位小数。QM 代表 Qwen2.5-Math-7B 表示骨干，所有候选的生成器均为归档的 Qwen2.5-Math-7B。独立奖励模型使用各自的骨干与监督。组方法的后两项无单候选定义。D 表示未定位到该正式基准原件。',tabs[groups[0]],
    'QM 的标准版、末层与全层适配和原归档版本均列。依据两份早期协议，SWFIT 对应 SWIFT 拼写，ELHSR 与 SWIFT 共用早期适配名。L21 和 L28 的输入层与检查点有别。完整方法名、仓库 revision、检查点、来源及精确点值见 INVENTORY.csv、PARAMETERS_AND_COSTS.csv 和 BENCHMARK_BY_SOURCE.csv。']
    contrasts=[]
    for k in ['HS__QM','CL__QM','CA__QM','OC__QM','SW21__QM','SW28__QM','LiLaVe__QM','QwenPRM','HMR','WRF']:
        v=[]
        for p in POOLS:
            u=ci.get((p,k));v.append(pm(u['pp'])+' ['+pm(u['sim_lo'])+', '+pm(u['sim_hi'])+']' if u else '归入相同原件')
        contrasts.append([display(k),*v])
    parts+=['## FSA96 减外部方法 · 百分点','每格给出未舍入分数求得的差值及双侧家族同时 95% 区间。其余全部主比较见 FSA_EXTERNAL_CONTRASTS.csv。',tab(['方法',*hdr],contrasts),
    '区间按原题配对，同一题的 50 组和各自已训练来源保持在一起。先在方法内按来源等权，再做方法差。每池独立使用 PCG64 产生 10,000 组原题索引，种子依次为 102025、202025、302025。家族两尾分位为 0.025/107 和 1−0.025/107，每尾约落在 2 至 3 个重抽样本的位置，临近门槛的判读受蒙特卡洛精度限制。下界 >+1 为实用优势，上界 <−1 为实用损失，整段落在 [−1,+1] 为近似等效，下界 >−1 为非劣。逐项 95% 区间一并保留，仅同时区间用于主判读。',
    '## 正式基准与多预算结果',
    tab(['基准','源训练域','原题','候选','50 组/题','有效 K','候选 ≥8 题','候选恰16题'],[[p,'MATH' if p==POOLS[2] else 'GSM',G['pools'][p]['questions'],G['pools'][p]['candidates'],50*G['pools'][p]['questions'],'4–8' if p==POOLS[2] else '8',G['pools'][p]['n_ge8'],G['pools'][p]['n16']] for p in POOLS]),
    '题 ID、候选 ID、逐行题面及回答文本、重复次数、标签和原 50 组全部成员与次序均已核验。R9 最高候选同分时取并列集正确比例。多数答案沿用同组最大票数、票数并列取最小候选 ID 所属答案。strict Pair-Macro 对同题正负平分计 0；AUROC 对平分计 0.5。历史 HMR 与 WRF 按原有答案分组和最小步骤奖励的规则处理并列。历史 +SC 辅助融合沿用其原来的未解析答案单列规则。',
    'A 取同一原组的有序前缀。B 仅对组无关逐候选分数枚举意义上的无放回均匀 K 子集求精确期望，用组合数处理最高同分块。下表为 FSA96，三列均为 Best。',tab(['口径 / K',*hdr],[[f'{f} / {k}',*fmtbd('FSA96',k,form=f)] for f in ('A','B') for k in ('1','2','4','8','All')]),
    '在所有混合题上，All 的 Oracle 为 100%，代表筛选后每题至少有一个正确候选。所有可评方法的 A@1 同成员成绩相同，B@1 等于均匀候选正确率。BUDGET_ABSOLUTES.csv 同时给出每项 Best、Oracle 与选择损失。MATH 的严格固定 8 在 330 题上统计，FSA96 的 A@8 为 '+ff(budget[POOLS[2],'FSA96','A','8','n_ge8']['Best'])+'%；16 候选子集单列。HMR / WRF 的 A@8 和 All 有原生证据，旧 K=2、4 为分别抽样的历史组，原点值在 NATIVE 下。两种历史 +SC 只有已发表的官方 K=8 点。',
    '![三基准原 R9 前缀预算](FIGURES/budgets_A.png)','![三基准精确均匀子集预算](FIGURES/budgets_B.png)',
    'FIGURES/all_external_budgets.pdf 将所有外部版本按方法分面，并另列恰 16 候选题；组依赖 B 和缺失点留空。横轴 All 表示各题全部候选。']
    parts+=['## 参数、实测耗时与范围','下表展示原始证据可核的资源口径。CPU 尾部、缓存读出、整池独立模型、树预测属于不同工作量。完整的逐方法、逐源和逐池记录在 PARAMETERS_AND_COSTS.csv。EVIDENCE 目录保留引用的原资源表。']
    show=['FSA96','P96','HS__QM','CL__QM','CA__QM','SW21__QM','SW28__QM','LiLaVe__QM','LiLaVe__Q15','QwenPRM','Flux7','Flux15','Eurus','Intern','DeepSeek','Mistral','Skywork','FsfairX','HMR','WRF'];costrows=[]
    def usable(x):return x and not str(x).startswith(('NA','未记录'))
    for k in show:
        e=next((r for r in res if r['pool']==POOLS[0] and r['method_id']==k),None)
        if not e:continue
        pp=e['deployment_parameters'];p0=e['added_training_parameters']
        if not usable(pp) and usable(e.get('tree_model_bytes')):pp='树模型 '+str(e['tree_model_bytes'])+' 字节'
        sec=ff(e['historical_cost']);costrows.append([display(k),e['source'],p0 if usable(p0) else '—',pp if usable(pp) else '—',sec,e['cost_scope'] if sec!='—' else '—',e['hardware'] if usable(e['hardware']) and sec!='—' else '—'])
    parts+=[tab(['GSM8K 示例','记录来源','本地训练权重','部署读出或全模型','原耗时 s','计量范围','记录硬件'],costrows),
    'FSA96 的尾部为 64→96→1，6,337 个可训练参数，含已学习前端共 469,473 个部署参数，冻结骨干另计。CLUE 原中心属于训练集统计量。LiLaVe 用树、节点和模型字节描述；历史 QM / GSM / 来源 42 共 30 棵树、1,890 个节点、84,780 字节。独立 RM 的整模型权重与 FSA 读出头口径不同。归档硬件只标 CPU、CUDA 或原项目 GPU 的行按原精度保留。']
    parts+=['## 其他骨干和所有归档版本','QB = Qwen2.5-7B；LM = FineMath-Llama-3B；LB = Llama-3.2-3B；Q15 = Qwen2.5-Math-1.5B。生成器和固定候选仍是同一套。',tabs[groups[1]],
    '同配置封存复本仅在整个分数流均一致时合并主比较。'+('；'.join(f"{p.replace('_',' ')}：{', '.join(r['method_id']+' → '+r['alias'] for r in aliases() if r['pool']==p)}" for p in POOLS) if aliases() else '无完全重合复本。'),
    '## 历史项目融合和其他内部参照','CLUE+SC 与 HSRM+SC 属于原项目在接触过测试结果后追加的分析。alpha 只由原源域 DEV 选定，SVAMP 继承 GSM。这里仅在其原公布 K=8 的真实组重新执行冻结选择规则并核对原分源结果。',tabs[groups[2]],tabs[groups[3]],
    '## 容量辅助','96/384 的实验仅有 GSM 源。容量收据与原 FSA-01/02 的内部家族各自封存。',tabs[groups[4]],
    '## 可比性、缺口与复算',
    f'共 {graded["A"]} 个 A 级方法×基准（含辅助和重复原件）、{graded["B"]} 个只有可核原汇总的 B 级、{graded["C"]} 个 C 级口径差异条目与 {graded["D"]} 个 D 级缺口。级别以方法和目标池为单位。所有空白的最小补齐材料及原证据路径见 MISSING_ASSETS.csv。']
    grouped=defaultdict(list)
    for r in missing:grouped[r['method_id'],r['method'],r['grade'],r['reason']].append(r['pool'])
    parts.append(tab(['方法或预算','级别','涉及基准','原因或最小补齐材料'],[[name,g,'、'.join(ps),why] for (k,name,g,why),ps in grouped.items()]))
    parts+=['历史 score-only 标量与原生组选择均在独立程序内从原件复算。原有 HSRM 训练适配、PRM 的外部过程监督及表示骨干的不同，均限制对方法因果优劣的解释。正式外部家族条件于现有训练来源与这三个混合题池。',
    tab(['目标池','复算正式行','核验源行','外部比较','原题向量最大误差','主差值/端点最大误差 pp'],[[p,v['official_rows'],v['source_checks'],v['family_cells'],f"{v['raw_question_max_abs']:.2e}",f"{v['max_primary_error_pp']:.2e}"] for p,v in rep['pools'].items()]),
    '便携核验首版误用 int32 序列化来核对重抽索引的字节哈希。原档在三池均使用 little-endian uint16；修正哈希写法后，便携核验通过。独立程序在修正前已逐值核验所有索引和官方端点，原脚本、失败日志及修正收据均保留。正式家族、原题向量和区间文件沿用原封存值。',
    f"从原件统计与复算共 {(current['numeric_elapsed_s']+J(P/'BUDGET_CHECKS.json')['elapsed_s']):.1f} 秒（含首次便携核验和纠正）。本轮训练、模型前向、GPU 作业和新生成候选均为 0。来源行表共 {t['source_rows']} 行，预算表 {t['budget_rows']} 行。下载结果包后运行 python -B verify_portable71.py 可独立核对全部正式点值及区间。"]
    extra=J(P/'BUDGET_CHECKS.json')
    parts.append(f"预算边界另核对 {extra['available_budget_cells_checked']} 个有成绩的点。对真实分数、同分块和全并列配置共做 {extra['enumeration_tests']} 个子集穷举对照，最大绝对误差 {extra['max_abs_enumeration_error']:.2e}。")
    dest('EXTERNAL_BENCHMARK_REPORT.md').write_text('\n\n'.join(parts)+'\n')
if __name__=='__main__':main()
