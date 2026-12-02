from assets71 import *
import shutil
from supplement71 import supplement
def metadata(rows):
    costs=csvrows(T52/'TASK52_RESOURCE_AND_ACCESS.csv');add=T52/'added/audit';rmp=csvrows(add/'ADDED_MODEL_PARAMETERS.csv');rmcost=csvrows(add/'ADDED_POOL_COST_AND_ACCESS.csv')
    nat=csvrows(one('TPAMI3-CROSSBACKBONE-RESTORE*/TABLE_7C_NATIVE_BASELINES_UPDATED.csv'));native_lm=csvrows(LM/'LM3_MATH_NATIVE_BASELINES.csv')
    code={'CL':'CLUE-28','CA':'CLUE-All','HS':'HSRM','SG21':'SG-LDSV-21','SG28':'SG-LDSV-28','LiLaVe':'LiLaVe'}
    extra_names={'Flux7':'ReasonFlux-PRM-7B','Flux15':'ReasonFlux-PRM-1.5B','Intern':'InternLM2-1.8B-Reward','Eurus':'Eurus-RM-7b'}
    bb=J(B/'PROTOCOL_LOCK.json');pre=J(T57/'TASK57_PROTOCOL_LOCK.json')
    independent_sources={'Skywork':('Skywork/Skywork-Reward-Llama-3.1-8B-v0.2','d4117fbfd81b72f41b96341238baa1e3e90a4ce1'),'FsfairX':('sfairXC/FsfairX-LLaMA3-RM-v0.1','94fad49f1b3227aa8b566f415a335adb68ec544c'),'DeepSeek':('RLHFlow/Llama3.1-8B-ORM-Deepseek-Data',bb['models']['revision']['deepseek']),'Mistral':('RLHFlow/Llama3.1-8B-ORM-Mistral-Data',bb['models']['revision']['mistral'])}
    rr=J(one('AIJ-Task53*/MANIFEST_LOCK.json'));sreg=J(T33/'METHODS_REGISTER.json')
    independent_sources['QwenPRM']=('Qwen/Qwen2.5-Math-PRM-7B',str(rr['prm_revision']))
    for k,m in [('Flux7','reasonflux_prm_7b'),('Flux15','reasonflux_prm_1p5b'),('Intern','internlm2_1_8b_reward'),('Eurus','eurus_rm_7b')]:
        lock=OLD/'manifests/wo07_model_input_lock.json';vv=J(lock);src=sreg.get('rm',{}).get(m);ident=(src[3] if src else extra_names[k])
        def search(z):
            if isinstance(z,dict):
                if any(str(v).lower()==ident.lower() or str(v)==m for v in z.values() if isinstance(v,str)):
                    for ky in ('revision','resolved_revision','sha','commit','pinned_revision','model_revision'):
                        if ky in z and isinstance(z[ky],str):return z[ky]
                for ky,v in z.items():
                    if ky==m and isinstance(v,dict):
                        for kw in ('revision','sha','commit','resolved_revision'):
                            if kw in v:return v[kw]
                    h=search(v)
                    if h:return h
            elif isinstance(z,list):
                for v in z:
                    h=search(v)
                    if h:return h
        independent_sources[k]=(ident,search(vv) or '见 WO07 模型锁 '+digest(lock))
    timings=csvrows(one('TPAMI3-C1-*/C_NATIVE_TIMING_SUMMARY.csv'))
    for r in rows:
        k=r['family'];b=r['backbone_code'];pool=r['pool'];s=r['source'];pr=Path(r['task_directory']);prov=[]
        if k=='DeepSeek':r['method']='RLHFlow Llama3.1-8B-ORM（DeepSeek 数据）'
        if k=='Mistral':r['method']='RLHFlow Llama3.1-8B-ORM（Mistral 数据）'
        if k=='MS':r['method']='FDR 已学习前端 Mean+Std / QM'
        if k=='MSK2':r['method']='P08 已学习前端 K2 / P / QM'
        r['paper_or_implementation']={'CL':'CLUE 论文重实现 / Task52 响应跨度适配','CA':'CLUE 论文重实现 / 28 层等权','OC':'WO03/06 CLUE 确定性中心原件','HS':'HSRM 论文重实现 / 历史步骤边界适配','OH':'HSRM-matched 原评分文件；lr=1e-4、固定 1000 步','SW21':'WO03/06 SWIFTL21Head；SWIFT/ELHSR 在旧协议共用名称','SW28':'TAI-SWIFT-L28-FULL-01；原 SWIFTL21Head 移至末层','LiLaVe':'LiLaVe Workshop 论文重实现，XGBoost','HMR':'历史 HMR 组选择实现','WRF':'历史 WRF 组选择实现，alpha=0.5'}.get(k,NAMES.get(k,k))
        r['training_data']='外部预训练，无此项目目标池训练' if k in RM else ('无额外拟合' if s=='group' else (('math_train / math_val' if pool==POOLS[2] else 'gsm8k_train / gsm8k_val')))
        r['supervision_type']='无本地新增标签；外部过程奖励' if k in ('QwenPRM','Flux7','Flux15') else ('无本地新增标签；冻结结果/偏好奖励' if k in RM else ('无额外标签；复用原组信息' if s=='group' else '本地候选最终答案 outcome'))
        if k in independent_sources:r['backbone'],r['revision']=independent_sources[k];r['added_training_parameters']=0;r['layer_or_input']='官方独立模型的题目与一个完整候选'
        if b in BACK:
            r['layer_or_input']={'CL':'末层首末有效回答 token','CA':'28 层的首末响应状态','OC':'WO03/06 原中心与缓存，详见来源元数据','HS':'历史步骤边界重编码，末层','OH':'历史步骤边界重编码','SW21':'block 21 全响应 token','SW28':'block 28 / hook 27 全响应 token','SG21':'原生 block 21 相邻响应 token','SG28':'block 28 相邻响应 token','LiLaVe':'论文指定多个层与位置，一候选内聚合树预测'}.get(k,'参见原评分条件；单候选标量')
            if k in NPARAM.get(b,{}):r['added_training_parameters']=r['deployment_parameters']=NPARAM[b][k]
            if k in ('CL','CA','OC'):r['added_training_parameters']=0
        if k in ('FSA96','P96','T','L','MC','FSA384','P384'):
            r['parameter_scope']='读出头可训练权重 / 部署含前端，不含冻结骨干'
            run=parent(pool)/'ALL_FITS.json' if k not in ('FSA384','P384') else EX/'P4-CAP-01/ALL_FITS.json'
            if run.exists():
                fit=J(run);li=fit.get('conditions',fit.get('selected',[]));arm={'P96':'P','FSA96':'FSA','FSA384':'F384'}.get(k,k)
                e=next((q for q in li if str(q.get('source'))==s and (q.get('condition') or q.get('arm'))==arm),{})
                if e:r['training_selection']+=' '+str(e['selected_epoch']);prov.append(str(run))
        elif k=='LiLaVe':r['parameter_scope']='树模型，用树数、节点和模型字节计量；无神经网络参数对应量'
        elif k in RM:r['parameter_scope']='冻结独立奖励模型的完整参数；本地拟合 0'
        elif k in ('CL','CA','OC'):r['parameter_scope']='训练中心经统计估计；部署列为读出常驻标量数（如有实录）'
        else:r['parameter_scope']='单一读出头；冻结骨干另计'
        if b=='QM' or k in RM:
            row=next((w for w in costs if w['dataset']==DATA[pool] and w['split']=='test' and M52.get((w['model'],w['variant']))==k),None)
            if row:
                r['added_training_parameters']=row['parameters_gradient_trained_by_historical_task'] or r['added_training_parameters'];r['deployment_parameters']=(row['separate_process_model_parameters_on_disk'] if k in RM else row['resident_readout_parameters']) or r['deployment_parameters']
                if row['sum_scoring_wall_s']:
                    r.update(historical_cost=row['sum_scoring_wall_s'],cost_scope='原池各来源评分墙钟合计（秒）',hardware=row['score_device'])
                prov.append(str(T52/'TASK52_RESOURCE_AND_ACCESS.csv'))
        if k in extra_names:
            n=extra_names[k].lower();prm=next((q for q in rmp if q['model'].lower()==n),None)
            if prm:r['deployment_parameters']=prm['independent_reward_model_parameters'];prov.append(str(add/'ADDED_MODEL_PARAMETERS.csv'))
            cost=next((q for q in rmcost if q['model'].lower()==n and q['dataset']==DATA[pool] and q['split']=='test'),None)
            if cost and cost['measured_historical_wall_seconds']:
                r.update(historical_cost=cost['measured_historical_wall_seconds'],cost_scope=cost['scope_of_historical_time']+'（秒）',hardware='历史 WO07；按原成本收据');prov.append(str(add/'ADDED_POOL_COST_AND_ACCESS.csv'))
        if k in ('DeepSeek','Mistral','Skywork','FsfairX'):
            recf=Path(r['source_file']).parent/'RECEIPT.json'
            if recf.exists():
                cr=J(recf);r['historical_cost']=cr.get('score_s',cr.get('wall_s',r['historical_cost']));r['hardware']=cr.get('gpu') or '原项目 GPU（见协议）';r['cost_scope']='原池评分墙钟秒，详见原收据';prov.append(str(recf))
        if b in ('QB','QM','LB','LM') and pool!=POOLS[2]:
            t=next((q for q in nat if q['model']==b and q['pool']==SHORT[pool] and q['method_code']==k),None)
            if t:
                if t['trainable_params'] not in ('NA',''):r['added_training_parameters']=t['trainable_params']
                prov.append(str(one('TPAMI3-CROSSBACKBONE-RESTORE*/TABLE_7C_NATIVE_BASELINES_UPDATED.csv')))
        if b=='LM' and pool==POOLS[2]:
            t=next((q for q in native_lm if q['method']==k and q['seed'] in (s,'deterministic') and q['checkpoint_sha256'] not in ('','NA')),None)
            if t:
                r['checkpoint_or_source']=t['checkpoint_sha256'];r['historical_cost']=t['scoring_wall_seconds'] or r['historical_cost'];r['cost_scope']=t['cost_scope'] or r['cost_scope'];r['hardware']=t['score_device'] or r['hardware']
                if t['trained_parameters'] not in ('','NA'):r['added_training_parameters']=t['trained_parameters']
        if b=='QM' and k in code:
            t=next((q for q in timings if q['method']==code[k] and q['batch']=='8'),None)
            if t:r['warm_batch8_archived_ms']=t['warm_p50_ms'];r['warm_scope']='原 C1 原生基准，warm p50，固定批 8，'+t['device'];prov.append(str(one('TPAMI3-C1-*/C_NATIVE_TIMING_SUMMARY.csv')))
        if not r.get('warm_batch8_archived_ms'):r['warm_batch8_archived_ms']=NAWHY
        if k=='LiLaVe' and b in ('QB','QM'):
            rec=J(Path(r['source_file']).parent/'RECEIPT.json');by=rec.get('by_seed',{});q=by.get(s,{}) if isinstance(by,dict) else {};r['checkpoint_or_source']=str(q.get('model_sha256') or q.get('model') or r['checkpoint_or_source']);prov.append(str(Path(r['source_file']).parent/'RECEIPT.json'))
        r['cost_and_parameter_evidence']=' | '.join(dict.fromkeys(prov)) or r['task_directory']
        if r.get('alias_of'):r['missing']='同配置封存复本，在该基准的全部原分数在 1e−12 内一致；归入 '+r['alias_of']
    return rows
def run():
    check(J(P/'G0_ASSETS.json')['status']=='PASS','G0 first');rs=metadata(csvrows(P/'ASSET_STREAMS.csv'));cases=[];missing=[];protocol=csvrows(P/'PROTOCOL_MATCH.csv');supplement(rs,protocol)
    for pool in POOLS:
        here=[r for r in rs if r['pool']==pool]
        for method in sorted({r['method_id'] for r in here}):
            cells=[r for r in here if r['method_id']==method];r=cells[0];src=[q['source'] for q in cells]
            check(len(src)==len(set(src)) and (set(src)==set(SEEDS) or len(src)==1),'fixed-source coverage '+method)
            cases.append(dict(pool=pool,method_id=method,family=r['family'],category=r['category'],name=r['method'],backbone=r['backbone_code'],sources=src,alias=r.get('alias_of',''),primary=r['category'] in ('外部读出','独立奖励模型','组依赖方法') and not r.get('alias_of')))
        for k,m,g,why,evi in [('ReProbe','ReProbe','D','审核留档，未形成 outcome-only 正式评分；需原生题组或既有预测',str(R1/'CL_LDSV_EXTERNAL_AUDIT.md')),('logprob','生成器 logprob / 熵','D','正式规范行及原生成文件缺少对齐的逐 token 概率；需原始生成日志和候选键',str(EX/'P4-MECH-01/release/GENERATOR_FIELD_AUDIT.json')),('logprob-other','E1/E2 条件／生成置信度','C','独立模板或新生成候选池，与正式原题不一致',str(EX/'P4-MECH-05-E2/G2/E2_REPORT.md'))]:
            missing.append(dict(pool=pool,method_id=k,method=m,grade=g,reason=why,evidence=evi))
        if pool==POOLS[1]:missing.append(dict(pool=pool,method_id='FsfairX',method=NAMES['FsfairX'],grade='D',reason='通用 RM 原件仅归档 GSM8K 和 MATH；需要同一 SVAMP 候选的已产出 FsfairX 打分',evidence=str(G/'results/SCORES_SEALED.json')))
        for c in ['HMR','WRF']:
            missing.append(dict(pool=pool,method_id=c+'/2,4',method=c+' 历史 K=2/4',grade='C',reason='原 K 单独抽样，与 A 的同一八候选组前缀不同；原点值存入 NATIVE 附表',evidence=str(R1/'analysis/cl_ldsv_supplement/hmr_wrf.json')))
        for k,b in [('LiLaVe','LB'),('CA','Q15'),('SW21','LM'),('SW28','QB'),('SW28','LB')]+([('CL','LB'),('CA','LB'),('HS','LB'),('SG21','LB'),('SG28','LB')] if pool==POOLS[2] else []):
            id=mid(k,b)
            if not any(r['method_id']==id for r in here):missing.append(dict(pool=pool,method_id=id,method=nm(k,b),grade='D',reason='所核项目未封存该骨干/目标配置的逐候选或正式聚合结果；需要既有评分或正式原表',evidence=str(T57/'TASK57_PROTOCOL_LOCK.json')))
        if pool==POOLS[2]:missing.append(dict(pool=pool,method_id='FSA384',method='FSA384',grade='D',reason='CAP-01 仅研究 GSM 源，未设计 MATH 宽头',evidence=str(EX/'P4-CAP-01/COMPLETE.json')))
    for r in missing:
        rs.append(dict(pool=r['pool'],method_id=r['method_id'],method=r['method'],grade=r['grade'],source=NA,scope=NA,missing=r['reason'],source_file=r['evidence'],sha256=digest(Path(r['evidence']))))
    fieldnames=list(dict.fromkeys(k for r in rs for k in r))
    for r in rs:
        for k in fieldnames:
            if k not in r or r[k]=='':r[k]=NAWHY
    table('INVENTORY.csv',rs);table('MISSING_ASSETS.csv',missing)
    protocol.extend(dict(pool=r['pool'],method_id=r['method_id'],grade=r['grade'],source=NA,scope=r['reason']) for r in missing);table('PROTOCOL_MATCH.csv',protocol)
    meta=J(P/'G0_ASSETS.json');family=[{'pool':r['pool'],'method_id':r['method_id'],'sources':r['sources']} for r in cases if r['primary']]
    files=sorted([f for f in P.glob('*.py') if f.name not in ('report71.py','release71.py')]+[P/'INVENTORY.csv',P/'ANCHORS.csv',P/'G0_ASSETS.json',P/'TASK_v71.md',P/'SUPPLEMENT_RECEIPTS.json',*sorted((P/'FUSIONS_Q').glob('*.npz')),*sorted((P/'FROZEN_SCORES').glob('*.npz')),*sorted((P/'BINDINGS').glob('*.npz')),*sorted((P/'NATIVE').glob('*.npz'))])
    check(not (P/'FAMILY_LOCK.json').exists() and not (P/'FSA_EXTERNAL_CONTRASTS.csv').exists(),'fresh pre-comparison lock')
    save('FAMILY_LOCK.json',dict(status='SEALED_BEFORE_NEW_CONTRASTS',time=now(),count=len(family),members=family,cases=cases,locks={f.relative_to(P).as_posix():digest(f) for f in files},correction='two-sided Bonferroni percentiles .025/m and 1-.025/m, 10000 original-question draws',primary='FSA96 minus every A external condition, including group-dependent methods on verified native K=8; deduplicate archived copies only; all other backbones and complete variants included.',seed=BOOTS,scope='Both original CI families and CAP remain independent. SG-LDSV is shown as a previously published project method.'))
    log('FAMILY_LOCKED',len(family),len(cases))
if __name__=='__main__':run()
