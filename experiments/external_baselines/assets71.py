from extcore import *
import ast,shutil
B=one('BASELINE-FINAL-01');G=one('BASELINE-GENERAL-RM-01');T52=one('AIJ-Task52*');T57=one('AIJ-Task57*');T33=one('TPAMI3-SMALL-SCALE*')
LM=one('TPAMI3-LM3-MATH*');SW=one('TAI-SWIFT*');LI=one('TPAMI3-LILAVE*');LL=one('TPAMI3-LM3-LIL*')
M52={('CLUE','lastlayer_response_span'):'CL',('CLUE','all_layers_response_span'):'CA',('HSRM','paper_reimplementation_reencoded_step_boundaries'):'HS',('SG-LDSV','native_layer_21'):'SG21',('SG-LDSV','matched_layer_28'):'SG28',('QwenPRM','OFFICIAL_PRODUCT'):'QwenPRM',('Endpoint','historical'):'E',('Full','historical'):'F',('Last25','historical'):'L4',('Spread25','historical'):'S4'}
BACK={'QM':'Qwen/Qwen2.5-Math-7B','QB':'Qwen/Qwen2.5-7B','LM':'HuggingFaceTB/FineMath-Llama-3B','LB':'meta-llama/Llama-3.2-3B','Q15':'Qwen/Qwen2.5-Math-1.5B'}
REV=dict(zip(BACK,['b101308fe89651ea5ce025f25317fea6fc07e96e','d149729398750b98c0af14eb82c78cfe92750796','00337b07f25b82ff07eb264cddc45fb7a6a7c02c','13afe5124825b4f3751f836b40dafda64c1ed062','4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2']))
NAMES={'CL':'CLUE·末层响应跨度','CA':'CLUE·全层响应跨度','OC':'CLUE·WO03/06 原适配','HS':'HSRM·步骤边界','OH':'HSRM·历史匹配实现','SW21':'SWIFT/ELHSR·L21','SW28':'SWIFT·L28 Full','LiLaVe':'LiLaVe·论文重实现','SG21':'SG-LDSV·原生 L21','SG28':'SG-LDSV·同层 L28','F':'历史 Full-LME','E':'Endpoint','L4':'Last25','S4':'Spread25','QwenPRM':'Qwen2.5-Math-PRM-7B','Flux7':'ReasonFlux-PRM-7B','Flux15':'ReasonFlux-PRM-1.5B','Eurus':'Eurus-RM-7B','Intern':'InternLM2-1.8B-Reward','DeepSeek':'DeepSeekMath-ORM','Mistral':'Mistral-ORM','Skywork':'Skywork-Reward-Llama-3.1-8B-v0.2','FsfairX':'FsfairX-LLaMA3-RM-v0.1','HMR':'HMR·原生组选择','WRF':'WRF·原生组选择','Mean':'历史 Full-Mean','MS':'历史 Full-MS','MeanK1':'P08 已学习前端 Mean','StdK1':'P08 已学习前端 Std','LMEK1':'P08 已学习前端 LME','MSK2':'P08 已学习前端双矩读出','FSA96':'FSA96','P96':'P96','T':'T','L':'L','MC':'MC','Majority':'多数答案','FSA384':'FSA384','P384':'P384'}
RM={'QwenPRM','Flux7','Flux15','Eurus','Intern','DeepSeek','Mistral','Skywork','FsfairX'}
RMM={'QwenPRM':'QwenPRM','Eurus-RM-7B':'Eurus','InternLM2-1.8B-Reward':'Intern','ReasonFlux-PRM-1.5B':'Flux15','ReasonFlux-PRM-7B':'Flux7'}
EXT={'CL','CA','OC','HS','OH','SW21','SW28','LiLaVe'}
NPARAM={'QM':{'HS':2498049,'SW28':7170,'SW21':7170,'SG21':1404388,'SG28':1404388},'QB':{'HS':2498049,'SG21':1404388,'SG28':1404388},'LM':{'HS':2366977,'SG21':1207780,'SG28':1207780,'SW28':6146},'LB':{'HS':2366977,'SG21':1207780,'SG28':1207780},'Q15':{'SW28':3074,'SW21':3074}}
def ctype(k):
    if k in EXT:return '外部读出'
    if k in RM:return '独立奖励模型'
    if k in ('HMR','WRF'):return '组依赖方法'
    if k in ('FSA384','P384'):return '容量辅助'
    if k in ('FSA96','P96','T','L','MC','Majority'):return 'FSA 协议'
    return '项目历史参照'
def mid(k,b):return k if not b else k+'__'+b
def nm(k,b):return NAMES.get(k,k)+(f' / {b}' if b else '')
def sense(k):
    if k in ('CL','CA','OC'):return '训练域标签中心，候选级距离；归档分数越大越优'
    if k in RM:return '冻结公开奖励模型；训练域外部监督随模型而异；整题和单个完整候选'
    if k in ('HMR','WRF'):return '原组答案票数与已封存逐候选最小步骤奖励'
    if k=='Majority':return '组内答案计数，最大票数并列取最小候选 ID 对应答案'
    return '历史训练的候选正确性监督，单个候选；归档分数越大越优'
NAWHY='NA：该原件未按此口径记录'
def project_for(f):
    f=Path(f).resolve()
    if f.is_relative_to(EX):return EX/f.relative_to(EX).parts[0]
    return OLD if f.is_relative_to(OLD) else R1
class Pool:
    def __init__(self,p):
        self.p=p;self.short=SHORT[p];self.ds=DATA[p];self.bp=BPOOL[p];self.source='MATH' if p=='MATH_FIXED' else 'GSM';self.parent=parent(p);self.pc=J(self.parent/'COMPLETE.json')
        check(self.pc['status']=='COMPLETE_AND_STOP',self.parent)
        a=J(self.parent/'ASSETS.json')['splits'][p];self.canonical=pin(a['canonical']);self.bind=pin(a['binding']);self.group=pin(a['group'])
        self.canon=[json.loads(s) for s in self.canonical.open()];self.q=np.array([str(r['problem_id']) for r in self.canon]);self.c=np.array([int(r['candidate_index']) for r in self.canon]);self.y=np.array([bool(r['label']) for r in self.canon]);key=[(r['problem'],r['solution_text']) for r in self.canon]
        # Length-prefixed text pairs preserve repeated candidates and their order.
        sh=hashlib.sha256()
        for prompt,answer in key:
            for s in (prompt,answer):
                u=s.encode();sh.update(len(u).to_bytes(8,'big'));sh.update(u)
        self.th=sh.hexdigest();self.mult=len(key)-len(set(key));self.index={(q,int(c)):i for i,(q,c) in enumerate(zip(self.q,self.c))};check(len(self.index)==len(self.q),'duplicate canonical ID')
        z=arr(self.bind,'questions','plan');self.names=z['questions'].astype(str);self.g=z['plan'].astype('i4');self.rows=splitrows(self.q,self.names,self.c);self.n=np.array(list(map(len,self.rows)));self.matches={};self.v={};self.rows_meta=[];self.sources={};self.extra={};self.problems=[]
        eq(SIZES[p],(len(self.rows),len(self.q),int((self.n==16).sum())),p);eq(self.g,regenerate(self.names,self.rows),'R9 RNG '+p)
        eq(arr(self.group,'members')['members'],self.g.reshape(-1,8),'R9 archived slots');check(all(self.y[ix].any() and (~self.y[ix]).any() for ix in self.rows),'mixed pool')
        self.binding(self.bind);bf=J(B/'PROTOCOL_LOCK.json')['targets'][self.bp];check(digest(pin(bf['canonical']))==digest(self.canonical),'BF text file');self.binding(pin(bf['binding']))
        self.provenance={'canonical':ref(self.canonical),'binding':ref(self.bind),'group':ref(self.group),'fsa_complete':ref(self.parent/'COMPLETE.json'),'text_sha':self.th,'duplicate_text_pairs':self.mult}
        # Two independently archived text sources can differ in their column schema; compare text and ID for every row.
        hp=T57/'inputs'/f'{self.short}_texts.jsonl' if p!='MATH_FIXED' else B/'inputs/math_test_texts.jsonl'
        if hp.is_file():
            with hp.open() as f:
                for canon,line in zip(self.canon,f,strict=True):
                    item=json.loads(line);check(str(item['problem_id'])==str(canon['problem_id']) and int(item['candidate_index'])==int(canon['candidate_index']) and item['problem']==canon['problem'] and item['solution_text']==canon['solution_text'],'original text comparison')
            self.provenance['independent_text']=ref(hp)
        self.control=arr(self.parent/f'RAW/{p}.npz');eq(self.control['candidate_id'],self.c,'parent candidate IDs');eq(self.control['question'].astype(str),self.q,'parent candidate order')
    def binding(self,f):
        f=Path(f)
        if str(f) in self.matches:return
        with np.load(f,allow_pickle=False) as z:
            cid='candidate_index' if 'candidate_index' in z else 'candidate_id';eq(z[cid].astype(int),self.c,'source candidate order '+str(f));eq(z['problem_id'].astype(str),self.q,'source question order '+str(f));eq(z['labels'].astype(bool),self.y,'source labels '+str(f))
            names=z['questions'].astype(str);lookup={q:i for i,q in enumerate(names)};check(set(lookup)==set(self.names),'binding q set');plan=z['plan'][[lookup[q] for q in self.names]]
            eq(plan,self.g,'source member + slot '+str(f))
        self.matches[str(f)]=ref(f)
    def record(self,k,b,s,v,f,key,bind,cp=None,selection=None,extra=None):
        method=mid(k,b);s=str(s);f=Path(f);cat=ctype(k);pr=project_for(f)
        if v is not None:
            v=np.ascontiguousarray(v,dtype='d');check(v.shape==(len(self.q),) and np.isfinite(v).all(),'score values '+method);check((method,s) not in self.v,'duplicate '+method);self.v[method,s]=v
        if bind is not None:self.binding(bind)
        rr=dict(pool=self.p,train_domain=('公开原权重' if k in RM or k in ('HMR','WRF') else ('无训练' if k=='Majority' else self.source)),source=s,method_id=method,method=nm(k,b),family=k,category=cat,backbone_code=b or NA,backbone=BACK.get(b,('模型自带，见版本' if k in RM else ('组内选择' if k in ('HMR','WRF','Majority') else BACK['QM']))),revision=REV.get(b,REV['QM'] if k not in RM and k not in ('HMR','WRF','Majority') else NAWHY),generator=BACK['QM'],generator_revision=REV['QM'],training_selection=selection or ('冻结公开权重/确定性' if k in RM or s in ['det','group'] else '沿用原项目已选权重；详见绑定锁或收据'),supervision_and_input=sense(k),score_direction='原生组选择' if k in ('Majority','HMR','WRF') else '高分优先',output='原生组统计' if k in ('Majority','HMR','WRF') else '逐候选标量',questions=len(self.names),candidates=len(self.q),groups=len(self.g)*50,scope='全体正式原题',grade='A',source_file=str(f),source_key=key,sha256=digest(f),historical_manifest_sha=verify_historical(f,pr) or NAWHY,task_directory=str(pr),score_array_sha256=hasharr(v) if v is not None else NA,canonical_sha256=digest(self.canonical),binding=str(bind or self.bind),text_rows_sha256=self.th,checkpoint_or_source=cp or NAWHY,added_training_parameters=NAWHY,deployment_parameters=NAWHY,layer_or_input=NAWHY,historical_cost=NAWHY,cost_scope=NAWHY,hardware=NAWHY,missing=NA)
        if extra:rr.update(extra)
        self.rows_meta.append(rr)
    def np(self,k,b,s,f,key,bind,**kw):
        with np.load(f,allow_pickle=False) as z:v=z[key]
        self.record(k,b,s,v,f,key,bind,**kw)
    def json_scores(self,k,b,s,f,bind,**kw):
        with Path(f).open() as src:
            head=json.loads(next(src))['__metadata__'];x=np.full(len(self.q),np.nan)
            for line in src:
                row=json.loads(line);i=self.index[(str(row['problem_id']),int(row['candidate_index']))];check(np.isnan(x[i]),'duplicate json score')
                if 'label' in row:check(bool(row['label'])==self.y[i],'json score label')
                x[i]=float(row['score'])
        if head.get('candidate_meta_sha256'):
            candidates=[OLD/'caches'/('qwen25math_1p5b' if b=='Q15' else 'qwen25math_7b')/(self.ds+'_test')/'candidate_meta.jsonl',SW/'inputs'/({'QM':'QM7','Q15':'QM1.5','LM':'LM3'}.get(b,'QM7'))/(self.ds+'_test')/'candidate_meta.jsonl']
            mf=next((u for u in candidates if u.exists() and digest(u)==head['candidate_meta_sha256']),None);check(mf is not None,('candidate metadata',f));self.meta_file(mf)
        cp=head.get('checkpoint_sha256') or head.get('centroid_sha256') or head.get('source_sha256')
        kw.setdefault('cp',str(cp) if cp else None);self.record(k,b,s,x,f,'score',bind,**kw)
    def meta_file(self,f):
        if str(f) in self.matches:return
        with Path(f).open() as h:
            for i,(r,l) in enumerate(zip(self.canon,h,strict=True)):
                m=json.loads(l);check(str(m['problem_id'])==self.q[i] and int(m['candidate_index'])==self.c[i] and bool(m['label'])==self.y[i],'candidate metadata')
        self.matches[str(f)]=ref(f)
def models_for(x):
    p=x.p;is_math=p==POOLS[2];bfile=pin(J(B/'PROTOCOL_LOCK.json')['targets'][x.bp]['binding']);par=x.parent
    # Parent score seals, selected model and calibration are metadata only; no model is loaded.
    for k in ['P','T','L','MC','FSA']:
        for s in SEEDS:
            sel=par/f'SELECTED/{s}_{k}.npz';verify_historical(sel,par)
            f=par/f'RAW/{p}.npz';name={'P':'P96','FSA':'FSA96'}.get(k,k)
            x.record(name,'',s,x.control[f'{s}/{k}'],f,f'{s}/{k}',x.bind,cp=digest(sel),selection='域内 DEV 固定 R9 最早最佳已训练轮',extra=dict(added_training_parameters=6337,deployment_parameters=469473,layer_or_input='QM7 block28/hook27 的 64 维 Full-MS 摘要'))
    x.record('Majority','','group',None,par/f'RAW/{p}.npz','vote1/2/4/8/All',x.bind,extra=dict(added_training_parameters=0,deployment_parameters=0))
    if not is_math:
        cap=EX/'P4-CAP-01';check(J(cap/'COMPLETE.json')['status']=='COMPLETE_AND_STOP','CAP complete')
        f=cap/f'RAW/{p}.npz'
        for k in ['P384','F384']:
            for s in SEEDS:x.np(k if k=='P384' else 'FSA384','',s,f,f'{s}/{k}',x.bind,cp=digest(cap/f'SELECTED/{s}_{k}.npz'),selection='与 v70 入选权重一致',extra=dict(added_training_parameters=25345,deployment_parameters=488481))
    base=['E','F','L4','S4','CL','CA','HS','SG21','SG28']
    def standard(f,b,binding,spelling=None):
        z=arr(f);headlock=J(T57/'TASK57_PROTOCOL_LOCK.json')['models'].get(b,{}).get('heads',{}) if not is_math else {}
        for k in base:
            for s in (['det'] if k in ('CL','CA') else SEEDS):
                suffix='deterministic' if s=='det' else s;key=f'{k}_{suffix}' if f'{k}_{suffix}' in z else k
                if key not in z:continue
                cp=None;v=headlock.get(k,{}).get(suffix,{})
                if isinstance(v,dict):cp=(v.get('file',{}) if isinstance(v.get('file'),dict) else v).get('sha256')
                if is_math and b=='LM':
                    locked=J(LM/'SCORES_COMPLETE.json')['baseline'].get(k,{});cp=cp or str(locked.get('vector_sha256',{}).get(key,'') or '') or None
                x.record(k,b,s,z[key],f,key,binding,cp=cp,selection={'CL':'按原训练域成功中心，确定性','CA':'按原训练域成功中心，28 层等权，确定性','HS':'历史固定 1,000 步；原项目步骤边界适配'}.get(k))
    if not is_math:
        bound=T57/f'inputs/{x.short}_binding.npz'
        for b in ['QM','QB','LM','LB']:standard(T57/f'results/{x.short}/{b}/all_scores.npz',b,bound)
        f=T57/f'results/{x.short}/RM/all_scores.npz';z=arr(f)
        for name,k in RMM.items():x.record(k,'','det',z[name+'_deterministic'],f,name+'_deterministic',bound)
    else:
        f=T52/'TASK52_ALL_CANDIDATE_SCORES.csv.gz';bound=T52/'replay/math_test.npz';acc={}
        with gzip.open(f,'rt') as h:
            for row in csv.DictReader(h):
                if (row['dataset'],row['split'])!=('math','test'):continue
                k=M52.get((row['model'],row['variant']))
                if not k:continue
                se=str(row['seed']) if k not in ('CL','CA','QwenPRM') else 'det';v=acc.setdefault((k,se),np.full(len(x.q),np.nan))
                i=x.index[(row['problem_id'],int(row['candidate_id']))];check(np.isnan(v[i]) and bool(int(row['label']))==x.y[i] and row['score']!='','Task52 distinct scored/label');v[i]=float(row['score'])
        for (k,s),v in acc.items():x.record(k,'' if k=='QwenPRM' else 'QM',s,v,f,f'math/test/{k}/{s}',bound)
        ff=pin(J(B/'results/features/QB/math_test/RECEIPT.json')['comparators']);standard(ff,'QB',bfile)
        ff=pin(J(LM/'SCORES_COMPLETE.json')['scores']);standard(ff,'LM',bfile)
        for pre,k in [('eurus_rm_7b','Eurus'),('internlm2_1_8b_reward','Intern'),('reasonflux_prm_7b','Flux7'),('reasonflux_prm_1p5b','Flux15')]:
            f=OLD/f'scores_jsonl_external/{pre}/math_test__{pre}__seed_null.jsonl';x.json_scores(k,'','det',f,bfile)
    # All historical non-miniature reward interfaces are kept as independent, frozen scoring methods.
    for tag,k in [('deepseek','DeepSeek'),('mistral','Mistral')]:
        receipt=B/f'results/orm/{tag}/{x.bp}/RECEIPT.json';rec=J(receipt);f=pin(rec['scores']);check(rec['score_mode']=='official_single_unpadded_bf16','official ORM')
        x.np(k,'','det',f,'score',bfile,cp=J(B/'PROTOCOL_LOCK.json')['models']['revision'][tag],extra=dict(deployment_parameters=8030261248,added_training_parameters=0,historical_cost=rec.get('wall_s',NAWHY),hardware='GPU，见原 ORM 收据',cost_scope='原池逐条官方 BF16 前向'))
    for tag,k in [('skywork','Skywork'),('fsfair','FsfairX')]:
        root=one('TPAMI3-SKYWORK-SVAMP*') if p==POOLS[1] and k=='Skywork' else G;f=root/f'results/predictions/{tag}/{x.bp}/scores.npz'
        if not f.exists():continue
        z=arr(f);eq(z['problem_id'].astype(str),x.q,'RM question');eq(z['candidate_index'].astype(int),x.c,'RM candidate')
        x.record(k,'','det',z['score'],f,'score',bfile,cp='d4117fbfd81b72f41b96341238baa1e3e90a4ce1' if k=='Skywork' else '94fad49f1b3227aa8b566f415a335adb68ec544c',extra=dict(deployment_parameters=7504928768 if k=='Skywork' else 7504932864,added_training_parameters=0))
    for b in ('QM','QB'):
        rec=J(B/f'results/lilave/{b}/{x.bp}/RECEIPT.json');f=pin(rec['scores']);z=arr(f);eq(z['seeds'].astype(str),SEEDS,'tree source names');eq(z['candidate_rows'],np.arange(len(x.q)),'tree candidate rows')
        for j,s in enumerate(SEEDS):x.record('LiLaVe',b,s,z['score'][j],f,'score['+str(j)+']',bfile,selection='原文主实验深度 5，30 轮，学习率 .1，源内固定',cp=str(rec.get('selected_checkpoint_sha256') or ref(B/'PROTOCOL_LOCK.json')['sha256'])+' / 见封存树收据')
    for b,folder in [('Q15',LI/'scores'),('LM',LL/'R1/SCORES')]:
        f=folder/f'{p}.npz';z=arr(f);eq(z['candidate_rows'],np.arange(len(x.q)),'order LiLaVe')
        bb=pin(J(folder/f'{p}_RECEIPT.json')['candidate_binding']) if b=='Q15' else LL/f'R1/EVIDENCE_INPUTS/{p}_binding.npz'
        for s in SEEDS:x.record('LiLaVe',b,s,z['LiLaVe_'+s],f,'LiLaVe_'+s,bb,selection='原先冻结的树训练协议，按来源全纳入')
    f=T33/f'scores/{p}.npz';z=arr(f);bb=pin(J(T33/'INPUT_IDENTITY_LOCK.json')['pools'][x.short]['binding'])
    for k in ['CL','HS','E','F']:
        for s in (['det'] if k=='CL' else SEEDS):
            key=k if s=='det' else f'{k}_{s}';x.record(k,'Q15',s,z[key],f,key,bb)
    f=T33/f'historical/{x.short}_scores.npz'
    for s in SEEDS:x.np('SG21','Q15',s,f,'SG_'+s,bb)
    for b,sz in [('QM','7b'),('Q15','1p5b')]:
        for k,code in [('SW21','swift_l21'),('OC','clue'),('OH','hsrm_matched')]:
            for s in (['det'] if k=='OC' else SEEDS):
                basep=R1/'scores/hsrm_matched' if k=='OH' else OLD/'scores';seed='null' if s=='det' else s
                f=basep/f'{sz}/{x.ds}/{x.ds}_test__{code}__seed_{seed}.jsonl'
                x.json_scores(k,b,s,f,bfile)
    for rec in csvrows(SW/'SCORE_STREAMS.csv'):
        if rec['pool']!=p:continue
        b={'QM7':'QM','QM1.5':'Q15','LM3':'LM'}[rec['model']];f=SW/rec['file'];check(digest(f)==rec['sha256'],'SW source')
        ck=next(q for q in csvrows(SW/'CHECKPOINTS.csv') if (q['model'],q['domain'],q['seed'])==(rec['model'],'math' if is_math else 'gsm8k',rec['seed']))
        check(ck['sha256']==rec['checkpoint_sha256'],'SW selected ID')
        x.json_scores('SW28',b,rec['seed'],f,bfile,cp=ck['sha256'],selection='原始 DEV strict Pair 最早最高轮 '+ck['epoch'],extra=dict(added_training_parameters=ck['parameters'],deployment_parameters=ck['parameters'],historical_cost=ck['wall_seconds'],hardware='RTX 5090',cost_scope='该种子源域头训练墙钟秒；跨池复用'))
    ff=EX/f'P4-MECH-01/inputs/{p}.npz'
    for k in ('Mean','LME'):
        for view in ('Full','Last25','Spread25'):
            if k=='LME' and view=='Full':continue
            for s in SEEDS:x.np(k if k=='Mean' and view=='Full' else k+'-'+view,'QM',s,ff,f'{k}/{view}/{s}',ff)
    for lab,code in [('MeanK1','M'),('StdK1','S'),('LMEK1','L'),('MSK2','P')]:
        ff=EX/f'P4-MECH-08/SCORES/{"K2" if code=="P" else "K1"}/{p}.npz'
        for s in SEEDS:x.np(lab,'QM',s,ff,f'LEARNED/{code}/{s}',ff)
def native_groups(x):
    root=R1/'analysis/cl_ldsv_supplement';st=J(root/'hmr_wrf.json');signed=OLD/'analysis/frozen_subsets.json';check(st['status']=='PASS' and digest(signed)==st['subset_sha256'],'native group receipt')
    plan=J(signed)['datasets'][x.ds]['problems'];lookup={str(a['problem_id']):a for a in plan};eq(sorted(lookup),sorted(x.names),'original group IDs')
    # The historical native executable consumes ordinal indices in candidate-ID order.
    src=R1/'r1code/cl_ldsv_supplement.py';tree=ast.parse(src.read_text())
    funcs=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in {'tie_expected','hmr_subset','wrf_subset','minmax'}]
    ns={'np':np,'Counter':Counter};exec(compile(ast.Module(body=funcs,type_ignores=[]),str(src),'exec'),ns)
    rewfile=root/f'reasonflux_min_{x.ds}.json';rec=J(rewfile);check(rec['status']=='PASS' and rec['count']==len(x.q),'native rewards');rewards=rec['values']
    old={ (r['method'],r['metric']):float(r['value']) for r in st['rows'] if r['dataset']==x.ds}
    outcomes={};supported={}
    for k in (1,2,4,8):
        supported[str(k)]=k!=1 and all(np.array_equal(x.g[i,:,:k],np.asarray([list(x.rows[i][sub])+[-1]*(k-len(sub)) for sub in lookup[name]['subsets'][str(k)]])) for i,name in enumerate(x.names))
    check(supported['8'],'old native group8 membership '+x.p);supported['All']=True
    for method in ('HMR','WRF'):
        which=ns[method.lower()+'_subset'];access=[]
        for k,ok in supported.items():
            if not ok:continue
            values=[]
            for i,(name,r) in enumerate(zip(x.names,x.rows)):
                items=[(int(x.c[j]),int(j),x.canon[j]) for j in r]
                sets=[list(range(len(r)))] if k=='All' else lookup[name]['subsets'][k]
                values.append(np.mean([which(items,subset,rewards) for subset in sets]))
            v=np.array(values);oldkey='best_at_full' if k=='All' else 'best_at_'+k
            check(abs(v.mean()-old[method,oldkey])<1e-12,('native archived group replay',method,x.p,k,v.mean(),old[method,oldkey]))
            outcomes[method+'/'+k]=v;access.append(k)
        x.record(method,'','group',None,root/'hmr_wrf.json','native groups '+','.join(access),x.bind,cp=digest(rewfile),extra=dict(added_training_parameters=0,layer_or_input='ReasonFlux-PRM-7B 最低步骤奖励和同组答案',deployment_parameters='复用冻结 ReasonFlux-PRM-7B；组规则无训练头'))
    pack('NATIVE/'+x.p+'.npz',minimum=np.asarray(rewards),**outcomes);x.extra['native']=dict(reward=ref(rewfile),formula=ref(src),aggregate=ref(root/'hmr_wrf.json'),signed_plan=ref(signed),matching_prefixes=supported)
    table('NATIVE/'+x.p+'_published.csv',[r for r in st['rows'] if r['dataset']==x.ds])
def archived_controls(x):
    ff=EX/f'P4-FDR-01/SCORES/{x.p}.npz'
    if ff.is_file():
        keys=arr(ff).keys()
        for k in ['MS','Mean','Std','LME']:
            if k+'/42' not in keys:continue
            if k=='Mean':continue
            label=k if k=='MS' else 'FDR-'+k
            for s in SEEDS:x.np(label,'QM',s,ff,k+'/'+s,x.bind)
    # Explicit baseline methods that were produced on both fixed test pools and the official OOD target.
    for b,sz in [('QM','7b'),('Q15','1p5b')]:
        d=OLD/f'scores/{sz}/{x.ds}'
        for key in sorted({f.name.split('__')[1] for f in d.glob('*.jsonl')} - {'clue','swift_l21','sg_ldsv'}):
            for f in sorted(d.glob('*__'+key+'__*.jsonl')):
                s=f.stem.rsplit('_',1)[-1];s='det' if s=='null' else s
                x.json_scores('WO-'+key,b,s,f,x.bind)
def audit_anchors(x):
    expected={'GSM8K_FIXED':[(76.282,86.951,85.857),(76.183,87.021,86.200),68.508],'SVAMP_OOD':[(73.425,79.041,77.704),(71.265,77.741,77.195),75.271],'MATH_FIXED':[(71.567,78.776,82.120),(70.708,78.923,82.015),67.265]}[x.p];out=[]
    for k,wanted in zip(('FSA96','P96'),expected[:2]):
        z=[metrics_primary(x.v[k,s],x.y,x.g,x.rows) for s in SEEDS];actual=np.mean([[q.mean(),np.nanmean(pair),auc] for q,pair,auc in z],axis=0)*100
        check(np.max(abs(actual-np.array(wanted)))<=.000501,'published anchors '+k)
        out.append(dict(pool=x.p,method=k,Best=actual[0],Pair=actual[1],AUROC=actual[2]))
    maj=x.y[x.control['vote8']].mean()*100;check(abs(maj-expected[2])<.000501,'majority anchor');out.append(dict(pool=x.p,method='Majority',Best=maj,Pair=NA,AUROC=NA));return out
def audit_duplicates(x):
    for old,fresh in [('OH','HS'),('OC','CL'),('OC','CA')]:
        for b in ('QM','Q15'):
            a=mid(old,b);c=mid(fresh,b);slist=SEEDS if old=='OH' else ['det']
            if all((c,s) in x.v and (a,s) in x.v for s in slist):
                er=max(float(np.max(np.abs(x.v[a,s]-x.v[c,s]))) for s in slist)
                if er<=1e-12:
                    for row in x.rows_meta:
                        if row['method_id']==a:row['alias_of']=c;row['alias_max_score_difference']=er
def run():
    tic=time.perf_counter();records=[];protocol=[];anchors=[];prs={};extra={}
    for p in POOLS:
        x=Pool(p);models_for(x);archived_controls(x);native_groups(x);audit_duplicates(x);anchors.extend(audit_anchors(x))
        ids=sorted({r['method_id'] for r in x.rows_meta});records+=x.rows_meta
        pack('FROZEN_SCORES/'+p+'.npz',**{k+'/'+s:v for (k,s),v in x.v.items()})
        code={};answer=[]
        for r in x.canon:
            key=r.get('answer_key')
            tag=('answer',str(key)) if key is not None and str(key).strip() else ('unparsed',str(r['problem_id']),int(r['candidate_index']))
            code.setdefault(tag,len(code));answer.append(code[tag])
        # Preserve the answer equality rule of the historical *native* evaluators too, including unparsed outcomes.
        ncode={};native_answer=[]
        for r in x.canon:
            key=r['answer_key'];ncode.setdefault(key,len(ncode));native_answer.append(ncode[key])
        pack('BINDINGS/'+p+'.npz',questions=x.names,question=x.q,candidate_id=x.c,labels=x.y,groups=x.g,answer_code=np.array(answer),native_answer=np.array(native_answer),n=x.n,**{k:v for k,v in x.control.items() if k.startswith('vote')})
        for rr in x.rows_meta:
            protocol.append(dict(pool=p,method_id=rr['method_id'],source=rr['source'],grade='A',candidate_ids='complete; unique composite keys',label_match='all rows',candidate_text_order_sha256=x.th,canonical_file_sha256=digest(x.canonical),same_text_pair_repeats=x.mult,binding=rr['binding'],original_R9='exact slot-by-slot and original RNG',min_effective_k=int(min(8,x.n.min())),max_effective_k=8,n16=int((x.n==16).sum()),q_ge8=int((x.n>=8).sum()),score_context=rr['output']))
        prs[p]=dict(**x.provenance,checkpoints_and_bindings=x.matches,questions=len(x.names),candidates=len(x.y),all_mixed=bool(all(x.y[ix].any() and (~x.y[ix]).any() for ix in x.rows)),n16=int((x.n==16).sum()),n_ge8=int((x.n>=8).sum()),groups_sha=hasharr(x.g),boot=ref(x.parent/f'BOOTSTRAP/{p}.npz'))
        extra[p]=x.extra;log('G0_POOL',p,len(ids),len(x.rows_meta))
    table('ASSET_STREAMS.csv',records);table('PROTOCOL_MATCH.csv',protocol);table('ANCHORS.csv',anchors)
    save('G0_ASSETS.json',dict(status='PASS',pools=prs,native=extra,elapsed_s=time.perf_counter()-tic,asof=now()))
if __name__=='__main__':run()
