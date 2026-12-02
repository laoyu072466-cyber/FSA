"""Bind the MATH inputs to the parent release receipts without reading raw token states."""
from common import *
from criteria import mixed_num
import random

V62_MANIFEST='20d69927bd1e147128f9ad6ac0ecfe9aedd7d996c33bb6ae517d0009c627ecee'
EXPECTED_REVISION='b101308fe89651ea5ce025f25317fea6fc07e96e'
def indexed(manifest, file):
    matches=[]
    for line in manifest.read_text().splitlines():
        h,name=line.split(maxsplit=1)
        candidate=Path(name.removeprefix('*'))
        if (manifest.parent/candidate).resolve()==file.resolve():
            matches.append(h)
    check(len(matches)==1 and sha(file)==matches[0],f'parent index {file}')
    return matches[0]

def bind():
    parent=EX/'P4-FSA-01'
    ready=js(parent/'COMPLETE.json')
    m=pin(ready['sha256_manifest'])
    check(sha(m)==V62_MANIFEST and ready['status']=='COMPLETE_AND_STOP','v62 source seal')
    source_code={}
    for script in ('common.py','criteria.py','bind.py','math_gate.py','g0_real.py','train.py','metrics.py','predict.py','evaluate.py','independent.py'):
        source_code[script]=indexed(m,parent/script)
    for name in ('criteria.py','math_gate.py'):
        check(source_code[name]==sha(ROOT/name),'exact v62 objective and math test '+name)
    source_assets=parent/'ASSETS.json'
    indexed(m,source_assets)
    pins=js(source_assets)['parent_sha256']
    for name,h in pins.items():check(sha(EX/name)==h,'parent '+name)
    old,group,fdr=manifests()
    model=group['model']
    check(model['repo']=='Qwen/Qwen2.5-Math-7B' and model['revision']==EXPECTED_REVISION and model['block']==28 and model['hook_index']==27,'model revision and depth')
    for label,rec in group['parent_seals'].items():
        pin(rec['index'])
    for rec in group.get('provenance',{}).values():
        if isinstance(rec,dict) and {'path','bytes','sha256'}<=rec.keys():pin(rec)
    frozen=js(SCCR/'FROZEN_FRONTS.json')
    scan=js(P08/'K0_SCAN_SEAL.json')
    order_manifest=pin(js(SCCR/'G1_G2/COMPLETE.json')['manifest'])
    cfg=js(EX/'AIJ-Task25-Independent-Pooling-Three-Seed/frozen_configuration.json')
    check(cfg['archived_seed']==42 and cfg['new_head_seeds']==[123,456],'three sources')
    fronts={};asset_rows=[];splits={};coverage=[]
    for s,epoch in zip(SEEDS,(1,2,1)):
        rec=old['fronts'][f'math/{s}'];h=fdr['common_init'][f'math/{s}']
        declared=next(x for x in frozen if x['domain']=='math' and x['seed']==s)
        for kind in ('INIT','LEARNED'):
            entry=rec[kind];ck=pin(entry['checkpoint']);bundle=readz(pin(entry['frozen']));pin(entry['dev_scores'])
            check(all(ah(bundle[k])==v for k,v in entry['tensor_sha256'].items()),'tensor identity')
            check(entry['checkpoint']==declared['epoch_0_checkpoint' if kind=='INIT' else 'learned_front_checkpoint'],'same MATH checkpoints')
            check('/math/' in str(ck) and ('AIJ-Task24-' if s==42 else 'AIJ-Task25-') in str(ck),'MATH source lineage')
        check(rec['INIT']['epoch']==0 and rec['LEARNED']['epoch']==epoch,'MATH selected epochs')
        rho=readz(pin(h['frozen']),*RHO);base=readz(rec['INIT']['frozen']['path'],*RHO)
        check(sum(v.size for v in rho.values())==6337 and all(np.array_equal(v,base[k]) and ah(v)==h['tensor_sha256'][k] for k,v in rho.items()),'shared genuine rho0')
        order=SCCR/f'G1_G2/ORDERS/math_{s}.npz';indexed(order_manifest,order)
        batches=readz(order)
        check(all(np.array_equal(np.sort(batches[f'epoch_{ep:02}']),np.arange(1418)) for ep in range(1,21)),'20 inherited full permutations')
        local=pack(f'ORDERS/math_{s}.npz',**batches)
        checkpoint=pin(h['frozen']);initcopy=pack(f'INITIAL/{s}.npz',**rho)
        fronts[str(s)]=dict(learned=rec['LEARNED'],initial=rec['INIT'],rho0=h['frozen'],initial_copy=ref(initcopy),order=ref(local),source_order=ref(order))
    for split in SPLITS:
        rec=group['sources'][split];summ=pin(rec['summary']);binding=pin(rec['binding']);gf=pin(group['records'][split]['group']);can=pin(rec['canonical'])
        check(rec['summary']==next(r['summary'] for r in scan['splits'] if r['split']==split) and rec['binding']==old['splits'][split]['frozen_binding'],'summary and binding')
        cols=('problem_id','candidate_index','offsets','labels')
        b=readz(binding,*cols);u=readz(summ,*cols);g=readz(gf,'candidate_question','candidate_index','questions','members')
        check(all(np.array_equal(b[k],u[k]) for k in cols),'summary identities')
        q=b['problem_id'].astype(str);c=b['candidate_index'];y=b['labels'];names=g['questions'].astype(str)
        check(np.array_equal(g['candidate_question'].astype(str),q) and np.array_equal(g['candidate_index'],c),'group identities')
        check(len(q)==COUNTS[split][1] and len(names)==len(set(q))==COUNTS[split][0] and np.isin(y,[0,1]).all(),'counts '+split)
        with can.open() as f:
            seen=0
            for i,line in enumerate(f):
                row=json.loads(line)
                check((str(row['problem_id']),int(row['candidate_index']),int(row['label']))==(q[i],int(c[i]),int(y[i])),'canonical identities')
                seen+=1
            check(seen==len(q),'canonical length')
        by=defaultdict(list)
        for i,qn in enumerate(q):by[qn].append(i)
        members=[sorted(by[n],key=lambda i:c[i]) for n in names]
        check(all(len({int(c[i]) for i in row})==len(row) for row in members),'distinct candidate IDs')
        ns=np.array([len(row) for row in members]);pp=np.array([int(y[row].sum()) for row in members])
        pair=int(np.sum(pp*(ns-pp)))
        check(pair=={'math_train':38611,'math_val':4607,'MATH_FIXED':8541}[split],'pairs '+split)
        for name,n,p in zip(names,ns,pp):
            k=min(8,int(n));den=mixed_num(int(p),int(n-p),k)
            coverage.append(dict(split=split,question=name,n=int(n),positive=int(p),negative=int(n-p),K=k,mixed_subsets=den,all_subsets=B(n,k),ranking_gradient=bool(den)))
        a=dict(**rec,group=ref(gf),questions=len(ns),candidates=len(q),pairs=pair,mixed_questions=int(((pp>0)&(pp<ns)).sum()),min_n=int(ns.min()),max_n=int(ns.max()),n_ge8=int((ns>=8).sum()),n16=int((ns==16).sum()),n_gt16=int((ns>16).sum()),offset_sha=ah(b['offsets']),label_id_sha=ah(y),candidate_id_sha=ah(c),question_id_sha=ah(q))
        if split!='math_train':
            original=readz(binding,'plan','questions');plan=original['plan']
            check(plan.shape==(len(ns),50,8) and np.array_equal(plan.reshape(-1,8),g['members']) and np.array_equal(names,original['questions'].astype(str)),'official plan identity')
            for qi,row in enumerate(members):
                rng=random.Random(2024+int(names[qi])*1000003+8*1009)
                k=min(8,len(row));replay=np.array([rng.sample(row,k)+[-1]*(8-k) for _ in range(50)])
                check(np.array_equal(replay,plan[qi]),'R9 original RNG and padding '+str(names[qi]))
            a['r9_groups']=len(ns)*50
            a['prefix']=ref(pack(f'GROUPS/{split}.npz',questions=names,candidate_question=q,candidate_index=c,official8=plan.astype('i4'),**{f'K{k}':plan[:,:,:k].astype('i4') for k in (1,2,4,8)}))
        for s in SEEDS:
            for key,v in readz(summ,f'LEARNED/{s}/M',f'LEARNED/{s}/S').items():
                check(v.dtype==np.float64 and v.shape==(len(q),32) and np.isfinite(v).all() and (v>=0).all(),'frozen M/S channels')
                asset_rows.append(dict(split=split,source=s,key=key,path=str(summ),sha_array=ah(v),file_sha=rec['summary']['sha256']))
        splits[split]=a
    proto=js(P08/'PROTOCOL.json')
    save('ASSETS.json',dict(splits=splits,fronts=fronts,parent_sha256=pins,v62_code_sha256=source_code,backbone=model,front=proto['front'],native=proto['historical_native'],end=clock()))
    table('ASSET_MANIFEST.csv',asset_rows);table('SUBSET_COVERAGE.csv',coverage)
    log('MATH_ASSETS_BOUND')
if __name__=='__main__':setup();bind()
