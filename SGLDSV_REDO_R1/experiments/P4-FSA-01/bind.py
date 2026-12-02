"""Parent-manifest checks. TEST access at this stage is identity only."""
from common import *
import random
PINS={'P4-MECH-08/ASSET_LOCK.json':'a3a635f542cb8e2a91c66723d5e7e2a61433f6364b69db3bce9bf6eab86679c5','P4-MECH-08/K0_SCAN_SEAL.json':'aafedf710a8ad6582370065d903553739b7b193b7fa5663d9520be6576c11caa','P4-FDR-01/F0_GATE.json':'80f53720fea541e36f1015c810f7852d3a86fb71fe17e3da335d25bc7cae9847','P4-SCCR-01/GROUP_MANIFEST.json':'a5f08f8bb5bed6385c74a7b84f8f54551016b468edf9115d26e23f4303ac6363','P4-SCCR-01/FROZEN_FRONTS.json':'61324140ba6e33f0b1874827b9ab06cb2e5cc7800c72b5d18979af500dbd153b','AIJ-Task25-Independent-Pooling-Three-Seed/frozen_configuration.json':'bdb10a31b78198603575f5e783c1cc5f35d1f12d432e11cdd273991cd8cf73fb','P4-SCCR-01/G1_G2/TARGET_SEAL.json':'b881737d3c5297ce03b75dfb0214397247329de36c45ff2cf33a81d3c79df98b','P4-MECH-08/PROTOCOL.json':'55eee168eacbe44206ce9f7c1ef42ec1151e84704874a0d4e14641148fece0c5'}
ORDER_SHA=['0a07e66f8e75b74b8122ad8e30f92d99d35ab45b80ee698db4b010fdcf38bd93','8269793f07ad0944c2171d29dbf14978f54e3ad8c86ac6979d9dd5aeb3bcf2c3','56de09dd07f80a0baa154a51a14f94a34528412d89c6dc7ab4eb86e4a460b84e']
def bind():
    check(sha(ROOT/'TASK_v62.md')==js(ROOT/'PRELOCK.json')['task_sha256'],'taskbook')
    for n,h in PINS.items():check(sha(EX/n)==h,'parent '+n)
    old,group,fdr=manifests();frozen=js(SCCR/'FROZEN_FRONTS.json');scan=js(P08/'K0_SCAN_SEAL.json');data={};fronts={};rows=[]
    cfg=js(EX/'AIJ-Task25-Independent-Pooling-Three-Seed/frozen_configuration.json');check(cfg['archived_seed']==42 and cfg['new_head_seeds']==[123,456],'Task25 provenance')
    for s,want in zip(SEEDS,ORDER_SHA):
        rec=old['fronts'][f'gsm8k/{s}'];h=fdr['common_init'][f'gsm8k/{s}'];f=next(r for r in frozen if r['domain']=='gsm8k' and r['seed']==s)
        for state in ('INIT','LEARNED'):
            r=rec[state];chk=pin(r['checkpoint']);bundle=pin(r['frozen']);w=readz(bundle)
            check(all(ah(w[k])==v for k,v in r['tensor_sha256'].items()),'tensor manifest')
            check(r['checkpoint']==f['epoch_0_checkpoint' if state=='INIT' else 'learned_front_checkpoint'],'exact checkpoint')
        check(rec['INIT']['epoch']==0 and rec['LEARNED']['epoch']==(3 if s==42 else 1),'selected epoch')
        pin(rec['LEARNED']['dev_scores']);rho=readz(pin(h['frozen']));base=readz(rec['INIT']['frozen']['path'],*RHO)
        check(all(np.array_equal(rho[k],base[k]) and ah(rho[k])==h['tensor_sha256'][k] for k in RHO) and sum(x.size for x in rho.values())==6337,'real epoch0 rho')
        of=SCCR/f'G1_G2/ORDERS/gsm8k_{s}.npz';check(sha(of)==want,'20 paired source orders')
        fronts[str(s)]=dict(learned=rec['LEARNED'],initial=rec['INIT'],rho0=h['frozen'],order=ref(of))
    for split in SPLITS:
        records=group['sources'][split];summ=pin(records['summary']);bind=pin(records['binding']);gp=pin(group['records'][split]['group']);can=pin(records['canonical'])
        check(records['summary']==next(r['summary'] for r in scan['splits'] if r['split']==split) and records['binding']==old['splits'][split]['frozen_binding'],'same summary producer / row binding')
        bs=readz(bind,'problem_id','candidate_index','offsets','labels');su=readz(summ,'problem_id','candidate_index','offsets','labels');gg=readz(gp,'candidate_question','candidate_index','questions','members')
        check(all(np.array_equal(v,su[k]) for k,v in bs.items()) and np.array_equal(bs['problem_id'],gg['candidate_question']) and np.array_equal(bs['candidate_index'],gg['candidate_index']),'source row identity')
        q,c,y=bs['problem_id'].astype(str),bs['candidate_index'],bs['labels'];nq,nc=COUNTS[split];check(len(q)==nc and len(set(q))==nq and np.isin(y,[0,1]).all(),'member count / label identity')
        with can.open() as fi:
            count=0
            for i,line in enumerate(fi):
                v=json.loads(line);check((str(v['problem_id']),int(v['candidate_index']),int(v['label']))==(q[i],int(c[i]),int(y[i])),'canonical identity');count+=1
            check(count==nc,'canonical count')
        per=defaultdict(list)
        for i,name in enumerate(q):per[name].append(i)
        for name,ix in per.items():check(sorted(c[ix].tolist())==list(range(len(ix))),'stable distinct ids')
        sizes=np.asarray([len(per[name]) for name in gg['questions']])
        a=dict(**records,group=ref(gp),questions=nq,candidates=nc,min_n=int(sizes.min()),max_n=int(sizes.max()),count_n16=int((sizes==16).sum()),count_n_gt16=int((sizes>16).sum()),id_sha=ah(q),candidate_id_sha=ah(c),label_identity_sha=ah(y))
        if split!=SPLITS[0]:
            g=readz(bind,'plan','questions');orig=g['plan'];check(orig.shape==(nq,50,8) and np.all(orig>=0) and np.array_equal(orig.reshape(-1,8),gg['members']) and np.array_equal(g['questions'],gg['questions']),'canonical R9')
            verified=True
            for qi,name in enumerate(g['questions']):
                members=sorted(per[name],key=lambda i:c[i]);rng=random.Random(2024+int(name)*1000003+8*1009)
                reproduced=[[members[j] for j in rng.sample(range(len(members)),8)] for _ in range(50)]
                verified &= np.array_equal(np.asarray(reproduced),orig[qi])
            prefix=orig.astype(np.int32).copy()
            if not verified:
                for qi,name in enumerate(g['questions']):
                    for j,ix in enumerate(orig[qi]):
                        prefix[qi,j]=sorted(ix,key=lambda i:hashlib.sha256(f'P4-FSA-01/v62/prefix|{split}|{name}|{j}|{c[i]}'.encode()).digest())
            a['prefix_method']='verified original random.sample order' if verified else 'locked SHA256 order';a['r9_groups']=len(gg['members'])
            a['prefix']=ref(pack(f'GROUPS/{split}.npz',questions=g['questions'],candidate_question=q,candidate_index=c,official8=orig.astype(np.int32),**{f'K{k}':prefix[:,:,:k] for k in (1,2,4,8)}))
        if split==SPLITS[0]:
            counts=[int(y[ix].sum()) for ix in (per[n] for n in gg['questions'])];pp=np.array(counts);pairs=int(((sizes-pp)*pp).sum());check(pairs==78404 and np.sum((pp>0)&(pp<sizes))==1701,'TRAIN pair identity');a.update(train_pairs=pairs,train_mixed=1701)
        for s in SEEDS:
            z=readz(summ,f'LEARNED/{s}/M',f'LEARNED/{s}/S')
            for k,x in z.items():
                check(x.shape==(nc,32) and x.dtype==np.float64 and np.isfinite(x).all() and (x>=0).all(),'real 32D moments')
                rows.append(dict(split=split,source=s,key=k,path=summ,shape=str(x.shape),dtype=x.dtype.str,sha_array=ah(x),file_sha=records['summary']['sha256']))
        data[split]=a
    p=js(P08/'PROTOCOL.json');cg=Path('/sys/fs/cgroup')
    save('ASSETS.json',dict(splits=data,fronts=fronts,parent_sha256=PINS,backbone=p['backbone'],front=p['front'],native=p['historical_native'],cpu_quota=(cg/'cpu.max').read_text().strip(),ram=int((cg/'memory.max').read_text()),free=shutil.disk_usage(ROOT).free,end=clock()))
    table('ASSET_MANIFEST.csv',rows);log('ASSETS_BOUND')
if __name__=='__main__':setup();bind()
