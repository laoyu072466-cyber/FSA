"""Input identity, narrow DEV trajectory, function-preserving initialization and CPU budget."""
from cap_model import *
from criteria import Batches
from collections import Counter
import random,resource,platform
PINS={'PRIMARY_SIM6.csv':'c6f5b954c62f7d3ab3cf2e14e99ea4043d42f7fc3606433e8814bb71a48163e3','INDEPENDENT.json':'87a19f9a715921b9575f5a242a3199c50a0f2aeccb8d056d64075139dade7c20','SHA256SUMS.txt':'20d69927bd1e147128f9ad6ac0ecfe9aedd7d996c33bb6ae517d0009c627ecee'}
def audit_assets():
    for n,h in PINS.items():check(sha(PARENT/n)==h,'parent anchor '+n)
    complete=js(PARENT/'COMPLETE.json');check(complete['status']=='COMPLETE_AND_STOP' and complete['independent']=='PASS','parent status')
    for k in ('sha256_manifest','portable_release','report','handover'):pin(complete[k])
    manifest={}
    for line in (PARENT/'SHA256SUMS.txt').read_text().splitlines():
        h,n=line.split(maxsplit=1);file=(PARENT/n.removeprefix('*')).resolve()
        check(file.is_relative_to(PARENT) and sha(file)==h,'parent manifest '+n);manifest[file]=h
    check(len(manifest)==complete['source_files_hashed'],'parent manifest count')
    for name in ('common.py','criteria.py','metrics.py','math_gate.py'):
        check(sha(ROOT/name)==manifest[(PARENT/name).resolve()],'unchanged v62 '+name)
    a=js(PARENT/'ASSETS.json');model=a['backbone'];check(model['revision']=='b101308fe89651ea5ce025f25317fea6fc07e96e' and model['block']==28 and model['hook_index']==27 and model['repo']=='Qwen/Qwen2.5-Math-7B','backbone identity')
    for n,h in a['parent_sha256'].items():check(sha(EX/n)==h,'upstream '+n)
    seen=set()
    def nested(x):
        if isinstance(x,dict):
            if {'path','bytes','sha256'}<=x.keys():
                t=(x['path'],x['bytes'],x['sha256'])
                if t not in seen:pin(x);seen.add(t)
            for child in x.values():nested(child)
        elif isinstance(x,list):
            for child in x:nested(child)
    nested(a)
    sums=[];pool_pairs=dict(zip(SPLITS,(78404,8773,50812,38701)))
    for split in SPLITS:
        src=a['splits'][split];idx=readz(src['binding']['path'],'problem_id','candidate_index','offsets','labels')
        cols=readz(src['summary']['path'],*idx);check(all(np.array_equal(v,cols[k]) for k,v in idx.items()),'offset/identity '+split)
        g=readz(src['group']['path'],'questions','candidate_question','candidate_index','members')
        q=idx['problem_id'].astype(str);ids=idx['candidate_index'];y=idx['labels'];names=g['questions'].astype(str)
        check(len(q)==COUNTS[split][1] and len(names)==len(set(q))==COUNTS[split][0] and np.array_equal(q,g['candidate_question'].astype(str)) and np.array_equal(ids,g['candidate_index']),'row identity')
        with Path(src['canonical']['path']).open() as f:
            ct=0
            for j,line in enumerate(f):
                o=json.loads(line);check((str(o['problem_id']),int(o['candidate_index']),int(o['label']))==(q[j],ids[j],y[j]),'canonical identity');ct+=1
            check(ct==len(q),'canonical length')
        by=defaultdict(list)
        for j,name in enumerate(q):by[name].append(j)
        cnt=0
        for name,ix in by.items():
            check(len({int(ids[j]) for j in ix})==len(ix),'candidate IDs distinct');p=int(y[ix].sum());cnt+=p*(len(ix)-p)
        check(cnt==pool_pairs[split],'pair count')
        if split!=SPLITS[0]:
            z=readz(PARENT/f'GROUPS/{split}.npz');plan=readz(src['binding']['path'],'plan')['plan']
            check(np.array_equal(z['official8'],plan) and np.array_equal(g['members'],plan.reshape(-1,8)) and (plan>=0).all(),'official R9 identity')
            for i,qn in enumerate(names):
                ix=sorted(by[qn],key=lambda j:ids[j]);rng=random.Random(2024+int(qn)*1000003+8*1009)
                check(np.array_equal(plan[i],[rng.sample(ix,8) for _ in range(50)]),'original slots '+split)
            check(all(np.array_equal(z[f'K{k}'],plan[:,:,:k]) for k in (1,2,4,8)),'prefix identity')
        sums.append(dict(split=split,questions=len(names),candidates=len(q),pairs=cnt,groups=0 if split==SPLITS[0] else len(names)*50,offset_sha=ah(idx['offsets']),id_sha=ah(q),label_sha=ah(y)))
    for s in SEEDS:
        f=a['fronts'][str(s)];le=f['learned'];initial=f['initial']
        check(initial['epoch']==0 and le['epoch']==(3 if s==42 else 1),'GSM learned/initial epochs')
        for item in (initial,le):
            b=readz(item['frozen']['path']);check(all(ah(b[k])==hh for k,hh in item['tensor_sha256'].items()),'source tensors')
        check(('AIJ-Task24-' if s==42 else 'AIJ-Task25-') in initial['checkpoint']['path'] and '/gsm8k/' in initial['checkpoint']['path'],'GSM lineage')
        original=readz(initial['frozen']['path'],*RHO);rho=readz(f['rho0']['path'],*RHO)
        check(all(np.array_equal(original[k],rho[k]) for k in RHO),'genuine rho0')
    a['cap_parent']=dict(root=str(PARENT),complete=ref(PARENT/'COMPLETE.json'),anchors=PINS,files=len(manifest),external_refs=len(seen),identities=sums)
    save('ASSETS.json',a);table('INPUT_IDENTITY.csv',sums)
def originals(a,d,v,src,x,xv):
    orig=readz(pin(a['fronts'][str(src)]['order']))
    for ep in range(1,21):check(np.array_equal(np.sort(orig[f'epoch_{ep:02}']),np.arange(1701)),'question order')
    # Copy the source archive byte-for-byte to preserve its exact existing hash.
    of=path(f'ORDERS/{src}.npz');shutil.copyfile(a['fronts'][str(src)]['order']['path'],of);check(sha(of)==a['fronts'][str(src)]['order']['sha256'],'order copy')
    out=[];u0=phash(init(src))
    for cond,expect in zip(('P96','F96'),EXPECTED_EPOCHS[src]):
        arm=parent_arm(cond);record=js(PARENT/f'FIT/{src}/{arm}/RECEIPT.json');units=[]
        check(record['initial']==u0 and record['order']==sha(of),'initial and order identity')
        for ep in range(1,21):
            info=js(PARENT/f'FIT/{src}/{arm}/e{ep:02}.json');w=pin(info['artifact']);z=score(xv,fromfile(w));stored=readz(w,'dev_scores')['dev_scores']
            u=int(common_best(z,v.y,v.g).sum());check(np.array_equal(z,stored) and u==info['dev_units'] and info['updates']==213,'original DEV epoch')
            units.append(u)
        choice=units.index(max(units))+1;check(choice==record['selected_epoch']==expect,'archived selection')
        sel=pin(record['selected']);pars=fromfile(sel);chosen=readz(parent_ep(src,cond,choice),*RHO)
        check(all(np.array_equal(tnp(pars[k]),chosen[k]) for k in RHO),'original selected weights')
        raw_train=score(x,pars);raw_dev=score(xv,pars)
        pack(f'G0_NARROW/{src}_{cond}.npz',train=raw_train,dev=raw_dev,epoch_dev_units=np.array(units))
        out.append(dict(source=src,arm=cond,selected_epoch=choice,train_scores_sha=ah(raw_train),dev_scores_sha=ah(raw_dev),selected_sha=sha(sel),verified_epochs=20))
    return out
def check_initial(s,d,x,ix):
    old,wide,pre,post=build_initial(s);nums=[state_count(old),state_count(wide)]
    check(nums==[6337,25345] and torch.equal(wide[RHO[0]][:96],old[RHO[0]]) and torch.equal(wide[RHO[1]][:96],old[RHO[1]]) and torch.equal(wide[RHO[2]][:,:96],old[RHO[2]]) and torch.equal(wide[RHO[3]],old[RHO[3]]) and (wide[RHO[2]][:,96:]==0).all(),'width identity')
    for w,pars in ((96,old),(384,wide)):pack(f'INITIAL/{s}_{w}.npz',**{k:tnp(z) for k,z in pars.items()})
    pack(f'INITIAL/{s}_RNG.npz',before=tnp(pre),after=tnp(post))
    initial=dict(source=s,seed_wide=extra_seed(s),dtype='torch.float32',torch_version=str(torch.__version__),narrow=phash(old),wide=phash(wide),rng_before=ah(tnp(pre)),rng_after=ah(tnp(post)))
    rowix=np.concatenate([d.rows[i] for i in ix]);in_tensor=torch.from_numpy(x[rowix])
    extra=F.relu(F.linear(in_tensor,wide[RHO[0]][96:],wide[RHO[1]][96:]));vary=extra.std(0,unbiased=False)
    check(torch.count_nonzero(vary)>0 and torch.isfinite(extra).all(),'extra features nondegenerate')
    initial['varying_extra_units']=int(torch.count_nonzero(vary));initial['activation_fraction']=float((extra>0).float().mean())
    rows=[];worst=0.
    for dtype,tol in ((torch.float64,1e-10),(torch.float32,2e-5)):
        b=Batches(d,x);b.x=b.x.to(dtype)
        if dtype==torch.float64:
            wk=b.wk.to(dtype)
            for i in ix:
                ny=d.y[d.rows[i]];pp=int(ny.sum());mm=len(ny)-pp;kk=min(8,len(ny))
                wk[i,:pp,:mm]=torch.tensor(np.asarray(counts(pp,mm,kk))/mixed_num(pp,mm,kk),dtype=dtype)
            b.wk=wk
        for arm in ('P','FSA'):
            runs=[]
            for pars in (old,wide):
                pt=as_params(pars,dtype);before=phash(pt);deltas=[]
                for _ in range(3):
                    for z in pt.values():z.grad=None
                    tic=time.perf_counter();values,sc=b.batch(ix,pt,arm);loss=values.sum()/8;loss.backward()
                    gradnorm=torch.linalg.vector_norm(torch.cat([par.grad.ravel() for par in pt.values()]));deltas.append(time.perf_counter()-tic)
                    check(torch.isfinite(gradnorm) and phash(pt)==before,'no-update parameters / finite gradients')
                runs.append((tnp(sc),tnp(values),[tnp(pt[k].grad).copy() for k in RHO],float(np.median(deltas))))
            narrow,large=runs;og=narrow[2];wg=large[2];g0=[wg[0][:96],wg[1][:96],wg[2][:,:96],wg[3]]
            err=lambda a,b:float(np.max(np.abs(a-b)))
            for lhs,rhs in [(narrow[0],large[0]),(narrow[1],large[1]),*zip(og,g0)]:np.testing.assert_allclose(lhs,rhs,atol=tol,rtol=tol)
            check(np.count_nonzero(wg[0][96:])==0 and np.count_nonzero(wg[1][96:])==0 and np.linalg.norm(wg[2][:,96:])>0,'new parameter pathways')
            rows.append(dict(source=s,loss=arm,dtype=str(dtype),score_abs=err(narrow[0],large[0]),loss_abs=err(narrow[1],large[1]),old_grad_abs=max(err(l,r) for l,r in zip(og,g0)),extra_output_grad_norm=float(np.linalg.norm(wg[2][:,96:])),extra_input_grad_norm=0.,optimizer_steps=0,median_seconds_wide=large[3]))
            if dtype==torch.float32:worst=max(worst,large[3])
    return initial,rows,worst
def main():
    setup();verify_lock('CODE_LOCK.json');check(js(ROOT/'G0_MATH.json')['status']=='PASS','math identity')
    tic=time.perf_counter();audit_assets();a=assets();d=Data('gsm8k_train',True);v=Data('gsm8k_val',True)
    ix=sorted(range(len(d.names)),key=lambda i:hashlib.sha256(f'P4-CAP-01|dry|{d.names[i]}'.encode()).digest())[:8]
    nar=[];checks=[];initial=[];batch_time=[];score_rows=[]
    for s in SEEDS:
        raw=raw64(d.split,s);mean=raw.mean(0,dtype=np.float64);sd=raw.std(0,dtype=np.float64);den=np.where(sd<1e-6,1.,sd);refnorm=readz(PARENT/f'NORMS/{s}.npz')
        for k,z in [('mean',mean),('sd',sd),('denom',den)]:check(np.array_equal(refnorm[k],z),'original TRAIN scale '+k)
        shutil.copyfile(PARENT/f'NORMS/{s}.npz',path(f'NORMS/{s}.npz'))
        x=X(d.split,s);xv=X(v.split,s);nar.extend(originals(a,d,v,s,x,xv));rec,rr,t=check_initial(s,d,x,ix);initial.append(rec);checks.extend(rr);batch_time.append(t)
        par=fromfile(ROOT/f'INITIAL/{s}_384.npz');times=[]
        for _ in range(3):
            start=time.perf_counter();pred=score(xv,par);times.append(time.perf_counter()-start)
        score_rows.append(float(np.median(times))/len(xv))
    table('G0_DRY.csv',checks);table('NARROW_G0_REPLAY.csv',nar);save('INIT_IDENTITY.json',initial)
    cg=Path('/sys/fs/cgroup');disk=shutil.disk_usage(ROOT);quota=(cg/'cpu.max').read_text().strip();ram=int((cg/'memory.max').read_text())
    # Budget for actual six fitted heads, matched trajectory diagnostics, bootstrap, independent audit and two packages.
    disk_bound=3*(120*25345*4*3 + (1142+883)*10000*2 + 48*2**20)
    estimate=100+max(batch_time)*25560*2+max(score_rows)*26967*240*3+180
    check(disk_bound<=2**30 and disk.free>=2**30 and ram>=4*2**30 and estimate+time.perf_counter()-tic<1800,'predeclared resource gates')
    save('G0_GATE.json',dict(status='PASS',finish=clock(),elapsed_s=time.perf_counter()-tic,optimizer_steps=0,dry_question_ids=d.names[ix].tolist(),dry_candidates=int(d.n[ix].sum()),cpu_quota=quota,memory_limit=ram,disk_free=disk.free,forecast_increment_bytes=disk_bound,forecast_numeric_seconds=estimate,score_seconds_per_candidate=score_rows,max_wide_batch_seconds=max(batch_time),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,verified_narrow_epochs=120,source_metadata=initial,device='CPU',cpu_model=platform.processor(),disk_limit_bytes=2**30,numeric_limit_s=1800))
    log('G0_PASS')
if __name__=='__main__':main()
