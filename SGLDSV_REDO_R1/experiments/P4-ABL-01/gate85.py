from ablcore import *
from itertools import combinations
import shutil,difflib
def mathgate():
    checks=0;err64=err32=0.;profiles=[]
    for n in range(2,13):
        for p in range(1,n):
            m=n-p
            for k in range(2,n+1):
                idx=np.array(list(combinations(range(n),k)));mix=(idx[:,0]<p)&(idx[:,-1]>=p);idx=idx[mix];pc=(idx<p).sum(1);neg=np.where(idx>=p,idx,n).min(1)-p;W=np.zeros((p,m));WA=W.copy()
                np.add.at(W,(idx[:,0],neg),1/len(idx))
                for j in range(k):
                    sel=idx[:,j]<p
                    np.add.at(WA,(idx[sel,j],neg[sel]),1/(len(idx)*pc[sel]))
                near(W,matrix(p,m,k),'enumerated FSA');near(WA,matrix(p,m,k,True),'enumerated AP');near(W.sum(0),WA.sum(0),'same negative marginal')
                for mode,expected in [(False,W),(True,WA)]:
                    for tp,tol in [(torch.float64,1e-10),(torch.float32,2e-5)]:
                        # Columns supplied to the original objective are in candidate-ID order.
                        raw=np.r_[np.linspace(1.75,-.27,p),np.linspace(1.31,-.44,m)];raw[:min(2,p)]=1.75 if checks%5==0 else raw[:min(2,p)]
                        z=torch.tensor(raw[None],dtype=tp,requires_grad=True);pi=torch.arange(p)[None,:];ni=torch.arange(p,n)[None,:];maskP=torch.ones_like(pi,dtype=torch.bool);maskN=torch.ones_like(ni,dtype=torch.bool)
                        out=parent_loss.objective(z,None,pi,ni,maskP,maskN,torch.tensor(matrix(p,m,k,mode)[None],dtype=tp),'FSA')[0];out.backward()
                        u=raw[p:][None,:]-raw[:p,None];grad=expected/(1+np.exp(-u));tgt=np.r_[-grad.sum(1),grad.sum(0)];er=max(near(out.item(),np.sum(expected*np.logaddexp(0,u)),'value',tol,tol),near(z.grad.numpy()[0],tgt,'gradient',tol,tol))
                        if tp==torch.float64:err64=max(err64,er)
                        else:err32=max(err32,er)
                if k==2:near(WA,np.full((p,m),1/(p*m)),'K2=P')
                if k==n:near(WA[:,0],np.ones(p)/p,'APall=T');ck(np.count_nonzero(W)==1 and W[0,0]>0,'KAll')
                if p==1:near(W,WA,'single positive')
                checks+=1
    ck(matrix(0,3,2).size==0 and matrix(4,0,3).size==0,'pure no gradient')
    # Relabel the input positions by candidate ID, move scores across ranks and add padded scores.
    y=np.array([0,1,1,0,1,0],bool);cid=np.array([4,5,1,0,3,2]);sc=np.array([.5,1.,1.,.2,-.4,-.2])
    def stable(z,perm,ap):
        xx=z[perm];yy=y[perm];ii=cid[perm];po=np.flatnonzero(yy);ne=np.flatnonzero(~yy);po=po[np.lexsort((ii[po],-xx[po]))];ne=ne[np.lexsort((ii[ne],-xx[ne]))];ww=matrix(3,3,4,ap);return np.sum(ww*np.logaddexp(0,xx[ne][None,:]-xx[po][:,None])),ii[po[0]]
    for ap in (False,True):
        eq(stable(sc,np.arange(6),ap),stable(sc,np.array([3,0,1,5,4,2]),ap),'permutation and tied ID');changed=sc.copy();changed[4]=2.;ck(stable(changed,np.arange(6),ap)[1]!=stable(sc,np.arange(6),ap)[1],'dynamic ranks')
    return dict(status='PASS',enumerated_n_p_K=checks,FP64_max_abs=err64,FP32_max_abs=err32)
def main():
    torchenv();tic=time.perf_counter();br=EX/'P4-BRIDGE-01';ck(J(br/'COMPLETE.json')['status']=='COMPLETE_AND_STOP' and J(br/'INDEPENDENT.json')['status']=='PASS','bridge reviewed')
    tests=mathgate();files=[];line=[];covers=[];dry=[];anchors=[];reg={};profiles=set()
    for p in SIZE:
        pa=par(p);rec=parents(p)['splits'][p];bp=J(br/'ASSETS.json')['splits'][p]
        for k in ['canonical','summary','binding','group']:pin(rec[k]);eq(rec[k]['sha256'],bp[k]['sha256'],'immutable seven-split lineage')
        d=data(p);n=d['n'];q=d['q'];y=d['y'];pairs=sum(int(y[r].sum())*int((~y[r]).sum()) for r in d['rows']);expect=dict(zip(SIZE,[78404,8773,50812,38701,38611,4607,8541]))[p];eq(pairs,expect,'pair identity');eq((len(n),len(y)),SIZE[p],'rows')
        if d['groups'] is not None:eq(regen(d['names'],d['rows']),d['groups'],'fixed slots')
        reg[p]={k:rec[k] for k in ['canonical','summary','binding','group']};covers.append(dict(pool=p,questions=len(n),candidates=len(y),pairs=pairs,n16=(n==16).sum(),n_ge8=(n>=8).sum()))
        if p.endswith('_train'):
            domain=dom(p);want=(3,1,1) if domain=='gsm8k' else (1,2,1)
            for rr in d['rows']:
                pp=int(y[rr].sum());nn=len(rr)
                for k in range(2,nn+1):profiles.add((nn,pp,k))
            for j,s in enumerate(SEEDS):
                fi=parents(p)['fronts'][str(s)];eq(fi['learned']['epoch'],want[j],'front epoch');pin(fi['learned']['checkpoint']);ck(('Task24' if s==42 else 'Task25') in fi['learned']['checkpoint']['path'],'source')
                raw=fields(p,s,'M','S');raw=np.column_stack(raw);norm=npz(pa/f'NORMS/{s}.npz');eq(raw.mean(0),norm['mean'],'norm');eq(np.where(raw.std(0)<1e-6,1.,raw.std(0)),norm['denom'],'scale')
                x=X(p,s);eq(x,np.asarray((raw-norm['mean'])/norm['denom'],dtype='f4'),'train input')
                f=pin(fi['rho0']);ini=npz(f,*RHO);ck(sum(t.size for t in ini.values())==6337,'size');pack(f'INITIAL/{domain}/{s}.npz',**ini)
                o=pin(fi['order']);oo=npz(o)
                for e in range(1,21):eq(np.sort(oo[f'epoch_{e:02}']),np.arange(len(n)),'whole question order')
                shutil.copyfile(o,dest(f'ORDERS/{domain}/{s}.npz'));line.append(dict(domain=domain,source=s,initial=ref(f),order=ref(o),cal=ref(pa/f'NORMS/{s}.npz'),front=fi['learned']['checkpoint'],selected_epoch=want[j],head_parameters=6337))
                xx=None
                for arm in NEW:
                    bt=Batch(d,x,arm);pms={k:torch.nn.Parameter(torch.from_numpy(t.copy())) for k,t in ini.items()};ix=oo['epoch_01'][:8];vals,scores=bt.batch(ix,pms,'FSA');(vals.sum()/8).backward();eq(ids(ini),ids(head_np(pms)),'dry no update');gn=float(torch.norm(torch.stack([torch.norm(v.grad) for v in pms.values()])))
                    ck(gn>0 and np.isfinite(gn),'finite real gradients');v=scores.detach().numpy()
                    if xx is not None:eq(v,xx,'same initial logits')
                    xx=v.copy();dry.append(dict(domain=domain,source=s,arm=arm,examples=8,loss=float(vals.detach().mean()),grad_norm=gn,score_sha=ah(xx),unchanged=True))
                dev=domain+'_val';dd=data(dev);xv=X(dev,s)
                for arm,old in OLD.items():
                    t=J(pa/f'FIT/{s}/{old}/RECEIPT.json');ck(ids(ini)==t['initial'],'parent initial');pin(t['selected']);epoch=t['selected_epoch'];sf=pa/f'FIT/{s}/{old}/e{epoch:02}.npz';devscore=score32(xv,weights(dev,s,old));eq(devscore,npz(sf,'dev_scores')['dev_scores'],'selected dev');eq(int(units(devscore,dd['y'],dd['groups']).sum()),t['dev_units'],'original DEV')
        if p in POOLS:
            arch=npz(pa/f'RAW/{p}.npz')
            expected=dict(zip(POOLS,[(76.183,76.282,76.713),(71.265,73.425,73.361),(70.708,71.567,71.245)]))[p]
            for ind,(arm,old) in enumerate(OLD.items()):
                src=[]
                for s in SEEDS:
                    z=score32(X(p,s),weights(p,s,old));eq(z,arch[f'{s}/{old}'],'parent TEST scores');src.append(units(z,y,d['groups']).mean()/840*100)
                ck(abs(np.mean(src)-expected[ind])<=.000501,'anchor');anchors.append(dict(pool=p,arm=arm,best=np.mean(src),displayed=expected[ind]))
    for n,p,k in profiles:
        W=matrix(p,n-p,k);WA=matrix(p,n-p,k,True);near(W.sum(),1,'actual W');near(W.sum(0),WA.sum(0),'actual beta');near(WA.sum(1),np.full(p,1/p),'actual AP')
    table('COVERAGE.csv',covers);table('G0_DRY.csv',dry);table('NATIVE_ANCHORS.csv',anchors);table('ACTUAL_PROFILES.csv',[dict(n=n,n_pos=p,k=k) for n,p,k in sorted(profiles)])
    save('ASSETS.json',dict(splits=reg,source_rows=line,bridge=ref(br/'COMPLETE.json'),front_sha=ref(br/'LINEAGE.csv'),parent_code=[ref(par(POOLS[0])/n) for n in ('common.py','criteria.py','train.py')]))
    table('LINEAGE.csv',[dict(domain=x['domain'],source=x['source'],initial=x['initial']['sha256'],front=x['front']['sha256'],order=x['order']['sha256'],calibration=x['cal']['sha256'],epoch=x['selected_epoch']) for x in line])
    save('PRELOCK.json',dict(time=ts(),primary=[(p,'K8-'+a) for p in POOLS for a in NEW],reps=10000,seed=BOOT,m=9,targets='official ordered R9',train='original 20 epochs; earliest R9 best; batches of 8; final batch divided by 8',arms=ARMS,additional_fit_count=18,updates=70380,budget_scopes=['all','n16','MATH n>=8'],authorization='两份 v85 任务书转交，负责人要求一起执行。范围为本次18次尾部拟合。',forecast_numeric_s=1050,forecast_new_bytes=450*2**20,cpu_quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),ram=Path('/sys/fs/cgroup/memory.max').read_text().strip(),free=shutil.disk_usage(R).free,training_workers=3,threads_each=1,limit_s=1800,limit_bytes=2**30))
    shutil.copyfile(par(POOLS[0])/'criteria.py',dest('PARENT/criteria.py'));shutil.copyfile(par(POOLS[0])/'train.py',dest('PARENT/train.py'))
    dest('LOSS_DIFF.md').write_text('复用父 criteria.Batches.batch 和 objective 的动态稳定排序、掩码、softplus 和反传。唯一目标变更位于 ablcore.matrix 和 Batch 中的逐题正负名次系数。K4、KAll 替换 K，AllPos 将每列负边际均分给所有正名次。每个真实候选仍只前向一次。\n')
    save('G0.json',dict(status='PASS',time=ts(),elapsed_s=time.perf_counter()-tic,math=tests,profiles=len(profiles),dry_batches=len(dry),updates=0))
    save('TRAIN_CODE_LOCK.json',dict(time=ts(),files={p.name:sha(p) for p in list(R.glob('*.py'))+[R/'TASK_v85.md',R/'PRELOCK.json',R/'ASSETS.json',R/'G0.json']}))
if __name__=='__main__':main()
