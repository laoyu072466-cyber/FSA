from criteria import *
from metrics import outcomes,negative_rank_mass
import resource
def main():
    setup();a=assets();check(js(ROOT/'G0_MATH.json')['status']=='PASS','math gate');t0=time.perf_counter()
    train=Data(SPLITS[0],True);dev=Data(SPLITS[1],True)
    ix=sorted(range(len(train.names)),key=lambda i:hashlib.sha256(f'P4-FSA-01/v62/dry|{train.names[i]}'.encode()).digest())[:8]
    dry=[];donor=[];rankout=[];heat=[];match={};norms={};tt={}
    for s in SEEDS:
        raw=raw64(train.split,s);mean=raw.mean(0);sd=raw.std(0);den=np.where(sd<1e-6,1,sd);norms[str(s)]=ref(pack(f'NORMS/{s}.npz',mean=mean,sd=sd,denom=den))
        batches=Batches(train,X(train.split,s));p=init(s);before=phash(p);draw=np.asarray([sample_one(train.y[train.rows[i]],s,train.names[i],1) for i in ix]);tk=time.perf_counter()
        for arm in ARMS:
            deltas=[]
            for rep in range(8):
                for par in p.values():par.grad=None
                ts=time.perf_counter();arr,_=batches.batch(ix,p,arm,draw);loss=arr.sum()/8;loss.backward();grad=float(torch.linalg.vector_norm(torch.cat([v.grad.flatten() for v in p.values()])))
                deltas.append(time.perf_counter()-ts);check(np.isfinite(grad) and grad>0 and np.isfinite(loss.item()) and phash(p)==before,'dry gradient/identity')
            dry.append(dict(source=s,arm=arm,questions=8,candidates=int(train.n[ix].sum()),no_steps=True,loss=loss.item(),grad=grad,median_batch_seconds=float(np.median(deltas)),max_seconds=max(deltas),initial=hashlib.sha256(json.dumps(before,sort_keys=True).encode()).hexdigest()))
        native=fromfile(a['fronts'][str(s)]['learned']['frozen']['path']);alltime=0
        for d in (train,dev):
            st=time.perf_counter();raw=raw64(d.split,s);raw[:,32:]=np.sqrt(raw[:,32:]**2+1e-6);z=score(raw.astype('f'),native)
            if d is dev:
                archived=readz(a['fronts'][str(s)]['learned']['dev_scores']['path'],'score')['score'].reshape(-1);err=np.abs(archived-z);match[str(s)]=dict(max_abs=float(err.max()),n=len(z),sha_archived=ah(archived));check(np.allclose(z,archived,atol=a['native']['logit_atol'],rtol=a['native']['logit_rtol']),'old DEV replay');z=archived
            out=outcomes(z,d);outpath=pack(f'G0_DONOR_QUESTION/{d.split}_{s}.npz',question=d.names,candidate_count=d.n,score=z,**out)
            for k,V in out.items():
                for scope,sel in [('all',np.ones(len(d.n),bool)),('n16',d.n==16)]:
                    ok=sel&np.isfinite(V[:,0]);v=V[ok]
                    if len(v):donor.append(dict(split=d.split,source=s,k=k,scope=scope,q=int(ok.sum()),candidates=int(d.n[ok].sum()),**{c:float(np.nanmean(v[:,j])) if np.isfinite(v[:,j]).any() else '' for j,c in enumerate(FIELDS)}))
                H=np.zeros((17,17,2));R=np.zeros((17,17));hhi=[];neff=[];topw=[];qs=0
                for i,r in enumerate(d.rows):
                    kk=len(r) if k=='All' else int(k)
                    if kk>len(r):continue
                    yy=d.y[r];qrank=negative_rank_mass(z[r],yy,kk);n=len(r);H[:n+1,:n+1]+=qrank;qs+=1
                    risk=risk_moments(z[r],yy,kk)
                    if risk:
                        _,_,w=risk;R[:w.shape[0],:w.shape[1]]+=w;hhi.append(float((w*w).sum()));neff.append(1/hhi[-1]);topw.append(float(w[0,0]))
                check(qs>0,'diagnostic cohort');check(abs(H[:,:,1].sum()/qs-np.nanmean(V[:,2]))<2e-12,'wrong-rank/gap')
                for gr,nr in zip(*np.nonzero(H[:,:,0])):rankout.append(dict(split=d.split,source=s,k=k,global_rank=gr,negative_rank=nr,all_wrong_mass=H[gr,nr,0]/qs,mixed_wrong_mass=H[gr,nr,1]/qs,questions=qs))
                for pr,nr in zip(*np.nonzero(R)):heat.append(dict(split=d.split,source=s,k=k,positive_rank=pr+1,negative_rank=nr+1,mean_weight=R[pr,nr]/len(hhi),top_pair=np.mean(topw),mean_HHI=np.mean(hhi),mean_effective_pairs=np.mean(neff),mixed_questions=len(hhi)))
            alltime+=time.perf_counter()-st
        tt[str(s)]=alltime;log('G0_SOURCE',s)
    table('G0_DRY.csv',dry);table('DONOR_BUDGET.csv',donor);table('DONOR_WRONG_RANK.csv',rankout);table('DONOR_RANK_WEIGHTS.csv',heat)
    md={arm:float(np.median([r['median_batch_seconds'] for r in dry if r['arm']==arm])) for arm in ARMS};update_cost=sum(md.values())*213*20*3
    cg=Path('/sys/fs/cgroup');disk=shutil.disk_usage(ROOT);check(disk.free>1024**3 and int((cg/'memory.max').read_text())>2*1024**3,'capacity')
    save('G0_GATE.json',dict(status='PASS',executed_sha=sha(__file__),engineering_note='First zero-update attempt stopped at a duplicate Python keyword when saving the donor table. Original log retained. No optimizer step; numerical thresholds and data unchanged.',end=clock(),benchmarked_qids=train.names[ix].tolist(),norms=norms,native_dev_replay=match,donor_seconds=tt,dry_seconds=md,estimated_training_core_seconds=update_cost,estimated_training_wall_range_s=[int(update_cost/3),int(update_cost*2+90)],estimated_eval_and_recompute_wall_range_s=[int(sum(tt.values())*2),int(sum(tt.values())*15+75)],estimated_increment_disk_MiB=540,cpu=a['cpu_quota'],ram_bytes=a['ram'],free_bytes=disk.free,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,elapsed_s=time.perf_counter()-t0,decision='technical PASS; authorized CPU; no target outcome used'))
    log('G0_PASS')
if __name__=='__main__':main()
