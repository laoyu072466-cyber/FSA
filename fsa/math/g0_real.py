"""Zero-update MATH gradient, native DEV replay and resource tests."""
from criteria import *
import resource
def run():
    setup(); start=time.perf_counter(); verify_lock('G0_CODE_LOCK.json')
    check(js(ROOT/'G0_MATH.json')['status']=='PASS','mathematical gate')
    a=assets();d=Data(SPLITS[0],True);v=Data(SPLITS[1],True)
    # Include the shortest real TRAIN and both partial and full-eight sampling paths.
    pick=sorted(range(len(d.names)),key=lambda i:hashlib.sha256(f'P4-FSA-01/v62/dry|{d.names[i]}'.encode()).digest())
    ix=list(dict.fromkeys([int(np.argmin(d.n)),int(np.argmax(d.n)),*pick]))[:8]
    rows=[];norms={};match={}
    for s in SEEDS:
        raw=raw64(d.split,s);mu=raw.mean(0);sd=raw.std(0);den=np.where(sd<1e-6,1,sd)
        norms[str(s)]=ref(pack(f'NORMS/{s}.npz',mean=mu,sd=sd,denom=den))
        b=Batches(d,X(d.split,s));p=init(s);before=phash(p)
        draws=np.asarray([sample_one(d.y[d.rows[i]],s,d.names[i],1) for i in ix])
        for arm in ARMS:
            timings=[]
            for rep in range(3):
                for t in p.values():t.grad=None
                st=time.perf_counter();losses,_=b.batch(ix,p,arm,draws);loss=losses.sum()/8;loss.backward()
                grad=float(torch.linalg.vector_norm(torch.cat([t.grad.flatten() for t in p.values()])))
                check(np.isfinite(loss.item()) and np.isfinite(grad) and grad>0 and before==phash(p),'zero-update '+arm)
                timings.append(time.perf_counter()-st)
            rows.append(dict(source=s,arm=arm,loss=float(loss.detach()),gradient=grad,seconds=float(np.median(timings)),parameter_hash_unchanged=True,steps=0))
        raw=raw64(v.split,s);raw[:,32:]=np.sqrt(raw[:,32:]**2+1e-6)
        native=score(raw.astype('f'),fromfile(a['fronts'][str(s)]['learned']['frozen']['path']))
        archive=readz(a['fronts'][str(s)]['learned']['dev_scores']['path'],'score')['score'].reshape(-1)
        check(np.allclose(native,archive,rtol=a['native']['logit_rtol'],atol=a['native']['logit_atol']),'native MATH DEV checkpoint')
        match[str(s)]=float(np.max(np.abs(native-archive)))
    table('G0_DRY.csv',rows)
    cg=Path('/sys/fs/cgroup');ram=int((cg/'memory.max').read_text());free=shutil.disk_usage(ROOT).free
    check(ram>=4*2**30 and free>=2**30,'local resource capacity')
    med={arm:float(np.median([r['seconds'] for r in rows if r['arm']==arm])) for arm in ARMS}
    save('G0_GATE.json',dict(status='PASS',end=clock(),elapsed_s=time.perf_counter()-start,cpu_quota=(cg/'cpu.max').read_text().strip(),ram_limit_bytes=ram,free_disk_bytes=free,forecast_increment_MiB=540,disk_ceiling_bytes=2**30,forecast_peak_ram_GiB=4,workers=3,threads_per_worker=1,estimated_training_core_seconds=sum(med.values())*178*20*3,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,initial_hash_checks=15,optimizer_steps=0,native_dev_max_abs=match,norms=norms,question_counts={k:v['questions'] for k,v in a['splits'].items()}))
    log('G0_PASS 15 zero-update runs')
if __name__=='__main__':run()
