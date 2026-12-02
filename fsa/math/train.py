"""Question-equal, fixed 20-epoch training. One worker per paired source."""
from criteria import *
import resource,subprocess
def worker(s):
    setup();check(js(ROOT/'G0_GATE.json')['status']=='PASS','G0');verify_lock('TRAIN_CODE_LOCK.json')
    st=time.perf_counter();d=Data(SPLITS[0],True);val=Data(SPLITS[1],True);bt=Batches(d,X(d.split,s));xv=X(val.split,s)
    oo=readz(pin(assets()['fronts'][str(s)]['order']));g=torch.Generator().manual_seed(s)
    for e in range(1,21):
        o=oo[f'epoch_{e:02}'];check(np.array_equal(np.sort(o),np.arange(len(d.names))),'complete source question order')
    drawfile=ROOT/f'DRAWS/{s}.npz'
    if not drawfile.exists():
        subs=np.empty((20,len(d.names),32,8),np.int16)
        for e in range(1,21):
            for j,r in enumerate(d.rows):subs[e-1,j]=sample_one(d.y[r],s,d.names[j],e)
        pack(f'DRAWS/{s}.npz',draws=subs,questions=d.names)
    else:subs=readz(drawfile,'draws')['draws']
    ds=sha(drawfile);record=[]
    for arm in ARMS:
        tag=f'FIT/{s}/{arm}';done=ROOT/tag/'RECEIPT.json'
        if done.exists():record.append(js(done));continue
        p=init(s);initial=phash(p);opt=torch.optim.AdamW(p.values(),lr=.001,weight_decay=.0001,betas=(.9,.999),eps=1e-8,foreach=False)
        opts=[];stm=time.perf_counter();rows=[];best=-1;sel=0
        for e in range(1,21):
            prefix=f'{tag}/e{e:02}';epseal=ROOT/(prefix+'.json')
            if epseal.exists():
                ep=js(epseal);npz=pin(ep['artifact']);optstate=pin(ep['optimizer'])
                with np.load(npz,allow_pickle=False) as fin,torch.no_grad():
                    for k in RHO:p[k].copy_(torch.from_numpy(fin[k]))
                opt.load_state_dict(torch.load(optstate,map_location='cpu',weights_only=True));rows.append(ep);units=ep['dev_units']
            else:
                order=oo[f'epoch_{e:02}'];loss_sum=0.;gmax=0.;gress=0.;gn=[];ls=[];ts=time.perf_counter()
                for pos in range(0,len(order),8):
                    ix=order[pos:pos+8];opt.zero_grad(set_to_none=True)
                    vals,_=bt.batch(ix,p,arm,subs[e-1,ix] if arm in ('L','MC') else None)
                    loss=vals.sum()/8;loss.backward();gnorm=float(torch.nn.utils.clip_grad_norm_(list(p.values()),1.,error_if_nonfinite=True));opt.step()
                    v=float(vals.detach().sum());check(np.isfinite(v),'finite loss');loss_sum+=v;gmax=max(gnorm,gmax);gn.append(gnorm);ls.append(v/8)
                training_s=time.perf_counter()-ts;z=score(xv,p);check(np.isfinite(z).all(),'DEV finite');units=int(common_best(z,val.y,val.g).sum());fn=pack(prefix+'.npz',**{k:tnp(v) for k,v in p.items()},dev_scores=z,batch_grad_before_clip=np.asarray(gn),batch_loss=np.asarray(ls))
                optpath=path(prefix+'.pt');tmp=optpath.with_suffix('.pt.part');torch.save(opt.state_dict(),tmp);tmp.replace(optpath)
                ep=dict(source=s,arm=arm,epoch=e,dev_units=units,dev_den=840*len(val.names)*50,updates=len(gn),examples=len(order),candidates=len(d.cid),train_loss_question_mean=loss_sum/len(order),max_grad_before_clip=gmax,train_seconds=training_s,artifact=ref(fn),optimizer=ref(optpath))
                save(prefix+'.json',ep);rows.append(ep)
            if units>best:best=units;sel=e
        z=rows[sel-1];sp=readz(pin(z['artifact']),*RHO);mon=ref(pack(f'SELECTED/{s}_{arm}.npz',**sp))
        rr=dict(source=s,arm=arm,selected_epoch=sel,dev_units=best,dev_best=best/(840*len(val.names)*50),selected=mon,epochs=20,updates=sum(e['updates'] for e in rows),initial=initial,order=assets()['fronts'][str(s)]['order']['sha256'],draw_sha=ds if arm in ('L','MC') else None,draws_per_question=32 if arm in ('L','MC') else 0,training_cpu_wall_s=sum(e['train_seconds'] for e in rows),wall_including_io=time.perf_counter()-stm)
        check(rr['updates']==3560 and rr['selected_epoch']==max(range(1,21),key=lambda i:rows[i-1]['dev_units']),'trained epochs')
        save(str(done.relative_to(ROOT)),rr);record.append(rr);log('FIT',s,arm,sel,best,round(rr['training_cpu_wall_s'],3))
    save(f'TRAIN_SOURCE/{s}.json',dict(source=s,elapsed=time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,draw_sha=ds,receipts=record))
def manager():
    check(js(ROOT/'G0_GATE.json')['status']=='PASS','G0');verify_lock('G0_CODE_LOCK.json');check(js(ROOT/'RUN_APPROVAL.json')['full_run'] is True,'full run approval');files=['TASK_v63.md','PRELOCK.json','G0_CODE_LOCK.json','common.py','criteria.py','metrics.py','bind.py','math_gate.py','g0_real.py','train.py','predict.py','evaluate.py','independent.py','aux_audit.py','ASSETS.json','G0_GATE.json']+[f'NORMS/{s}.npz' for s in SEEDS]
    if not (ROOT/'TRAIN_CODE_LOCK.json').exists():seal_names('TRAIN_CODE_LOCK.json',files)
    verify_lock('TRAIN_CODE_LOCK.json');start=clock();ts=time.perf_counter();log('G1_START')
    streams=[open(path(f'G1_{s}.log'),'a',buffering=1) for s in SEEDS]
    workers=[subprocess.Popen([sys.executable,'-Bu',__file__,str(s)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT) for s,f in zip(SEEDS,streams)]
    rc=[w.wait() for w in workers];[f.close() for f in streams];check(rc==[0,0,0],f'training workers {rc}; inspect source logs')
    receipts=[r for s in SEEDS for r in js(ROOT/f'TRAIN_SOURCE/{s}.json')['receipts']]
    for s in SEEDS:
        rr=[r for r in receipts if r['source']==s];check(len({str(r['initial']) for r in rr})==1 and len({r['order'] for r in rr})==1 and rr[2]['draw_sha']==rr[3]['draw_sha'],'matched sources');[pin(r['selected']) for r in rr]
    save('ALL_FITS.json',dict(start=start,end=clock(),elapsed=time.perf_counter()-ts,status='15_FITS_COMPLETE',selected=receipts));log('G1_FITS_COMPLETE')
if __name__=='__main__':worker(int(sys.argv[1])) if len(sys.argv)>1 else manager()
