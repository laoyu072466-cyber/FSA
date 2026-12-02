"""Two new width-384 heads per historical source. Each optimizer is created once."""
from cap_model import *
from criteria import Batches
import resource,subprocess

def worker(s):
    setup();verify_lock('CODE_LOCK.json');check(js(ROOT/'G0_GATE.json')['status']=='PASS','G0')
    train=Data(SPLITS[0],True);dev=Data(SPLITS[1],True)
    x=X(train.split,s);xv=X(dev.split,s);batch=Batches(train,x)
    orders=readz(ROOT/f'ORDERS/{s}.npz');initial=readz(ROOT/f'INITIAL/{s}_384.npz',*RHO)
    records=[];start=time.perf_counter()
    for cond in ('P384','F384'):
        arm=parent_arm(cond);folder=ROOT/f'FITS/{s}/{cond}'
        folder.mkdir(parents=True,exist_ok=False)
        par=as_params(initial);op=torch.optim.AdamW(list(par.values()),lr=.001,weight_decay=.0001,betas=(.9,.999),eps=1e-8,foreach=False)
        units=[];epochs=[];wall=time.perf_counter()
        for e in range(1,21):
            order=orders[f'epoch_{e:02}']
            check(len(order)==1701 and len(order)%8==5,'fixed question budget')
            gradients=[];losses=[];candidates=0;online=0.;tic=time.perf_counter()
            for j in range(0,len(order),8):
                ix=order[j:j+8];op.zero_grad(set_to_none=True)
                vals,_=batch.batch(ix,par,arm)
                loss=vals.sum()/8;loss.backward()
                gn=torch.nn.utils.clip_grad_norm_(list(par.values()),1.,error_if_nonfinite=True);op.step()
                total=float(vals.detach().sum());online+=total;candidates+=int(train.n[ix].sum())
                gradients.append(float(gn));losses.append(total/8)
            elapsed=time.perf_counter()-tic
            check(candidates==26967 and len(gradients)==213 and np.isfinite(online),'fixed budget')
            z=score(xv,par);check(np.isfinite(z).all(),'finite DEV scores');v=int(common_best(z,dev.y,dev.g).sum());units.append(v)
            pp,auc=pair_auc(z,dev)
            with torch.inference_mode():
                active=F.linear(torch.from_numpy(xv),par[RHO[0]][96:],par[RHO[1]][96:])>0
                fraction=float(active.float().mean());coverage=int(active.any(0).sum())
                pn=float(torch.linalg.vector_norm(torch.cat([p.flatten() for p in par.values()])))
                ow=float(torch.linalg.vector_norm(par[RHO[2]][:,96:]))
            prefix=f'FITS/{s}/{cond}/e{e:02}'
            artifact=pack(prefix+'.npz',**{k:tnp(p) for k,p in par.items()},dev_scores=z,batch_gradient_preclip=np.asarray(gradients),batch_loss=np.asarray(losses))
            optpath=path(prefix+'.pt');tmp=optpath.with_suffix('.part');torch.save(op.state_dict(),tmp);tmp.replace(optpath)
            # Dense GEMM work from ACTUAL candidate forwards. Input embeddings carry no input gradient.
            ff=candidates*2*(64+1)*384;bw=candidates*(2*64+4)*384
            row=dict(source=s,condition=cond,width=384,epoch=e,questions=len(order),candidates=candidates,updates=len(gradients),clipped_steps=sum(v>1 for v in gradients),mean_gradient_preclip=float(np.mean(gradients)),max_gradient_preclip=max(gradients),parameter_norm=pn,extra_output_norm=ow,dev_extra_activation_fraction=fraction,dev_extra_units_active=coverage,online_train_loss=online/len(order),dev_units=v,dev_Best_pct=100*v/(840*9450),dev_Pair_pct=float(np.mean(pp)*100),dev_AUROC_pct=100*auc,training_wall_s=elapsed,forward_matmul_flops=ff,backward_matmul_flops=bw)
            save(prefix+'.json',dict(**row,artifact=ref(artifact),optimizer=ref(optpath)));epochs.append(row)
        chosen=units.index(max(units))+1
        params=readz(epoch_path(s,cond,chosen),*RHO);selected=pack(f'SELECTED/{s}_{cond}.npz',**params)
        rec=dict(source=s,condition=cond,width=384,selected_epoch=chosen,epochs=20,updates=sum(z['updates'] for z in epochs),initial=ref(ROOT/f'INITIAL/{s}_384.npz'),order=ref(ROOT/f'ORDERS/{s}.npz'),selected=ref(selected),train_loop_seconds=sum(z['training_wall_s'] for z in epochs),elapsed=time.perf_counter()-wall)
        check(rec['updates']==4260,'per-fit updates');save(f'FITS/{s}/{cond}/RECEIPT.json',rec);table(f'FITS/{s}/{cond}/TRAJECTORY.csv',epochs);records.append(rec);log('FIT',s,cond,chosen,rec['updates'])
    save(f'WORKERS/{s}.json',dict(source=s,elapsed=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,receipts=records))
def manager():
    check(js(ROOT/'G0_GATE.json')['status']=='PASS','G0 first');verify_lock('CODE_LOCK.json')
    start=clock();tic=time.perf_counter();logs=[path(f'G1_{s}.log').open('x',buffering=1) for s in SEEDS]
    procs=[subprocess.Popen([sys.executable,'-Bu',__file__,str(s)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT) for s,f in zip(SEEDS,logs)]
    codes=[p.wait() for p in procs]
    for f in logs:f.close()
    check(codes==[0,0,0],f'training exit codes {codes}')
    records=[]
    for s in SEEDS:
        records.extend(js(ROOT/f'WORKERS/{s}.json')['receipts'])
        for cond in ('P96','F96'):
            rr=js(PARENT/f'FIT/{s}/{parent_arm(cond)}/RECEIPT.json')
            src=pin(rr['selected']);to=selected_path(s,cond);to.parent.mkdir(exist_ok=True);shutil.copyfile(src,to)
            records.append(dict(source=s,condition=cond,width=96,selected_epoch=rr['selected_epoch'],epochs=20,updates=rr['updates'],initial=ref(ROOT/f'INITIAL/{s}_96.npz'),order=ref(ROOT/f'ORDERS/{s}.npz'),selected=ref(to),parent_selected=ref(src),train_loop_seconds=rr['training_cpu_wall_s'],reuse=True))
    check(len(records)==12 and sum(r['updates'] for r in records if r['width']==384)==25560,'six fits')
    save('ALL_FITS.json',dict(start=start,end=clock(),elapsed=time.perf_counter()-tic,new_fits=6,reused=6,new_updates=25560,conditions=records))
    log('G1_PASS')
if __name__=='__main__':worker(int(sys.argv[1])) if len(sys.argv)>1 else manager()
