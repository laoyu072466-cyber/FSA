from ablcore import *
import subprocess,resource
def worker(domain,s):
    torchenv();chkcode();ck(J(R/'G0.json')['status']=='PASS','G0');start=time.perf_counter();tr=data(domain+'_train');dv=data(domain+'_val');x=X(domain+'_train',s);xv=X(domain+'_val',s);oo=npz(R/f'ORDERS/{domain}/{s}.npz');ini=init(domain,s);records=[]
    for arm in NEW:
        name=f'FIT/{domain}/{s}/{arm}';out=R/name
        if (out/'RECEIPT.json').exists():records.append(J(out/'RECEIPT.json'));continue
        bat=Batch(tr,x,arm);parms={k:torch.nn.Parameter(torch.from_numpy(v.copy())) for k,v in ini.items()};opt=torch.optim.AdamW(parms.values(),lr=.001,weight_decay=.0001,betas=(.9,.999),eps=1e-8,foreach=False);best=-1;selected=0;epochs=[]
        for e in range(1,21):
            pref=f'{name}/e{e:02}';mark=R/(pref+'.json')
            if mark.exists():
                ep=J(mark);p=npz(pin(ep['weights']),*RHO)
                with torch.no_grad():
                    for k in RHO:parms[k].copy_(torch.from_numpy(p[k]))
                opt.load_state_dict(torch.load(pin(ep['optimizer']),map_location='cpu',weights_only=True))
            else:
                order=oo[f'epoch_{e:02}'];tic=time.perf_counter();losses=[];gn=[];total=0.
                for j in range(0,len(order),8):
                    ix=order[j:j+8];opt.zero_grad(set_to_none=True);vals,_=bat.batch(ix,parms,'FSA');loss=vals.sum()/8;loss.backward();gn.append(float(torch.nn.utils.clip_grad_norm_(list(parms.values()),1.,error_if_nonfinite=True)));opt.step();losses.append(float(loss.detach()));total+=float(vals.detach().sum())
                sec=time.perf_counter()-tic;devlog=score32(xv,list(head_np(parms).values()));u=int(units(devlog,dv['y'],dv['groups']).sum());pt=pack(pref+'.npz',**head_np(parms),dev_scores=devlog,batch_grad=np.array(gn),batch_loss=np.array(losses));of=dest(pref+'.pt');tmp=of.with_suffix('.pt.partial');torch.save(opt.state_dict(),tmp);tmp.replace(of)
                ep=dict(epoch=e,domain=domain,source=s,arm=arm,updates=len(gn),mean_grad=np.mean(gn),max_grad=max(gn),clipped_steps=sum(x>1 for x in gn),online_train_loss=total/len(order),dev_units=u,dev_Best=100*u/(840*50*len(dv['names'])),wall_s=sec,weights=ref(pt),optimizer=ref(of));save(pref+'.json',ep)
            epochs.append(ep)
            if ep['dev_units']>best:best=ep['dev_units'];selected=e
        chosen=pack(f'SELECTED/{domain}/{s}_{arm}.npz',**npz(pin(epochs[selected-1]['weights']),*RHO));r=dict(domain=domain,source=s,arm=arm,selected_epoch=selected,dev_units=best,initial=ids(ini),order=ref(R/f'ORDERS/{domain}/{s}.npz'),selected=ref(chosen),updates=sum(x['updates'] for x in epochs),epochs=20,wall_s=sum(x['wall_s'] for x in epochs));eq(r['updates'],4260 if domain=='gsm8k' else 3560,'updates');save(name+'/RECEIPT.json',r);records.append(r);log('fit',domain,s,arm,selected)
    save(f'WORKERS/{domain}_{s}.json',dict(fits=records,elapsed_s=time.perf_counter()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
def main():
    if len(sys.argv)==3:worker(sys.argv[1],int(sys.argv[2]));return
    tic=time.perf_counter();subprocess.run([sys.executable,'-Bu',str(R/'gate85.py')],check=True);log('G0_PASS')
    for domain in ('gsm8k','math'):
        sinks=[dest(f'worker_{domain}_{s}.log').open('a') for s in SEEDS];pp=[subprocess.Popen([sys.executable,'-Bu',__file__,domain,str(s)],stdout=f,stderr=subprocess.STDOUT) for s,f in zip(SEEDS,sinks)]
        rr=[p.wait() for p in pp];[f.close() for f in sinks];ck(rr==[0,0,0],('workers',rr))
    fits=[v for f in (R/'WORKERS').glob('*.json') for v in J(f)['fits']];ck(len(fits)==18 and sum(x['updates'] for x in fits)==70380,'18 fits')
    save('FITS_DONE.json',dict(time=ts(),status='PASS',fits=fits,elapsed_G0_G1_s=time.perf_counter()-tic,updates=70380,epochs=360))
if __name__=='__main__':main()
