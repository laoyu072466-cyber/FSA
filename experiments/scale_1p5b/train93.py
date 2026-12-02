from base85 import *
from types import SimpleNamespace
import torch,resource,subprocess
from torch.nn import functional as F
import scan93
sys.path.insert(0,str(EX/'P4-FSA-01'))
import criteria as crit
ARMS=('P','FSA','INIT_M','LEARNED_M','INIT_S','LEARNED_S')
def features(p,s,arm,h0=False):
    state,ks=('LEARNED',('M','S0' if h0 else 'S')) if arm in HEADS else (arm.split('_')[0],(arm.split('_')[1],))
    f=R/f'FEATURES/{p}/{s}_{state}.npz';v=npz(f,*ks)
    return np.ascontiguousarray(np.column_stack(list(v.values())))
def calibration(ds,s,arm):
    f=R/f'NORMS/{ds}/{s}_{arm}.npz'
    if f.exists():return npz(f)
    z=features(ds+'_train',s,arm);mu=z.mean(0);sd=z.std(0);return npz(pack(f.relative_to(R),mean=mu,denom=np.where(sd<1e-6,1.,sd),std=sd))
def transform(p,s,arm,h0=False):
    ca=calibration(dom(p),s,arm);return np.ascontiguousarray((features(p,s,arm,h0)-ca['mean'])/ca['denom'],dtype='f4')
def initials(ds,s,arm):return npz(R/f'FRONTS/{ds}/{s}/{"INIT" if arm in HEADS else "PROBE"}.npz',*RHO)
def params(ds,s,arm):return {k:torch.nn.Parameter(torch.from_numpy(v.copy())) for k,v in initials(ds,s,arm).items()}
def npw(theta):return {k:v.detach().numpy().copy() for k,v in theta.items()}
def batch(d,x):
    full=d['full'][:,0,:].astype('i8');return crit.Batches(SimpleNamespace(full=full,valid=full>=0,names=d['names'],rows=d['rows'],y=d['y']),x)
def probeloss(x,order,th):
    p,n=order.T;z=crit.head(x[np.r_[p,n]],th);return F.softplus(-(z[:len(p)]-z[len(p):])).mean()
def gate():
    torchenv();tic=time.monotonic();ck((R/'SCAN_DONE.json').exists(),'summary complete')
    sys.path.append(str(EX/'P4-ABL-01'));from gate85 import mathgate
    maths=mathgate();dry=[];anchors=[];aa=J(R/'INPUTS.json')
    synthetic=np.array([[2,0,1],[2,0,0],[2,0,2],[2,1,0],[2,2,0]],dtype='f4');cuts=np.array([0,1,3,5]);v=scan93.summarize(synthetic,cuts);near(v['V'],v['S0']**2+v['p']*v['v_plus'],'edges');ck(np.all(v['S'][0]==0),'singleton');ck(any((v['p']==0).ravel()) and any((v['p']==1).ravel()),'zero/all active')
    for ds in ('gsm8k','math'):
        d=data(ds+'_train');dv=data(ds+'_val');pairs=npz(pin(aa['pair_orders'][ds]),'order_1')['order_1'];profiles=sorted(set((len(ix),int(d['y'][ix].sum())) for ix in d['rows']))
        for n,p in profiles:
            for k in {2,min(n,8),n}:near(np.sum(crit.counts(p,n-p,k)),crit.mixed_num(p,n-p,k),'real count')
        for s in SEEDS:
            rec=aa['fronts'][f'{ds}/{s}'];features_path=R/f'FEATURES/{ds}_val'
            for st in scan93.ST:
                ar=rec[st];vec=npz(pin(ar['score']),'score')['score'].reshape(-1);native=npz(features_path/f'{s}_{st}.npz','M','V')
                wz=npz(pin(ar['frozen']),*RHO);X=np.column_stack([native['M'],np.sqrt(native['V']+1e-6)]);re=score32(X,list(wz.values()));err=float(np.max(abs(vec-re)));near(vec,re,'Task27 original CPU score tolerance',atol=.0008,rtol=2e-5)
                # Historical DEV uses 50 fixed R9 groups; the exact uniform subset metric is independently recorded.
                for tag,z in (('original',vec),('cpu',re)):
                    pv=pairvec(z,dv['y'],dv['rows']).mean();av=area(z,dv['y']);bv=all_uniform(z,dv['y'],dv,'8').mean();br=groupscore(z,dv['y'],dv['groups'])[0].mean();near(br,ar['original']['best8'],'native R9 anchor',atol=.00005,rtol=0);ck(abs(pv-ar['original']['pair_macro'])<.00025 and abs(av-ar['original']['auroc'])<.00025,'native ranks')
                    anchors.append(dict(domain=ds,source=s,state=st,method=tag,selected_epoch=ar['epoch'],max_cpu_score_abs=err,original_report_Best=100*ar['original']['best8'],official_R9=100*br,exact_subset_B=100*bv,Pair=100*pv,AUROC=100*av))
            qorder=npz(pin(aa['orders'][f'{ds}/{s}']),'epoch_01')['epoch_01']
            for arm in ARMS:
                xt=transform(ds+'_train',s,arm);th=params(ds,s,arm)
                if arm in HEADS:
                    bat=batch(d,xt);loss=bat.batch(qorder[:8],th,arm)[0].sum()/8
                else:loss=probeloss(torch.from_numpy(xt),pairs[:32],th)
                loss.backward();gn=float(torch.nn.utils.clip_grad_norm_(th.values(),1.,error_if_nonfinite=True));ck(gn>0 and torch.isfinite(loss),'dry finite')
                dry.append(dict(domain=ds,source=s,arm=arm,loss=float(loss.detach()),grad_norm=gn,updates=0,train_columns=xt.shape[1],active_standard_columns=int(np.sum(calibration(ds,s,arm)['std']>=1e-6)),initial_tensors='|'.join(ah(q) for q in initials(ds,s,arm).values()),X_SHA=ah(xt)))
            a,b=dry[-6:-4];eq(a['initial_tensors'],b['initial_tensors'],'P/FSA init');eq(a['X_SHA'],b['X_SHA'],'P/FSA inputs')
            eq(len(set(v['initial_tensors'] for v in dry[-4:])),1,'four probes same init')
    table('DRY.csv',dry);table('NATIVE_DEV_REPLAY.csv',anchors)
    save('G0.json',dict(status='PASS',time=ts(),elapsed_s=time.monotonic()-tic,mathematics=maths,physical=J(R/'G0_PROFILE.json'),raw=J(R/'SCAN_DONE.json'),dry_batches=len(dry),updates=0,fits=[(d,s,a) for d in ('gsm8k','math') for s in SEEDS for a in ARMS],families={'A':3,'B':6,'C':5},files={p.name:sha(p) for p in [R/'TASK_v93.md',R/'scan93.py',R/'train93.py',R/'INPUTS.json',EX/'P4-FSA-01/criteria.py',P08/'p408_fit.py']}));log('G0 PASS')
def worker(ds,s):
    torchenv();tic=time.monotonic();g0=J(R/'G0.json');ck(g0['status']=='PASS' and sha(Path(__file__))==g0['files']['train93.py'],'gate')
    aa=J(R/'INPUTS.json');orders=npz(pin(aa['orders'][f'{ds}/{s}']));pairs=npz(pin(aa['pair_orders'][ds]),*[f'order_{e}' for e in range(1,6)]);d=data(ds+'_train');dv=data(ds+'_val');out=[]
    for arm in ARMS:
        tic1=time.monotonic();name=f'FIT/{ds}/{s}/{arm}';receipt=R/name/'RECEIPT.json'
        if receipt.exists():out.append(J(receipt));continue
        pair=arm not in HEADS;xt=transform(ds+'_train',s,arm);xv=transform(ds+'_val',s,arm);bat=None if pair else batch(d,xt);xtt=torch.from_numpy(xt);th=params(ds,s,arm);opt=torch.optim.AdamW(th.values(),lr=.001,weight_decay=.0001,betas=(.9,.999),eps=1e-8,foreach=False);best=-1.;selected=0;epochs=[]
        for e in range(1,6 if pair else 21):
            pref=f'{name}/e{e:02}';mark=R/(pref+'.json')
            if mark.exists():
                ep=J(mark);w=npz(pin(ep['weights']),*RHO)
                with torch.no_grad():
                    for k in RHO:th[k].copy_(torch.from_numpy(w[k]))
                opt.load_state_dict(torch.load(pin(ep['optimizer']),map_location='cpu',weights_only=True))
            else:
                order=pairs[f'order_{e}'] if pair else orders[f'epoch_{e:02}'];bs=32 if pair else 8;gr=[];loss_total=0.;start=time.monotonic()
                for i in range(0,len(order),bs):
                    ix=order[i:i+bs];opt.zero_grad(set_to_none=True)
                    if pair:
                        loss=probeloss(xtt,ix,th);loss_total+=float(loss.detach())*len(ix)
                    else:
                        vals=bat.batch(ix,th,arm)[0];loss=vals.sum()/8;loss_total+=float(vals.detach().sum())
                    loss.backward();gr.append(float(torch.nn.utils.clip_grad_norm_(th.values(),1.,error_if_nonfinite=True)));opt.step()
                w=npw(th);z=score32(xv,list(w.values()));u=units(z,dv['y'],dv['groups']).sum(1);pv=pairvec(z,dv['y'],dv['rows']);metric=pv.mean() if pair else int(u.sum());f=pack(pref+'.npz',**w,dev_scores=z,dev_r9_units=u,dev_strict_pair=pv)
                optfile=dest(pref+'.pt');tmp=optfile.with_suffix('.partial.pt');torch.save(opt.state_dict(),tmp);tmp.replace(optfile)
                ep=dict(domain=ds,source=s,arm=arm,epoch=e,updates=len(gr),train_loss=loss_total/len(order),grad_mean=np.mean(gr),grad_max=max(gr),clipped=sum(g>1 for g in gr),dev_Best=100*u.sum()/(840*50*len(u)),dev_Pair=100*pv.mean(),dev_AUROC=100*area(z,dv['y']),selection_value=metric,weights=ref(f),optimizer=ref(optfile),seconds=time.monotonic()-start);save(pref+'.json',ep)
            epochs.append(ep)
            if ep['selection_value']>best:best=ep['selection_value'];selected=e
            if pair and e-selected>=2:break
        wfile=pack(f'SELECTED/{ds}/{s}_{arm}.npz',**npz(pin(epochs[selected-1]['weights']),*RHO));v=dict(domain=ds,source=s,arm=arm,selected_epoch=selected,updates=sum(e['updates'] for e in epochs),epochs=len(epochs),selection='DEV strict Pair' if pair else 'DEV R9 Best@8',selected=ref(wfile),norm=ref(R/f'NORMS/{ds}/{s}_{arm}.npz'),init=aa['fronts'][f'{ds}/{s}']['PROBE' if pair else 'INIT']['frozen'],seconds=time.monotonic()-tic1);save(name+'/RECEIPT.json',v);out.append(v);log('fit',ds,s,arm,selected)
    save(f'WORKERS/{ds}_{s}.json',dict(elapsed_s=time.monotonic()-tic,fits=out,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
def main():
    if len(sys.argv)>1:return worker(sys.argv[1],int(sys.argv[2]))
    if not (R/'G0.json').exists():gate()
    handles=[];tic=time.monotonic()
    for ds in ('gsm8k','math'):
        for s in SEEDS:
            f=dest(f'LOG/{ds}_{s}.txt').open('a');p=subprocess.Popen([sys.executable,'-Bu',__file__,ds,str(s)],stdout=f,stderr=subprocess.STDOUT);handles.append((ds,s,p,f))
    for ds,s,p,f in handles:ck(p.wait()==0,('worker',ds,s));f.close()
    fits=[w for f in (R/'WORKERS').glob('*.json') for w in J(f)['fits']];ck(len(fits)==36,'36 heads');ha=[v for v in fits if v['arm'] in HEADS];eq(sum(v['updates'] for v in ha),46920,'FSA updates');eq(sum(v['epochs'] for v in ha),240,'FSA epochs');save('FITS_DONE.json',dict(status='PASS',end=ts(),elapsed_s=time.monotonic()-tic,fits=fits));log('G1 PASS')
if __name__=='__main__':main()
