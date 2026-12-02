from ablcore import *
from itertools import groupby
def independent_head(p,x):
    model=torch.nn.Sequential(torch.nn.Linear(64,96),torch.nn.ReLU(),torch.nn.Linear(96,1))
    model.load_state_dict({k.removeprefix('rho.'):torch.from_numpy(p[k]) for k in RHO})
    with torch.inference_mode():return model(torch.tensor(x,dtype=torch.float32)).squeeze(1).numpy()
def ranks(z,y,rows):
    ks=('1','2','4','8','All','16');out={k:[] for k in ks}
    for r in rows:
        n=len(r);order=r[np.argsort(z[r])[::-1]];v=[]
        for _,ii in groupby(order,key=lambda a:z[a]):
            ids=list(ii);v.extend([float(np.mean(y[ids]))]*len(ids))
        for k in ks:
            t=n if k in ('All','16') else min(n,int(k));out[k].append(sum(a*math.comb(n-j-1,t-1) for j,a in enumerate(v))/math.comb(n,t))
    return {k:np.array(v) for k,v in out.items()}
def pick(z,y,g):
    ix=np.maximum(0,g);ok=g!=-1;s=np.where(ok,z[ix],-np.inf);top=ok&(s==np.max(s,axis=2)[:,:,None])
    return np.sum(top*y[ix],2)/np.count_nonzero(top,axis=2)
def main():
    torchenv();tic=time.perf_counter();eq(J(R/'EVALUATION_DONE.json')['status'],'PASS','evaluation')
    checks=0;maxerr=0.;ncheck=0;new_epochs=0;init_checks=0
    for ds in ('gsm8k','math'):
        dg=data(ds+'_val')
        for s in SEEDS:
            M,S=fields(ds+'_train',s,'M','S');f=np.concatenate((M,S),1).astype('d');mean=f.mean(0);std=f.std(0);std[std<1e-6]=1
            orig=npz(par(ds)/f'NORMS/{s}.npz');near(mean,orig['mean'],'FP64 mean');near(std,orig['denom'],'FP64 std')
            true_init=npz(pin(parents(ds)['fronts'][str(s)]['rho0']),*RHO)
            for key,arr in init(ds,s).items():eq(arr,true_init[key],'real epoch0')
            init_checks+=1
            M,S=fields(ds+'_val',s,'M','S');x=((np.column_stack((M,S))-mean)/std).astype('f4')
            for arm in ARMS:
                folder=par(ds)/f'FIT/{s}/{OLD[arm]}' if arm in OLD else R/f'FIT/{ds}/{s}/{arm}';vals=[]
                for e in range(1,21):
                    dd=npz(folder/f'e{e:02}.npz');z=independent_head(dd,x);eq(z,dd['dev_scores'],'dev scores');units_=int(np.rint(840*pick(z,dg['y'],dg['groups'])).sum());eq(units_,J(folder/f'e{e:02}.json')['dev_units'],'DEV units');vals.append(units_);ncheck+=1;new_epochs+=arm in NEW
                rec=J(folder/'RECEIPT.json');seq=int(np.argmax(vals))+1;eq(seq,rec['selected_epoch'],'earliest dev peak')
                a=npz(select(ds,s,arm),*RHO);b=npz(folder/f'e{seq:02}.npz',*RHO)
                for key in a:eq(a[key],b[key],'selected parameters')
    out=readcsv(R/'PRIMARY_SIM9.csv');ab=readcsv(R/'BUDGET_ABSOLUTES.csv')
    for p in POOLS:
        d=data(p);raw=npz(R/f'RAW/{p}.npz');q=npz(R/f'QUESTION/{p}.npz');eq(q['question_ids'],d['names'],'question order');eq(raw['groups'],regen(d['names'],d['rows']),'slots');agg=defaultdict(list)
        for s in SEEDS:
            M,S=fields(dom(p)+'_train',s,'M','S');f=np.column_stack([M,S]).astype('d');sd=f.std(0);sd[sd<1e-6]=1
            M,S=fields(p,s,'M','S');x=((np.column_stack([M,S])-f.mean(0))/sd).astype('f4')
            for arm in ARMS:
                z=independent_head(npz(select(dom(p),s,arm)),x);eq(z,raw[f'{arm}/{s}'],'target FP32 stream');bb=ranks(z,d['y'],d['rows']);checks+=1
                for k in KS:
                    aa=pick(z,d['y'],choices(k,d)).mean(1)
                    for form,v in [('A',aa),('B',bb[k])]:
                        maxerr=max(maxerr,near(v,q[f'{arm}/{s}/{form}/{k}'],'all q/arm/source/budget'));agg[arm,k,form].append(v)
        for r in (r for r in ab if r['pool']==p):
            sc=r['scope'];use={'all':np.ones(len(d['n']),bool),'n16':d['n']==16,'n_ge8':d['n']>=8}[sc];vv=np.mean(agg[r['arm'],r['k'],r['form']],axis=0)
            near(vv[use].mean()*100,float(r['Best']),'budget aggregate')
        cols=np.stack([np.mean(agg['K8','8','A'],0)-np.mean(agg[a,'8','A'],0) for a in NEW],axis=1);n=len(cols);rng=np.random.Generator(np.random.PCG64(BOOT[p]));bb=[]
        for j in range(100):ii=rng.integers(n,size=(100,n));bb.append(100*cols[ii].mean(1))
        ci=np.quantile(np.concatenate(bb),[.025/9,1-.025/9],axis=0)
        for i,arm in enumerate(NEW):
            row=next(v for v in out if v['pool']==p and v['right']==arm);near(ci[:,i],[float(row['lo']),float(row['hi'])],'independent nine')
    from gate85 import mathgate
    proof=mathgate()
    save('INDEPENDENT_REPLAY.json',dict(status='PASS',FP32_target_streams=checks,FP32_DEV_epoch_streams=ncheck,new_epoch_streams=new_epochs,true_initials=init_checks,maximum_question_vector_error=maxerr,primary_replayed=9,rank_math=proof,elapsed_s=time.perf_counter()-tic,time=ts()));log('independent PASS')
if __name__=='__main__':main()
