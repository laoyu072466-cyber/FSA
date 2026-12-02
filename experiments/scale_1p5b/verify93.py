from base85 import *
import itertools,torch
from itertools import groupby

E=EX/'P4-EXT-01'; ARMS=('P','FSA','INIT_M','LEARNED_M','INIT_S','LEARNED_S')
def replay(w,x):
    sd={k[4:]:torch.from_numpy(v) for k,v in w.items()};model=torch.nn.Sequential(torch.nn.Linear(w[RHO[0]].shape[1],w[RHO[0]].shape[0]),torch.nn.ReLU(),torch.nn.Linear(w[RHO[0]].shape[0],1));model.load_state_dict(sd)
    with torch.inference_mode():return model(torch.from_numpy(x.astype('f4',order='C'))).flatten().numpy()
def readx(p,s,a,sub=False):
    keys=['M','S0' if sub else 'S'] if a in HEADS else [a.split('_')[1]];st='LEARNED' if a in HEADS else a.split('_')[0]
    with np.load(R/f'FEATURES/{p}/{s}_{st}.npz') as z:return np.concatenate([z[k] for k in keys],axis=1)
def pick(z,y,g):
    valid=g>=0;c=g.clip(0);top=valid&(np.where(valid,z[c],-np.inf)==np.where(valid,z[c],-np.inf).max(2,keepdims=True));return ((top*y[c]).sum(2)/top.sum(2))
def rankvec(z,y,d):
    # Sum rank probabilities for each possible earliest selected rank. Share tied-label mass first.
    out={k:np.zeros(len(d['rows'])) for k in KS};pair=[]
    for i,r in enumerate(d['rows']):
        yy=y[r];pos=z[r][yy];neg=np.sort(z[r][~yy]);pair.append(np.searchsorted(neg,pos,side='left').sum()/(len(pos)*len(neg)))
        order=r[np.argsort(-z[r],kind='stable')];rr=[];n=len(r)
        for _,ii in groupby(order,key=lambda a:z[a]):
            ids=list(ii);rr+=([np.mean(y[ids])]*len(ids))
        for k in KS:
            kk=n if k in ('All','16') else min(int(k),n);out[k][i]=sum(v*math.comb(n-j-1,kk-1) for j,v in enumerate(rr))/math.comb(n,kk)
    return out,np.array(pair)
def sc(meta,k,groups):
    g=groups if k in ('All','16') else groups[:,:,:int(k)];idx=g.clip(0);valid=g>=0;a=meta['answer_code'][idx];counts=((a[:,:,:,None]==a[:,:,None,:])&valid[:,:,None,:]).sum(3);counts=np.where(valid,counts,-1);candidates=valid&(counts==counts.max(2,keepdims=True));rank=np.where(candidates,meta['candidate_id'][idx],np.iinfo('i4').max);best=np.take_along_axis(idx,rank.argmin(2)[:,:,None],axis=2)[:,:,0];arch=meta['vote'+('All' if k in ('All','16') else k)].reshape(best.shape);eq(best,arch,'independent exact votes')
    return meta['labels'][best].mean(1)
def AUC(z,y):
    n=y.sum();m=(~y).sum();_,reverse,counts=np.unique(z,return_inverse=True,return_counts=True);end=np.cumsum(counts);averank=end-(counts-1)*.5;return (averank[reverse[y]].sum()-n*(n+1)/2)/(n*m)
def go():
    torchenv();start=time.monotonic();epochs=0;new=0;exts=0;err=0.;budgets=0;contr=0;cals={};sel={};fit=J(R/'FITS_DONE.json')['fits'];floor=1e-6;inv=readcsv(E/'INVENTORY.csv');budget=readcsv(R/'NATIVE_BUDGETS_A_B.csv');ui=readcsv(R/'INTERNAL_BUDGETS.csv');fam=[w for f in sorted(R.glob('PRIMARY_*.csv')) for w in readcsv(f)];cross=readcsv(R/'CROSS_SCALE.csv');extmain=readcsv(R/'NATIVE_MAIN_A.csv')+readcsv(R/'NATIVE_RM_A.csv');extsrc=readcsv(R/'STAGE/EXTERNAL_SOURCE.csv');refs={};extevidence=[]
    for rec in fit:
        ds,s,a=rec['domain'],rec['source'],rec['arm'];X=readx(ds+'_train',s,a);mu=X.mean(0);sd=X.std(0);sd[sd<floor]=1;cals[ds,s,a]=mu,sd;orig=npz(pin(rec['norm']));eq(mu,orig['mean'],'unshared normalization mean');eq(sd,orig['denom'],'unshared normalization sd')
        xd=(readx(ds+'_val',s,a)-mu)/sd;d=data(ds+'_val');w=npz(pin(rec['selected']),*RHO);sel[ds,s,a]=w;metric=[]
        for e in range(1,rec['epochs']+1):
            ep=J(R/f'FIT/{ds}/{s}/{a}/e{e:02}.json');ez=npz(pin(ep['weights']));z=replay({k:ez[k] for k in RHO},xd);eq(z,ez['dev_scores'],'all epoch CPU logits');u=np.rint(840*pick(z,d['y'],d['groups'])).sum(1);eq(u,ez['dev_r9_units'],'DEV R9 vectors');pv=np.array([(z[ix][d['y'][ix]][:,None]>z[ix][~d['y'][ix]]).mean() for ix in d['rows']]);eq(pv,ez['dev_strict_pair'],'DEV strict pair vectors');metric.append(pv.mean() if a not in HEADS else u.sum());epochs+=1
        eq(np.argmax(metric)+1,rec['selected_epoch'],'DEV earliest');raw=npz(R/f'FIT/{ds}/{s}/{a}/e{rec["selected_epoch"]:02}.npz',*RHO)
        for k in w:eq(w[k],raw[k],'source and weights')
    for p in POOLS:
        d=data(p);ds=dom(p);y=d['y'];g=d['groups'];meta=npz(E/f'BINDINGS/{p}.npz');eq(g,regen(d['names'],d['rows']),'group sequence');saved=npz(R/f'SCORES/{p}.npz');q=npz(R/f'QUESTION/{p}.npz');eq(q['questions'],d['names'],'question order');ext=npz(R/f'EXT_Q/{p}.npz');n=len(d['n']);evec={};newvec={};pv={};oracle={};scv={}
        for k in KS:
            gg=choices(k,d);oracle['A',k]=((gg>=0)&y[gg.clip(0)]).any(2).mean(1);arr=[]
            for ix in d['rows']:
                m=len(ix);kk=m if k in ('All','16') else min(int(k),m);arr.append(1-math.comb((~y[ix]).sum(),kk)/math.comb(m,kk))
            oracle['B',k]=np.array(arr);scv['A',k]=sc(meta,k,gg)
        for a in ARMS:
            for mode in (('F','H0') if a in HEADS else ('probe',)):
                method=mode+'/'+a if a in HEADS else a;src=[];pm=[]
                for s in SEEDS:
                    mu,sd=cals[ds,s,a];xx=(readx(p,s,a,mode=='H0')-mu)/sd;z=replay(sel[ds,s,a],xx);eq(z,saved[method+'/'+str(s)],'separate forward all targets');b,pa=rankvec(z,y,d);eq(pa,q[f'{method}/{s}/pair'],'strict pair per question');pm.append(pa);v={}
                    for k in KS:
                        v['A',k]=pick(z,y,choices(k,d)).mean(1);v['B',k]=b[k]
                        for form in ('A','B'):err=max(err,near(v[form,k],q[f'{method}/{s}/{form}/{k}'],'independent A,B all budgets'))
                    src.append(v);new+=1
                newvec[method]={k:np.mean([s[k] for s in src],0) for k in src[0]};pv[method]=np.mean(pm,0)
        with np.load(E/f'FROZEN_SCORES/{p}.npz') as raw:
            for row in [a for a in extmain if a['pool']==p and not a['missing']]:
                id_=row['method_id']
                if id_ in evec:continue
                if id_=='QM15_FSA':u=newvec['F/FSA']
                elif id_=='Oracle':u=oracle
                elif id_=='Majority':u=scv
                else:
                    srcd=[];ps=[];au=[]
                    for s in row['sources'].split('/'):
                        rr=next(c for c in inv if c['pool']==p and c['method_id']==id_ and c['source']==s and c['grade']=='A');z=raw[id_+'/'+s];eq(ah(z),rr['score_array_sha256'],'original series SHA');sf=Path(rr['source_file'])
                        if sf not in refs:refs[sf]=ref(sf)
                        eq(refs[sf]['sha256'],rr['sha256'],'original score source raw bytes');b,pa=rankvec(z,y,d);values={('B',k):b[k] for k in KS};values.update({('A',k):pick(z,y,choices(k,d)).mean(1) for k in KS});srcd.append(values);ps.append(pa.mean());au.append(AUC(z,y));exts+=1;extevidence.append(dict(pool=p,method_id=id_,source=s,array_sha=ah(z),path=sf,sha256=refs[sf]['sha256']))
                    u={k:np.mean([s[k] for s in srcd],axis=0) for k in srcd[0]};near(float(row['Pair']),100*np.mean(ps),'external pair');near(float(row['AUROC']),100*np.mean(au),'external AUROC')
                evec[id_]=u
                if id_!='QM15_FSA':
                    for (form,k),v in u.items():err=max(err,near(v,ext[f'{id_}/{form}/{k}'],'external vector'))
            old=np.mean([pick(raw['FSA96/'+str(s)],y,g).mean(1)-pick(raw['P96/'+str(s)],y,g).mean(1) for s in SEEDS],0)
        for rows,coll in [(budget,evec),(ui,newvec)]:
            for v in rows:
                if v['pool']!=p or v['Best']=='NA':continue
                scp=v['scope'];use=np.ones(n,bool) if scp=='all' else d['n']==16 if scp=='n16' else d['n']>=8
                z=coll[v['method_id']][v['form'],v['k']];near(float(v['Best']),100*z[use].mean(),'all reported budgets');oo=oracle[v['form'],v['k']];near(float(v['Oracle']),100*oo[use].mean(),'oracle_all');near(float(v['selection_loss']),100*(oo-z)[use].mean(),'oracle loss');eq(int(v['questions']),use.sum(),'coverage');budgets+=1
        f=newvec['F/FSA']['A','8'];pf=newvec['F/P']['A','8'];h=newvec['H0/FSA']['A','8'];hp=newvec['H0/P']['A','8'];fx=f-pf
        vx={'FSA−P':fx,'M LEARNED−INIT':pv['LEARNED_M']-pv['INIT_M'],'S LEARNED−INIT':pv['LEARNED_S']-pv['INIT_S'],'H0/FSA−F/FSA':h-f,'H0/FSA−H0/P':h-hp,'J0':(h-hp)-fx,'(FSA−P)QM1.5−(FSA−P)QM7':fx-old}
        rr=[z for z in fam+cross if z['pool']==p];columns=np.column_stack([100*vx[z['contrast']] for z in rr]);bs=npz(par(p)/f'BOOTSTRAP/{p}.npz','question_indices')['question_indices'];out=[]
        for j in range(0,10000,100):out.append(columns[bs[j:j+100]].mean(1))
        b=np.concatenate(out)
        for j,z in enumerate(rr):
            m=int(z['m']);low,hi=np.quantile(b[:,j],[.025/m,1-.025/m]);near([float(z[k]) for k in ('point','lo','hi')],[columns[:,j].mean(),low,hi],'independent simultaneous or auxiliary CI');contr+=1
    table('SOURCE_REPLAY.csv',extevidence);save('INDEPENDENT.json',dict(status='PASS',time=ts(),selected_heads=len(sel),epoch_dev_replays=epochs,new_target_streams=new,external_source_streams=exts,budget_rows=budgets,formal_primary=14,bootstrap_columns=contr,max_per_question_error=err,seconds=time.monotonic()-start));log('independent replay complete')
if __name__=='__main__':go()
