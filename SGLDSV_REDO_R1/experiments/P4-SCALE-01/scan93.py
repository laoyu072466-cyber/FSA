from base85 import *
import torch,resource,shutil
from torch.nn import functional as F
T=EX/'AIJ-Task27-1p5B-Independent-Pooling'
V=EX/'TPAMI3-SMALL-SCALE-AND-RM-01'
FR=('proj.weight','proj_ln.weight','proj_ln.bias','phi.0.weight','phi.0.bias')
ST=('INIT','LEARNED')
PAIRCOUNTS=dict(zip(SIZE,[78404,8773,50812,38701,38611,4607,8541]))
KEYS=('M','V','S','p','a','v_plus','S0')
def used():return sum(f.stat().st_size for f in R.rglob('*') if f.is_file())
def nr(p):return np.load(p,allow_pickle=False)
def audit():
    lic=J(V/'INPUT_IDENTITY_LOCK.json'); poolraw=J(V/'TARGET_CACHE_RECEIPT.json')['pools'];pr08=J(P08/'ASSET_LOCK.json')
    model=lic['model'];ck((model['revision'],model['hidden_size'],model['readout_block'],model['hook'],model['pre_final_norm'])==('4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2',1536,28,27,True),'backbone')
    records={};files=[];fronts={};metas={}; orders={}
    def keep(p,role,rec):
        f=pin(rec);files.append(dict(split=p,role=role,**ref(f)));return f
    for p,(nq,nc) in SIZE.items():
        ds=dom(p); d=data(p);parent=parents(p)['splits'][p]
        if p in POOLS:
            sk=dict(zip(POOLS,['test','svamp','math']))[p];s=poolraw[sk];b=lic['pools'][sk];rf=s['values'];off=s['offsets'];tok=s['tokenplan'];mask=b['masks_new'];canon=b['canonical'];ck(s['raw_exact_legacy'] and s['layer']==28 and s['format']=='prenorm response-only FP16','targets')
        else:
            sk=p.split('_')[-1];s=lic['training'][ds]['train_dev'][sk];rf=s['values'];off=s['offsets'];tok=s['tokens'];mask=s['masks'];canon=s['canonical'];mf=keep(p,'cache_row_ids',s['metadata']);meta=[json.loads(l) for l in mf.open()]
            eq([str(m['problem_id']) for m in meta],d['q'],p+' meta q');eq([m['candidate_index'] for m in meta],d['cid'],p+' meta cid');eq([m['label'] for m in meta],d['y'],p+' meta label')
        ck(canon['sha256']==parent['canonical']['sha256'],p+' canonical identity')
        cf=keep(p,'question_response_label_answer_keys',canon)
        can=[json.loads(l) for l in cf.open()]; valid={(str(c['problem_id']),c['candidate_index']):c for c in can};ck(len(valid)==len(can),'duplicate canonical')
        use=[valid[str(q),int(i)] for q,i in zip(d['q'],d['cid'])];eq([int(c['label']) for c in use],d['y'],p+' final labels')
        metas[p]={str(c['problem']).strip() for c in use};ck(all('solution_text' in c and 'answer_key' in c for c in use),'text schema')
        eq(len(set(zip(d['q'],d['cid']))),nc,'unique');eq((len(d['names']),len(d['q'])),(nq,nc),'size')
        eq(sum(int(d['y'][rr].sum())*int((~d['y'][rr]).sum()) for rr in d['rows']),PAIRCOUNTS[p],'pair count')
        for k in ('group','binding'):keep(p,'FSA_original_'+k,parent[k])
        if d['groups'] is not None:eq(d['groups'],regen(d['names'],d['rows']),'official R9')
        of=keep(p,'cache_offsets',off);tf=keep(p,'token_positions',tok);keep(p,'archive_masks',mask)
        offs=nr(of); tokens=npz(tf,'response_offsets','response_indices','token_offsets');eq(offs,tokens['response_offsets'],'response offsets');eq(offs,d['offsets'],'FSA offsets')
        lens=np.diff(offs);checkids=tokens['response_indices'];lend=np.repeat(np.diff(tokens['token_offsets']),lens);ck(np.all(lens>0) and np.all(checkids>=0) and np.all(checkids<lend),p+' response indices')
        f=Path(rf['path']);ck(f.stat().st_size==rf['bytes']==int(offs[-1])*3072,'raw byte extent');records[p]=dict(raw=rf,offsets=off,tokens=int(offs[-1]),questions=nq,candidates=nc,pairs=PAIRCOUNTS[p])
        files.append(dict(split=p,role='response_only_fp16_verify_in_single_pass',**{k:rf[k] for k in ('path','bytes','sha256')}))
    exclusion=[]
    for ds in ('gsm8k','math'):
        pa=pr08['pair_archives'][ds];pf=keep(ds,'P08_pair_order',pa);z=npz(pf)
        for sk in ('train','val'):
            d=data(ds+'_'+sk);eq(z[sk+'_problem_id'].astype(str),d['q'],'pair order q');eq(z[sk+'_candidate_index'],d['cid'],'pair order cid');eq(z[sk+'_label'],d['y'],'pair order labels')
        for e,h in enumerate(pa['counts']['orders_sha256'],1):eq(ah(z[f'order_{e}']),h,'pair order hash')
        for s in SEEDS:
            root=T/ds/f'seed_{s}'/'training'/ds; logs=readcsv(T/'per_seed.csv');entry=next(row for row in logs if row['dataset']==ds and row['seed']==str(s) and row['arm']=='MS')
            ep=int(entry['selected_epoch']);trace=J(root/'MS/trace.json');eq(ep,max(trace[1:],key=lambda e:e['pair_macro'])['epoch'],'Task27 original selection')
            key=ds+'/'+str(s);fronts[key]={}
            for state,e in [('INIT',0),('LEARNED',ep),('PROBE',0)]:
                dr=root/('LME' if state=='PROBE' else 'MS');tr=J(dr/'trace.json')[e];ckpt=dr/f'epoch_{e:02}.pt';eq(sha(ckpt),tr['checkpoint_sha256'],'front hash');head=torch.load(ckpt,map_location='cpu',weights_only=True)['head'];out={k:v.detach().numpy() for k,v in head.items() if k in RHO or (k in FR and state!='PROBE')}
                eq(sum(out[k].size for k in RHO),6325 if state=='PROBE' else 6337,'rho shape')
                if state!='PROBE':eq(sum(out[k].size for k in FR),200992,'front shape')
                fr=pack('FRONTS/'+key+'/'+state+'.npz',**out);ar=dr/f'epoch_{e:02}_scores.npz';eq(sha(ar),tr['scores_sha256'],'archived score')
                fronts[key][state]=dict(epoch=e,checkpoint=ref(ckpt),frozen=ref(fr),score=ref(ar),trace=ref(dr/'trace.json'),original=tr)
                files.append(dict(split=key,role=state+'_parent_epoch',**ref(ckpt)))
            qf=EX/'P4-ABL-01/ORDERS'/ds/f'{s}.npz';ordar=npz(qf);n=len(data(ds+'_train')['n'])
            for e in range(1,21):eq(np.sort(ordar[f'epoch_{e:02}']),np.arange(n),'FSA order permutation')
            orders[key]=ref(qf);files.append(dict(split=key,role='FSA_order',**ref(qf)))
        for sk in ('train','val'):
            p=ds+'_'+sk
            for target in POOLS:
                overlap=metas[p]&metas[target];exclusion.append(dict(split=p,target=target,exact_text_overlap=len(overlap)))
                if target!='SVAMP_OOD' and dom(target)==ds:ck(not overlap,('in-domain text leakage',p,target,len(overlap)))
    table('ASSETS_LINEAGE.csv',files);table('SPLIT_INTERSECTIONS.csv',exclusion)
    return dict(time=ts(),model={k:v for k,v in model.items() if k not in ('files','published_weights','historical_weight_identity')},splits=records,fronts=fronts,orders=orders,pair_orders={k:pr08['pair_archives'][k] for k in ('gsm8k','math')},parents={p.name:ref(p) for p in (T/'per_seed.csv',T/'REPORT.md',T/'REPORT_MATH.md',T/'trainer_1p5b.py',V/'INPUT_IDENTITY_LOCK.json',V/'TARGET_CACHE_RECEIPT.json',P08/'p408_extract.py',P08/'p408_fit.py',EX/'P4-FSA-01/criteria.py')},predicted_raw_bytes=sum(z['raw']['bytes'] for z in records.values()),space_free=shutil.disk_usage(R).free)
def summarize(phi,cut):
    xx=phi.astype('d');a0=cut[:-1];lens=np.diff(cut);n=lens[:,None];owner=np.repeat(np.arange(len(n)),lens);add=lambda a:np.add.reduceat(a,a0,axis=0,dtype='d')
    mu=add(xx)/n;mask=xx>0;cnt=add(mask);pr=cnt/n;a=np.divide(mu*n,cnt,out=np.zeros_like(mu),where=cnt>0)
    var=add((xx-mu[owner])**2)/n;vp=np.divide(add(np.where(mask,(xx-a[owner])**2,0)),cnt,out=np.zeros_like(mu),where=cnt>0);s0=a*np.sqrt(pr*(1-pr));sd=np.sqrt(var)
    return dict(M=mu,V=var,S=sd,p=pr,a=a,v_plus=vp,S0=s0)
def scan(lock,p):
    begin=time.monotonic();d=data(p);rec=lock['splits'][p];offs=nr(pin(rec['offsets']));ds=dom(p);H={};nc=len(offs)-1
    for s in SEEDS:
        for state in ST:H[s,state]={k:torch.from_numpy(v) for k,v in npz(pin(lock['fronts'][ds+'/'+str(s)][state]['frozen']),*FR).items()}
    W=torch.cat([w[FR[0]] for w in H.values()]); nnames=[(s,st,n) for s,st in H for n in KEYS];store={k:np.empty((nc,32),'d') for k in nnames};i=0;digest=hashlib.sha256();err=np.zeros(5);count=0;examples=0
    with open(rec['raw']['path'],'rb') as raw,torch.inference_mode():
        while i<nc:
            j=min(nc,max(i+1,int(np.searchsorted(offs,offs[i]+12288,side='right'))-1));cut=offs[i:j+1]-offs[i];nbytes=int(cut[-1])*3072;buf=raw.read(nbytes);eq(len(buf),nbytes,'chunk bytes');digest.update(buf);x=torch.from_numpy(np.frombuffer(buf,dtype='<f2').reshape(-1,1536).astype('f4'));big=F.linear(x,W)
            for h,((s,st),w) in enumerate(H.items()):
                y=F.layer_norm(big[:,h*128:(h+1)*128],(128,),w[FR[1]],w[FR[2]],1e-5)
                phi=F.relu(F.linear(y,w[FR[3]],w[FR[4]])).numpy();z=summarize(phi,cut)
                for k,arr in z.items():store[s,st,k][i:j]=arr
                a,sd,pp,vp,s0=z['a'],z['S'],z['p'],z['v_plus'],z['S0']
                diffs=(near(z['M'],pp*a,'mean'),near(z['V'],s0**2+pp*vp,'variance'),np.maximum(s0-sd,0).max())
                ck(diffs[2]<1e-10,'Std dominance');err[:3]=np.maximum(err[:3],diffs)
                if i==0 or j==nc:
                    for ii in (0,len(cut)-2):
                        u=phi[cut[ii]:cut[ii+1]];near(z['M'][ii],u.astype('d').mean(0),'direct mean');near(sd[ii],u.astype('d').std(0),'direct std');err[3]=max(err[3],np.max(abs(u.mean(0)-z['M'][ii])));err[4]=max(err[4],np.max(abs(u.std(0)-sd[ii])));examples+=1
            i=j;count+=1
            if count==3 and not (R/'G0_PROFILE.json').exists():
                sec=time.monotonic()-begin;project=sec*lock['predicted_raw_bytes']/(int(offs[j])*3072);size_est=lock['predicted_raw_bytes'];g=dict(time=ts(),sample_bytes=int(offs[j])*3072,sample_seconds=sec,scan_estimate_s=project,expected_read_bytes=size_est,cpu_threads=torch.get_num_threads(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,disk_bound_bytes=2*1024**3,predicted_persistent_features_bytes=sum(v['candidates'] for v in lock['splits'].values())*6*32*7*8,extra_reserved_bytes=380*1024**2);save('G0_PROFILE.json',g);log('measured',g);ck(project<3200 and g['predicted_persistent_features_bytes']+g['extra_reserved_bytes']<2*1024**3,'resource estimate')
        ck(raw.read(1)==b'','raw EOF')
    eq(digest.hexdigest(),rec['raw']['sha256'],'raw single-pass SHA');saved=[]
    for s,st in H:
        f=pack(f'FEATURES/{p}/{s}_{st}.npz',**{k:store[s,st,k] for k in KEYS});saved.append(ref(f))
    m=dict(split=p,elapsed_s=time.monotonic()-begin,raw_bytes=rec['raw']['bytes'],digest=digest.hexdigest(),blocks=count,features=saved,FP64_mean_abs=err[0],FP64_variance_abs=err[1],FP64_dominance=err[2],sampled_FP32_mean_abs=err[3],sampled_FP32_std_abs=err[4],sampled_direct_candidates=examples,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,disk_bytes=used());save('SCAN/'+p+'.json',m);ck(m['disk_bytes']<2*1024**3,'disk');log('complete split',p,m['elapsed_s'],m['disk_bytes'])
def main():
    torch.set_num_threads(6);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision('highest')
    f=R/'INPUTS.json';lock=J(f) if f.exists() else audit()
    if not f.exists():save('INPUTS.json',lock)
    for p in ('gsm8k_val','math_val','gsm8k_train','math_train',*POOLS):
        if not (R/f'SCAN/{p}.json').exists():scan(lock,p)
    save('SCAN_DONE.json',dict(time=ts(),read_bytes=sum(J(f)['raw_bytes'] for f in (R/'SCAN').glob('*.json')),disk_bytes=used()))
if __name__=='__main__':main()
