from extcore85 import *
def geometry(g,d,ans):
    ix=g.clip(0);ok=g>=0;L=ok.sum(-1);a=ans[ix];f=np.zeros(ix.shape,'d')
    for slot in range(g.shape[-1]):f+=((a==a[:,:,slot:slot+1])&ok[:,:,slot:slot+1])
    f/=L[:,:,None]
    def transform(z):
        lo=np.min(z,axis=2,where=ok,initial=np.inf);hi=np.max(z,axis=2,where=ok,initial=-np.inf);span=hi-lo;u=(z-lo[:,:,None])/np.where(span>0,span,1)[:,:,None];u[~ok]=0.;return u
    v=transform(f);return ix,ok,v,transform
def choose(z,y,a,geo):
    ix,ok,v,trans=geo;w=a*trans(z[ix].astype('d'))+(1.-a)*v;w[~ok]=-np.inf;win=np.equal(w,w.max(2)[:,:,None]);bits=np.zeros(win.shape[:2],dtype='u2')
    for i in range(win.shape[2]):bits|=(win[:,:,i].astype('u2')<<i)
    return bits,np.sum(y[ix]*win,axis=2)/win.sum(2)
def exact(z,y,d,k):
    out=np.empty(len(d['n']))
    for n in np.unique(d['n']):
        use=np.flatnonzero(d['n']==n);rr=d['full'][use,0,:n];s=z[rr];ahead=(s[:,:,None]>s[:,None,:]).sum(1);ties=(s[:,:,None]==s[:,None,:]).sum(1)
        K=int(n) if k in ('All','16') else int(min(n,int(k)));coef=np.array([math.comb(j,K) for j in range(n+1)])
        out[use]=((coef[n-ahead]-coef[n-ahead-ties])/ties*y[rr]).sum(1)/math.comb(n,K)
    return out
def dev_original(ds,z,d):
    lines=[r for r in readcsv(R/'DEV_LINEAGE.csv') if r['domain']==ds];cache={}
    pos={(q,int(i)):j for j,(q,i) in enumerate(zip(d['q'],d['cid']))}
    for row in lines:
        key=row['method']+'/'+row['source'];f=Path(row['origin']);eq(sha(f),row['origin_sha'],'source digest')
        if f.suffix=='.npz':
            with np.load(f) as a:t=a['dev_scores'] if 'dev_scores' in a else a['score']
        else:
            if f not in cache:
                cache[f]={}
                with gzip.open(f,'rt') as h:
                    for v in csv.DictReader(h):
                        if v['dataset']!=ds or v['split']!='dev':continue
                        m=M.get((v['model'],v['variant'])) if f.name.startswith('TASK52') else row['method']
                        if m is None:continue
                        t=cache[f].setdefault(m+'/'+sv(v['seed']),np.full(len(d['y']),np.nan));idx=pos[v['problem_id'],int(v['candidate_id'])];eq(d['y'][idx],bool(int(v['label'])),'DEV label');t[idx]=float(v['score'])
            t=cache[f][key]
        eq(t,z[key],'original dev score')
def main():
    tic=time.perf_counter();ck(J(R/'EVALUATION_DONE.json')['status']=='PASS','evaluation');fl=J(R/'FAMILY_LOCK.json');sr=readcsv(R/'SC_SELECTED_ALPHA.csv');gr=readcsv(R/'SC_DEV_GRID.csv');maxerr=0.;winners=0;vecs=0;bootn=0;budn=0;gridchecks=0
    for ds in ('gsm8k','math'):
        d=data(ds+'_val');ans,_=canon(ds+'_val',d);raw=npz(R/f'DEV/{ds}_scores.npz');dev_original(ds,raw,d);geo=geometry(d['groups'],d,ans)
        for r in sr:
            if r['domain']!=ds:continue
            m=r['method'];av=[]
            for a in GRID:
                vals=[]
                for s in r['sources'].split('/'):
                    _,group=choose(raw[m+'/'+s],d['y'],a,geo);v=group.mean(1).mean()*100;old=next(row for row in gr if row['domain']==ds and row['method']==m and row['source']==s and float(row['alpha'])==a);near(v,float(old['DEV_Best']),'DEV replay');vals.append(v);gridchecks+=1
                av.append(np.mean(vals)/100)
            pick=next(a for a,v in zip(GRID,av) if abs(v-max(av))<=1e-15);eq(pick,float(r['alpha']),'selected alpha')
    absolute=readcsv(R/'FUSION_BUDGET_ABSOLUTES.csv');rr=readcsv(R/'LEGACY_REPLAY.csv')
    for p in POOLS:
        d=data(p);ans,_=canon(p,d);raw=calibrated_parent(p);y=d['y'];qs=npz(R/f'QUESTION/{p}.npz');ms=npz(R/f'WINNERS/{p}.npz');alpha={r['method']:float(r['alpha']) for r in sr if r['domain']==dom(p)};agg={};eq(regen(d['names'],d['rows']),d['groups'],'original R9');eq(qs['questions'],d['names'],'IDs');native=npz(E/f'NATIVE/{p}.npz');arch=npz(E/f'FUSIONS_Q/{p}.npz');bindz=npz(E/f'BINDINGS/{p}.npz')
        for k in KS:
            g=choices(k,d);geo=geometry(g,d,ans);ix,ok,vote,_=geo;modal=ok&(np.where(ok,vote,-np.inf)==np.max(np.where(ok,vote,-np.inf),2,keepdims=True));ii=d['cid'][ix].astype('d');ii[~modal]=np.inf;ch=np.take_along_axis(ix,ii.argmin(2)[:,:,None],2)[:,:,0];eq(ch.reshape(-1),bindz['vote'+('All' if k=='16' else k)].reshape(-1),'majority');agg['Majority','A',k]=y[ch].mean(1);OA=(y[ix]&ok).any(2).mean(1);OB=exact(y.astype('d'),y,d,k)
            for m in ALL:
                vals=defaultdict(list)
                for stream,z in raw.items():
                    if stream.split('/')[0]!=m:continue
                    s=stream.split('/')[1];z=z.astype('d');zs=np.where(ok,z[ix],-np.inf);top=ok&(zs==zs.max(2,keepdims=True));nv=((top&y[ix]).sum(2)/top.sum(2)).mean(1);bv=exact(z,y,d,k)
                    for form,r in [('A',nv),('B',bv)]:
                        maxerr=max(maxerr,near(r,qs[f'{m}/{s}/{form}/{k}'],'budget vector'));vals[form].append(r);vecs+=1
                    if m in alpha:
                        mask,group=choose(z,y,alpha[m],geo);eq(mask,ms[f'{m}/{s}/{k}'],'all winner identities');result=group.mean(1);near(result,qs[f'{m}+SC/{s}/A/{k}'],'new fusion q');vals['fusion'].append(result);winners+=mask.size;vecs+=1
                for form,vs in vals.items():agg[(m+'+SC' if form=='fusion' else m),'A' if form=='fusion' else form,k]=np.mean(vs,0)
                if m in ('HMR','WRF') and k in ('8','All','16'):agg[m,'A',k]=native[m+'/'+('All' if k=='16' else k)]
            for row in absolute:
                if row['pool']!=p or row['k']!=k or row['Best']=='NA':continue
                m,form,sc=row['method'],row['form'],row['scope'];mask=np.ones(len(OA),bool) if sc=='all' else d['n']==16 if sc=='n16' else d['n']>=8
                v=agg[m,form,k];o=OA if form=='A' else OB
                near([100*v[mask].mean(),100*o[mask].mean(),100*(o-v)[mask].mean()],[float(row[i]) for i in ['Best','Oracle','selection_loss']],'absolute scope');budn+=1
            if k=='8':
                for row in rr:
                    if row['pool']!=p:continue
                    _,gg=choose(raw[row['upstream']],y,float(row['alpha']),geo);near(gg.mean(1),arch[row['method']+'/'+row['source']],'legacy question')
        for name,listing,m in [('FUSION_PRIMARY_SIM9',fl['primary'],9),('FUSED_EXTERNAL_CONTRASTS',fl['external'],fl['m_ext'])]:
            outs=[r for r in readcsv(R/(name+'.csv')) if r['pool']==p];sel=[r for r in listing if r['pool']==p];X=np.stack([(agg[v['left'],'A','8']-agg[v['right'],'A','8'])*100 for v in sel],1);draw=[];n=len(X);rng=np.random.Generator(np.random.PCG64(BOOT[p]));hs=hashlib.sha256()
            for j in range(1000):
                ind=rng.integers(n,size=(100,n),dtype=np.int64);hs.update(ind.astype('<u2').tobytes());draw.append(X[ind].mean(1))
            eq(hs.hexdigest(),J(R/f'BOOT/{p}_{name}.json')['index_hash_uint16'],'seed regeneration');bounds=np.quantile(np.concatenate(draw),[.025/m,1-.025/m],axis=0)
            for j,row in enumerate(outs):
                maxerr=max(maxerr,near([X[:,j].mean(),*bounds[:,j]],[float(row[c]) for c in ['point','lo','hi']],'paired interval'));bootn+=1
    save('INDEPENDENT_REPLAY.json',dict(status='PASS',elapsed_s=time.perf_counter()-tic,all_winner_groups_with_repeated_All_for_16=winners,source_question_vectors=vecs,absolute_budget_rows=budn,independent_primary_intervals=bootn,DEV_source_grid_cells=gridchecks,max_absolute_error=maxerr,legacy_vectors=len(rr),time=ts()));log('independent PASS')
if __name__=='__main__':main()
