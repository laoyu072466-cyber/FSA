"""Independent official replay from archived score files. No training or inference dependencies."""
from extcore import *
from assets71 import M52
def original_scores(r,meta,cache):
    f=Path(r['source_file']);key=r['source_key'];method=r['family'];s=r['source'];y=meta['labels'];q=meta['question'].astype(str);cid=meta['candidate_id']
    if f.suffix=='.npz':
        if str(f) not in cache:cache[str(f)]={}
        block=cache[str(f)];name='score' if key.startswith('score[') else key
        if name not in block:block[name]=arr(f,name)[name]
        a=block[name];return a[int(key[6:-1])] if key.startswith('score[') else a
    if f.suffix=='.jsonl':
        by={}
        with f.open() as h:
            for line in h:
                row=json.loads(line)
                if '__metadata__' in row:continue
                idx=(str(row['problem_id']),int(row['candidate_index']));check(idx not in by,'independent duplicate');by[idx]=(row['score'],row.get('label'))
        v=np.array([by[(qn,int(c))][0] for qn,c in zip(q,cid)],dtype='d');check(len(by)==len(y),'independent row count')
        for i,(qn,c) in enumerate(zip(q,cid)):
            lab=by[(qn,int(c))][1];check(lab is None or int(lab)==int(y[i]),'independent JSON label')
        return v
    if str(f).endswith('.csv.gz'):
        if str(f) not in cache:
            t=defaultdict(dict)
            with gzip.open(f,'rt') as h:
                for z in csv.DictReader(h):
                    if z['dataset']!='math' or z['split']!='test':continue
                    family=M52.get((z['model'],z['variant']))
                    if family is None:continue
                    seed='det' if family in ('CL','CA','QwenPRM') else z['seed'];item=(str(z['problem_id']),int(z['candidate_id']))
                    check(item not in t[family,seed],'CSV duplicate');t[family,seed][item]=(float(z['score']),int(z['label']))
            cache[str(f)]=t
        record=cache[str(f)][method,s];flat=[record[(qn,int(c))] for qn,c in zip(q,cid)];eq(np.array([v[1] for v in flat]),y,'independent CSV labels');return np.array([v[0] for v in flat])
    raise ValueError(f)
def independent_groups(pool,meta):
    q=meta['question'].astype(str);cid=meta['candidate_id'];names=meta['questions'].astype(str);ix=defaultdict(list)
    for j,(qn,c) in enumerate(zip(q,cid)):ix[qn].append((int(c),j))
    g=np.full((len(names),50,8),-1,'i4');rows=[]
    for i,qn in enumerate(names):
        ids=[j for _,j in sorted(ix[qn])];rows.append(ids);rng=random.Random(2024+1000003*int(qn)+8072)
        for j in range(50):
            selected=rng.sample(ids,min(len(ids),8));g[i,j,:len(selected)]=selected
    eq(g,meta['groups'],'independent slot by slot');return g,rows
def native_per_q(groups,codes,y,reward):
    h=[];w=[]
    for sets in groups:
        hv=[];wv=[]
        for z in sets:
            rr=z[z>=0];by=defaultdict(list)
            for j in rr:by[int(codes[j])].append(int(j))
            keys=sorted(by);freq=np.array([len(by[k]) for k in keys]);acc=np.array([np.mean(y[by[k]]) for k in keys]);ar=np.array([np.mean(reward[by[k]]) for k in keys]);top=freq==freq.max()
            hv.append(acc[top].mean() if 2*freq.max()>=len(rr) else np.mean(y[rr[reward[rr]==reward[rr].max()]]))
            norm=lambda a:((a-a.min())/(a.max()-a.min())) if a.max()>a.min() else np.zeros_like(a,dtype='d')
            weights=.5*norm(freq)+.5*norm(ar);wv.append(acc[weights==np.max(weights)].mean())
        h.append(np.mean(hv));w.append(np.mean(wv))
    return {'HMR':np.array(h),'WRF':np.array(w)}
def replay(pool,reg,contrasts,main,m):
    met=arr(P/f'BINDINGS/{pool}.npz');y=met['labels'];g,rows=independent_groups(pool,met);idx=g.clip(min=0);valid=g>=0;yn=y[idx];gt=arr(P/f'QUESTION/{pool}.npz');raw=arr(P/f'FROZEN_SCORES/{pool}.npz');minimum=arr(P/f'NATIVE/{pool}.npz','minimum')['minimum']
    native=native_per_q(g,met['native_answer'],y,minimum);voting=np.empty(g.shape[:2],dtype='i4')
    for i,groups in enumerate(g):
        for j,z in enumerate(groups):
            z=z[z>=0];a=met['answer_code'][z];counts=Counter(a.tolist());winner=max(counts.values());voting[i,j]=min((int(u) for u in z if counts[met['answer_code'][u]]==winner),key=lambda u:met['candidate_id'][u])
    eq(voting,met['vote8'],'archived majority choice');native['Majority']=y[voting].mean(1)
    supp={ (a['method_id'],a['source']):a for a in J(P/'SUPPLEMENT_RECEIPTS.json') if a['pool']==pool};per=defaultdict(list);qerr=0.;source_ct=0;cache={};mat={};mx=0.;source_sha=0
    for r in reg:
        key=r['method_id'];s=r['source'];f=Path(r['source_file']);check(digest(f)==r['sha256'],'source file '+str(f));source_sha+=1
        if r['family'] in native:bc=native[r['family']]
        elif key+'/'+s in raw:
            z=original_scores(r,met,cache).astype('d');eq(z,raw[key+'/'+s],'reloaded original stream '+key);v=np.where(valid,z[idx],-np.inf);win=(v==v.max(2)[:,:,None])&valid;bc=((win&yn).sum(2)/win.sum(2)).sum(1)/50;source_ct+=1
            pos=z[y];neg=np.sort(z[~y]);auc=sum((np.searchsorted(neg,pos,'left')+np.searchsorted(neg,pos,'right')).astype('d'))/(2*len(pos)*len(neg))
            # Original-question strict wins; labels and scores stay coupled within the row list.
            st=[]
            for group in rows:
                ar=z[group];yy=y[group];st.append(np.searchsorted(np.sort(ar[~yy]),ar[yy],'left').sum()/(np.sum(yy)*np.sum(~yy)))
            mat[key,s]=(np.mean(st)*100,auc*100)
        elif (key,s) in supp:
            receipt=supp[key,s];u=receipt['upstream_key'].rsplit('/',1)[0]
            parent_row=next(qr for qr in reg if qr['method_id']==u and qr['source']==s)
            base=original_scores(parent_row,met,cache);alpha=receipt['alpha']
            # Recompute one question at a time; frequency is the actual share in each archived group.
            out=[]
            for ss in g:
                ids=ss[ss>=0].reshape(50,-1);a=met['answer_code'][ids];sc=base[ids].astype('d')
                fr=np.stack([np.sum(a==a[:,[j]],axis=1) for j in range(a.shape[1])],axis=1)/a.shape[1]
                def normal(m):
                    x=m-m.min(1,keepdims=True);ran=x.max(1,keepdims=True)
                    return x/np.where(ran==0,1.,ran)
                zz=alpha*normal(sc)+(1.-alpha)*normal(fr);hit=zz==zz.max(1,keepdims=True)
                out.append(((hit&y[ids]).sum(1)/hit.sum(1)).mean())
            bc=np.array(out);check(abs(bc.mean()-receipt['archived_best'])<1e-12,'supplement original point')
        else:raise ValueError('unrecognized original stream '+key)
        err=np.max(np.abs(bc-gt[key+'/'+s]));qerr=max(qerr,float(err));check(err<1e-12,'question results '+key);per[key].append(bc)
    means={k:np.mean(a,axis=0) for k,a in per.items()}
    for r in main:
        key=r['method_id'];mx=max(mx,abs(means[key].mean()*100-float(r['Best'])))
        scores=[v for (k,s),v in mat.items() if k==key]
        if scores:
            pair,auc=np.mean(scores,axis=0);mx=max(mx,abs(pair-float(r['Pair'])),abs(auc-float(r['AUROC'])))
    check(mx<1e-9,'official absolutes '+str(mx));diff=np.column_stack([(means['FSA96']-means[r['external_id']])*100 for r in contrasts]);n=len(rows)
    # Direct indexing and resample means, separately regenerated; no multiplication by the primary count matrix.
    gen=np.random.Generator(np.random.PCG64(BOOTS[pool]));old=arr(pin(J(P/'G0_ASSETS.json')['pools'][pool]['boot']),'question_indices')['question_indices'];reps=[]
    for i in range(0,10000,32):
        batch=min(32,10000-i);ii=gen.integers(n,size=(batch,n),dtype='int64');eq(ii,old[i:i+batch],'bootstrap identities');reps.append(diff[ii].mean(1))
    bb=np.vstack(reps);lo,hi=np.quantile(bb,[.025/m,1-.025/m],axis=0);err=max(max(abs(diff[:,j].mean()-float(r['pp'])),abs(lo[j]-float(r['sim_lo'])),abs(hi[j]-float(r['sim_hi']))) for j,r in enumerate(contrasts))
    check(err<1e-8,'independent family endpoints');return dict(questions=n,scores_bitwise=source_ct,source_checks=source_sha,independent_native_methods=len(native),official_rows=len(main),family_cells=len(contrasts),raw_question_max_abs=qerr,max_official_error_pp=mx,max_primary_error_pp=err,all_R9_slots_identical=True,all_indices_identical=True)
def main():
    tic=time.perf_counter();lock=J(P/'FAMILY_LOCK.json');inventory=csvrows(P/'INVENTORY.csv');ct=csvrows(P/'FSA_EXTERNAL_CONTRASTS.csv');ab=csvrows(P/'BENCHMARK_MAIN.csv');out={}
    for pool in POOLS:
        out[pool]=replay(pool,[r for r in inventory if r['pool']==pool and r['grade']=='A'],[r for r in ct if r['pool']==pool],[r for r in ab if r['pool']==pool and r['grade']=='A'],lock['count']);log('INDEPENDENT_PASS',pool)
    save('INDEPENDENT_REPLAY.json',dict(status='PASS',scope='独立从原封存分数、R9 原始 RNG、原生组规则及重抽索引复放正式绝对结果和配对家族；辅助预算另有边界检查。',pools=out,elapsed_s=time.perf_counter()-tic,end=now()))
if __name__=='__main__':main()
