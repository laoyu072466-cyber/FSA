from core72 import *
import itertools,shutil
from functools import partial
def math_tests():
    tests=0
    for labels in itertools.product((0,1),repeat=3):
        y=np.array(labels,bool);ii=np.arange(3);d={'n':np.array([3]),'full':ii.reshape(1,1,3)}
        for s,e in [(np.array([3.,2.,1.]),np.array([3.,0.,0.])),(np.array([1.,1.,0.]),np.array([0.,1.,1.])),(np.zeros(3),np.ones(3)*.5)]:
            l,h=sides(s,e,y)
            for k in (1,2,3):
                sets=np.array(list(itertools.combinations(ii,k)))[None,:,:]
                values=[]
                for point in itertools.product(*zip(s-e,s,s+e)):
                    v=groupscore(np.array(point),y,sets)[0];values.append(v)
                lower=groupscore(l,y,sets)[0];upper=groupscore(h,y,sets)[0]
                near(np.min(values,axis=0),lower,'attainable lower');near(np.max(values,axis=0),upper,'attainable upper')
                for u in [l,h,s]:near(all_uniform(u,y,d,str(k))[0],groupscore(u,y,sets)[0].mean(),'uniform enumeration')
                dn,up,sup=exact_U(s,e,y,d,str(k))
                if sup[0]:
                    base=groupscore(s,y,sets)[0].mean();ck(lower.mean()>=base-dn[0]-1e-12 and upper.mean()<=base+up[0]+1e-12,'U bounds')
                    win=np.argmax(s[sets],axis=2);w=np.take_along_axis(sets,win[:,:,None],2);events=(((y[sets]!=y[w])&(s[w]-s[sets]<=e[w]+e[sets])).any(2))
                    near(dn[0],(events&y[w[:,:,0]]).mean(),'U count');near(up[0],(events&~y[w[:,:,0]]).mean(),'U count')
                tests+=1
    s=np.array([3.,2.,1.]);e=np.array([3.,0.,0.]);y=np.array([1,1,0],bool);d={'n':np.array([3]),'full':np.arange(3).reshape(1,1,3)}
    l,h=sides(s,e,y);near(all_uniform(l,y,d,'All'),1,'protected');near(exact_U(s,e,y,d,'All')[0],1,'loose U')
    g=np.array([[[2,-1,-1],[0,1,-1],[0,1,2]]]);near(groupscore(np.ones(3),y,g)[0],np.array([[0,1,2/3]]),'variable padding ties')
    rng=np.random.default_rng(68003);z=rng.normal(size=(35,64));q=rng.normal(size=(35,32));hh=z.copy();hh[:,32:]-=q
    w=[rng.normal(size=k) for k in [(96,64),(96,),(1,96),(1,)]];de,gg,err=path64(z,hh,q,w);ck(np.all(abs(de)<=radius(q,w)+1e-10),'radius')
    a,b=0,1;t1=-np.dot((gg[a]+gg[b])/2,q[a]-q[b]);t2=-np.dot(gg[a]-gg[b],(q[a]+q[b])/2);near(t1+t2,de[a]-de[b],'path contrast')
    return dict(status='PASS',synthetic_boxes_and_budgets=tests,scorepath_error=err,protection_example=dict(U_width=1,box_width=0),padding_tie_K1_pure_Full=True)
@lru_cache(None)
def manifest(h):
    items={}
    for row in (h/'SHA256SUMS.txt').read_text().splitlines():
        x=row.split(maxsplit=1)
        if len(x)==2:items[x[1].strip().lstrip('*')]=x[0]
    return items
def sign(h,f):
    f=Path(f);m=manifest(h);key=str(f.relative_to(h));want=m.get(key,m.get(str(f)))
    if want:ck(sha(f)==want,'sealed file '+str(f))
    return ref(f)
def main():
    tic=time.perf_counter();torchenv();maths=math_tests();gates={};resources=[];lines={};cov=[];moms=[];demos=[];checkpoint_rows=[];f_targets=[];seen={}
    specs=[(P08,'P408_RELEASE.json','K0_K2_VERIFIED'),(EX/'P4-MECH-08-R','RUN_RECEIPT.json','VERIFIED'),(C,'COMPLETE.json','P08_C_VERIFIED'),(EX/'P4-FDR-01','COMPLETE.json','P4_FDR_01_VERIFIED'),(par(POOLS[0]),'COMPLETE.json','COMPLETE_AND_STOP'),(par(POOLS[2]),'COMPLETE.json','COMPLETE_AND_STOP')]
    for h,n,status in specs:
        ck(J(h/n)['status']==status,'parent completion '+str(h));gates[h.name]=dict(completion=sign(h,h/n),manifest=ref(h/'SHA256SUMS.txt'),status=status)
    cc=J(C/'C0_GATE.json');p08=J(P08/'ASSET_LOCK.json')
    for p in SIZE:
        d=data(p);n=d['n'];y=d['y'];q=d['q'];ids=d['cid'];rec=parents(p)['splits'][p];domain=dom(p);parh=par(p);back=parents(p)['backbone']
        ck(back['repo']=='Qwen/Qwen2.5-Math-7B' and back['revision']==REV and back['block']==28 and back['hook_index']==27,'backbone')
        for a in ['canonical','summary','binding','group']:pin(rec[a])
        feat=pin(cc['derived'][p]);news=J(P08/f'SUMMARIES/{p}.json');ck(news['status']=='VERIFIED' and news['summary']['sha256']==rec['summary']['sha256'],'summary source')
        eq((len(n),len(q)),SIZE[p],'sizes');eq(d['offsets'][0],0,'offset origin');length=np.diff(d['offsets']);ck(np.all(length>0) and length.sum()==news['tokens'],'effective mask positions')
        eq(p08['splits'][p]['frozen_binding']['sha256'],rec['binding']['sha256'],'p08 binding');eq(p08['splits'][p]['canonical']['sha256'],rec['canonical']['sha256'],'canonical')
        canon=Path(rec['canonical']['path']);textpairs=[];hh=hashlib.sha256()
        with canon.open() as f:
            for i,line in enumerate(f):
                r=json.loads(line);ck(str(r['problem_id'])==q[i] and int(r['candidate_index'])==ids[i] and bool(r['label'])==y[i],'canonical row')
                fr=hashlib.sha256()
                for s in (r['problem'],r['solution_text']):
                    b=s.encode();fr.update(len(b).to_bytes(8,'big'));fr.update(b)
                textpairs.append((q[i],fr.digest()));hh.update(fr.digest())
        ck(len(textpairs)==len(q) and len(set(zip(q,ids)))==len(q),'multiplicity');oldg=npz(rec['group']['path'])
        eq(oldg['candidate_question'].astype(str),q,'group rows');eq(oldg['candidate_index'],ids,'group IDs')
        if d['groups'] is not None:
            eq(regen(d['names'],d['rows']),d['groups'],'R9 regenerated');eq(npz(pin(rec['prefix']),'official8')['official8'],d['groups'],'prefix')
            eq(oldg['members'],d['groups'].reshape(-1,8),'original all slots')
        for field,val in [('candidate_id_sha',ids),('question_id_sha' if 'question_id_sha' in rec else 'id_sha',q)]:ck(rec[field]==ah(val),'source '+field)
        if 'offset_sha' in rec:ck(rec['offset_sha']==ah(d['offsets']),'MATH offsets array')
        original_binding=npz(pin(p08['splits'][p]['historical_binding']),'offsets','problem_id','candidate_index','labels')
        eq(original_binding['offsets'],d['offsets'],'independent archived offsets');eq(original_binding['problem_id'].astype(str),q,'historical questions');eq(original_binding['candidate_index'],ids,'historical candidate IDs');eq(original_binding['labels'].astype(bool),y,'historical labels')
        lines[p]=dict(**{k:rec[k] for k in ('canonical','summary','binding','group')},S0=ref(feat),summary_receipt=ref(P08/f'SUMMARIES/{p}.json'),front_domain=domain,text_order_hash=hh.hexdigest(),bootstrap=ref(parh/f'BOOTSTRAP/{p}.npz') if p in POOLS else None)
        if p in POOLS:
            ck((n==16).sum()==dict(zip(POOLS,[916,744,16]))[p],'n16');ck(p!=POOLS[2] or (n>=8).sum()==330,'strict 8')
        cov.append(dict(split=p,questions=len(n),candidates=len(q),positions=int(length.sum()),duplicate_texts=len(textpairs)-len(set(textpairs)),min_candidates=n.min(),max_candidates=n.max(),n16=(n==16).sum(),n_ge8=(n>=8).sum(),r9=50*len(n) if d['groups'] is not None else 0,canonical_sha=rec['canonical']['sha256'],text_sha=hh.hexdigest()))
        for s in SEEDS:
            info=parents(p)['fronts'][str(s)]['learned'];cross=cc['fronts'][domain+'/'+str(s)]
            for part,extra in [('checkpoint','native_checkpoint'),('frozen','learned')]:
                pin(info[part]);ck(info[part]['sha256']==cross[extra]['sha256']==p08['fronts'][domain+'/'+str(s)]['LEARNED'][part]['sha256'],'front match')
            if s==42:ck('Task24' in info['checkpoint']['path'],'source42')
            f,h,qs,D,c=inp(p,s);mu,S,pr,aa,v,Stwo,diff,zero,ones=fields(p,s,'M','S','p','a','v_plus','S_two','var_excess','all_zero','all_positive')
            s0=npz(feat,f'LEARNED/{s}/S0')[f'LEARNED/{s}/S0'];cal=npz(parh/f'NORMS/{s}.npz');raw=np.column_stack((mu,S));eq(h[:,:32],f[:,:32],'copied M')
            ck(all(a.dtype==np.float64 and np.isfinite(a).all() for a in [mu,S,s0,pr,aa,v,D]),'FP64 finite');active=np.rint(pr*length[:,None]).astype('i4');near(pr,active/length[:,None],'integers');ck(((active>=0)&(active<=length[:,None])).all(),'counts');eq(active==0,zero,'all zero');eq(active==length[:,None],ones,'all positive')
            eq(mu[zero],np.zeros(zero.sum()),'zero mean');ck(np.all(S[zero]==0) and np.all(s0[zero]==0) and np.all(s0[ones]==0),'zero conventions')
            near(mu,pr*aa,'mean');near(s0,Stwo,'archived two-point');near(S*S,s0*s0+D,'variance');near(D,diff,'direct archived difference');near(np.maximum(s0-S,0),0,'S0<=S');ck(np.min(D)>=0,'positive residual')
            den=S+s0;rq=np.divide(D,den,out=np.zeros_like(D),where=den!=0);err=near(S-s0,rq,'rational form')
            moms.append(dict(split=p,seed=s,n_positive=int(active.sum()),n_nonpositive=int((length[:,None]-active).sum()),p0=int(zero.sum()),p1=int(ones.sum()),constant=int((S==0).sum()),nonfinite=0,min_D=float(D.min()),min_S_minus_S0=float((S-s0).min()),min_archived_variance_difference=float(diff.min()),var_error=float(abs(S*S-s0*s0-D).max()),S0_archive_rounding=float(abs(s0-Stwo).max()),rational_error=err))
            if p.endswith('_train'):
                mm=raw.mean(0);sd=raw.std(0);eq(mm,cal['mean'],'TRAIN candidate mean');eq(sd,cal['sd'],'TRAIN population std');eq(c,np.where(sd<1e-6,1,sd),'TRAIN denom')
            for head in HEADS:
                w=weights(p,s,head);sel=parh/f'SELECTED/{s}_{head}.npz';recset=next(x for x in J(parh/'ALL_FITS.json')['selected'] if x['source']==s and x['arm']==head)
                pin(recset['selected']);eq(sha(sel),recset['selected']['sha256'],'selected identity');ck([a.shape for a in w]==[(96,64),(96,),(1,96),(1,)],'head shapes')
                if (domain,s,head) not in seen:
                    seen[domain,s,head]=True;checkpoint_rows.append(dict(domain=domain,source=s,head=head,selected_epoch=recset['selected_epoch'],head_file=str(sel),head_sha=sha(sel),front_epoch=info['epoch'],front_checkpoint=info['checkpoint']['path'],front_sha=info['checkpoint']['sha256'],frozen_front_sha=info['frozen']['sha256'],calibration_sha=sha(parh/f'NORMS/{s}.npz')))
                ff=score32(f,w)
                if p in POOLS:
                    ff0=npz(parh/f'RAW/{p}.npz',f'{s}/{head}')[f'{s}/{head}'];eq(ff,ff0,'parent target F bitwise');f_targets.append(dict(pool=p,head=head,source=s,sha=ah(ff),max_logit_error=0,all_ties_equal=True))
                if p.endswith('_val'):
                    u=units(ff,y,d['groups']);eq(int(u.sum()),recset['dev_units'],'exact selection DEV score')
                if p.endswith(('_train','_val')):
                    take=np.arange(min(32,len(f)));z=f[take];zz=h[take];dd,gg,err1=path64(z,zz,qs[take],w);z32=z.astype('f4').astype('d');zz32=zz.astype('f4').astype('d');dda,_,err2=path64(z32,zz32,z32[:,32:]-zz32[:,32:],w)
                    e=radius(qs[take],w);ck(np.all(abs(dd)<=e+1e-10),'train radius');demos.append(dict(split=p,source=s,head=head,sample_rule='first 32 canonical rows',ideal_error=err1,rounded_input_reference_error=err2,fp32_F_max_abs_vs_ref=float(abs(ff[take]-score64(z32,w)).max()),fp32_H_max_abs_vs_ref=float(abs(score32(zz,w)-score64(zz32,w)).max())))
        log('G0',p)
    secs=time.perf_counter()-tic
    save('ASSETS.json',dict(parents=gates,splits=lines,backbone=parents(POOLS[0])['backbone'],resource=dict(free_disk=shutil.disk_usage(R).free),source_access='FP64 per-candidate archives only; original positions checked by archived offsets and manifests'))
    table('LINEAGE.csv',checkpoint_rows);table('COVERAGE.csv',cov);table('MOMENT_AUDIT.csv',moms);table('G0_REAL.csv',demos);table('PARENT_F_REPLAY.csv',f_targets);save('G0_MATH.json',maths)
    save('G0.json',dict(status='PASS',time=ts(),elapsed_s=secs,complete_F_replays=len(f_targets),new_target_H0=0,math=maths,head_files=len(checkpoint_rows),raw_hidden_bytes_read=0))
if __name__=='__main__':main()
