"""Independent process: reconstruction from frozen summaries, functional scores and all 15 CIs."""
from collections import Counter
from trial import *
from predict import donor_scores

def relative_close(x,y,rtol,atol,tag):
    check(x.shape==y.shape and np.array_equal(np.isfinite(x),np.isfinite(y)),"audit scope "+tag)
    v=np.isfinite(x);a=x[v].astype(float);b=y[v].astype(float);delta=abs(a-b)
    check(np.all(delta<=atol+rtol*np.maximum(abs(a),abs(b))),"functional replay "+tag+" max "+str(delta.max(initial=0.)))
    return float(delta.max(initial=0.))
def source_matrix(path,s):
    with np.load(path,allow_pickle=False) as f:return np.concatenate([f[f"LEARNED/{s}/M"],f[f"LEARNED/{s}/S"]],axis=1)
def sym(v):
    i,j=np.triu_indices(64);a=np.zeros((64,64));a[i,j]=v/np.where(i==j,1.,np.sqrt(2.))
    a[j,i]=a[i,j];return a
def native_np(arm,pars,X,g):
    fp64=arm in ("R","Q");x=X if fp64 else X.astype(np.float32)
    if fp64:
        p=pars[0];w=p[:64];c=sym(p[64:2144]);own=x@w+np.einsum("ij,ij->i",x@c,x)
        if arm=="R":xa=x@sym(p[2144:])
    out=np.full(g.shape,np.nan,dtype=np.float64 if fp64 else np.float32)
    for st in range(0,len(g),128):
        block=g[st:st+128];ok=block>=0;ix=np.maximum(0,block);width=block.shape[1];ks=ok.sum(1)
        z=x[ix]*ok[:,:,None]
        if arm=="Q":v=own[ix]
        elif arm=="R":
            v=own[ix].copy()
            # Exclude each position by explicit summation, independent of total-minus-self.
            for k in range(width):
                acc=z[:,:k].sum(1)+z[:,k+1:].sum(1)
                v[:,k]+=np.einsum("ij,ij->i",xa[ix[:,k]],acc)/np.maximum(ks-1,1)
        else:
            w,b,vw,vb=pars
            if arm=="SetMLP":
                avg=(z.sum(1)/ks.astype(np.float32)[:,None]).astype(np.float32)
                z=np.concatenate((z,np.broadcast_to(avg[:,None,:],z.shape)),axis=2)
            v=(np.maximum(z@w.T+b,0)@vw.T+vb)[:,:,0]
        v[~ok]=np.nan;out[st:st+len(block)]=v
    return out
def numbers(scores,plan,y):
    allowed=plan>=0;x=np.where(allowed,scores,-np.inf);top=allowed&(x==x.max(1)[:,None])
    a=(top*y[np.maximum(plan,0)]).sum(1)
    return a*(840//top.sum(1))
def own_full(v,plan,y):
    result=[]
    for sc,rows in zip(v,plan):
        keep=rows>=0;l=y[rows[keep]];p=sc[keep][l];m=sc[keep][~l]
        result.append(np.mean(p[:,None]>m[None,:]) if len(p)*len(m) else np.nan)
    return np.array(result)
def mixed_question(marg,group,ng,n):
    valid=np.isfinite(marg);den=np.bincount(group[valid],minlength=ng)
    count=np.bincount(group[valid],weights=marg[valid]>0,minlength=ng)
    a=np.divide(count,den,out=np.zeros(ng),where=den>0).reshape(n,50)
    good=(den>0).reshape(n,50).sum(1)
    return np.divide(a.sum(1),good,out=np.full(n,np.nan),where=good>0)
def weights_check(n,seed):
    result=np.empty((10000,n),np.uint16);gen=np.random.Generator(np.random.PCG64(seed))
    for st in range(0,10000,113):
        h=min(113,10000-st);ix=gen.integers(n,size=(h,n))
        for i,v in enumerate(ix):result[st+i]=np.bincount(v,minlength=n)
    return result
def run():
    cfg=lock("CODE_LOCK.json");hist.setup_torch();ss=load(HERE/"STATISTICS_SEAL.json");ts=load(pin(ss["target"]));fs=load(pin(ts["fit_seal"]))
    for r in ss["tables"].values():pin(r)
    selected={(r["domain"],r["seed"],r["arm"]):r for r in fs["sources"]}
    gr,don=g0refs();ab={(r["pool"],r["arm"],r["source"],r["metric"]):r for r in csvrows(HERE/"ABSOLUTE_METRICS.csv")}
    main={ (r["pool"],r["contrast"]):r for nm in ("PRIMARY_SIM9","MECH_SIM6") for r in csvrows(HERE/(nm+".csv"))}
    tests=[];replays=[];citable=[];absrow=[];inits=[];fmtol=[]
    for (d,s,a),r in selected.items():
        wf=pin(r["weights"]);pin(r["initial"]);pin(r["norm"]);gg=pin(r["gradients"])
        if a in ("Q","R"):
            calls=csvrows(wf.parent/"closure_calls.csv");accept=csvrows(wf.parent/"accepted_iterates.csv")
            with np.load(wf,allow_pickle=False) as f,np.load(gg,allow_pickle=False) as v:
                nr=int(accept[-1]["call"]);e=v["gradient"][nr-1];p=f["theta"]
                check(len(calls)==r["objective_calls"]==v["gradient"].shape[0]<=200 and ah(p)==calls[nr-1]["parameter_sha"] and float(np.max(abs(e)))==r["gradient_inf"],"sealed objective cap and actual gradient")
                check((r["gradient_inf"]<=1e-6)==r["technical_pass"],"strict convex gate")
                inits.append(dict(domain=d,seed=s,arm=a,checked="gradient/call limit & accepted parameter hash",value=r["gradient_inf"]))
        else:
            epochs=csvrows(wf.parent/"epochs.csv")
            best=max(epochs[1:],key=lambda v:int(v["dev_best_numerator"]))
            check(int(best["epoch"])==r["selected"] and 1<=r["trained_epochs"]<=20,"DEV decision independently recovered")
            inits.append(dict(domain=d,seed=s,arm=a,checked="earliest highest DEV Best",value=r["selected"]))
    for raw in ts["raw"]:
        pool=raw["pool"];dom=SPLITS[pool];n=COUNTS[pool][0]
        dr=next(r for r in don["pools"] if r["pool"]==pool);bank=read_cols(pin(dr["sha"]),["source_train_row"])["source_train_row"]
        bn=read_cols(pin(gr["records"][pool]["group"]),["questions","owner","members","candidate_question","candidate_index"])
        g=bn["members"];owner=bn["owner"];ng=len(g);check(np.array_equal(owner,np.repeat(np.arange(n),50)),"canonical question/50 groups layout")
        with np.load(gr["sources"][pool]["binding"]["path"],allow_pickle=False) as f:y=f["labels"].astype(bool)
        files=next(v for v in ss["pools"] if v["pool"]==pool)
        with np.load(pin(raw["file"]),allow_pickle=False) as sc,np.load(pin(files["MARGINS"]),allow_pickle=False) as packed,np.load(pin(files["BOOTSTRAP"]),allow_pickle=False) as boot:
            check(np.array_equal(sc["r9_members"],g),"sealed R9 members")
            full=sc["full_members"];expected=[]
            for q in bn["questions"]:
                r=np.flatnonzero(bn["candidate_question"]==q);expected.append(r[np.argsort(bn["candidate_index"][r])].tolist())
            check(all(row[row>=0].tolist()==exp for row,exp in zip(full,expected)),"all and only full question members")
            ans=[]
            with open(gr["sources"][pool]["canonical"]["path"]) as f:
                for line in f:
                    j=json.loads(line);rawkey=j.get("answer_key")
                    ans.append(("ans",str(rawkey)) if rawkey is not None and str(rawkey).strip() else ("failed",str(j["problem_id"]),str(j["candidate_index"])))
            win=[]
            for row in g:
                vals=row[row>=0];c=Counter(ans[i] for i in vals);ma=max(c.values())
                win.append(min((int(i) for i in vals if c[ans[i]]==ma),key=lambda i:bn["candidate_index"][i]))
            check(np.array_equal(sc["choice"],win),"independent majority answer, immutable-ID tie resolution")
            ok=g>=0;yl=y[np.maximum(g,0)]
            gi,ip,im=np.nonzero((ok&yl)[:,:,None] & (ok&~yl)[:,None,:])
            check(np.array_equal(gi,packed["group"]) and np.array_equal(ip,packed["positive_slot"]) and np.array_equal(im,packed["negative_slot"]),"exact all mixed group pair ledger")
            qv={("Majority","fixed","Best"):y[win].reshape(n,50).mean(1)}
            for s in SEEDS:
                train=source_matrix(gr["sources"][dom+"_train"]["summary"]["path"],s);m=train.mean(0);sd=train.std(0);den=np.where(sd<1e-6,1.,sd);donorX=(train-m)/den;del train
                with np.load(G0/f"NORMS/{dom}_{s}.npz",allow_pickle=False) as nn:check(np.array_equal(m,nn["mean"]) and np.array_equal(den,nn["denominator"]),"independent TRAIN-only scale")
                x=(source_matrix(gr["sources"][pool]["summary"]["path"],s)-m)/den
                for arm in ARMS:
                    rec=selected[dom,s,arm];pa=toparams(arm,pin(rec["weights"]));npwt=[a.numpy() for a in pa]
                    for scope,plan in [("r9",g),("full",full)]:
                        v=sc[f"{scope}/{arm}/{s}"];again=score_groups(arm,pa,x,plan)
                        check(bitmatch(again,v),"bitwise native replay "+pool+scope+arm)
                        tol=1e-10 if arm in ("R","Q") else 2e-5
                        er=relative_close(native_np(arm,npwt,x,plan),v,tol,tol,"independent "+arm)
                        replays.append(dict(pool=pool,source=s,arm=arm,scope=scope,valid_scalar_scores=int((plan>=0).sum()),bit_mismatches=0,independent_max_abs=er))
                        if scope=="r9":
                            qv[arm,s,"Best"]=numbers(v,plan,y).reshape(n,50).sum(1)/(840*50)
                            qv[arm,s,"mixed_R9_pair"]=mixed_question(v[gi,ip].astype(float)-v[gi,im].astype(float),gi,ng,n)
                        else:qv[arm,s,"full_pair"]=own_full(v,plan,y)
                rparam=toparams("R",selected[dom,s,"R"]["weights"]["path"]);p=rparam[0].numpy()
                nr,nd=donor_scores(rparam,x,donorX,g,bank)
                check(bitmatch(nr,sc[f"r9/Z/{s}"]) and bitmatch(nd,sc[f"r9/D/{s}"]),"native controls bitwise replay")
                a=sym(p[2144:]);c=sym(p[64:2144]);w=p[:64];q=x@w+(x@c*x).sum(1);az=x@a
                errstats={k:0. for k in ("T","Z","D")};sigstats={k:0 for k in errstats};marg={k:np.empty(len(gi)) for k in errstats}
                truths={k:packed[f"margin/{k}/{s}"] for k in errstats}
                for st in range(0,ng,128):
                    ed=min(ng,st+128);lo,hi=np.searchsorted(gi,[st,ed]);row=g[st:ed];gg=gi[lo:hi]-st;ii=ip[lo:hi];jj=im[lo:hi]
                    plus=row[gg,ii];minus=row[gg,jj];dd=az[plus]-az[minus];k=(row>=0).sum(1)
                    # Explicit list of the true K-2 companions for each fixed pair.
                    positions=np.arange(row.shape[1]);kept=(row[gg]>=0)&(positions!=ii[:,None])&(positions!=jj[:,None])
                    other=(x[np.maximum(0,row[gg])]*kept[:,:,None]).sum(1)
                    donors=bank[st:ed];don_sum=(donorX[np.maximum(0,donors)]*(donors>=0)[:,:,None]).sum(1)
                    own=q[plus]-q[minus];vals={"Z":own,"T":own+np.einsum("ij,ij->i",dd,other)/(k[gg]-1),
                        "D":own+np.einsum("ij,ij->i",dd,don_sum[gg])/(k[gg]-1)}
                    vals["D"][(donors>=0).sum(1)[gg]!=k[gg]-2]=np.nan
                    for lab,t in vals.items():
                        official=truths[lab][lo:hi];errstats[lab]=max(errstats[lab],relative_close(t,official,1e-10,1e-10,"fixed-target "+lab))
                        fin=np.isfinite(t);sigstats[lab]+=int(np.sum(np.sign(t[fin])!=np.sign(official[fin])))
                        marg[lab][lo:hi]=t
                # T as defined by the native R score, Z by native q; D from the
                # independent direct donor formula. Numerical sign checks are exported.
                qv["T",s,"mixed_R9_pair"]=qv["R",s,"mixed_R9_pair"]
                for lab in ("Z","D"):
                    qv[lab,s,"mixed_R9_pair"]=mixed_question(marg[lab],gi,ng,n)
                for lab in errstats:tests.append(dict(pool=pool,source=s,control=lab,compared_margins=len(gi),max_abs_error=errstats[lab],strict_sign_mismatches=sigstats[lab]))
                # Trained-parameter K=2 and nested family check on two TRAIN items (工程验收).
                test=donorX[:2];ownt=test@w+np.einsum("ij,ij->i",test@c,test)
                rr=ownt+np.array([test[0]@a@test[1],test[1]@a@test[0]])
                fmtol.append(dict(pool=pool,source=s,K2_abs=abs((rr[0]-rr[1])-(ownt[0]-ownt[1])),A_symmetry=float(abs(a-a.T).max())))
                check(abs((rr[0]-rr[1])-(ownt[0]-ownt[1]))<=1e-10*(1+abs(ownt[0]-ownt[1])),"trained K=2")
            for arm in (*ARMS,"T","Z","D"):
                for metric in (("Best","full_pair","mixed_R9_pair") if arm in ARMS else ("mixed_R9_pair",)):
                    qv[arm,"mean",metric]=sum(qv[arm,s,metric] for s in SEEDS)/3
            w=weights_check(n,POOLSEEDS[pool]);check(np.array_equal(w,boot["multiplicities"]),"independent PCG64 multiplicities")
            wf=w.astype(np.float64)
            def independent_stats(v):
                good=np.isfinite(v);wgt=wf@good.astype(float)
                return 100*np.mean(v[good]),100*(wf@np.where(good,v,0))/wgt
            for (arm,s,metric),q in qv.items():
                point,rep=independent_stats(q);ci=np.percentile(rep,[2.5,97.5]);row=ab[pool,arm,str(s),metric]
                er=max(abs(point-float(row["estimate_pp"])),abs(ci[0]-float(row["lo95"])),abs(ci[1]-float(row["hi95"])))
                check(er<=1e-10,"absolute metric and nominal CI");absrow.append(dict(pool=pool,source=s,arm=arm,metric=metric,max_error_pp=er))
            for lab in ("Q","MS","SetMLP","Z","D"):
                m=6 if lab in ("Z","D") else 9;metric="mixed_R9_pair" if m==6 else "Best";method="T" if m==6 else "R"
                vec=sum(qv[method,s,metric]-qv[lab,s,metric] for s in SEEDS)/3
                pt,drs=independent_stats(vec);l,h=np.percentile(drs,[2.5/m,100-2.5/m])
                labstr=method+"-"+lab;r=main[pool,labstr];refdr=100*boot[f"delta/{labstr}/mean/{metric}"]
                err=max(abs(pt-float(r["estimate_pp"])),abs(l-float(r["sim_lo"])),abs(h-float(r["sim_hi"])))
                derr=float(abs(refdr-drs).max());check(err<=1e-10 and derr<=1e-10,"independent family CI and draws")
                check(all(str(v)==r[k] for k,v in flags(l,h).items()),"matched unrounded flags")
                citable.append(dict(pool=pool,contrast=labstr,family=m,point_pp=pt,sim_lo=l,sim_hi=h,max_summary_error_pp=err,max_draw_error_pp=derr,flags_identical=True))
    check(len(citable)==15 and len(replays)==72 and len(absrow)==183 and len(inits)==24,"audit coverage")
    for n,v in [("AUDIT_SCORES",replays),("AUDIT_PAIR_MARGINS",tests),("AUDIT_CIS",citable),("AUDIT_ABSOLUTES",absrow),("AUDIT_FITS",inits),("AUDIT_TRAINED_IDENTITIES",fmtol)]:table(n+".csv",v)
    save("INDEPENDENT_REPLAY.json",dict(status="PASS",native_scopes=72,additional_native_ZD_streams=18,score_bit_mismatches=0,
             valid_native_scalar_scores=sum(r["valid_scalar_scores"] for r in replays),all_absolute_intervals=183,main_intervals=9,mechanism_intervals=6,
             max_simultaneous_endpoint_or_point_error_pp=max(r["max_summary_error_pp"] for r in citable),max_draw_error_pp=max(r["max_draw_error_pp"] for r in citable),
             independent_margin_sign_discrepancies=sum(r["strict_sign_mismatches"] for r in tests),max_margin_error=max(r["max_abs_error"] for r in tests),majority_streams=3,fit_receipts=24,
             score_labels_or_members_changed=0,source=ref(HERE/"STATISTICS_SEAL.json")))
if __name__=="__main__":run()
