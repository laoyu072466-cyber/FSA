"""Label analysis consumes the sealed score streams without changing any weights or groups."""
from fractions import Fraction
from trial import *
from predict import fits

METRICS=("Best","full_pair","mixed_R9_pair")
COMPS=("Q","MS","SetMLP")
CONTROLS=("Z","D")
SRC=(*SEEDS,"mean")
def ratio(n,d):
    return np.divide(n,d,out=np.full(np.shape(n),np.nan,dtype=np.float64),where=np.asarray(d)>0)
def by_question(v,owner,n):
    v=np.asarray(v,dtype=np.float64);ok=np.isfinite(v)
    return ratio(np.bincount(owner[ok],weights=v[ok],minlength=n),np.bincount(owner[ok],minlength=n))
def expected_best(v,g,y):
    good=g>=0;top=good&(v==np.where(good,v,-np.inf).max(1,keepdims=True))
    return (top & y[np.maximum(g,0)].astype(bool)).sum(1)/top.sum(1)
def full_pair(v,g,y):
    good=g>=0;lab=y[np.maximum(g,0)].astype(bool);sel=(good&lab)[:,:,None] & (good&~lab)[:,None,:]
    return ratio(((v[:,:,None]>v[:,None,:])&sel).sum((1,2)),sel.sum((1,2)))
def pair_index(g,y):
    good=g>=0;lab=y[np.maximum(g,0)].astype(bool)
    return tuple(a.astype(np.int32) for a in np.nonzero((good&lab)[:,:,None]&(good&~lab)[:,None,:]))
def paired_stat(st,group,ng):
    good=np.isfinite(st);return ratio(np.bincount(group[good],weights=st[good]>0,minlength=ng),np.bincount(group[good],minlength=ng))
def get_weights(n,seed):
    rng=np.random.Generator(np.random.PCG64(seed));w=np.empty((10000,n),dtype=np.uint16)
    for i in range(0,len(w),128):
        h=min(128,len(w)-i);a=rng.integers(0,n,(h,n))+n*np.arange(h)[:,None]
        w[i:i+h]=np.bincount(a.ravel(),minlength=h*n).reshape(h,n)
    return w
def summary(q,w):
    ok=np.isfinite(q);check(ok.any(),"some valid questions")
    pt=float(np.mean(q[ok]));num=w@np.where(ok,q,0);den=w@ok.astype(float)
    draws=ratio(num,den);check(np.isfinite(draws).all(),"all question bootstrap denominators nonzero")
    return pt,draws
def nominal(pt,dr):
    lo,hi=100*np.quantile(dr,[.025,.975]);return dict(estimate_pp=100*pt,lo95=lo,hi95=hi)
def distribution(meta,q):
    a=q[np.isfinite(q)]*100;v=np.quantile(a,[0,.25,.50,.75,1])
    return dict(**meta,valid_questions=len(a),negative=int((a<0).sum()),zero=int((a==0).sum()),positive=int((a>0).sum()),
              minimum=v[0],p25=v[1],median=v[2],p75=v[3],maximum=v[4],mean=float(a.mean()))
def thresholds(r):
    return flags(r["sim_lo"],r["sim_hi"])
def tensor_A(p):
    pa=p[0].detach();_,_,a=native.maps("R",[pa]);return a.numpy()
def explicit_margins(p,X,src,g,bank,gi,ip,im,saved):
    a=tensor_A(p);ng=len(g);q=saved["Z"]
    live={k:np.empty(len(gi),np.float64) for k in ("T","Z","D")}
    orig={k:saved[k][gi,ip].astype(np.float64)-saved[k][gi,im].astype(np.float64) for k in ("T","Z","D")}
    diffs={k:0. for k in live};mismatch={k:0 for k in live}
    for start in range(0,ng,128):
        end=min(ng,start+128);l,r=np.searchsorted(gi,[start,end]);mm=gi[l:r]-start
        mat=g[start:end];ok=(mat>=0);x=X[np.maximum(mat,0)]*ok[:,:,None];ks=ok.sum(1)
        plus=x[mm,ip[l:r]];minus=x[mm,im[l:r]];delta=(plus-minus)@a
        left=x.sum(1)[mm]-plus-minus;bo=bank[start:end];ds=(src[np.maximum(bo,0)]*(bo>=0)[:,:,None]).sum(1)
        denom=(ks-1)[mm];base=q[gi[l:r],ip[l:r]]-q[gi[l:r],im[l:r]]
        live["Z"][l:r]=base;live["T"][l:r]=base+np.einsum("ij,ij->i",delta,left)/denom
        dslice=base+np.einsum("ij,ij->i",delta,ds[mm])/denom
        dslice[(np.sum(bo>=0,axis=1)!=np.maximum(ks-2,0))[mm]]=np.nan;live["D"][l:r]=dslice
    for k,v in live.items():
        t=orig[k];ok=np.isfinite(t);check(np.array_equal(ok,np.isfinite(v)),"same mechanism scope")
        err=np.abs(t[ok]-v[ok]);diffs[k]=float(err.max(initial=0))
        check(np.all(err<=1e-10+1e-10*np.maximum(abs(t[ok]),abs(v[ok]))),"mechanism algebra "+k)
        mismatch[k]=int(np.count_nonzero(np.sign(t[ok])!=np.sign(v[ok])))
    # T uses the actual native group score difference, Z uses the native q difference,
    # and D uses the explicit fixed-target donor formula. Save both implementations.
    return {"T":orig["T"],"Z":orig["Z"],"D":live["D"]},live,dict(max_abs=diffs,strict_sign_discrepancies=mismatch)
def strata(ks,correct,repeat):
    yield "all","all",np.ones(len(ks),bool)
    for k in sorted(set(ks.tolist())):yield "K",str(k),ks==k
    vals=np.array([str(Fraction(int(c),int(k))) for c,k in zip(correct,ks)])
    for v in sorted(set(vals),key=Fraction):yield "correct_fraction",str(v),vals==v
    for value in (False,True):yield "answer_repeat",str(value),repeat==value
def transitions(rows,pool,source,comp,old,new,gi,ow,n,ng):
    ok=np.isfinite(old)&np.isfinite(new);den=np.bincount(gi[ok],minlength=ng);a=np.sign(old);b=np.sign(new)
    for i,name in ((-1,"loss"),(0,"tie"),(1,"win")):
        for j,after in ((-1,"loss"),(0,"tie"),(1,"win")):
            yes=ok&(a==i)&(b==j);gc=np.bincount(gi[yes],minlength=ng);q=by_question(ratio(gc,den),ow,n)
            rows.append(dict(pool=pool,source=source,comparator=comp,comparator_state=name,R_true_state=after,pair_count=int(yes.sum()),
                             micro_pct=100*yes.sum()/ok.sum(),question_macro_pct=100*np.nanmean(q)))
def main():
    lock("CODE_LOCK.json");hist.setup_torch();rawseal=load(HERE/"TARGET_SEAL.json");check(rawseal["status"]=="PREDICTIONS_LOCKED_BEFORE_LABEL_ANALYSIS","test labels only after raw seal")
    selected=fits();_,don=g0refs()
    absolute=[];contrast=[];primary=[];mech=[];states=[];strat=[];qdistr=[];algebra=[];coverage=[];outputs=[]
    for node in rawseal["raw"]:
        pool=node["pool"];d=SPLITS[pool];y=labels(pool).astype(bool);denote={}
        dr=next(v for v in don["pools"] if v["pool"]==pool);bank=read_cols(pin(dr["sha"]),["source_train_row"])["source_train_row"]
        with np.load(pin(node["file"]),allow_pickle=False) as file:
            g=file["r9_members"];fp=file["full_members"];ow=file["r9_owner"];qs=file["questions"];n=len(qs);ng=len(g)
            gi,ip,im=pair_index(g,y);nv=np.bincount(gi,minlength=ng);mixed=nv>0;ks=(g>=0).sum(1);poscnt=((g>=0)&y[np.maximum(0,g)]).sum(1)
            dup=file["answer_repeat"];dn=int(np.sum((fp>=0)&y[np.maximum(fp,0)]));mxq=len(np.unique(ow[mixed]))
            coverage.append(dict(pool=pool,questions=n,candidates=len(y),positive_candidates=dn,r9_groups=ng,mixed_R9= int(mixed.sum()),R9_pair_occurrences=len(gi),
                    mixed_group_questions=mxq,full_pairs=int(np.sum(((fp>=0)&y[np.maximum(fp,0)]).sum(1)*((fp>=0)&~y[np.maximum(fp,0)]).sum(1))),
                    all_correct_groups=int((poscnt==ks).sum()),all_wrong_groups=int((poscnt==0).sum()),unparsed_answers=node["unparsed"],tied_majority_groups=node["tied_majority_answer_groups"]))
            qdict={};groupstats={};pairdetail=dict(group=gi,positive_slot=ip.astype(np.int8),negative_slot=im.astype(np.int8));qfile=dict(questions=qs);boots={}
            for s in SEEDS:
                state={};X=standardized(pool,s);trainX=standardized(d+"_train",s)
                for arm in ARMS:
                    sc=file[f"r9/{arm}/{s}"];fs=file[f"full/{arm}/{s}"]
                    state[arm]=sc[gi,ip].astype(np.float64)-sc[gi,im].astype(np.float64)
                    best=expected_best(sc,g,y);pair=paired_stat(state[arm],gi,ng)
                    groupstats[arm,s,"Best"]=best;groupstats[arm,s,"mixed_R9_pair"]=pair
                    qdict[arm,s,"Best"]=by_question(best,ow,n);qdict[arm,s,"full_pair"]=full_pair(fs,fp,y);qdict[arm,s,"mixed_R9_pair"]=by_question(pair,ow,n)
                rp=toparams("R",pin(selected[d,s,"R"]["weights"]))
                saved={k:file[f"r9/{a}/{s}"] for k,a in [("T","R"),("Z","Z"),("D","D")]}
                actual,formula,err=explicit_margins(rp,X,trainX,g,bank,gi,ip,im,saved)
                check(np.array_equal(actual["T"],state["R"]),"T native strict scores")
                for v in ("T","Z","D"):
                    pairdetail[f"margin/{v}/{s}"]=actual[v]
                    if v=="T":pairdetail[f"direct_T/{s}"]=formula["T"]
                    groupstats[v,s,"mixed_R9_pair"]=paired_stat(actual[v],gi,ng)
                    qdict[v,s,"mixed_R9_pair"]=by_question(groupstats[v,s,"mixed_R9_pair"],ow,n)
                    algebra.append(dict(pool=pool,source=s,control=v,max_abs_margin_error=err["max_abs"][v],strict_sign_discrepancies=err["strict_sign_discrepancies"][v]))
                for comp in (*COMPS,*CONTROLS):
                    transitions(states,pool,s,comp,(state if comp in COMPS else actual)[comp],actual["T"],gi,ow,n,ng)
            for arm in (*ARMS,"T","Z","D"):
                for metric in (METRICS if arm in ARMS else ("mixed_R9_pair",)):
                    vectors=[qdict[arm,s,metric] for s in SEEDS];check(all(np.array_equal(np.isfinite(vectors[0]),np.isfinite(v)) for v in vectors),"paired seed masks")
                    qdict[arm,"mean",metric]=np.mean(vectors,axis=0)
            choice=file["choice"];qdict["Majority","fixed","Best"]=by_question(y[choice].astype(float),ow,n)
            w=get_weights(n,POOLSEEDS[pool]);boots["multiplicities"]=w;w64=w.astype(np.float64)
            for (arm,s,metric),q in qdict.items():
                pt,dd=summary(q,w64);name=f"{arm}/{s}/{metric}";qfile[name]=q;boots[name]=dd
                absolute.append(dict(pool=pool,arm=arm,source=s,metric=metric,valid_questions=int(np.isfinite(q).sum()),unit="percent",**nominal(pt,dd)))
            for comp in (*COMPS,*CONTROLS):
                reference="R" if comp in COMPS else "T";family=9 if comp in COMPS else 6
                for s in SRC:
                    for metric in (METRICS if comp in COMPS else ("mixed_R9_pair",)):
                        q=qdict[reference,s,metric]-qdict[comp,s,metric];pt,dd=summary(q,w64);key=f"delta/{reference}-{comp}/{s}/{metric}"
                        qfile[key]=q;boots[key]=dd;tag=dict(pool=pool,contrast=reference+"-"+comp,source=s,metric=metric)
                        row=dict(**tag,valid_questions=int(np.isfinite(q).sum()),unit="pp",**nominal(pt,dd))
                        if s=="mean" and ((family==9 and metric=="Best") or family==6):
                            l,h=100*np.quantile(dd,[.025/family,1-.025/family]);row.update(sim_lo=l,sim_hi=h,family_size=family,**flags(l,h))
                            (primary if family==9 else mech).append(row)
                        contrast.append(row);qdistr.append(distribution(tag,q))
            for typ,val,mask in strata(ks,poscnt,dup):
                if not mask.any():continue
                for comp in (*COMPS,*CONTROLS):
                    reference="R" if comp in COMPS else "T"
                    for metric in (("Best","mixed_R9_pair") if comp in COMPS else ("mixed_R9_pair",)):
                        vv=[]
                        for s in SEEDS:
                            x=groupstats[reference,s,metric]-groupstats[comp,s,metric]
                            q=by_question(np.where(mask,x,np.nan),ow,n);vv.append(q)
                        for s,q in zip(SRC,vv+[np.mean(vv,axis=0)]):
                            good=np.isfinite(q)
                            strat.append(dict(pool=pool,stratum=typ,value=val,source=s,contrast=reference+"-"+comp,metric=metric,
                                  groups=int(mask.sum()),mixed_groups=int((mask&mixed).sum()),valid_questions=int(good.sum()),estimate_pp=float(100*q[good].mean()) if good.any() else ""))
            out={}
            for folder,contents in [("MARGINS",pairdetail),("QUESTION_RESULTS",qfile),("BOOTSTRAP",boots)]:
                out[folder]=ref(arrays(folder+"/"+pool+".npz",contents,compressed=True))
            outputs.append(dict(pool=pool,**out));del w,w64,boots,qfile,pairdetail,qdict,groupstats
            print("STATS_POOL",pool,ng,len(gi),flush=True)
    agg=collections_states(states)
    states+=agg
    check((len(absolute),len(contrast),len(primary),len(mech))==(183,132,9,6),"all methods, all contrasts")
    for name,data in [("ABSOLUTE_METRICS",absolute),("CONTRASTS",contrast),("PRIMARY_SIM9",primary),("MECH_SIM6",mech),
         ("THREE_STATE_TRANSITIONS",states),("STRATA",strat),("QUESTION_DISTRIBUTIONS",qdistr),("MARGIN_IDENTITIES",algebra),("COVERAGE",coverage)]:table(name+".csv",data)
    save("STATISTICS_SEAL.json",dict(status="G2_STATS_SEALED",target=ref(HERE/"TARGET_SEAL.json"),pools=outputs,
           tables={n:ref(HERE/(n+".csv")) for n in ("ABSOLUTE_METRICS","CONTRASTS","PRIMARY_SIM9","MECH_SIM6","THREE_STATE_TRANSITIONS","STRATA","QUESTION_DISTRIBUTIONS","MARGIN_IDENTITIES","COVERAGE")}))
def collections_states(rows):
    groups={}
    for r in rows:groups.setdefault(tuple(r[k] for k in ("pool","comparator","comparator_state","R_true_state")),[]).append(r)
    out=[]
    for es in groups.values():
        check(len(es)==3,"three source states");out.append(dict(es[0],source="mean",**{k:float(np.mean([v[k] for v in es])) for k in ("pair_count","micro_pct","question_macro_pct")}))
    return out
if __name__=="__main__":main()
