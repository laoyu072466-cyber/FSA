"""G0 small-case identities, exact TRAIN objectives and gradient costs. No optimizer."""
import collections, math, resource, time
from shared import *
import torch
from torch.nn import functional as F

D=64
U,V=np.triu_indices(D)
S=np.zeros((D,D),np.int64);S[U,V]=np.arange(len(U));S[V,U]=S[U,V]
MUL=torch.tensor(np.where(np.eye(D,dtype=bool),1.,1/math.sqrt(2)),dtype=torch.float64)
IDX=torch.from_numpy(S)
def symmetric(t):return t[IDX]*MUL
def theta(arm,d,s,initref):
    if arm in ("R","Q"):return [torch.zeros(ARMS[arm],dtype=torch.float64,requires_grad=True)]
    if arm=="MS":
        with np.load(pin(initref["frozen"]),allow_pickle=False) as f:params=[torch.tensor(f[k],requires_grad=True) for k in RHO]
        check(all(ah(v.detach().numpy())==initref["tensor_sha256"][k] for k,v in zip(RHO,params)),"original common MS initialization")
        return params
    torch.manual_seed(s);a=torch.nn.Linear(128,48);b=torch.nn.Linear(48,1)
    return [a.weight,a.bias,b.weight,b.bias]
def maps(arm,params):
    if arm not in ("R","Q"):return None
    p=params[0];return p[:64],symmetric(p[64:2144]),symmetric(p[2144:]) if arm=="R" else None
def evaluate(arm,params,z,keep):
    z=z*keep.unsqueeze(-1);n=keep.sum(1).clamp_min(1).to(z.dtype);total=z.sum(1)
    if arm in ("Q","R"):
        w,c,a=maps(arm,params);v=z@w+((z@c)*z).sum(-1)
        if a is not None:
            context=(total[:,None,:]-z)/(n-1).clamp_min(1)[:,None,None]
            v=v+((z@a)*context).sum(-1)*(n>1)[:,None]
        return v
    if arm=="SetMLP":
        pooled=total/n[:,None];z=torch.cat([z,pooled[:,None,:].expand(-1,z.shape[1],-1)],dim=2)
    w,b,v,c=params
    return F.linear(F.relu(F.linear(z,w,b)),v,c).squeeze(-1)
def direct(arm,params,z):
    if arm in ("Q","R"):
        w,c,a=maps(arm,params);result=[]
        for i,x in enumerate(z):
            val=x@w+x@c@x
            if a is not None and len(z)>1:
                ctx=torch.stack([z[j] for j in range(len(z)) if i!=j]).mean(0)
                val=val+x@a@ctx
            result.append(val)
        return torch.stack(result)
    w,b,v,c=params;result=[]
    for x in z:
        row=torch.cat((x,z.mean(0))) if arm=="SetMLP" else x
        result.append((v@torch.relu(w@row+b)+c)[0])
    return torch.stack(result)

def tests(label,x,init,d,s,outrows):
    rng=np.random.default_rng(51017)
    pp=torch.tensor(rng.normal(0,.013,ARMS["R"]),dtype=torch.float64,requires_grad=True)
    w,c,a=maps("R",[pp]);record={}
    def close(tag,left,right,fp32=False):
        l=left.detach().numpy();r=right.detach().numpy();at=2e-5 if fp32 else 1e-10;rt=2e-5 if fp32 else 1e-10
        check(np.isfinite(l).all() and np.isfinite(r).all() and np.all(np.abs(l-r)<=at+rt*np.maximum(np.abs(l),np.abs(r))),"unit "+label+tag)
        record[tag]=max(record.get(tag,0.),float(np.max(abs(l-r),initial=0.)))
    close("symmetric_A",a,a.T);close("symmetric_C",c,c.T)
    close("frobenius_isometry",(a*a).sum()+(c*c).sum(),pp[64:].square().sum())
    for k in (1,2,3,5,8,16):
        zz=torch.tensor(x[:k],dtype=torch.float64);keep=torch.ones((1,k),dtype=torch.bool)
        z=zz[None];scores=evaluate("R",[pp],z,keep)[0];q=evaluate("Q",[pp[:2144]],z,keep)[0]
        close("direct_R",scores,direct("R",[pp],zz));close("A0_Q",evaluate("R",[torch.cat((pp[:2144],torch.zeros_like(pp[2144:])))],z,keep)[0],q)
        perm=torch.tensor(rng.permutation(k));close("perm_R",evaluate("R",[pp],z[:,perm],keep)[0],scores[perm])
        if k==1:close("K1",scores,q)
        if k>1:
            aij=zz[0]-zz[1];others=zz[2:].sum(0)
            close("pair_decomposition",scores[0]-scores[1],q[0]-q[1]+aij@a@others/(k-1))
            if k==2:close("K2_margin",scores[0]-scores[1],q[0]-q[1])
        if k==5:
            pairloss=F.softplus(-(scores[0]-scores[1]))+.5e-4*pp.square().sum()
            pa=torch.autograd.grad(pairloss,pp)[0]
            # Rebuild the independent expression to avoid sharing a consumed graph.
            alt=pp.detach().clone().requires_grad_(True);aw,ac,aa=maps("R",[alt])
            margin=zz[0]@aw+zz[0]@ac@zz[0]-zz[1]@aw-zz[1]@ac@zz[1]+(zz[0]-zz[1])@aa@zz[2:].sum(0)/(k-1)
            pg=torch.autograd.grad(F.softplus(-margin)+.5e-4*alt.square().sum(),alt)[0]
            close("pair_gradient",pa,pg)
        for arm in ("MS","SetMLP"):
            mt=theta(arm,d,s,init)
            with torch.no_grad():
                bz=z.float();rr=evaluate(arm,mt,bz,keep)[0]
                close("direct_"+arm,rr,direct(arm,mt,zz.float()),True)
                close("perm_"+arm,evaluate(arm,mt,bz[:,perm],keep)[0],rr[perm],True)
                pad=F.pad(bz,(0,0,0,3),value=23.7);km=F.pad(keep,(0,3),value=False)
                close("mask_"+arm,evaluate(arm,mt,pad,km)[0,:k],rr,True)
    for k,v in record.items():outrows.append(dict(source=label,domain=d,seed=s,check=k,max_abs_error=v,status="PASS"))

def ordered_groups(path,y):
    m=read_cols(path,["members","owner","questions"])
    g=m["members"];ow=m["owner"];n=len(m["questions"]);mask=g>=0
    label=y[np.maximum(g,0)].astype(bool);pair=(mask&label)[:,:,None]&(mask&~label)[:,None,:]
    nv=pair.sum((1,2));mixed=nv>0;gm=np.bincount(ow[mixed],minlength=n);active=np.flatnonzero(gm>0)
    used=np.flatnonzero(mixed)
    weight=1./(len(active)*gm[ow[used]]*nv[used]);wp=pair[used].astype(np.float64)*weight[:,None,None]
    check(abs(wp.sum()-1)<1e-12 and np.allclose(np.bincount(ow[used],weights=wp.sum((1,2)),minlength=n)[active],1/len(active)),"nested weights")
    rg=tuple(np.flatnonzero(np.isin(ow[used],active[i:i+32])) for i in range(0,len(active),32))
    return dict(g=torch.tensor(np.maximum(g[used],0),dtype=torch.int64),keep=torch.from_numpy(mask[used]),wp=torch.from_numpy(wp),batches=rg, 
        coverage=dict(all_questions=n,active_questions=len(active),all_groups=len(g),mixed_groups=len(used),unmixed_groups=len(g)-len(used),
              pair_occurrences=int(nv.sum()),distinct_ordered_candidate_pairs=len({(int(g[h,i]),int(g[h,j])) for h,i,j in np.argwhere(pair)}),
              active_question_batches=len(rg),mixed_group_count_per_question=dict(collections.Counter(map(int,gm))),K_all=dict(collections.Counter(map(int,mask.sum(1)))),
              K_mixed=dict(collections.Counter(map(int,mask[mixed].sum(1))))))

def run_objective(arm,param,X,group):
    for p in param:p.grad=None
    start=time.perf_counter();total=0.;xx=torch.from_numpy(X if arm in ("Q","R") else X.astype(np.float32))
    for ii in group["batches"]:
        z=xx[group["g"][ii]];keep=group["keep"][ii]
        sc=evaluate(arm,param,z,keep);weight=group["wp"][ii].to(sc.dtype)
        value=(F.softplus(-(sc[:,:,None]-sc[:,None,:]))*weight).sum();value.backward();total+=float(value.detach())
    reg=0.
    if arm in ("Q","R"):
        ridge=.5e-4*param[0].square().sum();ridge.backward();reg=float(ridge.detach())
    grads=torch.cat([p.grad.flatten().double() for p in param])
    check(torch.isfinite(grads).all() and float(grads.abs().max())>0 and np.isfinite(total),"finite complete objective and gradient")
    return dict(data_loss=total,explicit_regularization=reg,objective=total+reg,gradient_inf=float(grads.abs().max()),gradient_l2=float(grads.norm()),wall_s=time.perf_counter()-start)

def proxy(x,group,d,s,init):
    # Real TRAIN features only, zero label use; no target or DEV scoring.
    rows=min(1024,len(group["g"]));g=group["g"][:rows];keep=group["keep"][:rows];x=torch.from_numpy(x);z=x[g];sizes=keep.sum(1)
    proxy={}
    for arm in ARMS:
        p=theta(arm,d,s,init)
        if arm in ("R","Q"):
            rng=np.random.default_rng(5119);p=[torch.tensor(rng.normal(0,.01,ARMS[arm]),dtype=torch.float64)]
        yy=z if arm in ("R","Q") else z.float()
        with torch.no_grad():
            tic=time.perf_counter()
            for i in range(0,len(z),96):evaluate(arm,p,yy[i:i+96],keep[i:i+96])
            proxy[arm]=(time.perf_counter()-tic)/rows
    with torch.no_grad():
        p=torch.tensor(np.random.default_rng(5119).normal(0,.01,4224),dtype=torch.float64)
        w,c,a=maps("R",[p]);tic=time.perf_counter()
        for i in range(0,len(z),96):
            v=z[i:i+96];ok=keep[i:i+96];q=evaluate("Q",[p[:2144]],v,ok);t=evaluate("R",[p],v,ok)
            donor=z[(np.arange(i,min(i+96,len(z)))+31)%len(z),:6].sum(1)
            dd=q+((v@a)*donor[:,None]).sum(2)/(sizes[i:i+96]-1).clamp_min(1)[:,None]
            for vv in (q,t,dd):(vv[:,:,None]-vv[:,None,:]).sign()
        proxy["mechanism"]=(time.perf_counter()-tic)/rows
    return dict(domain=d,seed=s,train_proxy_groups=rows,seconds_per_group=proxy)

def main():
    from datetime import datetime
    cfg=locked();setup_torch();seal=load(ROOT/"MEMBERSHIP_SEAL.json");groups=load(pin(seal["group"]))["records"];pin(seal["donor"])
    assets,sums=parent_sources();fdr=load(FDR/"F0_GATE.json")
    historical={(d["domain"],d["seed"]):d for d in load(FDR/"FITS_SEAL.json")["runs"] if d["operator"]=="MS"}
    scale=[];unit=[];measure=[];cov={};pr=[];source_inits=[]
    for d in ("gsm8k","math"):
        sp=d+"_train"
        # Supervision is opened only after group and donor membership have been sealed.
        with np.load(assets["splits"][sp]["frozen_binding"]["path"],allow_pickle=False) as f:y=f["labels"]
        gg=ordered_groups(pin(groups[sp]["group"]),y);cov[d]=gg["coverage"]
        for s in SEEDS:
            raw=raw_features(sums[sp]["path"],s);mean=raw.mean(0);std=raw.std(0);den=np.where(std<1e-6,1.,std)
            ini=fdr["common_init"][f"{d}/{s}"];ms=historical[d,s];pi=assets["fronts"][f"{d}/{s}"]
            for state in ("INIT","LEARNED"):
                for name in ("checkpoint","frozen"):pin(pi[state][name])
            check(ini["origin"]["checkpoint"]["sha256"]==pi["INIT"]["checkpoint"]["sha256"] and ini["front"]["checkpoint"]["sha256"]==pi["LEARNED"]["checkpoint"]["sha256"],"Task25 frontend identity")
            source_inits.append(dict(domain=d,seed=s,ms_rho_sha=ini["frozen"]["sha256"],epoch_0_checkpoint=pi["INIT"]["checkpoint"],learned_front_checkpoint=pi["LEARNED"]["checkpoint"]))
            with np.load(pin(ms["norm"]),allow_pickle=False) as fn:
                check(np.array_equal(fn["mean"],mean) and np.array_equal(fn["population_std"],std) and np.array_equal(fn["denominator"],den),"TRAIN scaling vs FDR")
            array(f"NORMS/{d}_{s}.npz",mean=mean,population_std=std,denominator=den,flagged=std<1e-6)
            for split,domain in SPLITS.items():
                if domain!=d:continue
                v=raw if split==sp else raw_features(sums[split]["path"],s);z=(v-mean)/den;z32=z.astype(np.float32)
                with np.load(ms["norm"]["path"],allow_pickle=False) as orig:
                    ev=((v-orig["mean"])/orig["denominator"]).astype(np.float32)
                check(np.isfinite(z32).all() and np.array_equal(z32.view(np.uint32),ev.view(np.uint32)),"z32 all splits")
                diff=np.abs(z-z32.astype(np.float64))
                scale.append(dict(split=split,domain=d,seed=s,rows=len(v),cols=v.shape[1],nonfinite=0,raw_min=float(v.min()),raw_max=float(v.max()),mu_zeros=int((v[:,:32]==0).sum()),S_zeros=int((v[:,32:]==0).sum()),train_std_below_floor=int((std<1e-6).sum()),
                  fp32_abs_median=float(np.median(diff)),fp32_abs_p99=float(np.quantile(diff,.99)),fp32_abs_max=float(diff.max()),FDR_common_z32_bitwise=True))
            X=(raw-mean)/den
            with np.load(groups[sp]["group"]["path"],allow_pickle=False) as frozen:
                ids=frozen["candidate_question"];idxs=frozen["candidate_index"];qns=frozen["questions"];members=frozen["members"];owners=frozen["owner"]
                count=collections.Counter(map(str,ids));which=next(j for j,qid in enumerate(qns) if count[str(qid)]>=16)
                chosen=members[np.flatnonzero(owners==which)[0]].tolist();chosen=[i for i in chosen if i>=0]
                which_rows=sorted(np.flatnonzero(ids==qns[which]),key=lambda i:int(idxs[i]))
                ordered=chosen+[i for i in which_rows if i not in chosen]
                check(len(ordered)>=16,"real same-question test")
                tests("real_TRAIN_q"+str(qns[which]),X[ordered[:16]],ini,d,s,unit)
            if d=="gsm8k" and s==42:tests("synthetic",np.random.default_rng(51017).normal(size=(16,64)),ini,d,s,unit)
            for arm,expected in ARMS.items():
                p=theta(arm,d,s,ini);check(sum(a.numel() for a in p)==expected,"parameter count "+arm)
                digest0=[ah(a.detach().numpy()) for a in p];rec=run_objective(arm,p,X,gg)
                check(digest0==[ah(a.detach().numpy()) for a in p],"no parameter changes")
                if arm in ("R","Q"):check(abs(rec["data_loss"]-math.log(2))<1e-12 and rec["explicit_regularization"]==0,"zero convex head")
                measure.append(dict(domain=d,seed=s,arm=arm,params=expected,dtype=str(p[0].dtype),active_questions=cov[d]["active_questions"],
                    mixed_groups=cov[d]["mixed_groups"],pairs=cov[d]["pair_occurrences"],optimizer_steps=0,weight_identity="|".join(digest0),**rec))
            pr.append(proxy(X,gg,d,s,ini));print("G0_NO_UPDATE",d,s,flush=True)
    table("NORMALIZATION_PRECISION.csv",scale);table("ALGEBRA_TESTS.csv",unit);table("FULL_TRAIN_OBJECTIVE.csv",measure)
    save("TRAIN_COVERAGE.json",cov);save("FROZEN_FRONTS.json",source_inits)
    times={};from time import perf_counter
    for pool,(n,_) in [(k,COUNTS[k]) for k in POOLS]:
        # Synthetic bounded array to time paired question multiplicities only.
        rng=np.random.default_rng(991);v=np.linspace(-1.,1.,n*48).reshape(n,48)
        tic=perf_counter();b=rng.integers(0,n,(384,n))+n*np.arange(384)[:,None]
        w=np.bincount(b.ravel(),minlength=384*n).reshape(384,n);w@v
        times[pool]=(perf_counter()-tic)*10000/384
    save("COST_PROXIES.json",dict(train_only_forward=pr,synthetic_bootstrap_10000_by_pool=times,unit="seconds",official_test_scores=0))
if __name__=="__main__":main()
