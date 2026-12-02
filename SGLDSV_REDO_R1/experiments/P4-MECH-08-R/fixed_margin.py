"""Exact coordinate and fixed ReLU-margin accounting on archived features."""
from __future__ import annotations

import itertools
import time

import numpy as np

from read_only import (ROOT, CFG, NUM, RHO, OPS, SEEDS, POOLS, Archive, check, ref, read, np_binding, load_stats,
                       qualified, lme, scaled_check, arrays, table, save, telemetry)


FACTOR_NAMES=("p","a","res","boundary","numeric")
PERMUTATIONS=tuple(itertools.permutations(range(3)))


def get_tail(archive,record,torch):
    check(record["params"]==6325,"single-statistic P08 rho schema")
    with np.load(archive.pin(record["norm"]),allow_pickle=False) as z:
        norm=dict(z)
    m,d,sd,flag=(norm[k] for k in ("mean","denominator","population_std","flagged"))
    check(all(np.isfinite(x).all() and x.shape==(32,) and x.dtype.str=="<f8" for x in (m,d,sd)) and
          np.array_equal(flag,sd<archive.protocol["fit"]["scale_floor"]) and
          np.array_equal(d,np.where(flag,1.,sd)) and (d>0).all(),"original TRAIN scale floor/normalizer")
    w=torch.load(archive.pin(record["weights"]),weights_only=True,map_location="cpu")
    check(set(w)==set(RHO) and all(tuple(w[k].shape)==s and w[k].dtype==torch.float32 and
          torch.isfinite(w[k]).all() for k,s in zip(RHO,((186,32),(186,),(1,186),(1,)),strict=True)),"archived 32→186→1 ReLU")
    return norm,w


def tail_arrays(x,norm,w,torch,reference):
    f=torch.nn.functional
    z=np.ascontiguousarray((x-norm["mean"])/norm["denominator"],dtype=np.float32)
    with torch.inference_mode():
        a=torch.from_numpy(z)
        observed=f.linear(f.relu(f.linear(a,w[RHO[0]],w[RHO[1]])),w[RHO[2]],w[RHO[3]]).numpy().ravel()
    check(np.isfinite(reference).all() and reference.dtype.str=="<f4" and observed.shape==reference.shape and
          np.array_equal(observed.view(np.uint32),reference.view(np.uint32)),"bit-identical archived FP32 score replay")
    W,b,t,c=(w[k].detach().numpy().astype(np.float64) for k in RHO)
    z64=z.astype(np.float64)
    u=z64@W.T+b
    ideal=np.maximum(u,0)@t.ravel()+float(c[0])
    return z64,u,W,t.ravel(),ideal,observed


def occupancy(um,up):
    result=((um>=0)&(up>=0)&((um>0)|(up>0))).astype(np.float64)
    inc=(um<0)&(up>0)
    dec=(up<0)&(um>0)
    np.divide(up,up-um,out=result,where=inc)
    np.divide(um,um-up,out=result,where=dec)
    check((result>=0).all() and (result<=1).all(),"ReLU segment occupancy in [0,1]")
    return result


def factor_values(v,q,op,i,j):
    p,a=v["p"],v["a"]
    offset=v[op][i]-v[op][j]
    valid=q["positive"][i]&q["positive"][j]
    dp,da=p[i]-p[j],a[i]-a[j]
    if op=="M":
        pv=(a[i]+a[j])*0.5*dp
        av=(p[i]+p[j])*0.5*da
        res=np.zeros_like(pv)
        known=p[i]*a[i]-p[j]*a[j]
    else:
        extra=q["k"] if op=="S" else q["j_feasible"]
        plus=(p[i],a[i],extra[i])
        minus=(p[j],a[j],extra[j])
        mixed=[]
        for mask in range(8):
            px,ax,rx=((plus[d] if mask & (1<<d) else minus[d]) for d in range(3))
            mixed.append(ax*np.sqrt(px*(1-px+rx)) if op=="S" else lme(px,ax+rx))
        sums=[np.zeros_like(offset) for d in range(3)]
        for path in PERMUTATIONS:
            mask=0
            for d in path:
                nxt=mask | (1<<d)
                sums[d]+=mixed[nxt]-mixed[mask]
                mask=nxt
        pv,av,res=(x/6. for x in sums)
        known=mixed[-1]-mixed[0]
    err=scaled_check((pv+av+res)[valid],known[valid],op+" coordinate permutation sums")
    return np.stack([np.where(valid,x,0.) for x in (pv,av,res)]+[np.where(valid,0.,offset)],axis=-1),offset,err


def margin(v,q,op,pairs,tensors,norm,reference):
    i,j,g=pairs.T
    z,u,W,t,ideal,_=tensors
    corr,offset,error=factor_values(v,q,op,i,j)
    dz=z[i]-z[j]
    h=(occupancy(u[j],u[i])*t)@W
    path=np.sum(h*dz,axis=1)
    true_ideal=ideal[i]-ideal[j]
    integ=scaled_check(path,true_ideal,"ReLU line integral",NUM["integral_atol"],NUM["integral_rtol"])
    original=reference[i].astype(np.float64)-reference[j].astype(np.float64)
    d=norm["denominator"]
    parts=np.sum((corr/d[None,:,None])*h[:,:,None],axis=1)
    subtotal=parts.sum(axis=1)
    stored_diff=offset/d
    round_summary=np.sum(h*((offset-corr.sum(axis=2))/d),axis=1)
    round_input=np.sum(h*(dz-stored_diff),axis=1)
    round_integration=true_ideal-path
    round_output=original-true_ideal
    numeric=original-subtotal
    explain=round_summary+round_input+round_integration+round_output
    err=scaled_check(numeric,explain,"independent numeric closure",NUM["integral_atol"],NUM["integral_rtol"])
    tol=NUM["archive_round_atol"]+NUM["archive_round_rtol"]*(abs(reference[i].astype(float))+abs(reference[j].astype(float)))
    check((abs(numeric)<=tol).all(),"margin numeric outside locked P08 envelope")
    total=subtotal+numeric
    final=scaled_check(total,original,"archived margin accounting",NUM["integral_atol"],NUM["integral_rtol"])
    check(np.array_equal(np.sign(total),np.sign(original)),"strict three-state accounting, no tie coercion")
    cancellation=np.count_nonzero(np.sign(subtotal)!=np.sign(original))
    calc=dict(D_p=parts[:,0],D_a=parts[:,1],D_res=parts[:,2],D_boundary=parts[:,3],D_numeric=numeric,
              round_summary=round_summary,round_input=round_input,round_integration=round_integration,round_output=round_output,
              stored_delta=original,ideal_delta=true_ideal,factor_subtotal=subtotal,reconstructed_delta=total,
              reconstruction_error=total-original,boundary_channels=((~q["positive"][i])|(~q["positive"][j])).sum(1).astype(np.uint8))
    stats=dict(summary_permutation_error=error,integral_error=integ,numeric_closure_error=err,
               score_reconstruction_abs_error=final,archive_numeric_max_abs=float(abs(numeric).max(initial=0)),
               subtotal_three_state_changes=int(cancellation),exact_archive_ties=int((original==0).sum()),
               reconstructed_three_state_changes=0,integral_three_state_changes=int((np.sign(true_ideal)!=np.sign(original)).sum()))
    for value,name in ((numeric,"archive_numeric_max_relative_on_nonzero"),(total-original,"reconstruction_max_relative_on_nonzero")):
        use=original!=0
        stats[name]=float((abs(value[use])/abs(original[use])).max(initial=0))
    return calc,stats


def summarize_margin(pool,op,seed,q,pair_ids,pack):
    group=pair_ids[:,2]
    n=len(q)
    counts=np.bincount(group,minlength=n)
    active=counts>0
    original=pack["stored_delta"]
    total_ties=np.bincount(group,weights=original==0,minlength=n).astype(int)

    def qmean(v,n0=counts):
        total=np.bincount(group,weights=v,minlength=n)
        return np.divide(total,n0,out=np.zeros(n),where=n0>0)

    total_abs=qmean(abs(original))
    total_mean=qmean(original)
    total_rms=np.sqrt(qmean(original*original))
    aggregate={}
    by_question=[dict(pool=pool,operator=op,seed=seed,problem_id=str(x),pairs=int(counts[j]),
                      archive_ties=int(total_ties[j]),archive_signed_mean=float(total_mean[j]),
                      archive_mean_abs=float(total_abs[j]),archive_rms=float(total_rms[j]))
                 for j,x in enumerate(q) if active[j]]
    absmat=[]
    for k in FACTOR_NAMES:
        v=pack[f"D_{k}"]
        valid=(v!=0)&(original!=0)
        concord=valid & (np.sign(v)==np.sign(original))
        cond=np.bincount(group,weights=valid,minlength=n).astype(int)
        equal=np.bincount(group,weights=(v==0),minlength=n).astype(int)
        cw=qmean(concord,cond)
        av,bv,cv=qmean(v),qmean(abs(v)),qmean(v*v)
        absmat.append(bv)
        aggregate[k]=dict(signed_mean=float(av[active].mean()),mean_abs=float(bv[active].mean()),
                          rms=float(np.sqrt(cv[active].mean())),same_direction=float(cw[cond>0].mean()) if cond.any() else None,
                          direction_pairs=int(cond.sum()),direction_questions=int((cond>0).sum()),factor_zero_pairs=int(equal.sum()))
        for row,j in zip(by_question,np.flatnonzero(active),strict=True):
            row.update({f"{k}_signed_mean":av[j],f"{k}_mean_abs":bv[j],f"{k}_rms":np.sqrt(cv[j]),
                        f"{k}_direction_pairs":int(cond[j]),f"{k}_same_direction":cw[j] if cond[j] else "",
                        f"{k}_zero_pairs":int(equal[j])})
    denom=np.sum(absmat,axis=0)
    avail=active&(denom>0)
    cancel=np.divide(total_abs,denom,out=np.ones_like(total_abs),where=avail)
    for row,j in zip(by_question,np.flatnonzero(active),strict=True):
        row["abs_sum_denominator"]=float(denom[j])
        row["cancellation_ratio"]=float(1.-cancel[j]) if avail[j] else ""
    norm=float(denom[active].mean())
    net=float(total_abs[active].mean())
    data=dict(pool=pool,operator=op,seed=seed,pairs=len(group),questions=int(active.sum()),archive_ties=int(total_ties.sum()),
              zero_denominator_questions=int((active&(denom==0)).sum()),mean_abs_denominator=norm,mean_abs_archive=net,
              cancellation_ratio=1.-net/norm if norm else "",boundary_pairs=int((pack["boundary_channels"]>0).sum()))
    result=[dict(**data,factor=k,absolute_share=aggregate[k]["mean_abs"]/norm if norm else "",**aggregate[k]) for k in FACTOR_NAMES]
    return by_question,result


def run_pool(pool,torch):
    start=time.monotonic()
    check(read(ROOT/"R1_SEAL.json")["status"]=="VERIFIED","R1 before R2")
    archive=Archive()
    proof=archive.splits[pool]
    path=archive.summary(pool)
    qdata,by_q,result,checks={},[],[],[]
    with np.load(path,allow_pickle=False) as file,np.load(archive.score_file("K1",pool),allow_pickle=False) as scorefile:
        b=np_binding(file)
        for k in b:
            check(np.array_equal(b[k],scorefile[k]),"summary and archived score binding "+k)
        qdata.update(b)
        q=b["questions"]
        pairs=b["pairs"]
        expect=CFG["target_counts"][pool]
        check([len(q),len(b["labels"]),len(pairs)]==expect,"all original target coverage")
        for seed in SEEDS:
            v=load_stats(file,"LEARNED",seed)
            qtips,_=qualified(v,np.diff(b["offsets"]))
            for op in OPS:
                key=f"{op}/{seed}"
                record=archive.fit(proof["domain"],"LEARNED",seed,op)
                norm,w=get_tail(archive,record,torch)
                raw=scorefile[f"LEARNED/{op}/{seed}"]
                ts=tail_arrays(v[op],norm,w,torch,raw)
                endpoint=scaled_check(ts[-2],raw.astype(float),"F64 endpoint vs native FP32",
                                      NUM["archive_round_atol"],NUM["archive_round_rtol"])
                storage={}
                report={}
                for a in range(0,len(pairs),CFG["budget"]["pair_chunk"]):
                    z=min(a+CFG["budget"]["pair_chunk"],len(pairs))
                    ans,diag=margin(v,qtips,op,pairs[a:z],ts,norm,raw)
                    for k,x in ans.items():
                        if k not in storage:
                            storage[k]=np.empty(len(pairs),dtype=x.dtype)
                        storage[k][a:z]=x
                    for k,x in diag.items():
                        report[k]=report.get(k,0)+x if k.endswith(("changes","ties")) else max(report.get(k,0),x)
                checks.append(dict(stage="R2_POOL",split=pool,operator=op,state="LEARNED",seed=seed,
                                   questions=len(q),pairs=len(pairs),candidates=len(raw),bitwise_score_replay=True,
                                   endpoint_fp64_archive_max_abs=endpoint,**report))
                qdata[f"{key}/archive_score"]=raw
                qdata.update({f"{key}/{k}":x for k,x in storage.items()})
                qrows,rs=summarize_margin(pool,op,seed,q,pairs,storage)
                by_q.extend(qrows)
                result.extend(rs)
    h=arrays(f"PAIR_MARGINS/{pool}.npz",qdata)
    t=table(f"parts/{pool}_margin_questions.csv",by_q)
    s=table(f"parts/{pool}_margin_summary.csv",result)
    k=table(f"parts/{pool}_margin_checks.csv",checks)
    save(f"parts/{pool}_R2.json",dict(pool=pool,status="VERIFIED",pair_payload=ref(h),by_question=ref(t),
                                     summary=ref(s),checks=ref(k),question_rows=len(by_q),source_hashes=archive.used,
                                     **telemetry(start)))
    print("R2_POOL_VERIFIED",pool,len(by_q),flush=True)
