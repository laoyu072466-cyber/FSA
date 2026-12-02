"""All-channel, original-question-weighted R1 distribution constraints."""
from __future__ import annotations

import hashlib
import time

import numpy as np

from read_only import (ROOT, CFG, NUM, STATES, SEEDS, OPS, POOLS, Archive, check, ref, read, arrays, table,
                       save, csv_rows, np_binding, pair_lists, load_stats, qualified, scaled_check,
                       weighted_mean_q, telemetry)


MEASURES=tuple(CFG["r1"]["measures"])
CONDITIONAL={"log_a","log_p","log_M","a","v_plus","ell_plus","k","CV","j"}
ENDPOINT_MEANS={"var_end_mean":"var_excess","lme_end_mean":"lme_excess"}


def inverse_ecdf(x,q,count):
    order=np.argsort(x,kind="stable")
    weights=1./count[q[order]]
    mass=np.cumsum(weights)
    indexes=np.searchsorted(mass,mass[-1]*np.array([.25,.5,.75]),side="left")
    return x[order[indexes]]


def measure_values(values,derived):
    allx={**values,**{k:derived[k] for k in ("k","CV","j")}}
    for k in ("a","p","M"):
        allx["log_"+k]=np.log(values[k],out=np.zeros_like(values[k]),where=derived["positive"])
        check(np.isfinite(allx["log_"+k]).all(),"archived positive-channel F64 logs")
    return allx


def stats_for_measure(field,x,mask,pairs,nq,seed,state,split,group):
    i,j,q=pairs.T
    use_signed=group=="PN"
    endpoint=field in ENDPOINT_MEANS
    source=ENDPOINT_MEANS.get(field,field)
    nqshape=(nq,32)
    sa=np.zeros(nqshape)
    ss=np.zeros(nqshape)
    sd=np.zeros(nqshape) if use_signed else None
    rows=[]
    for c in range(32):
        if field in CONDITIONAL:
            use=mask[i,c]&mask[j,c]
            pi,ni,qi=i[use],j[use],q[use]
        else:
            pi,ni,qi=i,j,q
        a,b=x[source][pi,c],x[source][ni,c]
        diff=(a+b)*0.5 if endpoint else a-b
        absd=abs(diff)
        check(np.isfinite(diff).all() and np.isfinite(diff*diff).all(),"finite paired moment")
        count=np.bincount(qi,minlength=nq)
        active=count>0
        sa[:,c]=np.bincount(qi,weights=absd,minlength=nq)
        ss[:,c]=np.bincount(qi,weights=diff*diff,minlength=nq)
        s0=""
        if use_signed:
            sd[:,c]=np.bincount(qi,weights=diff,minlength=nq)
            if active.any():
                s0=float(np.mean(sd[active,c]/count[active]))
        mean_abs,rms,p25,median,p75,exact,approx=("","","","","","","")
        if active.any():
            mean_abs=float(np.mean(sa[active,c]/count[active]))
            rms=float(np.sqrt(np.mean(ss[active,c]/count[active])))
            p25,median,p75=(float(v) for v in inverse_ecdf(diff if use_signed or endpoint else absd,qi,count))
            if not endpoint:
                exact=weighted_mean_q((a==b).astype(float),qi,nq)
                t=NUM["stability_by_channel"]
                approx=weighted_mean_q((absd<=t["atol"]+t["rtol"]*np.maximum(abs(a),abs(b))).astype(float),qi,nq)
        rows.append(dict(split=split,state=state,seed=seed,group=group,metric=field,channel=c,
                         all_pairs=len(q),valid_pairs=len(qi),questions_total=nq,questions_available=int(active.sum()),
                         signed_q_mean=s0,q_mean_abs=mean_abs,q_rms=rms,q25=p25,q50=median,q75=p75,
                         q_exact_equal=exact,q_near_equal=approx,
                         quantile_of="endpoint mean" if endpoint else "signed PN delta" if use_signed else "absolute same-label delta"))
    stored={"sum_abs":sa,"sum_sq":ss}
    if use_signed:
        stored["sum_signed_or_endpoint_mean"]=sd
    return rows,stored


def per_group(x,deriv,v,pairs,nq,split,state,seed,group):
    i,j,q=pairs.T
    pos=deriv["positive"]
    active=pos[i]&pos[j]
    count0=np.bincount(q,minlength=nq)
    valid=np.zeros((nq,32),np.int64)
    np.add.at(valid,q,active)
    near=(v["a"]<=NUM["activation_near_zero"])&pos
    near_pairs=(near[i]|near[j])&active
    near_counts=np.zeros_like(valid)
    np.add.at(near_counts,q,near_pairs)
    both0=~pos[i]&~pos[j]
    one0=(pos[i]^pos[j])
    equal=(x["p"][i]==x["p"][j]).all(1)
    near_eq=(abs(x["p"][i]-x["p"][j])<=NUM["occupancy_vector_sensitivity_atol"]).all(1)
    log_err=scaled_check((x["log_M"][i]-x["log_M"][j])[active],
                         (x["log_a"][i]-x["log_a"][j]+x["log_p"][i]-x["log_p"][j])[active],"log-difference identity")
    check(count0.max(initial=0)<=np.iinfo(np.uint16).max,"lossless per-question count encoding")
    struct={"q_count_total":count0.astype(np.uint16),"q_count_both_positive":valid.astype(np.uint16),
            "q_count_both_positive_and_nearzero":near_counts.astype(np.uint16),
            "q_p_vector_exact_same":np.bincount(q,weights=equal,minlength=nq).astype(np.uint16),
            "q_p_vector_near_same":np.bincount(q,weights=near_eq,minlength=nq).astype(np.uint16)}
    coverage=dict(split=split,state=state,seed=seed,group=group,pairs=len(pairs),questions=nq,
                  questions_with_pairs=int((count0>0).sum()),channel_cells=len(pairs)*32,
                  both_positive_cells=int(active.sum()),one_p_zero_cells=int(one0.sum()),both_p_zero_cells=int(both0.sum()),
                  both_positive_near_zero_a_cells=int(near_pairs.sum()),pairs_with_any_both_positive=int(active.any(1).sum()),
                  questions_with_any_both_positive=int((valid>0).any(1).sum()),
                  exact_equal_p_vectors=int(equal.sum()),near_equal_p_vectors=int(near_eq.sum()),
                  q_exact_equal_p_vector=weighted_mean_q(equal.astype(float),q,nq),
                  q_near_equal_p_vector=weighted_mean_q(near_eq.astype(float),q,nq),max_log_delta_identity_error=log_err)
    check(coverage["both_positive_cells"]+coverage["one_p_zero_cells"]+coverage["both_p_zero_cells"]==coverage["channel_cells"],
          "conditional coverage partition")
    return coverage,struct,equal


def p_only_bound(pool,state,seed,pairs,nq,equal,raw,k2_rows):
    i,j,q=pairs.T
    ties=raw[i]==raw[j]
    win=raw[i]>raw[j]
    check(not np.any(equal&~ties),"identical p must produce archived P-only ties")
    v=weighted_mean_q(win.astype(float),q,nq)
    nonident=weighted_mean_q((~equal).astype(float),q,nq)
    record=next(x for x in k2_rows if x["pool"]==pool and x["arm"]=="LEARNED/P" and
                x["seed"]==str(seed) and x["metric"]=="strict Pair-Macro")
    scaled_check(np.array([v]),np.array([float(record["estimate"])/100]),"P08 p-only absolute score parity")
    check(v<=nonident+1e-15,"p-only necessary pair difference bound")
    return dict(split=pool,state=state,seed=seed,pairs=len(pairs),questions=nq,pair_macro=v,
                q_nonidentical_p_fraction=nonident,exact_equal_vectors=int(equal.sum()),
                exact_equal_without_score_tie=int((equal&~ties).sum()),p_score_ties=int(ties.sum()),
                fraction_margin=nonident-v)


def check_norm(archive,domain,state,seed,v,f):
    count=0
    for op in (*OPS,*(("P",) if state=="LEARNED" else ())):
        r=archive.fit(domain,state,seed,op)
        x=v["p"] if op=="P" else v[op]
        check(hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()==r["normalization_train_feature_sha256"],
              "per-arm exact TRAIN coordinates")
        with np.load(archive.pin(r["norm"]),allow_pickle=False) as z:
            check(np.array_equal(x.mean(0),z["mean"]) and np.array_equal(x.std(0),z["population_std"]),
                  "exact TRAIN candidate-equal mean and population std")
            check(np.array_equal(np.where(z["flagged"],1.,z["population_std"]),z["denominator"]),
                  "exact train normalization denominator")
        count+=1
    return count


def run_split(split):
    start=time.monotonic()
    check(read(ROOT/"R0_SEAL.json")["status"]=="VERIFIED","R0 before full R1")
    archive=Archive()
    spec=archive.splits[split]
    path=archive.summary(split)
    outrows=[]
    coverage=[]
    boundaries=[]
    bound=[]
    checked_norms=0
    p_only={}
    if split in POOLS:
        with np.load(archive.score_file("K2",split),allow_pickle=False) as fs:
            p_only={k:fs[k] for k in fs.files}
        k2_rows=csv_rows(archive.pin(ROOT.parent/"P4-MECH-08"/"K2_RESULTS.csv"))
    with np.load(path,allow_pickle=False) as f:
        b=np_binding(f)
        q,owner,groups=pair_lists(b)
        lengths=np.diff(b["offsets"])
        check((lengths>0).all() and len(lengths)==spec["candidates"] and int(lengths.sum())==spec["tokens"],
              "identified lengths and candidate coverage")
        if split.endswith("_train"):
            count=archive.provenance["pair_archives"][spec["domain"]]["counts"]["pairs"]
            check(len(groups["PN"])==count,"archived TRAIN complete positive-negative count")
        if split in POOLS:
            check([len(q),len(lengths),len(groups["PN"])]==CFG["target_counts"][split],"locked original target identities")
            for key in b:
                check(np.array_equal(b[key],p_only[key]),"p score candidate alignment "+key)
        qpack=dict(questions=q)
        for state in STATES:
            for seed in SEEDS:
                v=load_stats(f,state,seed)
                derived,diag=qualified(v,lengths)
                boundaries.append(dict(split=split,state=state,seed=seed,candidates=len(lengths),questions=len(q),**diag))
                if split.endswith("_train"):
                    checked_norms+=check_norm(archive,spec["domain"],state,seed,v,f)
                x=measure_values(v,derived)
                for group in CFG["r1"]["pairs"]:
                    pairs=groups[group]
                    row,items,equal=per_group(x,derived,v,pairs,len(q),split,state,seed,group)
                    coverage.append(row)
                    prefix=f"{state}/{seed}/{group}"
                    qpack.update({prefix+"/"+k:y for k,y in items.items()})
                    for name in MEASURES:
                        records,stats=stats_for_measure(name,x,derived["positive"],pairs,len(q),seed,state,split,group)
                        outrows.extend(records)
                        qpack.update({f"{prefix}/{name}/{k}":z for k,z in stats.items()})
                    if split in POOLS and state=="LEARNED" and group=="PN":
                        bound.append(p_only_bound(split,state,seed,pairs,len(q),equal,p_only[f"LEARNED/P/{seed}"],k2_rows))
    qfile=arrays(f"QUESTION_FACTORS/{split}.npz",qpack)
    dfile=table(f"parts/{split}_factors.csv",outrows)
    cov=table(f"parts/{split}_coverage.csv",coverage)
    edge=table(f"parts/{split}_edge_cases.csv",boundaries)
    px=table(f"parts/{split}_p_bound.csv",bound) if bound else None
    save(f"parts/{split}_R1.json",dict(status="VERIFIED",split=split,rows=len(outrows),
        qpayload=ref(qfile),factors=ref(dfile),coverage=ref(cov),edges=ref(edge),p_bound=ref(px) if px else None,
        training_normalizers_checked=checked_norms,source_hashes=archive.used,**telemetry(start)))
    print("R1_SPLIT_VERIFIED",split,len(outrows),flush=True)
