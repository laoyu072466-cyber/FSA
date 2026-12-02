"""Audit original sources and derive two-point features without token trajectories."""
import shutil
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from common_c import (ROOT,EX,OLD,RR,SEEDS,SPLITS,POOLS,RHO,LIMIT,ah,arrays,check,check_lock,
                      digest,learned_runs,load,original,pin,ref,save,table,verify_bits)
from p408_io import load_binding, verify_bindings


def verify_release(cfg):
    indices={}
    for directory in (OLD,RR):
        p=directory/"SHA256SUMS.txt"
        hashes={name:h for h,name in (l.split("  ",1) for l in p.read_text().splitlines() if l)}
        for name,h in hashes.items():
            f=(directory/name).resolve()
            check(f.is_relative_to(directory) and f.is_file() and digest(f)==h,"archive seal "+str(f))
        indices[directory.name]=dict(files=len(hashes),sha256=digest(p),verified_bytes=sum((directory/k).stat().st_size for k in hashes))
    check(load(OLD/"P408_RELEASE.json")["status"]=="K0_K2_VERIFIED" and load(RR/"DELIVERY_RECEIPT.json")["status"]=="R0_R2_VERIFIED","signed stages")
    for d,names in [(OLD,("K0_SCAN_SEAL","K1_FITS_SEALED","K1_SCORES_SEALED","K2_FITS_SEALED","K2_SCORES_SEALED")),
                    (RR,("R0_SEAL","R1_SEAL","R2_SEAL"))]:
        for n in names:check(load(d/(n+".json"))["status"]=="VERIFIED","required phase "+n)
    check(load(RR/"R0_SEAL.json")["p08_manifest"]==cfg["parent_seals"][OLD.name],"P08-R parent seal")
    return indices


def external(ref0,refs):
    p=pin(ref0);refs[str(p)]=ref0["sha256"];return p


def bindings(split,meta,archive,src,external_files):
    b=load_binding(src,split)
    frozen=meta["frozen_binding"]
    verify_bindings(b,load_binding(pin(frozen),split),"canonical order "+split)
    y=b["labels"];q=b["problem_id"];i=b["candidate_index"];off=b["offsets"]
    check(len(y)==meta["candidates"]==len(set(zip(q.tolist(),i.tolist()))) and len(off)==len(y)+1 and
          np.all(np.diff(off)>0) and np.isin(y,[0,1]).all(),"identity, labels and token offsets "+split)
    counts={"split":split,"candidates":len(y),"questions":len(np.unique(q)),"valid_tokens":int(off[-1]),
            "candidate_keys_sha256":ah(q)+"/"+ah(i),"labels_sha256":ah(y),"r9_groups":0,"r9_valid_min":0,"r9_valid_max":0,"pairs":0}
    domain=SPLITS[split]
    canonical=external(meta["canonical"],external_files)
    with canonical.open() as cf:
        for line,qid,cid,label in zip(cf,q,i,y,strict=True):
            row=json.loads(line)
            check((str(row["problem_id"]),int(row["candidate_index"]),int(row["label"]))==(str(qid),int(cid),int(label)),"canonical candidate, label and order "+split)
    if split.endswith(("_train","_val")):
        state=split.rsplit("_",1)[1]
        with np.load(external(archive["pair_archives"][domain],external_files),allow_pickle=False) as z:
            check(all(np.array_equal(z[state+"_"+k],b[bk]) for k,bk in [("problem_id","problem_id"),("candidate_index","candidate_index"),("label","labels")]),"training source binding")
            check(np.array_equal(z[state+"_lengths_math"],np.diff(off)),"length order")
            if state=="train":
                hashes=archive["pair_archives"][domain]["counts"]["orders_sha256"]
                for e,h in enumerate(hashes,1):
                    arr=z["order_"+str(e)];a,c=arr.T
                    check(ah(arr)==h and np.all((q[a]==q[c]) & (y[a]==1) & (y[c]==0)) and
                          len(np.unique(a.astype(np.int64)*len(q)+c))==len(a),"historic within-question epoch order")
                counts["pairs"]=len(arr);counts["epoch_order_hashes"]=hashes
            else:
                check(np.array_equal(z["val_pairs"],b["pairs"]) and np.array_equal(z["plan"],b["plan"]),"DEV order and R9")
    if "plan" in b:
        qs,owner,plan=b["questions"],b["owner"],b["plan"]
        check(np.array_equal(q,qs[owner]),"owner "+split)
        a,c,j=b["pairs"].T
        check(np.all((y[a]==1)&(y[c]==0)&(owner[a]==j)&(owner[c]==j)) and len(np.unique(a.astype(np.int64)*len(q)+c))==len(a),"mixed pair completeness")
        pc=np.bincount(owner,weights=y,minlength=len(qs));nc=np.bincount(owner,minlength=len(qs))-pc
        check(len(a)==int(np.sum(pc*nc)),"no missing pairs")
        valid=plan>=0; at=np.maximum(plan,0); k=valid.sum(-1)
        check(plan.shape==(len(qs),50,8) and np.all((~valid)|(owner[at]==np.arange(len(qs))[:,None,None])),"R9 members and qid")
        counts.update(r9_groups=int(k.size),r9_valid_min=int(k.min()),r9_valid_max=int(k.max()),pairs=len(a),mixed_questions=int((pc*nc>0).sum()),
                      r9_sha256=ah(plan),pair_sha256=ah(b["pairs"]))
        if split in POOLS:
            check(int(k.min())==(4 if split=="MATH_FIXED" else 8) and int(k.max())==8,"target R9 group bounds")
    return b,counts


def close(x,y,where):
    diff=np.abs(x-y);scale=1e-10+1e-10*np.maximum(np.abs(x),np.abs(y))
    check(np.isfinite(x).all() and np.isfinite(y).all() and np.all(diff<=scale),"FP64 tolerance "+where)
    return float(diff.max(initial=0))


def logmix(p,conditional):
    ret=np.zeros_like(p);one=p==1;mid=(p>0)&~one
    ret[one]=conditional[one]
    ret[mid]=np.logaddexp(np.log1p(-p[mid]),np.log(p[mid])+conditional[mid])
    return ret


def derive(f,seed,split,mean_norm,ext):
    prefix=f"LEARNED/{seed}/"
    features={k:f[prefix+k] for k in ("p","a","v_plus","ell_plus","M","S","L","S_two","L_two","var_excess","lme_excess")}
    p,a,v,ell,m,s,l=(features[k] for k in ("p","a","v_plus","ell_plus","M","S","L"))
    check(all(x.dtype==np.float64 and x.shape==p.shape and np.isfinite(x).all() for x in features.values())
          and p.ndim==2 and p.shape[1]==32 and ((p>=0)&(p<=1)).all() and (a[p>0]>0).all(),"finite summaries and support")
    m0=p*a;s0=a*np.sqrt(p*(1-p));l0=logmix(p,a);s02=s0**2
    zero,one=p==0,p==1
    check(np.array_equal(f[prefix+"all_zero"],zero) and np.array_equal(f[prefix+"all_positive"],one),"exact stored endpoint masks")
    check(all((w[zero]==0).all() for w in (m,s,l,m0,s0,l0)) and (s0[one]==0).all() and
          np.array_equal(l0[one],a[one]),"p=0/1 boundaries")
    errors={k:close(u,w,k+" "+split) for k,u,w in [("mean",m,m0),("var",s*s,p*v+s02),("lme",l,logmix(p,ell)),
            ("S0",s0,features["S_two"]),("L0",l0,features["L_two"]),("var_gap",s*s-s02,p*v),
            ("stored_var_gap",s*s-s02,features["var_excess"]),("stored_lme_gap",l-l0,features["lme_excess"])]}
    for left,right in [(s*s,s02),(l,l0),(ell,a),(v,np.zeros_like(v))]:
        check((left>=right-(1e-10+1e-10*np.maximum(abs(left),abs(right)))).all(),"two-point ordering")
    raw1,raw2=m0.astype(np.float32),m.astype(np.float32)
    z1,z2=ext.transform(m0,mean_norm).numpy(),ext.transform(m,mean_norm).numpy()
    r=dict(split=split,seed=seed,candidates=len(p),channel_values=p.size,p0=int(zero.sum()),p1=int(one.sum()),nonfinite=0,
           mean_fp32_changed=int(np.count_nonzero(raw1.view(np.uint32)!=raw2.view(np.uint32))),
           mean_fp32_max_abs=float(np.max(abs(raw1-raw2))),mean_standardized_fp32_changed=int(np.count_nonzero(z1.view(np.uint32)!=z2.view(np.uint32))),
           mean_standardized_fp32_max_abs=float(np.max(abs(z1-z2))),
           variance_lower_violation_max=float(np.maximum(s02-s*s,0).max()),lme_lower_violation_max=float(np.maximum(l0-l,0).max()),
           **{k+"_max_abs":w for k,w in errors.items()})
    for label,x in [("S0",s0),("L0",l0)]:
        r[label+"_zero_columns"]=int(np.sum(np.all(x==0,axis=0)));r[label+"_low_variance_columns"]=int(np.sum(x.std(axis=0)<1e-6))
    return r,{prefix+"S0":s0,prefix+"L0":l0}


def main():
    cfg=check_lock();ext,fit=original();indices=verify_release(cfg)
    assets=load(OLD/"ASSET_LOCK.json");scan=load(OLD/"K0_SCAN_SEAL.json")
    fits=learned_runs();external_files={};fronts={}
    for identity,st in assets["fronts"].items():
        rec=st["LEARNED"];external(rec["checkpoint"],external_files)
        with np.load(pin(rec["frozen"]),allow_pickle=False) as bank:
            check(all(ah(bank[k])==h for k,h in rec["tensor_sha256"].items()),"learned front "+identity)
        init=assets["initial_rho"][identity];external(init["original"],external_files)
        with np.load(pin(init["frozen"]),allow_pickle=False) as z:
            check(set(z.files)==set(RHO) and all(ah(z[k])==init["tensor_sha256"][k] for k in RHO),"common initial tail")
        fronts[identity]={"selected_epoch":rec["epoch"],"learned":rec["frozen"],"native_checkpoint":rec["checkpoint"],
                          "initial_rho":init["frozen"],"initial_tensors":init["tensor_sha256"]}
    check(shutil.disk_usage(ROOT).free>LIMIT,"available disk")
    counts=[];algebra=[];replays=[];datafiles={}
    for spec in scan["splits"]:
        split=spec["split"];dom=spec["domain"];src=pin(spec["summary"])
        b,n=bindings(split,assets["splits"][split],assets,src,external_files)
        counts.append(n);packed={}
        with np.load(src,allow_pickle=False) as f:
            for seed in SEEDS:
                prefix=f"LEARNED/{seed}/"
                with np.load(pin(fits[dom,seed,"M"]["norm"]),allow_pickle=False) as mnorm:
                    line,pack=derive(f,seed,split,mnorm,ext)
                algebra.append(line);packed.update(pack)
                if split.endswith(("_train","_val")):
                    for op in ("S","L"):
                        rec=fits[dom,seed,op];x=f[prefix+op]
                        with np.load(pin(rec["norm"]),allow_pickle=False) as z: norm=dict(z)
                        if split.endswith("_train"):
                            yp=ext.normalize(x)
                            check(ah(x)==rec["normalization_train_feature_sha256"] and all(np.array_equal(yp[k],v) for k,v in norm.items()),"original TRAIN normalization")
                        else:
                            with np.load(pin(rec["dev_scores"]),allow_pickle=False) as z: hist=z["selected_dev"]
                            w=torch.load(pin(rec["weights"]),map_location="cpu",weights_only=True)
                            val=fit.score(w,ext.transform(x,norm));verify_bits(val,hist,"DEV "+split+"/"+op)
                            replays.append({"domain":dom,"seed":seed,"op":op,"candidates":len(hist),"max_abs":0.0,"score_sha256":ah(hist),
                                            "native_weights":rec["weights"],"normalization":rec["norm"],"dev_file":rec["dev_scores"]})
        datafiles[split]=ref(arrays("FEATURES/"+split+".npz",packed))
        print("C0_SPLIT",split,n["candidates"],flush=True)
    check(len(fronts)==6 and len(counts)==7 and len(algebra)==21 and len(replays)==12 and
          sum(r["r9_groups"] for r in counts if r["split"] in POOLS)==118250,"complete prespecified coverage")
    for q in load(OLD/"K1_SCORES_SEALED.json")["pools"]:
        check(Path(q["score"]["path"]).is_file(),"original target scores present")
    table("C0_COVERAGE.csv",counts);table("C0_NUMERICS.csv",algebra);table("C0_DEV_REPLAY.csv",replays)
    save("C0_GATE.json",dict(status="PASS",archives=indices,fronts=fronts,derived=datafiles,external_inputs=external_files,dev_bitwise_pass=len(replays),
                              precalc_bytes=sum(r["bytes"] for r in datafiles.values()),target_groups=118250,
                              verified_splits=7,cells=sum(r["channel_values"] for r in algebra),source_score_access="Target logits replayed after C1 selection."))
    print("C0_PASS",len(replays),flush=True)


if __name__=="__main__":
    main()
