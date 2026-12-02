"""P08-R sealed source access, original-question bindings, and numerical checks."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np


ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/"P4-MECH-08"
CFG=json.loads((ROOT/"PROTOCOL.json").read_text())
SOURCES=("P408_RELEASE.json","PROTOCOL.json","ASSET_LOCK.json","K0_SCAN_SEAL.json","K1_FITS_SEALED.json",
         "K1_SCORES_SEALED.json","K2_FITS_SEALED.json","K2_SCORES_SEALED.json","K2_RESULTS.csv")
SEEDS=tuple(CFG["seeds"])
STATES=tuple(CFG["states"])
OPS=tuple(CFG["r2"]["operators"])
POOLS=tuple(CFG["target_counts"])
NUM=CFG["numerics"]
ATTRS=("p","a","v_plus","ell_plus","M","S","L","S_two","L_two","var_excess","lme_excess")
BINDING=("problem_id","candidate_index","labels","offsets","questions","owner","plan","pairs")
RHO=("rho.0.weight","rho.0.bias","rho.2.weight","rho.2.bias")


def check(ok,context):
    if not ok:
        raise RuntimeError(context)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def ref(p):
    p=Path(p)
    return {"path":str(p),"bytes":p.stat().st_size,"sha256":sha(p)}


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def output(p):
    path=ROOT/p
    check(path.resolve().is_relative_to(ROOT) and not path.resolve().is_relative_to(BASE),"new tree only")
    path.parent.mkdir(parents=True,exist_ok=True)
    return path


def save_text(name,data):
    p=output(name)
    q=p.with_suffix(p.suffix+".partial")
    q.write_text(data,encoding="utf-8")
    q.replace(p)
    return p


def save(name,x):
    return save_text(name,json.dumps(x,allow_nan=False,indent=2,ensure_ascii=False)+"\n")


def table(name,rows):
    path=output(name)
    tmp=path.with_suffix(path.suffix+".partial")
    check(len(rows)>0,"empty output "+name)
    with tmp.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)
    return path


def arrays(name,items,compress=True):
    p=output(name)
    tmp=p.with_suffix(".partial.npz")
    (np.savez_compressed if compress else np.savez)(tmp,**items)
    tmp.replace(p)
    return p


def csv_rows(path):
    with Path(path).open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def telemetry(start):
    r=resource.getrusage(resource.RUSAGE_SELF)
    return {"wall_seconds":time.monotonic()-start,"cpu_user_seconds":r.ru_utime,
            "cpu_system_seconds":r.ru_stime,"peak_rss_kib":r.ru_maxrss}


class Archive:
    def __init__(self):
        mp=BASE/"SHA256SUMS.txt"
        check(sha(mp)==CFG["parent_manifest_sha256"],"exact P08 seal")
        self.manifest={n:h for h,n in (s.split("  ",1) for s in mp.read_text().splitlines())}
        self.used={}
        self.meta={n:read(self.pin(BASE/n)) for n in SOURCES if n.endswith(".json")}
        self.protocol=self.meta["PROTOCOL.json"]
        c=self.protocol
        check(self.manifest["PROTOCOL.json"]==CFG["parent_protocol_sha256"] and
              c["backbone"]["revision"]==CFG["backbone_revision"] and c["backbone"]["block"]==CFG["block"]
              and c["seeds"]==list(SEEDS) and c["states"]==list(STATES) and c["fit"]["params"]==6325 and
              c["summary"]["identity_atol"]==NUM["summary_atol"] and c["summary"]["identity_rtol"]==NUM["summary_rtol"] and
              c["historical_native"]["logit_atol"]==NUM["archive_round_atol"] and
              c["historical_native"]["logit_rtol"]==NUM["archive_round_rtol"],"parent protocol and source conventions")
        check(self.meta["P408_RELEASE.json"]["status"]=="K0_K2_VERIFIED" and
              self.meta["P408_RELEASE.json"]["triggered"] is True,"P08 complete including P-only")
        self.provenance=self.meta["ASSET_LOCK.json"]
        self.splits={r["split"]:r for r in self.meta["K0_SCAN_SEAL.json"]["splits"]}
        self.fits={(r["domain"],r["state"],r["seed"],r["operator"]):r
                   for phase in ("K1","K2") for r in self.meta[f"{phase}_FITS_SEALED.json"]["runs"]}
        check(len(self.splits)==7 and len(self.fits)==42 and len(self.provenance["fronts"])==6,"P08 scope")
        self.scores={(phase,q["pool"]):q["score"] for phase in ("K1","K2")
                     for q in self.meta[f"{phase}_SCORES_SEALED.json"]["pools"]}

    def pin(self,p,verify=True):
        expected=p if isinstance(p,dict) else None
        path=Path(expected["path"] if expected else p)
        check(path.resolve().is_relative_to(BASE.resolve()),f"P08 sealed directory only {path}")
        name=str(path.relative_to(BASE))
        h=self.manifest.get(name)
        check(h is not None and path.is_file(),f"sealed asset exists {name}")
        if expected:
            check(h==expected["sha256"] and path.stat().st_size==expected["bytes"],f"seal/receipt {name}")
        if verify and name not in self.used:
            check(sha(path)==h,f"hash {name}")
            self.used[name]=h
        return path

    def summary(self,split,verify=True):
        return self.pin(self.splits[split]["summary"],verify=verify)

    def score_file(self,phase,pool):
        return self.pin(self.scores[phase,pool])

    def fit(self,domain,state,seed,op):
        return self.fits[domain,state,seed,op]


def use_cpu_torch():
    import torch

    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","CPU-only environment")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    return torch


def np_binding(f):
    return {k:f[k] for k in BINDING if k in f.files}


def pair_lists(b):
    q,owner=(b["questions"],b["owner"]) if "owner" in b else np.unique(b["problem_id"],return_inverse=True)
    check(np.array_equal(q[owner],b["problem_id"]),"original problem ownership")
    check(len(set(zip(b["problem_id"],b["candidate_index"])))==len(owner),"unique candidate keys")
    order=np.argsort(owner,kind="stable")
    cut=np.r_[0,np.cumsum(np.bincount(owner,minlength=len(q)))]
    y=b["labels"]
    check(set(np.unique(y)).issubset({0,1}),"candidate labels")
    groups={k:[] for k in ("PN","PP","NN")}
    for qi,(a,z) in enumerate(zip(cut[:-1],cut[1:],strict=True)):
        ix=order[a:z]
        pos,neg=ix[y[ix]==1],ix[y[ix]==0]
        cross=np.column_stack([np.repeat(pos,len(neg)),np.tile(neg,len(pos)),np.full(len(pos)*len(neg),qi)])
        groups["PN"].append(cross)
        for key,c in (("PP",pos),("NN",neg)):
            i,j=np.triu_indices(len(c),1)
            groups[key].append(np.column_stack([c[i],c[j],np.full(len(i),qi)]))
    pairs={k:np.concatenate(v,axis=0).astype(np.int64,copy=False) for k,v in groups.items()}
    if "pairs" in b:
        orig=b["pairs"]
        test=pairs["PN"]
        key=lambda v: np.sort(v[:,0]*len(y)+v[:,1])
        check(orig.shape==test.shape and np.array_equal(key(orig),key(test)) and
              (owner[orig[:,0]]==orig[:,2]).all() and (owner[orig[:,1]]==orig[:,2]).all(),
              "archived Pair complete set and question coordinates")
        pairs["PN"]=orig
    return q,owner,pairs


def load_stats(f,state,seed,selection=None):
    result={}
    for k in ATTRS:
        x=f[f"{state}/{seed}/{k}"]
        check(x.ndim==2 and x.shape[1]==32 and x.dtype.str==NUM["input_dtype"],"exact candidatewise F64 feature "+k)
        result[k]=x if selection is None else x[selection]
    return result


def scaled_check(x,y,name,atol=None,rtol=None):
    atol=NUM["summary_atol"] if atol is None else atol
    rtol=NUM["summary_rtol"] if rtol is None else rtol
    diff=abs(x-y)
    check(np.isfinite(x).all() and np.isfinite(y).all() and
          (diff<=atol+rtol*np.maximum(abs(x),abs(y))).all(),
          f"{name} exceeds locked tolerance; max {float(diff.max(initial=0)):.8g}")
    return float(diff.max(initial=0))


def lme(p,ell):
    with np.errstate(divide="ignore"):
        return np.logaddexp(np.log1p(-p),np.log(p)+ell)


def qualified(v,lengths):
    p,a,var,ell,m,s,l=(v[k] for k in ("p","a","v_plus","ell_plus","M","S","L"))
    bad=sum(int((~np.isfinite(x)).sum()) for x in v.values())
    check(bad==0,"nonfinite archived summary")
    ispos=p>0
    iszero=~ispos
    j=ell-a
    tv=NUM["summary_atol"]+NUM["summary_rtol"]*abs(var)
    tj=NUM["summary_atol"]+NUM["summary_rtol"]*np.maximum(abs(ell),abs(a))
    check((((p>=0)&(p<=1))&(s>=0)&(var>=-tv)&(j>=-tj)).all(),"candidate geometry, v+, Jensen gap")
    check((a[ispos]>0).all() and (m[ispos]>0).all(),"positive conditional and unconditional means")
    check(all((x[iszero]==0).all() for x in v.values()),"p=0 stored convention")
    check((s[lengths==1]==0).all() and (var[lengths==1]==0).all(),"one-position conditional and total std")
    # Preserve the raw quantities; use nonnegative eligible values for mixed coordinates only.
    var_pos=np.maximum(var,0)
    j_pos=np.maximum(j,0)
    k=np.divide(var_pos,a*a,out=np.zeros_like(a),where=ispos)
    cv=np.divide(s,m,out=np.zeros_like(s),where=ispos)
    cv_formula=np.divide(1+k,p,out=np.ones_like(p),where=ispos)-1
    var_two=p*(1-p)*a*a
    summaries=dict(mean_error=scaled_check(m,p*a,"mu=p a"),
                   var_error=scaled_check(s*s,p*var+var_two,"population variance"),
                   lme_error=scaled_check(l,lme(p,ell),"LME mixture"),
                   cv2_abs_error=scaled_check(cv*cv,cv_formula,"CV^2 identity"),
                   two_std_error=scaled_check(v["S_two"],np.sqrt(var_two),"two-point Std"),
                   two_lme_error=scaled_check(v["L_two"],lme(p,a),"two-point LME"),
                   var_excess_error=scaled_check(v["var_excess"],p*var,"two-point residual var"),
                   lme_excess_error=scaled_check(v["lme_excess"],l-v["L_two"],"two-point residual LME"),
                   max_negative_variance=float(np.maximum(-var,0).max(initial=0)),
                   max_negative_jensen=float(np.maximum(-j,0).max(initial=0)),
                   v_small_negative=int(((var<0)&ispos).sum()),j_small_negative=int(((j<0)&ispos).sum()),
                   nonfinite=bad,p0=int(iszero.sum()),p1=int((p==1).sum()),zero_std=int((s==0).sum()),
                   positive_near_zero=int((ispos & (a<=NUM["activation_near_zero"])).sum()),
                   singletons=int((lengths==1).sum()),cells=p.size)
    check((v["var_excess"]>=-tv).all() and (v["lme_excess"]>=-(NUM["summary_atol"]+NUM["summary_rtol"]*abs(l))).all(),
          "two-point excess nonnegative in locked floating envelope")
    return {"k":k,"CV":cv,"j":j,"j_feasible":j_pos,"positive":ispos},summaries


def weighted_mean_q(x,q,n):
    den=np.bincount(q,minlength=n)
    num=np.bincount(q,weights=x,minlength=n)
    return float((num[den>0]/den[den>0]).mean()) if np.any(den) else None
