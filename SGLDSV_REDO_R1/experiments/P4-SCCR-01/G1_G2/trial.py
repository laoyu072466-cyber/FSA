"""G1/G2 use the sealed G0 data and kernels. Writes are confined to the continuation."""
import csv, hashlib, json, os, sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
G0=HERE.parent
sys.path.insert(0,str(G0))
import shared as hist
import numerics as native
from shared import check,sha,ah,load,pin,ref,SEEDS,ARMS,POOLS,SPLITS,COUNTS,read_cols
DOMAINS=("gsm8k","math")
SEEDMARK=("42","123","456","mean")
POOLSEEDS={"GSM8K_FIXED":102025,"SVAMP_OOD":202025,"MATH_FIXED":302025}
PARAM_KEYS={"R":["theta"],"Q":["theta"],"MS":list(hist.RHO),"SetMLP":list(hist.RHO)}
def path(n):
    f=(HERE/n).resolve();check(f.is_relative_to(HERE),"output outside continuation");f.parent.mkdir(parents=True,exist_ok=True);return f
def save(n,data):
    f=path(n);t=f.with_suffix(f.suffix+".partial");t.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n");t.replace(f);return f
def arrays(n,data,compressed=False):
    f=path(n);t=f.with_suffix(".partial.npz");(np.savez_compressed if compressed else np.savez)(t,**data);t.replace(f);return f
def table(n,rows):
    f=path(n);t=f.with_suffix(".partial.csv")
    with t.open("w",newline="") as h:
        w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator="\n")
        w.writeheader();w.writerows(rows)
    t.replace(f);return f
def csvrows(f):
    with Path(f).open(newline="") as h:return list(csv.DictReader(h))
def lock(which="G1_CODE_LOCK.json"):
    cfg=load(HERE/"PRELOCK.json")
    for n,h in load(HERE/which).items():check(sha(HERE/n)==h,"locked execution code "+n)
    for n,h in cfg["g0_files"].items():check(sha(G0/n)==h,"G0 identity "+n)
    return cfg
def g0refs():
    se=load(G0/"MEMBERSHIP_SEAL.json")
    return load(pin(se["group"])),load(pin(se["donor"]))
def standardized(split,s,verify_train=False):
    d=SPLITS[split];gr,_=g0refs();source=gr["sources"][split]["summary"]
    x=hist.raw_features(source["path"],s)
    fn=G0/f"NORMS/{d}_{s}.npz"
    with np.load(fn,allow_pickle=False) as n:
        m=n["mean"];den=n["denominator"]
        if verify_train:
            check(split==d+"_train" and np.array_equal(x.mean(0),m) and np.array_equal(x.std(0),n["population_std"]) and np.array_equal(np.where(x.std(0)<1e-6,1.,x.std(0)),den),"TRAIN-only scaler")
    z=np.ascontiguousarray((x-m)/den)
    check(z.shape==(COUNTS[split][1],64) and np.isfinite(z).all(),"standardized summary "+split)
    return z
def members(split):
    g,_=g0refs()
    return read_cols(pin(g["records"][split]["group"]),["members","owner","questions","ordinal","candidate_question","candidate_index"])
def labels(split):
    g,_=g0refs()
    with np.load(g["sources"][split]["binding"]["path"],allow_pickle=False) as f:return f["labels"]
def full_plan(b):
    index={str(q):i for i,q in enumerate(b["questions"])};oi=np.array([index[str(q)] for q in b["candidate_question"]],dtype=int)
    order=np.lexsort((b["candidate_index"],oi));counts=np.bincount(oi,minlength=len(index))
    g=np.full((len(index),int(counts.max())),-1,np.int32);start=np.r_[0,np.cumsum(counts)[:-1]];row=oi[order]
    g[row,np.arange(len(order))-start[row]]=order
    check(np.all(counts>0) and np.array_equal(np.sort(g[g>=0]),np.arange(len(oi))),"full question scope")
    return g
def toparams(arm,filename):
    with np.load(filename,allow_pickle=False) as f:return [torch.from_numpy(f[k].copy()) for k in PARAM_KEYS[arm]]
def dump_params(n,arm,params):
    return arrays(n,{k:p.detach().cpu().numpy() for k,p in zip(PARAM_KEYS[arm],params,strict=True)})
def bitmatch(a,b):
    return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
@torch.inference_mode()
def score_groups(arm,params,X,members):
    typ=np.float64 if arm in ("R","Q") else np.float32
    x=torch.from_numpy(np.ascontiguousarray(X,dtype=typ))
    out=np.empty(members.shape,dtype=typ)
    if arm in ("Q","MS"):
        # Context-free candidates are scored once per split. The GEMM shape is fixed
        # for both R9 and the independent full question protocol.
        if arm=="Q":
            w,c,_=native.maps(arm,params);v=x@w+((x@c)*x).sum(-1)
        else:v=torch.nn.functional.linear(torch.relu(torch.nn.functional.linear(x,params[0],params[1])),params[2],params[3]).flatten()
        out[:]=v.numpy()[np.maximum(members,0)]
    else:
        for i in range(0,len(out),128):
            row=members[i:i+128];keep=torch.from_numpy(row>=0)
            z=x[np.maximum(row,0)]
            out[i:i+len(row)]=native.evaluate(arm,params,z,keep).numpy()
    out[members<0]=np.nan
    check(np.isfinite(out[members>=0]).all(),"finite group score")
    return out
def dev_metrics(arm,p,x,g,full,y):
    r=score_groups(arm,p,x,g);allr=score_groups(arm,p,x,full)
    mask=g>=0;yy=y[np.maximum(g,0)].astype(bool);peak=mask&(r==np.where(mask,r,-np.inf).max(1,keepdims=True))
    count=peak.sum(1);best=int(((peak&yy).sum(1)*(840//count)).sum())
    yf=y[np.maximum(full,0)].astype(bool);ok=full>=0
    pairs=(ok&yf)[:,:,None]&(ok&~yf)[:,None,:]
    den=pairs.sum((1,2));num=((allr[:,:,None]>allr[:,None,:])&pairs).sum((1,2))
    return dict(dev_best_numerator=best,dev_best_denominator=840*len(g),dev_best=best/(840*len(g)),dev_full_pair=float((num[den>0]/den[den>0]).mean()))
def clock():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")
def flags(l,h):
    return dict(noninferior=bool(l> -1),practical_loss=bool(h< -1),equivalent=bool(l>=-1 and h<=1),practical_advantage=bool(l>1),
                direction="positive" if l>0 else "negative" if h<0 else "unresolved")
