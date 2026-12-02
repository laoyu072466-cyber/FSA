"""K0: qualify historical MS and make one pass over each immutable FP16 cache."""
from __future__ import annotations

import hashlib
import mmap
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from p408_io import (ROOT, CFG, DOMAINS, SEEDS, STATES, OPS, SPLITS, FRONT, RHO, PROTOCOL,
                     check, pin, sha, reference, load, load_binding, read, out, put, save, save_arrays,
                     table, cpu_torch, telemetry)
from p408_assets import audit_assets


FIELDS = ("p","p_eps","a","v_plus","ell_plus","M","S","L","S_two","L_two","var_excess","lme_excess")
SUMMARY = CFG["summary"]
NATIVE = CFG["historical_native"]


def frozen_heads(lock, domain):
    arrivals = {}
    for seed in SEEDS:
        for state in STATES:
            fd = pin(lock["fronts"][f"{domain}/{seed}"][state]["frozen"])
            with np.load(fd,allow_pickle=False) as file:
                arrivals[seed,state] = dict(file)
    projection = np.ascontiguousarray(np.concatenate([h[FRONT[0]] for h in arrivals.values()]))
    return arrivals, projection


def front(x, bank, projection):
    projected = x @ projection.T
    for j,(key,w) in enumerate(bank.items()):
        y = np.ascontiguousarray(projected[:,j*128:(j+1)*128])
        y -= y.mean(axis=1,keepdims=True)
        y /= np.sqrt((y*y).mean(axis=1,keepdims=True)+np.float32(NATIVE["ln_epsilon"]))
        y *= w[FRONT[1]]
        y += w[FRONT[2]]
        yield key, np.maximum(y @ w[FRONT[3]].T + w[FRONT[4]], 0.)


def combined_lme(p, cond):
    with np.errstate(divide="ignore"):
        return np.logaddexp(np.log1p(-p), np.log(p)+cond)


def require_identity(actual, expected, name):
    delta = abs(actual-expected)
    bound = SUMMARY["identity_atol"]+SUMMARY["identity_rtol"]*np.maximum(abs(actual),abs(expected))
    check(np.all(delta<=bound),f"{name} scaled FP64 residual {float(delta.max())}")
    return float(delta.max())


def summarize(values, cut):
    x = np.asarray(values,dtype=np.float64)
    lengths = np.diff(cut)
    count = lengths[:,None]
    starts = cut[:-1]
    owner = np.repeat(np.arange(len(count)),lengths)

    def sum_rows(array):
        return np.add.reduceat(array,starts,axis=0,dtype=np.float64)

    check(np.isfinite(x).all() and (x>=0).all(), "finite nonnegative phi")
    positive = x>0
    active = sum_rows(positive)
    p = active/count
    valid = active>0
    p_eps = sum_rows(x>SUMMARY["sensitivity_positive_eps"])/count
    total = sum_rows(x)
    mu = total/count
    a = np.divide(total,active,out=np.zeros_like(total),where=valid)
    var = sum_rows((x-mu[owner])**2)/count
    v = np.divide(sum_rows(np.where(positive,(x-a[owner])**2,0)),active,out=np.zeros_like(total),where=valid)
    peak = np.maximum.reduceat(x,starts,axis=0)
    exp = np.exp(x-peak[owner])
    lme = peak+np.log(sum_rows(exp)/count)
    ell = peak+np.log(np.divide(sum_rows(np.where(positive,exp,0)),active,out=np.ones_like(total),where=valid))
    var_two = (p*(1-p))*a*a
    lme_two = combined_lme(p,a)
    dvar = var-var_two
    dlme = lme-lme_two
    jensen = ell-a
    stats = {"p":p,"p_eps":p_eps,"a":a,"v_plus":v,"ell_plus":ell,"M":mu,"S":np.sqrt(var),"L":lme,
             "S_two":np.sqrt(var_two),"L_two":lme_two,"var_excess":dvar,"lme_excess":dlme,
             "all_zero":~valid,"all_positive":active==count}
    check(all(np.isfinite(v).all() for v in stats.values()), "finite decomposition summaries")
    check(all((z >= -(SUMMARY["identity_atol"]+SUMMARY["identity_rtol"]*scale)).all()
              for z,scale in ((jensen,abs(ell)),(dvar,var),(dlme,abs(lme)))), "Jensen/two-point nonnegative loss")
    check(all((stats[k][~valid]==0).all() for k in FIELDS) and
          (var[lengths==1]==0).all() and (v[lengths==1]==0).all(), "zero and singleton conventions")
    diag = dict(mu_residual=require_identity(mu,p*a,"mean"),
                population_variance_residual=require_identity(var,p*v+var_two,"variance"),
                lme_residual=require_identity(lme,combined_lme(p,ell),"LME"),
                two_point_var_residual=require_identity(dvar,p*v,"two-point variance difference"),
                min_jensen_gap=float(jensen.min()),min_two_point_var_gap=float(dvar.min()),
                min_two_point_lme_gap=float(dlme.min()),max_phi=float(x.max()))
    return stats,diag


def direct_summary_check(values,cut,observed):
    # Independent per-candidate reference, using real anchors plus edge cases below.
    for i,(begin,end) in enumerate(zip(cut[:-1],cut[1:],strict=True)):
        x = values[begin:end].astype(np.float64)
        a = observed["a"][i]
        two = np.where(x>0,a[None,:],0)
        use = {"M":x.mean(0),"S":x.std(0),"L":np.logaddexp.reduce(x,axis=0)-np.log(len(x)),
               "p":(x>0).mean(0),"S_two":two.std(0),"L_two":np.logaddexp.reduce(two,axis=0)-np.log(len(x))}
        for k,v in use.items():
            require_identity(observed[k][i],v,f"independent real per-candidate {k}")
        for j in range(x.shape[1]):
            q = x[:,j][x[:,j]>0]
            if len(q):
                v = np.array([q.mean(),q.var(),np.logaddexp.reduce(q)-np.log(len(q))])
                require_identity(v,np.array([observed[k][i,j] for k in ("a","v_plus","ell_plus")]),"conditional positive arithmetic")


def numeric_tests():
    x = np.array([[0.,0.,5.,0.],[1.,0.,0.,2.],[3.,0.,1.,5.],[2.,0.,0.,0.],[3.,1.,0.,0.]],np.float32)
    cut = np.array([0,1,4,5])
    result,_ = summarize(x,cut)
    direct_summary_check(x,cut,result)
    flipped = np.concatenate([x[a:b][::-1] for a,b in zip(cut[:-1],cut[1:],strict=True)])
    other,_ = summarize(flipped,cut)
    for k in FIELDS:
        require_identity(result[k],other[k],f"permutation smoke {k}")


def from_rows(raw, offsets, rows):
    lengths = offsets[rows+1]-offsets[rows]
    cut = np.r_[0,np.cumsum(lengths,dtype=np.int64)]
    data = np.empty((int(cut[-1]),3584),np.float32)
    for j,i in enumerate(rows):
        data[cut[j]:cut[j+1]] = raw[offsets[i]:offsets[i+1]]
    return cut,data


def normalize(x):
    y = np.asarray(x,dtype=np.float64,order="C")
    mean,sd = y.mean(axis=0),y.std(axis=0)
    flagged = sd<CFG["fit"]["scale_floor"]
    return {"mean":mean,"population_std":sd,"denominator":np.where(flagged,1.,sd),"flagged":flagged}


def transform(x, norm):
    return torch.from_numpy(np.ascontiguousarray((x-norm["mean"])/norm["denominator"],dtype=np.float32))


def tail(params, x):
    return F.linear(F.relu(F.linear(x,params[RHO[0]],params[RHO[1]])),params[RHO[2]],params[RHO[3]]).flatten()


def native_summary(w, values):
    z = np.column_stack([values["M"],np.sqrt(values["S"]**2+NATIVE["std_epsilon"])]).astype(np.float32)
    return (np.maximum(z@w[RHO[0]].T+w[RHO[1]],0)@w[RHO[2]].T+w[RHO[3]]).ravel()


@torch.inference_mode()
def native_exact(w, x, cut):
    # Source qualified in K0: Task24/25 FP32 packed effective tokens then padding
    # and Task18 moments via Task22 deterministic("MS").
    v = {k:torch.from_numpy(q) for k,q in w.items()}
    a = F.linear(torch.from_numpy(x),v[FRONT[0]])
    q = F.layer_norm(a,(128,),v[FRONT[1]],v[FRONT[2]],NATIVE["ln_epsilon"])
    phi = F.relu(F.linear(q,v[FRONT[3]],v[FRONT[4]]))
    lengths = np.diff(cut)
    valid = torch.arange(int(lengths.max()))[None,:]<torch.from_numpy(lengths)[:,None]
    u = phi.new_zeros((*valid.shape,32))
    u[valid] = phi
    mask = valid.to(u.dtype)
    n = mask.sum(1,keepdim=True).clamp_min(1.)
    mu = (u*mask[:,:,None]).sum(1)/n
    var = ((u-mu[:,None,:]).square()*mask[:,:,None]).sum(1)/n
    z = torch.cat((mu,torch.sqrt(var+NATIVE["std_epsilon"])),dim=-1)
    return tail(v,z).numpy(), phi.numpy()


def tolerance_check(v,u,label):
    check(v.shape==u.shape and np.isfinite(v).all() and np.isfinite(u).all(),f"finite native {label}")
    check(np.allclose(v,u,atol=NATIVE["logit_atol"],rtol=NATIVE["logit_rtol"]),
          f"native tolerance {label}: max |delta|={abs(v-u).max()}")
    return float(abs(v-u).max())


def anchor_validation(lock):
    cases = []
    timings = []
    dry_runs = 0
    for domain in DOMAINS:
        heads,projection = frozen_heads(lock,domain)
        with np.load(pin(lock["pair_archives"][domain]),allow_pickle=False) as f:
            batch = f["order_1"][:CFG["fit"]["batch_pairs"]]
        for split in (domain+"_train",domain+"_val"):
            sec = lock["splits"][split]
            b = load_binding(pin(sec["frozen_binding"]),split)
            off = b["offsets"]
            raw = np.memmap(pin(sec["raw"],full=False),mode="r",dtype="<f2",shape=tuple(sec["shape"]))
            if split.endswith("_train"):
                rows = np.unique(np.r_[batch.ravel(),[r["row"] for r in sec["sampled_rows"]]])
                groups = [rows]
            else:
                # The archived DEV prediction batches used 48 consecutive candidates.
                begins = sorted({0,(len(off)//2//48)*48,((len(off)-2)//48)*48})
                groups = [np.arange(a,min(a+48,len(off)-1)) for a in begins]
            for rows in groups:
                cut,x = from_rows(raw,off,rows)
                started = time.monotonic()
                outputs = [(key,values,*summarize(values,cut)) for key,values in front(x,heads,projection)]
                timings.append((len(x),time.monotonic()-started))
                for (seed,state),features,stats,diag in outputs:
                    direct_summary_check(features,cut,stats)
                    h = heads[seed,state]
                    native, phi = native_exact(h,x,cut)
                    ms = native_summary(h,stats)
                    info = dict(split=split,seed=seed,state=state,first_row=int(rows[0]),rows=len(rows),tokens=len(x),**diag,
                                phi_fp32_path_max_abs=float(abs(phi-features).max()),
                                summary_vs_native_max_abs=tolerance_check(ms,native,f"{split}/{seed}/{state} direct CPU"))
                    if split.endswith("_val"):
                        found = lock["fronts"][f"{domain}/{seed}"][state]["dev_scores"]
                        with np.load(pin(found),allow_pickle=False) as f:
                            prev = f["score"][rows]
                        info["cpu_native_vs_archive_max_abs"] = tolerance_check(native,prev,f"{split}/{seed}/{state} native vs archive")
                        info["summary_vs_archive_max_abs"] = tolerance_check(ms,prev,f"{split}/{seed}/{state} summary vs archive")
                    else:
                        with np.load(pin(lock["initial_rho"][f"{domain}/{seed}"]["frozen"]),allow_pickle=False) as f:
                            w = dict(f)
                        for oper in OPS:
                            features = stats[oper]
                            z = transform(features,normalize(features))
                            pos,neg = np.searchsorted(rows,batch).T
                            work = {k:torch.nn.Parameter(torch.from_numpy(v.copy())) for k,v in w.items()}
                            scores = tail(work,z[np.r_[pos,neg]])
                            loss = F.softplus(-(scores[:len(pos)]-scores[len(pos):])).mean()
                            loss.backward()
                            grad = torch.nn.utils.clip_grad_norm_(work.values(),CFG["fit"]["clip"],error_if_nonfinite=True)
                            check(torch.isfinite(loss) and float(grad)>0,"real TRAIN dry finite backprop")
                            dry_runs += 1
                        info["dry_backprop_cells"] = len(OPS)
                    cases.append(info)
            del raw
    return cases,timings,dry_runs


def preflight():
    started = time.monotonic()
    check(not (ROOT/"K0_PREFLIGHT.json").exists(), "K0 already sealed")
    numeric_tests()
    lock = audit_assets()
    cases,times,dry_runs = anchor_validation(lock)
    check(dry_runs==36,"dry TRAIN backward passes without optimizer")
    table("K0_ANCHORS.csv",cases)
    raw_bytes = sum(v["raw"]["bytes"] for v in lock["splits"].values())
    disk_used = sum(v["candidates"] for v in lock["splits"].values())*6*32*(8*len(FIELDS)+2)
    free = shutil.disk_usage(ROOT).free
    check(free>3*disk_used,"disk reserve for summaries and analysis")
    positions = sum(v["response_positions"] for v in lock["splits"].values())
    tested,elapsed = map(sum, zip(*times,strict=True))
    receipt = dict(status="VERIFIED",raw_bytes_planned=raw_bytes,tokens_planned=positions,
                   summaries_estimated_bytes=disk_used,free_disk_bytes=free,
                   anchor_float64_cells=len(cases),anchor_tokens=tested,anchor_pack_seconds=elapsed,
                   point_serial_scan_seconds=positions*elapsed/tested,peak_anchor_rss_scope="one K0 process",
                   dry_backprop_cells=dry_runs,optimizer_steps=0,
                   peak_native_archive_error=max(q.get("cpu_native_vs_archive_max_abs",0.) for q in cases),
                   peak_summary_archive_error=max(q.get("summary_vs_archive_max_abs",0.) for q in cases),
                   cpu_quota=read("/sys/fs/cgroup/cpu.max").strip(),
                   cgroup_limit_bytes=int(read("/sys/fs/cgroup/memory.max")),
                   cgroup_current_bytes=int(read("/sys/fs/cgroup/memory.current")),
                   asset_lock=reference(ROOT/"ASSET_LOCK.json"),protocol=reference(PROTOCOL),**telemetry(started))
    save("K0_PREFLIGHT.json",receipt)
    put("ASSET_GATE.md","# P08 K0 资产门槛\n\n六个匹配 Task25 MS 初始化和选中权重及六个 P02 未训练 32D 尾部均验收。七划分候选、offset、配对和 R9 绑定已验证。历史 MS Std 按总体方差加 1e−6 后开方复放。K1 使用任务书定义的总体 Std。小规模数值、CPU 资源和零优化步骤见 K0_PREFLIGHT.json。\n")
    print("K0_PREFLIGHT_OK",receipt,flush=True)


def scan_split(split):
    started = time.monotonic()
    pre = load(ROOT/"K0_PREFLIGHT.json")
    check(pre["status"]=="VERIFIED","K0 small-scale gate")
    lock = load(pin(pre["asset_lock"]))
    sec = lock["splits"][split]
    domain = sec["domain"]
    binding = load_binding(pin(sec["frozen_binding"]),split)
    off = binding["offsets"]
    lengths = np.diff(off)
    n = len(lengths)
    heads,projection = frozen_heads(lock,domain)
    raw = np.memmap(pin(sec["raw"],full=False),mode="r",dtype="<f2",shape=tuple(sec["shape"]))
    raw_sha = hashlib.sha256()
    archive_bytes=0
    arrays = {f"{state}/{seed}/{k}":np.empty((n,32),dtype=(bool if k.startswith("all_") else np.float64))
              for seed,state in heads for k in (*FIELDS,"all_zero","all_positive")}
    checks = {key:{} for key in heads}
    page = os.sysconf("SC_PAGE_SIZE")
    a=0
    while a<n:
        z = int(np.searchsorted(off,int(off[a])+SUMMARY["chunk_tokens"],side="right")-1)
        check(z>a,"candidate must fit the locked token chunk")
        start,end = int(off[a]),int(off[z])
        byte_start,byte_end = start*3584*2,end*3584*2
        span = raw[start:end]
        raw_sha.update(memoryview(span).cast("B"))
        archive_bytes += span.nbytes
        x = np.array(span,dtype=np.float32,order="C",copy=True)
        del span
        if hasattr(raw._mmap,"madvise"):
            aligned = byte_start//page*page
            raw._mmap.madvise(mmap.MADV_DONTNEED,aligned,byte_end-aligned)
        cut = off[a:z+1]-start
        for (seed,state),v in front(x,heads,projection):
            stats,d = summarize(v,cut)
            for k,data in stats.items():
                arrays[f"{state}/{seed}/{k}"][a:z]=data
            for k,value in d.items():
                old = checks[seed,state].get(k,value)
                checks[seed,state][k] = min(old,value) if k.startswith("min_") else max(old,value)
        if a//4096<z//4096 or z==n:
            print("K0_SCAN",split,z,n,round(time.monotonic()-started,2),flush=True)
        a=z
    check(raw_sha.hexdigest()==sec["raw"]["sha256"] and archive_bytes==sec["raw"]["bytes"],"whole mmap in-stream SHA")
    evidence=[]
    for (seed,state),d in checks.items():
        prefix=f"{state}/{seed}/"
        row=dict(split=split,domain=domain,seed=seed,state=state,response_positions=int(off[-1]),candidates=n,
                 candidate_channels=n*32,singletons=int((lengths==1).sum()),
                 all_zero=int(arrays[prefix+"all_zero"].sum()),all_positive=int(arrays[prefix+"all_positive"].sum()),
                 mean_candidate_channel_activation=float(arrays[prefix+"p"].mean()),**d)
        if split.endswith("_val"):
            prior=lock["fronts"][f"{domain}/{seed}"][state]["dev_scores"]
            with np.load(pin(prior),allow_pickle=False) as file:
                historic=file["score"]
            observed=native_summary(heads[seed,state],{k:arrays[prefix+k] for k in ("M","S")})
            row["full_dev_native_logit_max_abs"]=tolerance_check(observed,historic,f"full DEV {split}/{seed}/{state}")
            i,j,_=binding["pairs"].T
            delta=abs(observed-historic)
            changes=np.sign(observed[i]-observed[j])!=np.sign(historic[i]-historic[j])
            outside=abs(historic[i]-historic[j])>delta[i]+delta[j]+1e-9
            row.update(full_dev_pairs=len(i),full_dev_rank_changes=int(changes.sum()),
                       full_dev_rank_changes_outside_numeric_envelope=int((changes&outside).sum()))
            check(not np.any(changes&outside),"DEV three-state sign outside observed floating error")
        evidence.append(row)
    p=save_arrays(f"SUMMARIES/{split}.npz",{**binding,**arrays})
    save(f"SUMMARIES/{split}.json",
         dict(status="VERIFIED",split=split,domain=domain,summary=reference(p),source_raw_sha256=raw_sha.hexdigest(),
              source_bytes_read=archive_bytes,candidates=n,tokens=int(off[-1]),checks=evidence,**telemetry(started)))
    print("K0_SCAN_COMPLETE",split,n,flush=True)


def scan_all():
    started = time.monotonic()
    pre = load(ROOT/"K0_PREFLIGHT.json")
    check(pre["status"]=="VERIFIED" and not (ROOT/"K0_SCAN_SEAL.json").exists(),"scan needs passed, unspent K0 gate")

    def run(split):
        with out(f"logs/scan_{split}.log").open("x",encoding="utf-8") as f:
            subprocess.run([sys.executable,"-u",__file__,"scan_one",split],stdout=f,stderr=subprocess.STDOUT,check=True)
        print("K0_SPLIT_SEALED",split,flush=True)
        return load(ROOT/"SUMMARIES"/f"{split}.json")

    with ThreadPoolExecutor(max_workers=CFG["device"]["scan_workers"]) as work:
        items=list(work.map(run,SPLITS))
    bytes_read=sum(r["source_bytes_read"] for r in items)
    check(bytes_read==pre["raw_bytes_planned"] and all(r["status"]=="VERIFIED" for r in items),"verified one-pass scan")
    table("MOMENT_DECOMPOSITION.csv",[check for r in items for check in r["checks"]])
    save("K0_SCAN_SEAL.json",dict(status="VERIFIED",preflight=reference(ROOT/"K0_PREFLIGHT.json"),
                                  protocol=reference(PROTOCOL),full_raw_bytes_read=bytes_read,
                                  summaries_bytes=sum(r["summary"]["bytes"] for r in items),splits=items,**telemetry(started)))
    print("K0_SCAN_SEALED",len(items),bytes_read,flush=True)


if __name__=="__main__":
    cpu_torch()
    mode=sys.argv[1]
    if mode=="preflight": preflight()
    elif mode=="scan_one": scan_split(sys.argv[2])
    elif mode=="scan": scan_all()
    else: raise ValueError(mode)
