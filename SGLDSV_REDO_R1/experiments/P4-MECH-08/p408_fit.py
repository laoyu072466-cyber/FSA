"""K1 and conditional K2 tail fitting. This executable reads TRAIN/DEV only."""
from __future__ import annotations

import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.nn import functional as F

from p408_extract import normalize, transform, tail
from p408_io import (ROOT, CFG, DOMAINS, SEEDS, STATES, OPS, RHO, PROTOCOL, BINDING, check, pin,
                     reference, load, manifest, sha, ah, out, save, save_arrays, table, cpu_torch, paired, telemetry)


FITTING = CFG["fit"]
PHASE_CELLS = {"K1":tuple((st,op) for st in STATES for op in OPS), "K2":(("LEARNED","P"),)}


def sealed_sources():
    path=ROOT/"EXECUTION_SOURCE_SHA256.txt"
    refs={}
    for name,h in manifest(path).items():
        p=ROOT/name
        check(p.resolve().is_relative_to(ROOT) and sha(p)==h,f"execution source {name}")
        refs[name]=reference(p)
    check({"PROTOCOL.json","p408_fit.py","p408_score.py","p408_extract.py"}.issubset(refs),"sealed scoring and fitting code")
    refs[path.name]=reference(path)
    return refs


def gate(phase):
    scan=load(ROOT/"K0_SCAN_SEAL.json")
    check(scan["status"]=="VERIFIED","K0 sealed before fit")
    check(pin(scan["protocol"])==PROTOCOL,"immutable K0 protocol")
    pre=load(pin(scan["preflight"]))
    lock=load(pin(pre["asset_lock"]))
    refs=sealed_sources()
    if phase=="K2":
        trigger=load(ROOT/"K2_TRIGGER.json")
        check(trigger["triggered"] is True and trigger["fit_limit"]==6,"K1 trigger required for P-only fit")
        for r in trigger["k1_sources"].values():
            pin(r)
        check(len(trigger["eligible_pools"])>0,"same-pool K2 eligibility")
    return {s["split"]:s["summary"] for s in scan["splits"]},lock,refs


def save_torch(path,obj):
    target=out(path)
    staging=target.with_suffix(".pt.partial")
    torch.save(obj,staging)
    staging.replace(target)
    return target


def score(weights,x):
    with torch.inference_mode():
        return tail(weights,x).numpy()


def fit_cell(phase, domain, seed, state, operator, train, dev, orders, archived_hashes, ini):
    start=time.monotonic()
    base=f"TAILS/{domain}/{seed}/{state}/{operator}"
    receipt=ROOT/base/"receipt.json"
    recipe=dict(phase=phase,domain=domain,seed=seed,state=state,operator=operator)
    if receipt.exists():
        r=load(receipt)
        check(all(r[k]==v for k,v in recipe.items()),"resume exact fit identity")
        for key in ("weights","norm","dev_scores","init"):
            pin(r[key])
        return r

    key=f"{state}/{seed}/"+("p" if operator=="P" else operator)
    raw=train[key]
    norm=normalize(raw)
    x=transform(raw,norm)
    y=transform(dev[key],norm)
    check(x.shape[1]==32 and y.shape[1]==32 and torch.isfinite(x).all() and torch.isfinite(y).all(),"32D standardized input")
    pairs=dev["pairs"]
    with np.load(pin(ini["frozen"]),allow_pickle=False) as f:
        initial={k:torch.from_numpy(f[k]) for k in RHO}
    check({k:ah(v.numpy()) for k,v in initial.items()}==ini["tensor_sha256"],"ρ fixed archived initial tensors")
    theta={k:torch.nn.Parameter(v.clone()) for k,v in initial.items()}
    nparams=sum(w.numel() for w in theta.values())
    check(nparams==FITTING["params"]==6325,"same parameter count")
    opt=torch.optim.AdamW(theta.values(),lr=FITTING["lr"],weight_decay=FITTING["weight_decay"])
    untrained=score(theta,y)
    pm,mi,ties=paired(untrained,pairs)
    traces=[dict(epoch=0,dev_pair_macro=pm,dev_pair_micro=mi,dev_ties=ties,train_updates=0)]
    preds={"epoch_00":untrained}
    best=-np.inf
    selected=0
    selected_state=None
    histories=[]
    provenance={"recipe":recipe,"protocol_sha256":sha(PROTOCOL),"init_sha256":ini["frozen"]["sha256"],
                "feature_train_sha256":ah(raw),"feature_dev_sha256":ah(dev[key]),"train_order_sha256":archived_hashes}

    for epoch,order in enumerate(orders,1):
        t0=time.monotonic()
        archive=ROOT/base/f"epoch_{epoch:02d}.pt"
        if archive.exists():
            pack=torch.load(archive,mmap=True,weights_only=True,map_location="cpu")
            check(pack["identity"]==provenance and pack["trace"]["epoch"]==epoch,"resume sealed epoch")
            with torch.no_grad():
                for k in RHO:
                    theta[k].copy_(pack["weights"][k])
            opt.load_state_dict(pack["optimizer"])
            current=score(theta,y)
            record=pack["trace"]
            pm,mi,ties=paired(current,pairs)
            check((pm,mi,ties)==(record["dev_pair_macro"],record["dev_pair_micro"],record["dev_ties"]),"resume DEV identity")
        else:
            total=0.
            grad=[]
            for start_row in range(0,len(order),FITTING["batch_pairs"]):
                pos,neg=order[start_row:start_row+FITTING["batch_pairs"]].T
                opt.zero_grad(set_to_none=True)
                pred=tail(theta,x[np.r_[pos,neg]])
                loss=F.softplus(-(pred[:len(pos)]-pred[len(pos):])).mean()
                check(torch.isfinite(loss),"finite logistic pair loss")
                loss.backward()
                g=torch.nn.utils.clip_grad_norm_(theta.values(),FITTING["clip"],error_if_nonfinite=True)
                opt.step()
                grad.append(float(g))
                total+=float(loss.detach())*len(pos)
            check(max(grad)>0 and all(torch.isfinite(w).all() for w in theta.values()),"finite optimizer updates")
            current=score(theta,y)
            pm,mi,ties=paired(current,pairs)
            record=dict(epoch=epoch,dev_pair_macro=pm,dev_pair_micro=mi,dev_ties=ties,train_loss=total/len(order),
                        train_pairs=len(order),train_updates=len(grad),train_grad_l2_min=min(grad),
                        train_grad_l2_max=max(grad),train_grad_l2_mean=float(np.mean(grad)),
                        train_clipped_batches=sum(v>FITTING["clip"] for v in grad),
                        pair_order_sha256=archived_hashes[epoch-1],wall_seconds=time.monotonic()-t0)
            save_torch(f"{base}/{archive.name}",dict(identity=provenance,trace=record,
                       weights={k:v.detach().clone() for k,v in theta.items()},optimizer=opt.state_dict()))
        check(np.isfinite(current).all(),"finite DEV logits")
        histories.append(reference(archive))
        traces.append(record)
        preds[f"epoch_{epoch:02d}"]=current
        if pm>best:
            best,selected,selected_state=pm,epoch,{k:v.detach().clone() for k,v in theta.items()}
        print("FIT_EPOCH",phase,domain,seed,state,operator,epoch,round(100*pm,5),
              round(record["train_loss"],6),flush=True)
        if epoch-selected>=FITTING["patience"]:
            break
    check(selected==max(traces[1:],key=lambda r:r["dev_pair_macro"])["epoch"] and selected_state is not None,
          "earliest highest DEV strict Pair-Macro")
    check(any(not torch.equal(selected_state[k],initial[k]) for k in RHO),"trained selected rho changed")
    cp=save_torch(f"{base}/rho.pt",selected_state)
    loaded=torch.load(cp,weights_only=True,map_location="cpu")
    replay=score(loaded,y)
    check(np.array_equal(replay,preds[f"epoch_{selected:02d}"]),"selected DEV exact")
    standardization=save_arrays(f"{base}/standardization.npz",norm)
    zeros=np.flatnonzero((raw==0).all(axis=0)).tolist()
    active=np.flatnonzero(~norm["flagged"])
    repeats=[(int(i),int(j)) for t,i in enumerate(active) for j in active[:t] if np.array_equal(raw[:,i],raw[:,j])]
    output=save_arrays(f"{base}/dev_scores.npz",dict(**preds,selected_dev=replay))
    r=dict(**recipe,params=nparams,init=ini["frozen"],initial_tensor_sha256=ini["tensor_sha256"],
           normalization_train_feature_sha256=provenance["feature_train_sha256"],train_candidates=len(x),dev_candidates=len(y),
           trained_epochs=len(traces)-1,selected_epoch=selected,selected_dev_pair=best,trace=traces,epochs=histories,
           effective_columns=len(active),low_variance_columns=np.flatnonzero(norm["flagged"]).tolist(),
           zero_columns=zeros,repeated_nonconstant_columns=repeats,
           weights=reference(cp),norm=reference(standardization),dev_scores=reference(output),**telemetry(start))
    save(f"{base}/receipt.json",r)
    return r


def one_seed(phase,domain,seed):
    summaries,lock,_=gate(phase)
    paths=[pin(summaries[domain+s]) for s in ("_train","_val")]
    trainref=lock["pair_archives"][domain]
    with np.load(pin(trainref),allow_pickle=False) as b:
        orders=[b[f"order_{i}"] for i in range(1,1+FITTING["epochs"])]
        hashes=trainref["counts"]["orders_sha256"]
    check([ah(o) for o in orders]==hashes,"exact training pair orders")
    with np.load(paths[0],allow_pickle=False) as train,np.load(paths[1],allow_pickle=False) as dev:
        entries=[fit_cell(phase,domain,seed,state,op,train,dev,orders,hashes,lock["initial_rho"][f"{domain}/{seed}"])
                 for state,op in PHASE_CELLS[phase]]
    save(f"TAILS/{domain}/{seed}/{phase}_receipt.json",dict(status="VERIFIED",runs=entries))
    print("FIT_SEED_SEALED",phase,domain,seed,len(entries),flush=True)


def fit_all(phase):
    start=time.monotonic()
    summaries,_,refs=gate(phase)
    finish=ROOT/f"{phase}_FITS_SEALED.json"
    check(not finish.exists(),f"{phase} fits already sealed")

    def worker(domain,seed):
        with out(f"logs/{phase}_fit_{domain}_{seed}.log").open("a",encoding="utf-8") as log:
            subprocess.run([sys.executable,"-u",__file__,"seed",phase,domain,str(seed)],stdout=log,stderr=subprocess.STDOUT,check=True)
        r=load(ROOT/f"TAILS/{domain}/{seed}/{phase}_receipt.json")
        check(r["status"]=="VERIFIED",f"{phase} worker receipt")
        print("FIT_SEED_COMPLETE",phase,domain,seed,flush=True)
        return r["runs"]

    with ThreadPoolExecutor(max_workers=CFG["device"]["fit_workers"]) as pool:
        futures=[pool.submit(worker,d,s) for d in DOMAINS for s in SEEDS]
        runs=[r for future in futures for r in future.result()]
    expected=len(DOMAINS)*len(SEEDS)*len(PHASE_CELLS[phase])
    check(len(runs)==expected and len({(r["domain"],r["seed"],r["state"],r["operator"]) for r in runs})==expected,
          "exact prescribed fits")
    table(f"{phase}_TRAINING_TRACE.csv",[dict(domain=r["domain"],seed=r["seed"],state=r["state"],operator=r["operator"],
                                            selected_epoch=r["selected_epoch"],effective_columns=r["effective_columns"],**t)
                                          for r in runs for t in r["trace"]])
    save(finish.name,dict(status="VERIFIED",stage=phase,fit_count=expected,runs=runs,source_refs=refs,
                          train_dev_summaries={s:r for s,r in summaries.items() if s.endswith(("_train","_val"))},
                          k0_scan=reference(ROOT/"K0_SCAN_SEAL.json"),**telemetry(start)))
    print("FITS_SEALED",phase,expected,flush=True)


if __name__=="__main__":
    cpu_torch()
    mode,phase=sys.argv[1:3]
    if mode=="all": fit_all(phase)
    elif mode=="seed": one_seed(phase,sys.argv[3],int(sys.argv[4]))
    else: raise ValueError(mode)
