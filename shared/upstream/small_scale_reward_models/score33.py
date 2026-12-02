"""Train only the 12 frozen C0/C1 cells and score their prescribed pools."""
from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import torch

from small33 import *
from gpu33 import (CACHES, PROBES, GPU_ROOT, TRAINED, SCORE_RECEIPT, ARCHIVE, ready_gpu, cuda_lme,
                   predict, kind_mask, reuse, pilot)
from vc_metrics import Development, training_pairs
import clue52


def domain_cards():
    a=load_lock("inputs")
    cache=read_json(CACHES)
    return a,cache,read_json(PROBES)["probes"]


def train():
    if TRAINED.exists():
        print("V33_TRAIN_ALREADY_SEALED",sha(TRAINED),flush=True)
        return
    inp,cache,prov=domain_cards()
    settings=load_lock("train")
    ready_gpu()
    out={}
    good=("RESTORED","REUSED")
    for domain in DOMAINS:
        d=inp["training"][domain]
        gate=prov[domain]
        keys=[(a,s,f"{domain}/{a}/{s}") for a in ARMS for s in SEEDS]
        if gate["status"]!="PASS" or not any(cache["pools"][p]["status"] in good for p in POOLS if DOMAIN[p]==domain):
            for a,s,key in keys:
                out[key]=gate if gate["status"]!="PASS" else {"status":"BLOCKED_IDENTITY","detail":"No verified target pool for this training domain"}
            continue
        res={}
        try:
            with gpu_session("train",domain):
                b=arrays(pin(d["binding"]))
                check([array_sha(b[f"order_{i}"]) for i in range(1,6)]==d["pair_order_sha256"],"Unchanged archived pair order")
                validation=Development(b); pairs=training_pairs(b)
                budget=reuse.DiskGuard()
                res=reuse.configure(domain,d,budget)
                for arm,s,key in keys:
                    try:
                        out[key]=reuse.train_cell(domain,arm,s,d,settings["weights"],res,b,validation,pairs,budget)
                    except (RuntimeError,OSError,ValueError,KeyError) as exc:
                        out[key]=fail(exc)
                        print("V33_HEAD_BLOCKED",key,out[key],flush=True)
        except (RuntimeError,OSError,ValueError,KeyError) as exc:
            for a,s,key in keys:
                out.setdefault(key,fail(exc))
        finally:
            res.clear()
            gc.collect();torch.cuda.empty_cache()
    done=sum(v["status"]=="COMPLETE" for v in out.values())
    check(len(out)==12,"Two separately frozen 6-head rosters")
    seal(TRAINED,{"cells":out,"complete":done,"training_lock":sha(LOCKS["train"]),"source_version":source(__file__)})
    print("V33_TRAINED",done,sha(TRAINED),flush=True)


def select():
    inp=load_lock("inputs")
    old=read_json(TRAINED)
    check(old["training_lock"]==sha(LOCKS["train"]),"Sealed train roster")
    if LOCKS["select"].exists():
        load_lock("select")
        return
    r={}
    initials={}
    for dom in DOMAINS:
        if not any(old["cells"][f"{dom}/{a}/{s}"]["status"]=="COMPLETE" for a in ARMS for s in SEEDS):
            continue
        b=arrays(pin(inp["training"][dom]["binding"]))
        dev=Development(b); pairs=training_pairs(b)
        for arm in ARMS:
            for seed in SEEDS:
                key=f"{dom}/{arm}/{seed}"
                x=old["cells"][key]
                if x["status"]!="COMPLETE":
                    continue
                root=pin(x["checkpoint"]).parent.parent
                trace=[]
                for i,h in enumerate(x["record_sha256"]):
                    ep=root/f"epoch_{i:02d}"
                    check(sha(ep/"record.json")==h,"All epoch receipts")
                    z=pilot.read_epoch(ep,x["identity"])
                    v=arrays(ep/"dev_scores.npz");t=arrays(ep/"train_scores.npz")
                    check(all(dev.point(v[k])[0]==z["dev"][k] and pairs.pair_macro(t[k])==z["train"][k]["pair_macro"] for k in VIEWS)
                          and float(np.mean([z["dev"][k]["pair_macro"] for k in VIEWS]))==z["selection"],
                          "Independent CPU dev/training metric and early-stop selection")
                    if i==0:
                        k=(dom,seed)
                        hashes={f"dev/{v0}":array_sha(a) for v0,a in v.items()}|{f"train/{v0}":array_sha(a) for v0,a in t.items()}
                        check(initials.setdefault(k,hashes)==hashes,"C0/C1 epoch0 prediction arrays identical")
                        cp=torch.load(ep/"checkpoint.pt",map_location="cpu",weights_only=True)["head"]
                        check(pilot.tensor_hashes(cp)==inp["training"][dom]["initial"][str(seed)]["tensor_sha256"],
                              "Epoch0 checkpoint tensors are the historical Full-LME tensors")
                    trace.append(z)
                n=pilot.selected_epoch(trace)
                check(n==x["selected_epoch"] and x["checkpoint"]["sha256"]==trace[n]["files"]["checkpoint.pt"]
                      and pilot.done(trace) and all(not pilot.done(trace[:k]) for k in range(1,len(trace))),"Earliest-best dev checkpoint")
                r[key]={"status":"COMPLETE","checkpoint":x["checkpoint"],"epoch":n,"params":x["params"],
                        "receipt":x["receipt"],"dev_hash":trace[n]["files"]["dev_scores.npz"]}
    for key,x in old["cells"].items():
        if key not in r:
            r[key]=x
    seal_lock("select",{"cells":r,"train_manifest":source(TRAINED),"sealed_taipei":now(),"complete":old["complete"],
                         "eval_sha256":sha(LOCKS["eval"]),"code_sha256":{n:sha(ROOT/n) for n in ("score33.py",)}})
    print("V33_SELECTION_FROZEN",sha(LOCKS["select"]),len(r),flush=True)


def class_centers(inp):
    clue52.WIDTH=WIDTH
    centers={}
    for ds in DOMAINS:
        q=inp["training"][ds]
        if "train_dev" not in q:
            continue
        cache=q["train_dev"]["train"]
        raw,off=memmap(cache)
        rows=read_jsonl(pin(cache["metadata"]))
        count=int(np.count_nonzero(np.diff(off)>1))+len(off)-1
        labels=np.array([int(r["label"]) for r in rows],dtype=np.int8)
        def delta(ii):
            return (raw[off[ii+1]-1].astype(np.float64)-raw[off[ii]].astype(np.float64))[:,None,:]
        start=time.monotonic()
        center,ns=clue52.fit(ds,rows,delta,1,False)
        elapsed=time.monotonic()-start
        path=ROOT/f"CLUE_CENTER_{ds}.npz"
        if not path.exists():
            save_arrays(path,centers=center,counts=np.asarray(ns))
        check(np.array_equal(arrays(path)["centers"],center) and np.array_equal(np.bincount(labels,minlength=2),ns),"CLUE deterministic supervised centroids")
        centers[ds]={"center":source(path),"train_states_logical":2*len(rows),"train_unique_state_indices":count,
                 "train_sec":elapsed,"positives":int(ns[1]),"negatives":int(ns[0])}
    return centers


def hsrm_heads(raw):
    from r1code.hsrm_matched import HSRM
    heads={}
    for r in raw["heads"]:
        head=HSRM(WIDTH)
        cp=torch.load(pin(r["checkpoint"]),weights_only=True,map_location="cpu")
        head.load_state_dict(cp["head_state_dict"],strict=True)
        check(sum(x.numel() for x in head.parameters())==r["params"],"HSRM genuine 1536-wide matching checkpoint")
        heads[f"HS_{r['seed']}"]=head.eval().requires_grad_(False).cuda()
    return heads


def time_score(m, fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t=time.monotonic()
    z=fn()
    torch.cuda.synchronize()
    return z,{"method":m,"seconds":time.monotonic()-t,"peak":torch.cuda.max_memory_allocated()}


def pool_score(p,card,cache,ds,selected,archive,center):
    raw,off=memmap(cache)
    plan=arrays(pin(card["masks_new"]))
    old=arrays(pin(archive["scores"]))
    scores={}
    receipt={}
    for v in VIEWS:
        if all(selected[f"{DOMAIN[p]}/{a}/{s}"]["status"]=="COMPLETE" for a in ARMS for s in SEEDS):
            heads={f"{a}_{s}":cuda_lme(selected[f"{DOMAIN[p]}/{a}/{s}"]["checkpoint"]) for a in ARMS for s in SEEDS}
            y,t=time_score(v,lambda:predict(heads,raw,off,v,plan))
            scores.update({f"{v}/{k}":x for k,x in y.items()})
            receipt[v]={**t,"candidates":len(off)-1,"batch":48,"states":int(plan["offsets"][-1]),"layer":28,"streams":6,
                        "fp16_bytes":int(plan["offsets"][-1])*WIDTH*2}
            heads.clear()
    for m in ("E","F"):
        heads={f"{m}_{s}":cuda_lme(ds["heads"][f"{m}_{s}"]) for s in SEEDS}
        y,t=time_score(m,lambda:predict(heads,raw,off,m,kind_mask(off,m)))
        scores.update(y);heads.clear()
        n=len(off)-1 if m=="E" else int(off[-1])
        receipt[m]={**t,"status":"ARCHIVED_HEAD_REPLAY","candidates":len(off)-1,"batch":48,"states":n,"layer":28,"fp16_bytes":n*WIDTH*2,"streams":3}
    if center:
        import clue52
        begin=time.monotonic()
        cen=arrays(pin(center["center"]))["centers"][1]
        scores["CL"]=clue52.score((raw[off[1:]-1].astype(np.float64)-raw[off[:-1]].astype(np.float64))[:,None,:],cen)
        receipt["CL"]={"status":"VERIFIED_NATIVE","seconds":time.monotonic()-begin,"peak":0,"batch":len(off)-1,"states":2*(len(off)-1),
                       "unique_states":(len(off)-1)+int(np.count_nonzero(np.diff(off)>1)),"layer":28,
                       "fp16_bytes":4*(len(off)-1)*WIDTH,"streams":1}
    latest=archive["native"]["HS"]
    if latest["status"]=="VERIFIED_HISTORICAL":
        try:
            from r1code.hsrm_matched import score_all
            heads=hsrm_heads(latest)
            bounds=arrays(pin(latest["boundary"]))
            proxy=SimpleCache(raw,off)
            y,t=time_score("HS",lambda:{k:score_all(proxy,bounds["offsets"],bounds["indices"],h,"cuda",96) for k,h in heads.items()})
            errors={k:float(np.max(np.abs(x-old[k]))) for k,x in y.items()}
            check(max(errors.values())<=load_lock("restore")["target_probe"]["native_HSRM_replay_abs_limit"],
                  f"HSRM historical step logit identity max errors {errors}")
            scores.update(y)
            receipt["HS"]={**t,"status":"VERIFIED_NATIVE_REPLAY","max_abs_archive_error":errors,"batch":96,"layer":28,
                           "fp16_bytes":latest["fp16_bytes"],"states":latest["states"],"streams":3}
            heads.clear()
        except (RuntimeError,OSError,ValueError,KeyError) as exc:
            receipt["HS"]=fail(exc,"BLOCKED_NATIVE_IMPLEMENTATION")
            print("V33_HSRM_BLOCKED",p,receipt["HS"],flush=True)
    file=GPU_ROOT/f"{PAPER_POOLS[p]}.npz"
    if not file.exists():
        save_arrays(file,**scores)
    else:
        z=arrays(file)
        check(set(z)==set(scores) and all(np.array_equal(z[k],v) for k,v in scores.items()),"Existing sealed pool score vectors")
    result={"status":"COMPLETE","methods":receipt,"scores":source(file),"candidate_order":card["candidate_order"],
            "candidate_count":len(off)-1,"vector_sha256":{k:array_sha(v) for k,v in scores.items()},
            "raw_cache":cache["values"],"eval_sha256":sha(LOCKS["eval"]),"select_sha256":sha(LOCKS["select"])}
    seal(GPU_ROOT/f"{PAPER_POOLS[p]}_RECEIPT.json",result)
    return result


class SimpleCache:
    def __init__(self,raw,offsets):
        self.raw=raw
        self.off=offsets
        self.hidden_size=raw.shape[1]
        self.metadata=range(len(offsets)-1)

    def sequence(self,row):
        return self.raw[self.off[row]:self.off[row+1]]


def score():
    if SCORE_RECEIPT.exists():
        print("V33_SCORES_ALREADY_SEALED",sha(SCORE_RECEIPT),flush=True)
        return
    inp,cache,prov=domain_cards()
    a=read_json(ARCHIVE)
    sel=load_lock("select")["cells"]
    load_lock("eval")
    ready_gpu()
    centers=class_centers(inp)
    GPU_ROOT.mkdir(exist_ok=True)
    out={}
    count=0
    for p in POOLS:
        q=cache["pools"][p]
        if q["status"] not in ("RESTORED","REUSED"):
            out[p]=q
            continue
        try:
            with gpu_session("score",p):
                out[p]=pool_score(p,inp["pools"][p],q,inp["training"][DOMAIN[p]],sel,a["pools"][p],centers.get(DOMAIN[p]))
            count+=sum(k.startswith(VIEWS) for k in out[p]["vector_sha256"])
            print("V33_POOL_SCORE",p,sorted(out[p]["methods"]),out[p]["scores"]["sha256"],flush=True)
        except (OSError,RuntimeError,ValueError,KeyError) as exc:
            out[p]=fail(exc)
            print("V33_POOL_SCORE_BLOCKED",p,out[p],flush=True)
        finally:
            gc.collect();torch.cuda.empty_cache()
    check(count<=36,"Only the 36 preregistered C0/C1 scoring streams")
    seal(SCORE_RECEIPT,{"pools":out,"streams":count,"class_centers":centers,"historical_archives":source(ARCHIVE),
                       "eval_sha256":sha(LOCKS["eval"]),"selected_sha256":sha(LOCKS["select"]),"model":REPO,"new_rm_forwards":0})
    print("V33_SCORES",count,sha(SCORE_RECEIPT),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("train","select","score"))
    {"train":train,"select":select,"score":score}[cli.parse_args().stage]()
