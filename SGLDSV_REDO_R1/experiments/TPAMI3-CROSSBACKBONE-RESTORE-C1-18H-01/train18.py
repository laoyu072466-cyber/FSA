"""Train the two archived pilot arms and seal dev-selected sparse scores."""
from __future__ import annotations

import argparse
import gc
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from common18 import (
    ARMS, EVAL, INPUT, MODELS, PILOT, POOLS, REPLAY, RESTORE, RESTORED, ROOT, SCORED,
    SEEDS, SELECTED, TASK_ID, TRAIN, VIEWS, array_sha, arrays, check, failure, locked,
    now, pin, read_json, ref, require_disk, seal, sha, timed,
)
from frozen_inputs import save_arrays
from restore18 import gpu_ready, validate_cache
import vc_train as pilot
from vc_metrics import Development, auroc, gap_stats, training_pairs

RUNLOG = ROOT/"A_TRAINING_MANIFEST.json"
RUNS = ROOT/"A_runs"
D = ROOT/"A_scores"


class DiskGuard:
    def __init__(self):
        self.next = 0.

    def check(self):
        t=time.monotonic()
        if t>=self.next:
            require_disk()
            self.next=t+5.


def freeze():
    inputs=locked(INPUT)
    g=locked(EVAL)
    r=locked(REPLAY)
    check(r["eval_sha256"]==sha(EVAL) and g["input_sha256"]==sha(INPUT)
          and r["raw_manifest_sha256"]==sha(RESTORED),"Eligibility by sealed R1 native replay")
    if TRAIN.exists():
        locked(TRAIN)
        return
    lock_path=PILOT/"PROTOCOL_LOCK.json"
    check(sha(lock_path)==inputs["pilot_lock_sha256"],"Frozen source pilot protocol")
    source=read_json(lock_path)
    prior=source["training"]
    check([prior[k] for k in ("batch_pairs","clip_norm","lr","weight_decay","max_epochs","patience","optimizer")] ==
          [32,1.0,.001,.0001,5,2,"AdamW"],"Exact pilot optimization")
    check(all(source["arms"][a]["rank"]==0 and source["arms"][a]["lambda"]==weight
              for a,weight in zip(ARMS,(0.,.1),strict=True)),"Exact C0 / C1 recipe")
    rows=[]
    for m in MODELS:
        status=r["models"][m]["status"]
        for a in ARMS:
            for seed in SEEDS:
                rows.append({"model":m,"arm":a,"seed":seed,"status":status})
    p={
        "id":TASK_ID,"status":"FROZEN_BEFORE_C0_C1_TRAINING","sealed_taipei":now(),
        "input_sha256":sha(INPUT),"replay_sha256":sha(REPLAY),"eval_sha256":sha(EVAL),
        "source_pilot_lock":ref(PILOT/"PROTOCOL_LOCK.json"),
        "source_pilot_code":{n:ref(PILOT/n) for n in ("vc_train.py","vc_metrics.py","vc_inputs.py")},
        "code_sha256":{n:sha(ROOT/n) for n in ("train18.py","common18.py","restore18.py")},
        "training":prior,"weights":{"C0":0.,"C1":.1},"matrix":rows,
        "initialization":"Task56/58 original Full-LME epoch0 weights. Same tensor values and pair order for both arms for each seed.",
        "architecture":"Exact pilot JointLME at rank 0, one shared LME across Head and Tail. BF16 backbone states archived and stored FP16; head training/scores FP32.",
        "source_task56_task58_bindings":inputs["binding"],
        "pair_order_sha256":inputs["pair_order_sha256"],
        "targets_never_used_in_selection":True,
    }
    seal(TRAIN,p)
    print("A_TRAIN_PROTOCOL_FROZEN",sha(TRAIN),flush=True)


def configure(m,card,budget):
    """Set the pilot's width and file bindings and retain its exact packing and optimizer code."""
    pilot.WIDTH=card["model"]["width"]
    pilot.INPUTS=ROOT/"train_positions"/m
    pilot.INPUTS.mkdir(parents=True,exist_ok=True)
    rs={}
    for s,d in card["train_dev"].items():
        off=pin(d["offsets"])
        value=pin(d["values"],False)
        v=arrays(pin(d["masks"]))
        positions={"offsets":v["offs"],VIEWS[0]:v["F"],VIEWS[1]:v["L"]}
        f=pilot.INPUTS/f"positions_{s}.npz"
        if f.exists():
            z=arrays(f)
            check(set(z)==set(positions) and all(np.array_equal(positions[k],z[k]) for k in z),"Sealed resident mask")
        else:
            save_arrays(f,**positions)
        archive={"mmap":{**d["values"],"path":str(value),"offsets":str(off),"offsets_sha256":d["offsets"]["sha256"],"shape":d["shape"]}}
        rs[s]=pilot.ResidentViews(s,archive,budget)
    return rs


def epoch_record(folder, identity, epoch, model, optimizer, resident, b, d, pairs, budget, training, gradients, seconds):
    require_disk()
    dev=pilot.predict(model,resident["val"],budget)
    train=pilot.predict(model,resident["train"],budget)
    dp={v:d.point(s)[0] for v,s in zip(VIEWS,dev,strict=True)}
    tp={v:{"pair_macro":pairs.pair_macro(s),"auroc":auroc(s,b["train_label"]),
           "pair_softplus":float(np.logaddexp(0.,-pairs.margins(s)).mean())} for v,s in zip(VIEWS,train,strict=True)}
    with tempfile.TemporaryDirectory(prefix=".epoch-",dir=folder) as temp:
        t=Path(temp)
        torch.save({"identity":identity,"epoch":epoch,"head":model.state_dict(),
                    "optimizer":optimizer.state_dict(),"rng_cpu":torch.get_rng_state(),"rng_cuda":torch.cuda.get_rng_state()},
                   t/"checkpoint.pt")
        save_arrays(t/"dev_scores.npz",**dict(zip(VIEWS,dev,strict=True)))
        save_arrays(t/"train_scores.npz",**dict(zip(VIEWS,train,strict=True)))
        row={"identity":identity,"epoch":epoch,"dev":dp,"train":tp,
             "selection":sum(dp[v]["pair_macro"] for v in VIEWS)/len(VIEWS),
             "training":training,"gradients":gradients,"train_wall_s":seconds,
             "dev_pair_gaps":gap_stats(*dev,d.pairs,1e-6)[0],
             "train_pair_gaps":gap_stats(*train,pairs,1e-6)[0],
             "files":{x.name:sha(x) for x in t.iterdir()}}
        seal(t/"record.json",row)
        dest=folder/f"epoch_{epoch:02d}"
        check(not dest.exists(),"Immutable epoch destination")
        os.rename(t,dest)
    print("A_EPOCH_SEALED",identity["model"],identity["arm"],identity["seed"],epoch,
          f"{row['selection']:.9f}",f"{seconds:.2f}s",flush=True)
    return row


def train_cell(m,a,s,card,weights,resident,b,d,pairs,budget):
    folder=RUNS/m/a/f"seed_{s}"
    folder.mkdir(parents=True,exist_ok=True)
    anc=card["initial"][str(s)]
    initial=pilot.load_checkpoint(pin(anc,False),anc["sha256"])["head"]
    check(pilot.tensor_hashes(initial)==anc["tensor_sha256"],"Same archived FP32 initial head")
    identity={"model":m,"arm":a,"seed":s,"train_protocol_sha256":sha(TRAIN),
              "initial_sha256":anc["sha256"],"initial_tensors":anc["tensor_sha256"]}
    trace=[pilot.read_epoch(q,identity) for q in sorted(folder.glob("epoch_*"))]
    check([ep["epoch"] for ep in trace]==list(range(len(trace))),"Consecutive saved epochs")
    dest=folder/"sealed_run.json"
    if dest.exists():
        x=read_json(dest)
        check(x["identity"]==identity and pilot.done(trace) and x["selected_epoch"]==pilot.selected_epoch(trace),"Existing complete run")
        return {**x,"receipt":ref(dest)}
    torch.manual_seed(s)
    model=pilot.JointLME(initial,0,s).cuda()
    params=sum(pilot.count_tensors(model).values())
    check(params==card["model"]["params"] and model.rank==0 and pilot.tensor_hashes(model.state_dict())==anc["tensor_sha256"],
          "Exact configured parameter budget and initialization")
    optimizer=torch.optim.AdamW(model.parameters(),lr=pilot.LR,weight_decay=pilot.WEIGHT_DECAY)
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    if trace:
        ep=trace[-1]["epoch"]
        state=pilot.load_checkpoint(folder/f"epoch_{ep:02d}"/"checkpoint.pt",trace[-1]["files"]["checkpoint.pt"])
        check(state["identity"]==identity and state["epoch"]==ep,"Resume immutable epoch")
        model.load_state_dict(state["head"],strict=True)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng_cpu"])
        torch.cuda.set_rng_state(state["rng_cuda"])
    else:
        trace.append(epoch_record(folder,identity,0,model,optimizer,resident,b,d,pairs,budget,None,None,0.))
    while not pilot.done(trace):
        ep=trace[-1]["epoch"]+1
        train,gradients,seconds=pilot.train_epoch(model,optimizer,resident["train"],b[f"order_{ep}"],{"lambda":weights[a]},budget,ep)
        trace.append(epoch_record(folder,identity,ep,model,optimizer,resident,b,d,pairs,budget,train,gradients,seconds))
    selected=pilot.selected_epoch(trace)
    ck=folder/f"epoch_{selected:02d}"/"checkpoint.pt"
    n=len(trace)-1
    sizes=np.diff(resident["train"].offset)
    accesses=int(sum(sizes[b[f"order_{i}"]].sum() for i in range(1,n+1)))
    result={
        "status":"COMPLETE","identity":identity,"params":params,"selected_epoch":selected,"epochs_trained":n,
        "checkpoint":ref(ck),"record_sha256":[sha(folder/f"epoch_{i:02d}"/"record.json") for i in range(len(trace))],
        "selected_dev":trace[selected]["dev"],"selected_train":trace[selected]["train"],
        "training_seconds":sum(x["train_wall_s"] for x in trace),"run_wall_seconds":time.monotonic()-start,
        "per_view_optimization_state_reads":accesses,"optimization_fp16_bytes":accesses*2*2*pilot.WIDTH,
        "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved(),
    }
    check(result["checkpoint"]["sha256"]==trace[selected]["files"]["checkpoint.pt"],"Selected epoch digest")
    seal(dest,result)
    print("A_HEAD_SEALED",m,a,s,selected,n,result["checkpoint"]["sha256"],flush=True)
    return {**result,"receipt":ref(dest)}


def run_train():
    if RUNLOG.exists():
        print("A_TRAINING_ALREADY_SEALED",sha(RUNLOG),flush=True)
        return
    tr=locked(TRAIN)
    inputs=locked(INPUT,tr["input_sha256"])
    eligible=locked(REPLAY,tr["replay_sha256"])
    locked(EVAL,tr["eval_sha256"])
    for r in tr["source_pilot_code"].values():
        pin(r)
    b=arrays(pin(inputs["binding"]))
    check([array_sha(b[f"order_{i}"]) for i in range(1,6)]==tr["pair_order_sha256"],"Exact five original train pair orders")
    d=Development(b)
    pairs=training_pairs(b)
    gpu_ready()
    torch.set_num_threads(1)
    result={}
    for m in MODELS:
        gate=eligible["models"][m]
        if gate["status"]!="READY":
            for a in ARMS:
                for s in SEEDS:
                    result[f"{m}/{a}/{s}"]=gate
            continue
        for p in POOLS:
            pin(eligible["cells"][f"{m}/{p}"]["receipt"])
        resident={}
        try:
            with timed("readout_train",m):
                budget=DiskGuard()
                card=inputs["models"][m]
                resident=configure(m,card,budget)
                for s in SEEDS:
                    r=card["initial"][str(s)]
                    pilot.mask_smoke(pilot.load_checkpoint(pin(r,False),r["sha256"])["head"])
                for a in ARMS:
                    for s in SEEDS:
                        k=f"{m}/{a}/{s}"
                        try:
                            result[k]=train_cell(m,a,s,card,tr["weights"],resident,b,d,pairs,budget)
                        except (OSError,ValueError,RuntimeError) as exc:
                            result[k]=failure(exc)
                            print("A_HEAD_BLOCKED",k,result[k],flush=True)
        except (OSError,ValueError,RuntimeError) as exc:
            for a in ARMS:
                for s in SEEDS:
                    result.setdefault(f"{m}/{a}/{s}",failure(exc))
        finally:
            resident.clear()
            gc.collect()
            torch.cuda.empty_cache()
    check(len(result)==18,"Planned full head matrix")
    n=sum(x["status"]=="COMPLETE" for x in result.values())
    seal(RUNLOG,{"status":"TRAINING_ROSTER_SEALED","trained_count":n,"cells":result,"train_sha256":sha(TRAIN),"finished":now()})
    print("A_TRAINED_HEADS",n,sha(RUNLOG),flush=True)


def freeze_selected():
    tr=locked(TRAIN)
    inp=locked(INPUT,tr["input_sha256"])
    done=read_json(RUNLOG)
    check(done["train_sha256"]==sha(TRAIN),"Training run provenance for selection")
    if SELECTED.exists():
        locked(SELECTED)
        return
    b=arrays(pin(inp["binding"]))
    d=Development(b)
    pairs=training_pairs(b)
    initial_scores={}
    results={}
    for k,r in done["cells"].items():
        if r["status"]!="COMPLETE":
            results[k]=r
            continue
        out=read_json(pin(r["receipt"]))
        check({x:y for x,y in r.items() if x!="receipt"}==out,"Per-head sealed run receipt")
        ck=pin(r["checkpoint"])
        folder=ck.parent.parent
        trace=[]
        for i,h in enumerate(r["record_sha256"]):
            epoch=folder/f"epoch_{i:02d}"
            check(sha(epoch/"record.json")==h,"Epoch record hash")
            row=pilot.read_epoch(epoch,r["identity"])
            src=arrays(epoch/"dev_scores.npz")
            train=arrays(epoch/"train_scores.npz")
            check(all(d.point(src[v])[0]==row["dev"][v] and pairs.pair_macro(train[v])==row["train"][v]["pair_macro"]
                      for v in VIEWS),"CPU replay of epoch development and training predictions")
            check(row["selection"]==sum(row["dev"][v]["pair_macro"] for v in VIEWS)/len(VIEWS),"Exact prelocked selection")
            if i==0:
                key=(r["identity"]["model"],r["identity"]["seed"])
                digests={f"dev_{v}":array_sha(src[v]) for v in VIEWS}|{f"train_{v}":array_sha(train[v]) for v in VIEWS}
                check(initial_scores.setdefault(key,digests)==digests,"Verified identical epoch0 across both arms")
                state=pilot.load_checkpoint(epoch/"checkpoint.pt",row["files"]["checkpoint.pt"])
                check(pilot.tensor_hashes(state["head"])==r["identity"]["initial_tensors"],"Epoch0 checkpoint tensors")
            trace.append(row)
        sel=pilot.selected_epoch(trace)
        check(sel==r["selected_epoch"] and ck.parent.name==f"epoch_{sel:02d}" and
              all(not pilot.done(trace[:n]) for n in range(1,len(trace))) and pilot.done(trace),
              "Earliest selection and frozen stopping rule")
        results[k]={"status":"COMPLETE","checkpoint":r["checkpoint"],"epoch":sel,"epochs_trained":len(trace)-1,
                    "params":r["params"],"dev_scores_sha256":trace[sel]["files"]["dev_scores.npz"]}
    seal(SELECTED,{"status":"FROZEN_BEFORE_NEW_HEAD_TARGET_SCORING","sealed_taipei":now(),"trained_count":done["trained_count"],
                  "train_sha256":sha(TRAIN),"eval_sha256":sha(EVAL),"training_manifest_sha256":sha(RUNLOG),"cells":results})
    print("A_CHECKPOINTS_FROZEN",sha(SELECTED),flush=True)



@torch.inference_mode()
def target_scores(heads, data, off, mask, view, budget, batch):
    split=mask["offsets"]
    pos=mask[view]
    scores={k:[] for k in heads}
    for i in range(0,len(off)-1,batch):
        budget.check()
        j=min(i+batch,len(off)-1)
        n=np.diff(split[i:j+1])
        index=np.repeat(off[i:j],n)+pos[split[i]:split[j]]
        valid=np.arange(int(n.max()))[None,:]<n[:,None]
        x=torch.from_numpy(data[index]).cuda().float()
        valid=torch.from_numpy(valid).cuda()
        for k,mod in heads.items():
            scores[k].append(mod(x,valid).cpu().numpy())
    out={k:np.concatenate(x) for k,x in scores.items()}
    check(all(x.shape==(len(off)-1,) and x.dtype==np.float32 and np.isfinite(x).all() for x in out.values()),"Sparse scoring for all frozen candidates")
    return out


def group_score(m,p,v,rows,raw,off,mask,target,e,c,started,heads,budget):
    q=D/m/p/v
    index=q/"RECEIPT.json"
    if index.exists():
        rec=read_json(index)
        check(rec["selected_sha256"]==sha(SELECTED) and rec["eval_stats_sha256"]==sha(EVAL),"Existing target receipt")
        pin(rec["scores"])
        return {"receipt":ref(index)}
    require_disk()
    q.mkdir(parents=True,exist_ok=True)
    result=target_scores(heads,raw,off,mask,v,budget,e["score_batch_candidates"])
    f=q/"scores.npz"
    if f.exists():
        other=arrays(f)
        check(set(result)==set(other) and all(np.array_equal(result[k],other[k]) for k in result),"Immutable partially sealed scores")
    else:
        with tempfile.TemporaryDirectory(prefix=".scores-",dir=q) as tmp:
            dest=Path(tmp)/f.name
            save_arrays(dest,**result)
            os.rename(dest,f)
    rec={
        "status":"SIX_STREAMS_SEALED","model":m,"pool":p,"view":v,"candidates":target["candidate_rows"],
        "candidate_order_sha256":target["candidate_order_sha256"],"cache_sha256":c["values"]["sha256"],
        "mask_sha256":target["mask"]["sha256"],"candidate_token_plan_sha256":target["token_plan"]["sha256"],
        "eval_stats_sha256":sha(EVAL),"selected_sha256":sha(SELECTED),
        "state_vectors":int(mask["offsets"][-1]),"fp16_bytes":int(mask["offsets"][-1])*c["shape"][1]*2,
        "state_fraction":float(mask["offsets"][-1]/off[-1]),"stream_count":len(result),"seconds":time.monotonic()-started,
        "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"scores":ref(f),
        "stream_sha256":{k:array_sha(x) for k,x in result.items()},
        "checkpoints":{k:row["checkpoint"]["sha256"] for k,row in rows.items()},
    }
    seal(index,rec)
    print("A_TARGET_VIEW_SEALED",m,p,v,len(result),rec["scores"]["sha256"],flush=True)
    return {"receipt":ref(index)}


def score():
    if SCORED.exists():
        print("A_SCORES_ALREADY_SEALED",sha(SCORED),flush=True)
        return
    sel=locked(SELECTED)
    e=locked(EVAL,sel["eval_sha256"])
    inp=locked(INPUT,e["input_sha256"])
    r1=locked(RESTORED,e["raw_manifest_sha256"])
    check(sha(TRAIN)==sel["train_sha256"] and read_json(REPLAY)["raw_manifest_sha256"]==sha(RESTORED),"Final frozen provenance")
    gpu_ready()
    budget=DiskGuard()
    views={}
    model_status={}
    pool_status={}
    for m in MODELS:
        rows={f"{a}_{s}":sel["cells"][f"{m}/{a}/{s}"] for a in ARMS for s in SEEDS}
        flags=[x for x in rows.values() if x["status"]!="COMPLETE"]
        if flags:
            model_status[m]=flags[0]
            pool_status[m]={p:flags[0] for p in POOLS}
            continue
        heads={}
        pool_status[m]={}
        try:
            pilot.WIDTH=inp["models"][m]["model"]["width"]
            for k,spec in rows.items():
                z=pilot.load_checkpoint(pin(spec["checkpoint"],False),spec["checkpoint"]["sha256"])
                check(z["epoch"]==spec["epoch"],"Frozen selected checkpoint epoch")
                layer=pilot.LME()
                layer.load_state_dict(z["head"],strict=True)
                layer.requires_grad_(False).eval().cuda()
                check(sum(x.numel() for x in layer.parameters())==spec["params"],"Shared target readout count")
                heads[k]=layer
            for p in POOLS:
                t=inp["models"][m]["targets"][p]
                c=r1["cells"][f"{m}/{p}"]
                try:
                    with timed("target_scoring",m,p):
                        raw,offset=validate_cache(c,t,False)
                        mask=arrays(pin(t["mask"]))
                        torch.cuda.reset_peak_memory_stats()
                        for view in VIEWS:
                            views[f"{m}/{p}/{view}"]=group_score(m,p,view,rows,raw,offset,mask,t,e,c,time.monotonic(),heads,budget)
                    pool_status[m][p]={"status":"COMPLETE"}
                except (OSError,RuntimeError,ValueError) as exc:
                    pool_status[m][p]=failure(exc)
        except (OSError,RuntimeError,ValueError) as exc:
            for p in POOLS:
                pool_status[m].setdefault(p,failure(exc))
        finally:
            heads.clear()
            gc.collect()
            torch.cuda.empty_cache()
        model_status[m]=next((z for z in pool_status[m].values() if z["status"]!="COMPLETE"),{"status":"COMPLETE"})
    entries=len(views)*6
    seal(SCORED,{"status":"COMPLETE" if entries==72 else "INCOMPLETE","scoring_count":entries,"cells":views,
                 "models":model_status,"pool_status":pool_status,"selected_sha256":sha(SELECTED),"eval_stats_sha256":sha(EVAL),
                 "generator_forwards":0,"sealed_taipei":now()})
    print("A_TARGET_STREAMS",entries,sha(SCORED),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("freeze","train","select","score"))
    {"freeze":freeze,"train":run_train,"select":freeze_selected,"score":score}[p.parse_args().stage]()
