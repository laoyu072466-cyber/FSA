"""Freeze the v33 experiment, verify weight probes, and restore only missing target states."""
from __future__ import annotations

import argparse
import gc
import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from small33 import *
from archives33 import ARCHIVE, CLUE_SRC_URL, HS_SRC_URL, RM_MODELS, SG_SRC_URL
from prepare33 import PROBE_ROWS
from r1code.extraction_cde import load_model
import train18 as reuse
import vc_train as pilot

CACHES = ROOT/"TARGET_CACHE_RECEIPT.json"
PROBES = ROOT/"DEV_NUMERICAL_PROBES.json"
TRAINED = ROOT/"TRAINING_MANIFEST.json"
SCORE_RECEIPT = ROOT/"SCORES_COMPLETE.json"
GPU_ROOT = ROOT/"scores"


def freeze():
    inp=load_lock("inputs")
    if LOCKS["eval"].exists():
        for k in ("restore","methods","train","eval"):
            load_lock(k)
        return
    a=read_json(ARCHIVE)
    check(a["inputs_sha256"]==sha(LOCKS["inputs"]) and a["new_rm_forwards"]==0, "Verified historical methods before target work")
    state=read_json(pin(inp["archive_search"]))["targets"]
    required=sum(r.get("expected_bytes",0) for r in state.values())
    prepared={"small33.py","prepare33.py","archives33.py","gpu33.py","score33.py"}
    code={n:sha(ROOT/n) for n in sorted(prepared)}
    common={"input_lock_sha256":sha(LOCKS["inputs"]),"sealed_taipei":now(),"code_sha256":code}
    seal_lock("restore",{**common,"id":"v33 target response-only","targets":state,
        "floor_bytes":FLOOR,"cache_bytes":required,"free_before_target":require_space(required+2**30),
        "forward":"frozen BF16 SDPA right padding, no KV cache, fixed historical batch 4",
        "hook":27,"block":28,"after_final_norm":False,"cache_dtype":"FP16",
        "dev_probe":{"rows":list(PROBE_ROWS),"batch":4,"raw_max_abs":0,
                     "fp32_abs_tolerance":"128 × float32 epsilon × max(1, max archived absolute logit)"},
        "target_probe":{"rows":list(PROBE_ROWS),"cached_live_parity_tolerance":0,
                        "native_HSRM_replay_abs_limit":0.0002},
        "new_candidates":0,"max_runs":1})
    native = {
        "Endpoint":{"method":"archived Task32 Endpoint-32","layer":28,"label_supervision":"training-domain candidate correctness"},
        "Full-LME":{"method":"archived Task27 Full-LME, ordinary single-view training","layer":28,
                    "label_supervision":"training-domain candidate correctness"},
        "CL":{"method":"CLUE final-layer response-span adaptation","layer":28,"reference":CLUE_SRC_URL,
               "training":"class-wise means of raw last-minus-first, negative distance to success center; Task52"},
        "SG":{"method":"official SG-LDSV native-layer gate and adjacent transitions","layer":21,"reference":SG_SRC_URL,
              "training":"verified archived 1536-wide heads; registered raw score reuse"},
        "HS":{"method":"HSRM two-layer Transformer at historical step boundaries","layer":28,"reference":HS_SRC_URL,
              "training":"verified archived 1536-wide steps, 1000 training updates fixed; faithful labeled re-encoding adaptation"},
        "LiLaVe":{"method":"not in formal family","status":"NOT_COMPARABLE","detail":"No pinned matched 1.5B multi-layer evaluation artifact."},
    }
    seal_lock("methods",{**common,"archive_sha256":sha(ARCHIVE),"native":native,"rm":RM_MODELS,
         "external_family_scope":["CL","SG","HS"],"native_availability":{p:a["pools"][p]["native"] for p in POOLS},
         "forward_limit":{"rm":0,"candidates_generated":0,"new_native_heads":0}})
    old=read_json(PILOT/"PROTOCOL_LOCK.json")
    check(sha(PILOT/"PROTOCOL_LOCK.json")=="95e83f633e92fc76a3c3ae9f4b12aec3c593d146bc34252eed838915b5c690e8"
          and all(sha(PILOT/n)==h for n,h in old["code_sha256"].items()), "Unchanged original Pilot executable")
    recipe=old["training"]
    check([recipe[k] for k in ("batch_pairs","clip_norm","lr","weight_decay","max_epochs","patience","optimizer")]==
          [32,1.0,.001,.0001,5,2,"AdamW"],"Registered Pilot recipe")
    seal_lock("train",{**common,"optimizer":recipe,"weights":{"C0":0.,"C1":.1},"params":PARAMS,
             "loss":"Exact Pilot vcons pair loss, half sum of two mean softplus; C1 adds mean Huber(Head-Tail, delta=1)*0.1",
             "selection":"earliest max mean of both dev strict Pair-Macro, epochs 1..5, patience 2",
             "matrix":[f"{d}/{a}/{s}" for d in DOMAINS for a in ARMS for s in SEEDS],
             "pair_order":{d:v.get("pair_order_sha256") for d,v in inp["training"].items()},
             "archived_epoch0":{d:v.get("initial") for d,v in inp["training"].items()},"same_seed_arms_equal":True})
    cmp=("best","pair_macro","auroc")
    seal_lock("eval",{**common,"scoring_batch":48,"pools":PAPER_POOLS,"expected_streams":36,
         "bootstrap":{"draws":10000,"rng":"PCG64","seed":DRAWS,"unit":"original question with all 50 R9 groups, seed, view and method"},
         "ties":{"best":"fractional top ties","pair":"strict positive gap","AUROC":"half tie","disagreement":"both zero agree; one zero differs"},
         "primary":{"m":3,"members":[f"{p} C1-C0 mean H/T Pair-Macro" for p in POOLS]},
         "secondary":{"m":21,"members":[f"{p} {x}" for p in POOLS for x in (
              *[f"C1-C0 {v} {k}" for v in VIEWS for k in cmp],"C0-C1 sign disagreement")]},
         "external":{"m":18,"members":[f"{p} C1 {v} vs {m} Best" for p in POOLS for v in VIEWS for m in ("CL","SG","HS")]},
         "family_procedure":"two-sided percentile Bonferroni at total alpha=.05; unavailable entries stay NA with fixed m",
         "derived_intervals":"pointwise absolute 95%; other pairs exploratory and pointwise",
         "bench":{"domain":"gsm8k historical dev","candidate_ids":[i for i in range(0,256,8)],
                  "batch_sizes":[1,8],"warmup":3,"samples":24,"full_reencode":True}})
    print("V33_LOCKS_FROZEN",{k:sha(LOCKS[k]) for k in ("inputs","restore","methods","train","eval")},flush=True)


def ready_gpu():
    check(torch.cuda.is_available() and torch.cuda.device_count()==1,"One active AutoDL CUDA device")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    pilot.WIDTH=WIDTH
    reuse.ROOT=ROOT
    reuse.RUNS=ROOT/"runs"
    reuse.TRAIN=LOCKS["train"]


class Backbone:
    """Capture exactly the registered prenorm response states from the original decoder call."""
    def __init__(self,pad,layers=(28,)):
        self.model=load_model(MODEL,SimpleNamespace(label=REPO,num_blocks=28))
        check(self.model.config._attn_implementation=="sdpa" and self.model.config.hidden_size==WIDTH,"Loaded original BF16 SDPA model")
        self.pad=pad
        self.h={}
        self.handles=[self.model.model.layers[k-1].register_forward_hook(self.capture(k)) for k in layers]

    def capture(self,key):
        def hook(mod,args,out):
            h=out[0] if isinstance(out,tuple) else out
            check(h.dtype==torch.bfloat16,"The backbone emits frozen BF16")
            self.h[key]=h
        return hook

    @torch.inference_mode()
    def decode(self,plan,ii):
        ix=plan["token_offsets"]
        rx=plan["response_offsets"]
        lens=ix[ii+1]-ix[ii]
        L=int(lens.max())
        tokens=np.full((len(ii),L),self.pad,dtype=np.int64)
        att=np.arange(L)[None,:]<lens[:,None]
        pick=np.zeros_like(att)
        for j,i in enumerate(ii):
            tokens[j,:lens[j]]=plan["ids"][ix[i]:ix[i+1]]
            pick[j,plan["response_indices"][rx[i]:rx[i+1]]]=True
        self.h.clear()
        mask=torch.from_numpy(pick).cuda()
        self.model.model(input_ids=torch.from_numpy(tokens).cuda(),attention_mask=torch.from_numpy(att).cuda().long(),
                         use_cache=False,output_hidden_states=False,return_dict=True)
        result={k:v[mask].half().cpu().numpy() for k,v in self.h.items()}
        self.h.clear()
        return result

    def close(self):
        for h in self.handles:
            h.remove()
        self.model=None


def cuda_lme(r):
    t=pilot.LME()
    a=torch.load(pin(r),map_location="cpu",weights_only=True)
    t.load_state_dict(a["head"],strict=True)
    check(sum(v.numel() for v in t.parameters())==PARAMS,"207,317 shared head weights")
    return t.eval().requires_grad_(False).cuda()


def pack(raw,off,rows,mask=None,view=None):
    if mask is None:
        n=off[rows+1]-off[rows]
        left=off[rows]
        j=np.arange(int(n.max()))
        valid=j[None,:]<n[:,None]
        ix=(left[:,None]+j)[valid]
    else:
        sparse=mask["offsets"]
        n=sparse[rows+1]-sparse[rows]
        j=np.arange(int(n.max()))
        valid=j[None,:]<n[:,None]
        local=(sparse[rows,None]+j)[valid]
        ix=np.repeat(off[rows],n)+mask[view][local]
    return torch.from_numpy(raw[ix]).cuda().float(),torch.from_numpy(valid).cuda()


def kind_mask(off,mode):
    if mode=="E":
        return {"offsets":np.arange(len(off),dtype=np.int64),"E":np.diff(off)-1}
    return None


@torch.inference_mode()
def predict(heads,raw,off,mode,mask=None,rows=None,batch=48):
    if rows is None:
        rows=np.arange(len(off)-1)
    outputs={k:[] for k in heads}
    for a in range(0,len(rows),batch):
        x,valid=pack(raw,off,rows[a:a+batch],mask,mode)
        for k,h in heads.items():
            outputs[k].append(h(x,valid).cpu().numpy())
    out={k:np.concatenate(x) for k,x in outputs.items()}
    check(all(x.shape==(len(rows),) and np.isfinite(x).all() for x in out.values()),"Finite unpadded readout coverage")
    return out


def dev_probe(cap,card,domain):
    val=card["train_dev"]["val"]
    raw,off=memmap(val)
    plan=arrays(pin(val["tokens"]))
    ids=np.asarray(PROBE_ROWS,dtype=np.int64)
    samples={}
    for a in sorted({i//4*4 for i in PROBE_ROWS}):
        z=min(a+4,len(off)-1)
        v=cap.decode(plan,np.arange(a,z))[28]
        for i in ids[(ids>=a)&(ids<z)]:
            samples[int(i)]=v[off[i]-off[a]:off[i+1]-off[a]]
    extracted=np.concatenate([samples[i] for i in PROBE_ROWS])
    expected=np.concatenate([raw[off[i]:off[i+1]] for i in PROBE_ROWS])
    check(np.array_equal(extracted,expected),"Old training-side L28 states are bitwise across fixed historical batches")
    result={}
    # Match the archived readout kernel's batch geometry on the groups containing these rows.
    for mode in ("F","E"):
        h=cuda_lme(card["heads"][f"{mode}_42"])
        old=arrays(pin(card["heads"][f"{mode}_42"]["dev_archive"]))[mode]
        phases={}
        for a in sorted({i//48*48 for i in PROBE_ROWS}):
            rows=np.arange(a,min(a+48,len(off)-1))
            new=predict({mode:h},raw,off,mode,kind_mask(off,mode),rows)[mode]
            for j in ids[(ids>=a)&(ids<rows[-1]+1)]:
                phases[int(j)]=new[j-a]
        y=np.array([phases[i] for i in PROBE_ROWS])
        diff=float(np.max(np.abs(y-old[ids])))
        limit=float(128*np.finfo(np.float32).eps*max(1.,np.max(np.abs(old[ids]))))
        check(diff<=limit,f"Archived Task27/32 {domain} {mode} readout {diff} <= {limit}")
        result[mode]={"max_abs_error":diff,"limit":limit,"prior":old[ids].tolist(),"repr":y.tolist()}
    return {"status":"PASS","rows":list(PROBE_ROWS),"candidate_states_sha256":array_sha(extracted),
            "raw_bitwise":True,"historical_readout":result,"domain":domain}


def target_sample(h,raw,off,rows):
    short=np.concatenate([raw[off[i]:off[i+1]] for i in rows])
    at=np.r_[0,np.cumsum(np.diff(off)[rows],dtype=np.int64)]
    return {"state_hash":array_sha(short),"lme":predict({"score":h},short,at,"F")["score"].tolist()}


def restore_group(cap,p,card,asset,head):
    start=time.monotonic()
    root=ROOT/"caches"/PAPER_POOLS[p]
    ready=root/"RECEIPT.json"
    if ready.exists():
        old=read_json(ready)
        memmap(old,True)
        return {**old,"receipt":source(ready)}
    shape=card["shape"]
    plan=arrays(pin(card["tokens"]))
    off=plan["response_offsets"]
    batch=4; n=len(off)-1
    restored=asset["action"]=="RESTORE_MISSING_BLOCK28"
    originals=card.get("historical_block28") or {}
    old_hash=originals.get("files",{}).get("hidden.f16.mmap",{}).get("sha256")
    fwd=0; padded=0; fwd_sec=0.; live=None
    torch.cuda.reset_peak_memory_stats()
    if restored:
        require_space(asset["expected_bytes"]+128*2**20)
        root.parent.mkdir(exist_ok=True)
        check(not root.exists(),"No incomplete file at final path")
        dos=Path(tempfile.mkdtemp(prefix=f".{PAPER_POOLS[p]}.partial-",dir=root.parent))
        t=dos/"hidden.f16.mmap"
        raw=np.memmap(t,mode="w+",dtype="<f2",shape=tuple(shape))
        samples={}
        for a in range(0,n,batch):
            z=min(a+batch,n)
            if a%256==0:
                require_space()
            now_s=time.monotonic()
            value=cap.decode(plan,np.arange(a,z))[28]
            fwd_sec+=time.monotonic()-now_s
            check(value.shape==(int(off[z]-off[a]),WIDTH) and np.isfinite(value).all(),"Contiguous target FP16 states")
            for i in PROBE_ROWS:
                if a<=i<z:
                    samples[i]=value[off[i]-off[a]:off[i+1]-off[a]].copy()
            raw[off[a]:off[z]]=value
            fwd+=1
            ll=plan["token_offsets"][a:z+1]
            padded+=int(np.diff(ll).max())*(z-a)
            if a%2048==0 or z==n:
                print("V33_CACHE_PROGRESS",p,z,n,round(time.monotonic()-start,1),flush=True)
        raw.flush()
        del raw
        with t.open("rb") as handle:
            os.fsync(handle.fileno())
        r=source(t)
        check(r["bytes"]==asset["expected_bytes"],"FP16 sealed bytes")
        dense_ref=np.concatenate([samples[i] for i in PROBE_ROWS])
        off_ref=np.r_[0,np.cumsum(np.diff(off)[list(PROBE_ROWS)],dtype=np.int64)]
        live={"state_hash":array_sha(dense_ref),"lme":predict({"score":head},dense_ref,off_ref,"F")["score"].tolist()}
        stored=np.memmap(t,mode="r",dtype="<f2",shape=tuple(shape))
        check(live==target_sample(head,stored,off,np.asarray(PROBE_ROWS,dtype=np.int64)),
              "Atomic mmap numeric replay of frozen Task27 head against captured states")
        v={**r,"path":str(root/t.name)}
        rec={"status":"RESTORED","shape":shape,"values":v,"offsets":card["offsets_new"],"historical_sha256":old_hash,
             "raw_exact_legacy":old_hash==v["sha256"],"verification":live}
    else:
        check(asset["action"]=="REUSE_ARCHIVED_BLOCK28","Allowed target cache source")
        v=asset["values"]
        raw,offsets=memmap({"values":v,"offsets":asset["offsets"],"shape":shape},True)
        live=target_sample(head,raw,off,np.asarray(PROBE_ROWS,dtype=np.int64))
        root.mkdir(parents=True,exist_ok=False)
        dos=root
        rec={"status":"REUSED","shape":shape,"values":v,"offsets":asset["offsets"],"historical_sha256":old_hash,
             "raw_exact_legacy":old_hash==v["sha256"],"verification":live}
    rec.update(pool=p,forward_batches=fwd,forward_candidates=n if restored else 0,padded_tokens=padded,
               input_tokens=card["input_tokens"],forward_seconds=fwd_sec,extraction_total_seconds=time.monotonic()-start,
               peak_allocated_bytes=torch.cuda.max_memory_allocated(),layer=28,format="prenorm response-only FP16",
               tokenplan=card["tokens"],candidate_order=card["candidate_order"],lock_sha256=sha(LOCKS["restore"]))
    seal(dos/"RECEIPT.json",rec)
    if restored:
        os.rename(dos,root)
    print("V33_TARGET_CACHE_SEALED",p,rec["status"],"legacy_sha_match",rec["raw_exact_legacy"],flush=True)
    return {**rec,"receipt":source(ready)}


def restore():
    if CACHES.exists():
        print("V33_CACHE_REUSED",sha(CACHES),flush=True)
        return
    inp=load_lock("inputs")
    plan=load_lock("restore")
    load_lock("methods");load_lock("train");load_lock("eval")
    ready_gpu()
    for r in inp["model"]["files"].values():
        pin(r,False)
    from r1code.extraction_cde import load_tokenizer
    cap=Backbone(load_tokenizer(MODEL).pad_token_id)
    results={};probes={}
    try:
        for d,c in inp["training"].items():
            if "train_dev" not in c:
                probes[d]=c
                continue
            try:
                with gpu_session("dev_probe",d):
                    probes[d]=dev_probe(cap,c,d)
                print("V33_DEV_PROBE",d,probes[d]["historical_readout"],flush=True)
            except (OSError,RuntimeError,ValueError,KeyError) as exc:
                probes[d]=fail(exc)
                print("V33_DEV_PROBE_BLOCKED",d,probes[d],flush=True)
        seal(PROBES,{"identity_sha":sha(LOCKS["inputs"]),"probes":probes})
        for p in POOLS:
            d=DOMAIN[p]
            if probes[d]["status"]!="PASS":
                results[p]=probes[d]
                continue
            try:
                with gpu_session("cache",p):
                    head=cuda_lme(inp["training"][d]["heads"]["F_42"])
                    results[p]=restore_group(cap,p,inp["pools"][p],plan["targets"][p],head)
            except (OSError,RuntimeError,ValueError,KeyError) as exc:
                results[p]=fail(exc)
                print("V33_TARGET_CACHE_BLOCKED",p,results[p],flush=True)
    finally:
        cap.close()
        gc.collect()
        torch.cuda.empty_cache()
    seal(CACHES,{"pools":results,"restore_sha":sha(LOCKS["restore"]),"probe_sha":sha(PROBES)})
    print("V33_CACHES_DONE",sha(CACHES),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("freeze","restore"))
    {"freeze":freeze,"restore":restore}[cli.parse_args().stage]()
