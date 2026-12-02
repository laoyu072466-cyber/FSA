"""Freeze dev-only numerical calibration, then restore just the authorized cache gaps."""
from __future__ import annotations

import argparse
import gc
import os
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from common18 import (
    INPUT, MODELS, POOLS, PROBE, RESERVE, RESTORE, RESTORED, ROOT, SEEDS, TASK_ID, VIEWS,
    Blocked, array_sha, arrays, check, failure, locked, now, pin, read_json, ref,
    require_disk, seal, sha, target57, timed,
)
from frozen_inputs import save_arrays
from score57 import BLOCK, FrozenSparse, Packed, capture_model, limited_pack


def gpu_ready():
    check(torch.cuda.is_available() and torch.cuda.device_count() == 1, "One authorized CUDA device")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False


def old_head_mode(key):
    if key.startswith("B_F_"):
        return VIEWS[0]
    if key.startswith("B_L_"):
        return VIEWS[1]
    return key.split("_")[0]


def native_heads(model):
    width = model["model"]["width"]
    return {k: FrozenSparse(width, torch.load(pin(r),map_location="cpu",weights_only=True)["head"]).cuda()
            for k,r in model["native_heads"].items()}


@torch.inference_mode()
def native_scores(heads, raw, offsets):
    by_view = defaultdict(dict)
    for k,v in heads.items():
        by_view[old_head_mode(k)][k] = v
    scores = {}
    for a in range(0,len(offsets)-1,BLOCK):
        b = min(a+BLOCK,len(offsets)-1)
        local = offsets[a:b+1] - offsets[a]
        data = raw[offsets[a]:offsets[b]]
        for view, models in by_view.items():
            d = Packed(data,local) if view=="F" else limited_pack(data,local,view)
            for lo in range(0,d.n,48):
                x, mask = d.batch(np.arange(lo,min(lo+48,d.n)))
                for k,head in models.items():
                    score = head(x,mask)[0].cpu().numpy()
                    scores.setdefault(k,[]).append(score)
    answer = {s:np.concatenate(v) for s,v in scores.items()}
    check(all(v.dtype == np.float32 and v.shape==(len(offsets)-1,) and np.isfinite(v).all() for v in answer.values()),
          "Finite archived head scores")
    return answer


def held_states(cap, plan, pad, anchors, batch):
    offsets = plan["response_offsets"]
    controls = {}
    for a in sorted({i//batch*batch for i in anchors}):
        z = min(a+batch,len(offsets)-1)
        _,_,out = cap.block(plan,pad,a,z,False,True)
        for i in anchors:
            if a <= i < z:
                controls[i] = out[offsets[i]-offsets[a]:offsets[i+1]-offsets[a]]
    return np.concatenate([controls[i] for i in anchors])


def dry_probe(m, fd, source, rows):
    data = source["models"][m]
    a = data["anchor"]
    plan = arrays(pin(a["plan"]))
    off = np.load(pin(a["raw"]["offsets"]),allow_pickle=False)
    check(np.array_equal(off,plan["response_offsets"]), "Task57 dev response offsets")
    check(a["raw"]["value"]["sha256"] == data["train_dev"]["val"]["values"]["sha256"], "Historical anchored dev tensor")
    archived = np.memmap(pin(a["raw"]["value"],False),dtype="<f2",mode="r",shape=tuple(a["raw"]["shape"]))
    ref_states = np.concatenate([archived[off[i]:off[i+1]] for i in rows])
    ref_offsets = np.r_[0,np.cumsum(np.diff(off)[list(rows)],dtype=np.int64)]
    cap = None
    with timed("probe",m):
        try:
            cap = capture_model({"models":{m:fd["models"][m]["backbone"]}},m)
            check(len(cap.hs)==28 and cap.width==data["model"]["width"], "Historical decoder layer geometry")
            main = held_states(cap,plan,a["pad_id"],rows,data["batch"])
            single = held_states(cap,plan,a["pad_id"],rows,1)
            check(main.shape == single.shape == ref_states.shape and main.dtype==np.float16 and
                  np.isfinite(main).all() and np.isfinite(single).all(), "Dev probe shape and dtype")
            if not np.array_equal(main,ref_states):
                raise Blocked("BLOCKED_LAYER_MISMATCH", "Block 28 FP16 differs on the original Task57 dev minibatch geometry")
            heads = native_heads(data)
            x,y,z = (native_scores(heads,h,ref_offsets) for h in (ref_states,main,single))
            r = {}
            for k in x:
                normal = float(np.max(np.abs(x[k]-y[k])))
                alternate = float(np.max(np.abs(x[k]-z[k])))
                scale = max(1.,float(np.max(np.abs(x[k]))))
                eps = 128*np.finfo(np.float32).eps*scale
                envelope = float(max(eps, 16*normal))
                check(np.array_equal(x[k],y[k]),"Exact native dev score in original geometry")
                r[k] = {"historical_geometry_max_abs":normal,"single_geometry_max_abs":alternate,
                        "calibration_scale":scale,"target_max_abs":envelope}
            check(len(rows)==5, "Prespecified dev anchors")
            archival = ROOT/"probe_scores"/f"{m}.npz"
            archival.parent.mkdir(exist_ok=True)
            if not archival.exists():
                save_arrays(archival,**{f"{p}_{k}":u for p,q in (("archive",x),("task57",y),("single",z)) for k,u in q.items()})
            float_diff = np.abs(single.astype(np.float32)-ref_states.astype(np.float32))
            return {"status":"PASS","rows":rows,"task57_batch":data["batch"],"shape":list(main.shape),
                    "archive_hash":array_sha(ref_states),"task57_geometry_hash":array_sha(main),"single_geometry_hash":array_sha(single),
                    "main_raw_bitwise":True,"single_max_hidden_abs":float(float_diff.max()),
                    "single_changed_hidden_fraction":float(np.count_nonzero(float_diff)/float_diff.size),
                    "readout_limits":r,"score_vectors":ref(archival)}
        finally:
            if cap is not None:
                cap.close()
            gc.collect()
            torch.cuda.empty_cache()


def probes():
    if PROBE.exists():
        print("R0_PROBE_REUSED",sha(PROBE),flush=True)
        return
    source = locked(INPUT)
    fd = target57()
    gpu_ready()
    status = {}
    for m in MODELS:
        if source["models"][m]["status"] != "READY":
            status[m] = source["models"][m]
            continue
        try:
            status[m] = dry_probe(m,fd,source,source["probes"])
        except (OSError, ValueError, RuntimeError) as exc:
            status[m] = failure(exc)
        print("R0_PROBE",m,status[m]["status"],status[m].get("detail",""),flush=True)
    seal(PROBE,{"input_lock_sha256":sha(INPUT),"tested_taipei":now(),"models":status,
                "code_sha256":{k:sha(ROOT/k) for k in ("common18.py","restore18.py")},
                "gpu":torch.cuda.get_device_name(),"torch":torch.__version__,"cuda":torch.version.cuda})


def freeze():
    source = locked(INPUT)
    probe = locked(PROBE)
    check(probe["input_lock_sha256"] == sha(INPUT), "Dev probe provenance")
    if RESTORE.exists():
        locked(RESTORE)
        return
    approved = {m: [p for p in POOLS if source["models"][m]["targets"][p]["mode"]=="RESTORE"]
                for m in MODELS if probe["models"][m]["status"]=="PASS"}
    required = sum(source["models"][m]["targets"][p]["bytes"] for m,ps in approved.items() for p in ps)
    stamp = {
        "id":TASK_ID,"status":"FROZEN_BEFORE_TARGET_STATE_EXTRACTION","sealed_taipei":now(),
        "input_sha256":sha(INPUT),"probe_sha256":sha(PROBE),
        "probes":source["probes"],"approved_target_forward":approved,"expected_missing":source["missing_plan"],
        "reuse_candidate":"LB/svamp (read-only Task44 P2/L1, no transformer forward)",
        "exact_new_raw_bytes":required,"free_bytes_at_freeze":require_disk(required+RESERVE),
        "floor_bytes":30*2**30,"write_reserve_bytes":RESERVE,
        "probe_to_replay_limit":"Per frozen head: max(16 × dev worst absolute error in the archived Task57 batch geometry, 128 × FP32 epsilon × dev amplitude). Singleton batching is a separate drift diagnostic. Formal extraction keeps the original Task57 batch and block sizes; Task44 P2/L1 used the archived Llama batch size 4 and right padding.",
        "superseded_zero_target_attempt":ref(ROOT/"attempts/pre_target_probe_01/RESTORE_PROTOCOL_LOCK.json"),
        "replay_metric_guard_pp":0.1,"replay_pair_sign_flip_fraction":0.0025,
        "replay_shape_dtype":"Exact full candidate ID order, FP32 native scores, no missing or nonfinite scores",
        "source_task57_sha256":source["task57_sha256"],
        "target_plans":{m:source["models"][m]["targets"] for m in approved},
        "source_runtime":"Original offline Python environment, Torch SDPA BF16, TF32 off",
        "generation":False,"use_cache":False,"decoder_block":28,"hook_index":27,"before_final_norm":True,
        "numeric_limits": {m:probe["models"][m]["readout_limits"] for m in approved},
        "code_sha256":{f:sha(ROOT/f) for f in ("common18.py","prepare18.py","restore18.py","TASK.md")},
    }
    seal(RESTORE,stamp)
    print("RESTORE_PROTOCOL_FROZEN",sha(RESTORE),required,flush=True)


def cache_meta(m,p,model,target,raw_ref,offsets,elapsed,batches,rows,peak,source):
    return {"status":"RAW_SEALED_FOR_NATIVE_REPLAY","model":m,"pool":p,
            "source":source,"plan":target["token_plan"],"offsets":offsets,
            "mask":target["mask"],"mask_arrays_sha256":target["mask_arrays_sha256"],
            "candidate_order_sha256":target["candidate_order_sha256"],"unlabeled_sha256":target["unlabeled_sha256"],
            "values":raw_ref,"shape":target["shape"],"dtype":"FP16","states_per_sparse_view":target["view_states"],
            "one_token_collisions":target["T1_candidates"],"candidate_rows":target["candidate_rows"],
            "decoder_batches":batches,"decoder_rows":rows,"extract_seconds":elapsed,
            "cuda_peak_bytes":peak,"backbone":model,"restore_lock_sha256":sha(RESTORE)}


def validate_cache(c, t, digest=True):
    check(c["shape"] == t["shape"] and c["values"]["bytes"] == t["bytes"] and
          c["candidate_order_sha256"] == t["candidate_order_sha256"] and c["restore_lock_sha256"] == sha(RESTORE),
          "Sealed raw extent and source identity")
    p = pin(c["values"],digest)
    rope = arrays(pin(t["token_plan"]))["response_offsets"]
    off = np.load(pin(c["offsets"]),allow_pickle=False)
    check(np.array_equal(rope,off), "Restored candidate offset bytes")
    m = arrays(pin(c["mask"]))
    check({k:array_sha(v) for k,v in m.items()}==t["mask_arrays_sha256"],"Sealed view positions")
    return np.memmap(p,dtype="<f2",mode="r",shape=tuple(c["shape"])), off


def build_cache(m,p,source,cap):
    target = source["targets"][p]
    path = ROOT/"caches"/m/p
    if (path/"RECEIPT.json").is_file():
        c = read_json(path/"RECEIPT.json")
        validate_cache(c,target)
        return c
    check(not path.exists(), f"No unsealed output at final path {path}")
    clock=time.monotonic()
    path.parent.mkdir(parents=True,exist_ok=True)
    plan = arrays(pin(target["token_plan"]))
    off = plan["response_offsets"]
    reused = target["mode"]=="REUSE"
    size = 0 if reused else target["bytes"]
    require_disk(size+RESERVE)
    work = Path(tempfile.mkdtemp(prefix=f".{p}.partial-",dir=path.parent))
    np.save(work/"offsets.npy",off,allow_pickle=False)
    off_ref = {**ref(work/"offsets.npy"),"path":str(path/"offsets.npy")}
    batches=rows=peak=0
    if reused:
        r = target["reuse"]
        raw = {**r["values"],"path":str(pin(r["values"]))}
        alias = arrays(pin(r["token_plan"]))
        check(all(np.array_equal(alias[k],plan[v]) for k,v in (("ids","ids"),("off","token_offsets"),
                  ("idx","response_indices"),("roff","response_offsets"))), "Historical LB SVAMP token, response and candidate plan")
        origin = "Task44 P2/L1 verified read-only reuse"
    else:
        target_path=work/"hidden.f16.mmap"
        states=np.memmap(target_path,dtype="<f2",mode="w+",shape=tuple(target["shape"]))
        torch.cuda.reset_peak_memory_stats()
        for a in range(0,target["candidate_rows"],BLOCK):
            end=min(a+BLOCK,target["candidate_rows"])
            require_disk((int(off[end])-int(off[a]))*target["shape"][1]*2)
            for i in range(a,end,source["batch"]):
                j=min(i+source["batch"],end)
                _,_,value=cap.block(plan,target["pad_id"],i,j,False,True)
                check(value.shape==(off[j]-off[i],target["shape"][1]) and value.dtype==np.float16 and
                      np.isfinite(value).all() and i==rows,"Contiguous frozen candidate token rows")
                states[off[i]:off[j]]=value
                batches+=1
                rows=j
            if a==0 or end==target["candidate_rows"] or a//BLOCK%12==11:
                print("R1_FORWARD",m,p,rows,target["candidate_rows"],round(time.monotonic()-clock,1),flush=True)
        check(rows==target["candidate_rows"] and int(off[-1])==len(states),"Full ordinal state coverage")
        states.flush()
        del states
        with target_path.open("rb") as handle:
            os.fsync(handle.fileno())
        check(target_path.stat().st_size==target["bytes"],"Raw file byte count")
        raw={**ref(target_path),"path":str(path/"hidden.f16.mmap")}
        origin = "Task57 frozen teacher-forced decoder block 28, no candidate generation"
        peak = torch.cuda.max_memory_allocated()
    result=cache_meta(m,p,source["model"],target,raw,off_ref,time.monotonic()-clock,batches,rows,peak,origin)
    seal(work/"RECEIPT.json",result)
    os.rename(work,path)
    validate_cache(result,target,False)
    return result


def run_restore():
    if RESTORED.exists():
        print("R1_MANIFEST_EXISTS",sha(RESTORED),flush=True)
        return
    gate = locked(RESTORE)
    v=locked(INPUT,gate["input_sha256"])
    probe=locked(PROBE,gate["probe_sha256"])
    for r in v["original_code"]:
        pin(r)
    fd=target57()
    gpu_ready()
    all_caches={}
    for m in MODELS:
        if probe["models"][m]["status"]!="PASS":
            for p in POOLS:
                all_caches[f"{m}/{p}"]={k:probe["models"][m][k] for k in ("status","detail")}
            continue
        card=v["models"][m]
        cap=None
        try:
            for p in POOLS:
                key=f"{m}/{p}"
                try:
                    cached = ROOT/"caches"/m/p/"RECEIPT.json"
                    if card["targets"][p]["mode"]=="RESTORE":
                        check(p in gate["approved_target_forward"][m],"No target forward outside the recovery roster")
                        if not cached.exists() and cap is None:
                            with timed("restore_load",m):
                                cap=capture_model({"models":{m:fd["models"][m]["backbone"]}},m)
                    with timed("reuse_cache" if card["targets"][p]["mode"]=="REUSE" else "restore_cache",m,p):
                        done=build_cache(m,p,card,cap)
                    all_caches[key]={**done,"receipt":ref(cached)}
                except (RuntimeError,OSError,ValueError) as exc:
                    all_caches[key]=failure(exc)
                    if cap is not None:
                        cap.close()
                        del cap
                        cap=None
                        gc.collect()
                        torch.cuda.empty_cache()
                print("R1_RAW_CACHE",key,all_caches[key]["status"],all_caches[key].get("detail",""),flush=True)
        finally:
            if cap is not None:
                cap.close()
            gc.collect()
            torch.cuda.empty_cache()
    seal(RESTORED,{"restore_lock_sha256":sha(RESTORE),"inputs_sha256":sha(INPUT),"cells":all_caches,"finished":now()})
    print("R1_RAW_CACHE_MANIFEST",sha(RESTORED),flush=True)


if __name__ == "__main__":
    a=argparse.ArgumentParser()
    a.add_argument("stage",choices=("probe","freeze","restore"))
    {"probe":probes,"freeze":freeze,"restore":run_restore}[a.parse_args().stage]()
