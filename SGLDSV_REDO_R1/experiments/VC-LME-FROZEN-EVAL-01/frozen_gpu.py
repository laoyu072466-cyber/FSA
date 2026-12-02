"""Project frozen readout heads on Task57 FP16 response states, once per view."""
from __future__ import annotations
import os
import signal
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from frozen_inputs import (ARMS, DIAGNOSTICS, INPUTS, LOCK, MAX_SECONDS, PILOT, POOLS, ROOT, SEEDS, VIEWS,
                           WARN_SECONDS, arrays, atom_json, check, check_stat, now, opened,
                           read_json, save_arrays, sha)
from vc_train import (JointLME, ResidentViews, adapter_summary, count_tensors, load_checkpoint, predict)


SCORES = ROOT / "scores"
READY = ROOT / "GPU_PREFLIGHT.json"
SUMMARY = ROOT / "GPU_COMPLETE.json"


class GpuSession:
    def __init__(self):
        folder = ROOT / "gpu_sessions"
        folder.mkdir(exist_ok=True)
        self.elapsed_before = 0.
        for path in folder.glob("*.json"):
            prior = read_json(path)
            charged = prior["seconds"]
            if prior["status"] == "running":
                charged += 10.
            self.elapsed_before += charged
        self.file = folder / f"gpu-session-{time.time_ns()}-{os.getpid()}.json"
        self.start = time.monotonic()
        self.heartbeat = 0.
        self.warned = False
        self.check()

    def charge(self, status):
        with tempfile.TemporaryDirectory(prefix=".gpu-",dir=self.file.parent) as work:
            temp = Path(work)/self.file.name
            from frozen_inputs import write_json
            write_json(temp,{"status":status,"seconds":time.monotonic()-self.start,"pid":os.getpid(),"taipei":now()})
            os.replace(temp,self.file)

    def check(self):
        elapsed = time.monotonic()-self.start
        total = self.elapsed_before+elapsed
        check(total < MAX_SECONDS, "GPU hard budget exhausted")
        self.forecast(total)
        if elapsed >= self.heartbeat:
            self.charge("running")
            self.heartbeat = elapsed+10.

    def forecast(self, total):
        check(total < MAX_SECONDS,"Projected GPU usage at or over six hours")
        if total >= WARN_SECONDS and not self.warned:
            self.warned = True
            print("GPU_RESOURCE_WARNING estimated GPU hours",round(total/3600.,3),flush=True)


class TargetCache:
    """Read only indexed FP16 rows and transfer only effective selected states."""
    def __init__(self, pool, data):
        c = data["cache"]
        path = check_stat(c["value"])
        if "offsets" in c:
            offsets = np.load(check_stat(c["offsets"]),allow_pickle=False)
        else:
            from frozen_inputs import subkeys
            offsets = subkeys(check_stat(c["plan"]),("roff",))["roff"]
        check(sha(check_stat(data["token_plan"]))==data["token_plan"]["sha256"],f"Changed token plan {pool}")
        self.state = np.memmap(path,mode="r",dtype="<f2",shape=tuple(c["shape"]))
        self.raw_offset = offsets
        m = arrays(INPUTS/f"{pool}_positions.npz")
        self.selected = m["offsets"]
        self.indices = [m[view] for view in VIEWS]
        self.n = len(offsets)-1
        check(self.n == data["candidates"] and int(self.selected[-1]) == data["masks"]["states"] and
              np.array_equal(np.diff(self.selected),(np.diff(offsets)+3)//4),f"Changed target budget {pool}")

    def pack(self, ids, view):
        ids = np.asarray(ids,dtype=np.int64)
        k = self.selected[ids+1]-self.selected[ids]
        columns = np.arange(int(k.max()))
        keep = columns[None,:]<k[:,None]
        loc = (self.selected[ids,None]+columns)[keep]
        index = np.repeat(self.raw_offset[ids],k)+self.indices[view][loc]
        hidden = torch.from_numpy(self.state[index]).cuda().float()
        valid = torch.from_numpy(keep).cuda()
        return hidden,valid


def gpu_models(receipt):
    models = {}
    archive = read_json(PILOT/"inputs"/"receipt.json")["native"]
    for seed in SEEDS:
        native = archive[str(seed)]
        initial = load_checkpoint(native["initial"],native["initial_sha256"])["head"]
        for arm in ARMS:
            key = f"{arm}/{seed}"
            cp = receipt["checkpoints"][key]
            model = JointLME(initial,cp["rank"],seed)
            ckpt = load_checkpoint(cp["path"],cp["sha256"])
            check(ckpt["identity"]==cp["identity"] and ckpt["epoch"]==cp["epoch"],f"Selected weight {key}")
            model.load_state_dict(ckpt["head"],strict=True)
            check(sum(count_tensors(model).values())==cp["params"],f"Named parameter count {key}")
            models[key] = model.requires_grad_(False).eval().cuda()
    return models


@torch.inference_mode()
def development_replay(receipt, models, budget):
    old = read_json(PILOT/"inputs"/"receipt.json")
    lock = sha(LOCK)
    cache = ResidentViews("val",old["splits"]["val"],budget)
    per_cell = {}
    for key,model in models.items():
        expected = receipt["checkpoints"][key]
        ref = Path(expected["dev_scores"])
        check(sha(ref)==expected["dev_scores_sha256"],f"Archived Pilot dev scores: {key}")
        want = arrays(ref)
        got = predict(model,cache,budget)
        for i,view in enumerate(VIEWS):
            check(np.array_equal(got[i],want[view]), f"Pilot dev replay {key}/{view}: max error {np.max(abs(got[i]-want[view]))}")
        per_cell[key] = {"epoch":expected["epoch"],"checkpoint_sha256":expected["sha256"],
                         "dev_scores_sha256":expected["dev_scores_sha256"],"all_candidates_exact":True}
    del cache
    torch.cuda.empty_cache()
    device = torch.cuda.get_device_name()
    result = {"status":"24_PILOT_DEV_STREAMS_EXACT","lock_sha256":lock,"gpu":device,
              "same_device_model":device==receipt["pilot_gpu"],"torch":str(torch.__version__),
              "cuda":torch.version.cuda,"device_bytes":torch.cuda.get_device_properties(0).total_memory,
              "cells":per_cell,"adapters":{str(seed):adapter_summary(models[f"C3/{seed}"]) for seed in SEEDS}}
    if READY.exists():
        check(read_json(READY)==result,"Previous GPU preflight receipt changed")
    else:
        atom_json(READY,result)
    print("GPU_PREFLIGHT_PASS 24_DEV_STREAMS_EXACT",flush=True)


def expected_keys():
    return [f"{a}_{seed}" for seed in SEEDS for a in ARMS]+[f"C3_{mode}_{seed}" for seed in SEEDS for mode in DIAGNOSTICS]


@torch.inference_mode()
def score_view(pool,name,view,cache,models,policy,budget):
    folder = SCORES / pool
    folder.mkdir(parents=True,exist_ok=True)
    path = folder / name
    lock = sha(LOCK)
    keys = expected_keys()
    if path.exists():
        record = read_json(path/"receipt.json")
        check(record["lock_sha256"]==lock and record["pool"]==pool and record["view"]==name and
              record["candidates"]==cache.n and sorted(record["stream_sha256"])==sorted(keys) and
              record["file_sha256"]==sha(path/"streams.npz"), f"Archived scored view: {path}")
        print("VIEW_REUSED",pool,name,flush=True)
        return record
    batch = policy["scores"]["batch_candidates"]
    scores = np.empty((len(keys),cache.n),dtype=np.float32)
    begin = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    print("VIEW_SCORING",pool,name,cache.n,flush=True)
    for step,i in enumerate(range(0,cache.n,batch)):
        budget.check()
        stop = min(i+batch,cache.n)
        h,m = cache.pack(np.arange(i,stop),view)
        result, diagnostics = [],[]
        for key,model in models.items():
            if key.startswith("C3/"):
                z = model.pooled(h,m)
                result.append(model.rho(model.adapt(z,view)).flatten())
                diagnostics.extend((model.rho(model.adapt(z,1-view)).flatten(),model.rho(z).flatten()))
            else:
                result.append(model(h,m,view))
        scores[:,i:stop] = torch.stack([*result,*diagnostics]).cpu().numpy()
        if step==63:
            duration = time.monotonic()-begin
            # Conservative extrapolation to four equally long views and a full timing pass.
            budget.forecast(budget.elapsed_before+(time.monotonic()-budget.start)+
                            4*duration*max(x[3] for x in POOLS.values())/(stop)+90.)
    check(np.isfinite(scores).all(),f"Nonfinite target scores {pool}/{name}")
    from frozen_inputs import array_sha
    with tempfile.TemporaryDirectory(prefix=".view-",dir=folder) as temp:
        dest = Path(temp)
        values = dict(zip(keys,scores,strict=True))
        save_arrays(dest/"streams.npz",**values)
        record = {"lock_sha256":lock,"pool":pool,"view":name,"candidates":cache.n,"formal_streams":12,
                  "diagnostic_streams":6,"file_sha256":sha(dest/"streams.npz"),
                  "stream_sha256":{k:array_sha(v) for k,v in values.items()},"seconds":time.monotonic()-begin,
                  "allocated_peak_bytes":torch.cuda.max_memory_allocated(),
                  "reserved_peak_bytes":torch.cuda.max_memory_reserved(),"sealed_taipei":now()}
        from frozen_inputs import write_json
        write_json(dest/"receipt.json",record)
        os.rename(dest,path)
    print("VIEW_SEALED",pool,name,record["file_sha256"],f"{record['seconds']:.2f}s",flush=True)
    return record


@torch.inference_mode()
def timing(pool,cache,models,card,budget):
    path = SCORES / pool / "timing.json"
    lock = sha(LOCK)
    if path.exists():
        old = read_json(path)
        check(old["lock_sha256"]==lock and old["pool"]==pool, "Latency receipt identity")
        return old
    counts = {}
    from frozen_inputs import array_sha
    for bs in card["batches"]:
        i = tuple(POOLS).index(pool)
        rng = np.random.Generator(np.random.PCG64(card["planning_seed"]+100*i+bs))
        counts[bs] = rng.choice(cache.n,size=card["cases_per_panel"]*bs,replace=False).reshape(-1,bs)
    first = torch.cuda.Event(enable_timing=True)
    last = torch.cuda.Event(enable_timing=True)
    cells = []
    for arm in card["arm"]:
        for seed in card["seeds"]:
            head = models[f"{arm}/{seed}"]
            for view,name in enumerate(VIEWS):
                for n,batches in counts.items():
                    budget.check()
                    torch.cuda.synchronize()
                    base = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    pure_ms,warm_ms = [],[]
                    incremental_head = 0
                    warm_peak = base
                    for ids in batches:
                        # Warm the page cache, transfers, allocator, and readout for this exact batch.
                        for _ in range(card["warmups"]):
                            head(*cache.pack(ids,view),view).cpu()
                        h,mask = cache.pack(ids,view)
                        start_mem = torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                        for _ in range(card["repeats"]):
                            first.record()
                            z = head(h,mask,view)
                            last.record()
                            last.synchronize()
                            pure_ms.append(first.elapsed_time(last))
                            del z
                        incremental_head = max(incremental_head,torch.cuda.max_memory_allocated()-start_mem)
                        del h,mask
                        torch.cuda.reset_peak_memory_stats()
                        for _ in range(card["repeats"]):
                            t=time.perf_counter_ns()
                            head(*cache.pack(ids,view),view).cpu()
                            warm_ms.append((time.perf_counter_ns()-t)/1e6)
                        warm_peak = max(warm_peak,torch.cuda.max_memory_allocated())
                    cells.append({"arm":arm,"seed":seed,"view":name,"batch":n,"latency_pure_ms":pure_ms,
                                  "latency_warm_ms":warm_ms,"cases_sha256":array_sha(batches),
                                  "pure_incremental_peak_bytes":incremental_head,
                                  "warm_incremental_peak_bytes":warm_peak-base,"warm_absolute_peak_bytes":warm_peak})
    result = {"lock_sha256":lock,"pool":pool,"cells":cells}
    atom_json(path,result)
    print("TIMING_SEALED",pool,len(cells),flush=True)
    return result


def main():
    if SUMMARY.exists():
        check(read_json(SUMMARY)["lock_sha256"]==sha(LOCK),"Existing GPU complete lock")
        print("GPU_COMPLETE_ALREADY_SEALED",flush=True)
        return
    policy,receipt = opened()
    check(torch.cuda.is_available() and torch.cuda.device_count()==1,"Expected one visible scoring GPU")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    budget = GpuSession()

    def stop(signum,_):
        raise InterruptedError(f"Received signal {signum}")
    signal.signal(signal.SIGTERM,stop)
    try:
        models = gpu_models(receipt)
        development_replay(receipt,models,budget)
        SCORES.mkdir(exist_ok=True)
        scoring = {}
        timings = {}
        for pool in POOLS:
            raw = TargetCache(pool,policy["pools"][pool])
            for view,name in enumerate(VIEWS):
                scoring[f"{pool}/{name}"] = score_view(pool,name,view,raw,models,policy,budget)
            timing(pool,raw,models,policy["cost"],budget)
            timing_path = SCORES / pool / "timing.json"
            timings[pool] = sha(timing_path)
            del raw
        budget.charge("complete")
        atom_json(SUMMARY,{"status":"48_MAIN_24_DIAGNOSTIC_STREAMS_SEALED","lock_sha256":sha(LOCK),
                           "completed_taipei":now(),"gpu_preflight_sha256":sha(READY),
                           "scores":scoring,"timings":timings,"session":budget.file.name,
                           "transformer_forwards":0,"trained_heads":0})
    except BaseException:
        budget.charge("failed")
        raise
    print("FROZEN_GPU_COMPLETE 48_MAIN 24_DIAGNOSTIC",flush=True)


if __name__=="__main__":
    main()
