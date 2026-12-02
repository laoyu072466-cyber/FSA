from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from r1code import r4_llama as base
from r1code import r6_layer_sensitivity as r6
from r1code import cl_ldsv_p0 as p0
from vfrm.heads import trainable_parameter_count
from vfrm.sc_grouping import answer_group_key

V2_ROOT = p0.V2_ROOT
R1_ROOT = p0.R1_ROOT
MODEL_ROOT = p0.MODEL_ROOT
PROTOCOL_SHA = p0.PROTOCOL_SHA
SUBSETS_SHA = p0.SUBSETS_SHA
DEPTHS = p0.DEPTHS
SEEDS = p0.SEEDS
ALPHAS = tuple(round(x / 10.0, 1) for x in range(11))
SUPPLEMENTAL = (("1p5b", "math"), ("7b", "gsm8k"))
FULL_CELLS = (("1p5b", "gsm8k"), ("1p5b", "math"), ("7b", "gsm8k"), ("7b", "math"))
SPECS = {
    "1p5b": {"label":"Qwen2.5-Math-1.5B", "hidden_size":1536,
              "r3_namespace":"qwen25math_multidepth_1p5b", "v2_namespace":"qwen25math_1p5b"},
    "7b": {"label":"Qwen2.5-Math-7B", "hidden_size":3584,
            "r3_namespace":"qwen25math_multidepth_7b", "v2_namespace":"qwen25math_7b"},
}

LR = base.LEARNING_RATE
WD = base.WEIGHT_DECAY
PAIR_BATCH = base.PAIR_BATCH_SIZE
MAX_EPOCHS = base.MAX_EPOCHS
PATIENCE = base.PATIENCE
GRAD_CLIP = base.GRADIENT_CLIP


def cache_dir(scale: str, dataset: str, split: str, depth: int) -> Path:
    if split not in ("train", "val"):
        raise RuntimeError(f"P1-A forbids non-train/val split: {split}")
    spec = SPECS[scale]
    if depth == 21:
        return V2_ROOT / "caches" / spec["v2_namespace"] / f"{dataset}_{split}"
    return R1_ROOT / "caches" / spec["r3_namespace"] / f"block_{depth:02d}" / f"{dataset}_{split}"


class MultiCache:
    def __init__(self, scale: str, dataset: str, split: str):
        self.scale, self.dataset, self.split = scale, dataset, split
        self.caches = {d: r6.Cache(cache_dir(scale, dataset, split, d), d) for d in DEPTHS}
        ref = self.caches[14]
        self.metadata, self.lengths, self.hidden_size = ref.metadata, ref.lengths, ref.hidden_size
        ref_offsets = np.asarray(ref.offsets)
        ref_ids = [(base.problem_key(x["problem_id"]), int(x["candidate_index"]), int(x["label"])) for x in ref.metadata]
        for depth in DEPTHS[1:]:
            cur = self.caches[depth]
            ids = [(base.problem_key(x["problem_id"]), int(x["candidate_index"]), int(x["label"])) for x in cur.metadata]
            if ids != ref_ids or not np.array_equal(np.asarray(cur.offsets), ref_offsets):
                raise RuntimeError(f"cross-depth alignment mismatch {scale}/{dataset}/{split}/d{depth}")
            if cur.hidden_size != self.hidden_size:
                raise RuntimeError("cross-depth hidden-size mismatch")

    def sequence(self, depth: int, row: int) -> np.ndarray:
        return self.caches[depth].sequence(row)
def collate_multi(cache: MultiCache, rows: Sequence[int]):
    return p0.collate_multi(cache, rows)


def run_paths(scale: str, dataset: str, seed: int) -> dict[str, Path]:
    root = R1_ROOT / "checkpoints" / "cl_ldsv_p1_val" / scale / dataset / f"seed_{seed}"
    return {"root":root, "best":root/"best.pt", "last":root/"last.pt",
            "result":root/"run_result.json",
            "log":R1_ROOT/"logs"/"cl_ldsv_p1_val"/f"{scale}_{dataset}_seed_{seed}.jsonl"}


def write_history(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    base.atomic_text(path, "".join(json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False)+"\n" for x in rows))


def checkpoint_payload(head, optimizer, scale, dataset, seed, epoch, history, best_epoch, best_macro, best_micro, stale):
    spec = SPECS[scale]
    return {"schema_version":"SGLDSV_CL_LDSV_P1A_CHECKPOINT_V1", "stage":"CL-LDSV-P1A",
            "condition":"full validation matrix supplement", "scale":scale, "dataset":dataset,
            "backbone":spec["label"], "hidden_size":spec["hidden_size"], "depths":list(DEPTHS),
            "method":"cl_ldsv", "seed":seed, "epoch":epoch, "head_state_dict":head.state_dict(),
            "optimizer_state_dict":optimizer.state_dict(), "history":history,
            "best_epoch":best_epoch, "best_val_pair_macro":best_macro, "best_val_pair_micro":best_micro,
            "stale_epochs":stale, "protocol_sha256":PROTOCOL_SHA, "selection_metric":"val_pair_macro",
            "tie_break":"earliest_epoch", "evaluation_split":"val", "test_accessed":False}


def score_head(cache: MultiCache, head: p0.CLLDSVHead, device: torch.device, batch_size: int = 32) -> np.ndarray:
    out = np.empty(len(cache.metadata), dtype=np.float64)
    head.eval()
    with torch.inference_mode():
        for start in range(0, len(cache.metadata), batch_size):
            end = min(len(cache.metadata), start + batch_size)
            hs, mask = collate_multi(cache, list(range(start, end)))
            hs = {d:h.to(device=device, dtype=torch.float32, non_blocking=True) for d,h in hs.items()}
            mask = mask.to(device=device, non_blocking=True)
            values = head(hs, mask)["score"].detach().cpu().to(torch.float64).numpy()
            if not np.isfinite(values).all():
                raise FloatingPointError("nonfinite CL-LDSV validation score")
            out[start:end] = values
    return out
def finalize(paths, state, scale, dataset, seed, train_stats, val_stats):
    best = torch.load(paths["best"], map_location="cpu", weights_only=False)
    if int(best["epoch"]) != int(state["best_epoch"]):
        raise RuntimeError("best checkpoint epoch mismatch")
    rec = {"status":"PASS", "schema_version":"SGLDSV_CL_LDSV_P1A_RUN_V1", "stage":"CL-LDSV-P1A",
           "condition":"full validation matrix supplement", "scale":scale, "dataset":dataset,
           "backbone":SPECS[scale]["label"], "depths":list(DEPTHS), "method":"cl_ldsv", "seed":seed,
           "trainable_parameters":state["parameter_count"], "train_pairs":train_stats,
           "validation_pairs":val_stats, "epochs_completed":len(state["history"]),
           "best_epoch":state["best_epoch"], "best_val_pair_macro":state["best_macro"],
           "best_val_pair_micro":state["best_micro"], "final_lambda":state["history"][-1]["lambda"],
           "protocol_sha256":PROTOCOL_SHA, "evaluation_split":"val", "test_accessed":False,
           "best_checkpoint":str(paths["best"]), "best_checkpoint_sha256":base.sha256_file(paths["best"]),
           "last_checkpoint":str(paths["last"]), "last_checkpoint_sha256":base.sha256_file(paths["last"]),
           "log_path":str(paths["log"]), "log_sha256":base.sha256_file(paths["log"]),
           "wall_seconds":sum(float(x["epoch_wall_seconds"]) for x in state["history"]),
           "early_stopped":len(state["history"]) < MAX_EPOCHS, "nan_count":0}
    base.atomic_json(paths["result"], rec)
    return rec


def train_one(scale: str, dataset: str, seed: int) -> dict[str, Any]:
    paths = run_paths(scale, dataset, seed)
    if paths["result"].is_file():
        r = json.loads(paths["result"].read_text())
        if r.get("status") == "PASS" and r.get("protocol_sha256") == PROTOCOL_SHA:
            print(f"SKIP completed {scale}/{dataset}/seed={seed}", flush=True); return r
        raise RuntimeError(f"inconsistent existing result {paths['result']}")
    train_cache, val_cache = MultiCache(scale,dataset,"train"), MultiCache(scale,dataset,"val")
    spec = SPECS[scale]
    for cache, split in ((train_cache,"train"),(val_cache,"val")):
        if cache.hidden_size != spec["hidden_size"] or len(cache.metadata) != base.EXPECTED_COUNTS[(dataset,split)]:
            raise RuntimeError(f"cache gate fail {scale}/{dataset}/{split}")
        base.validate_identity(cache.caches[21], dataset, split)
    train_pairs, train_stats = base.build_pairs(train_cache.metadata, seed)
    val_pairs, val_stats = base.build_pairs(val_cache.metadata, seed)
    device = torch.device("cuda:0"); base.seed_everything(seed)
    head = p0.CLLDSVHead(spec["hidden_size"]).to(device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WD)
    state = {"head":head,"optimizer":opt,"history":[],"best_epoch":0,"best_macro":-math.inf,
             "best_micro":-math.inf,"stale":0,"next_epoch":1,
             "parameter_count":trainable_parameter_count(head),"paths":paths}
    if paths["last"].is_file():
        ck = torch.load(paths["last"], map_location="cpu", weights_only=False)
        expected = (scale,dataset,seed,spec["hidden_size"],list(DEPTHS),PROTOCOL_SHA)
        observed = (ck.get("scale"),ck.get("dataset"),ck.get("seed"),ck.get("hidden_size"),ck.get("depths"),ck.get("protocol_sha256"))
        if observed != expected:
            raise RuntimeError(f"incompatible resume {paths['last']}")
        head.load_state_dict(ck["head_state_dict"]); opt.load_state_dict(ck["optimizer_state_dict"])
        state.update(history=list(ck["history"]), best_epoch=int(ck["best_epoch"]),
                     best_macro=float(ck["best_val_pair_macro"]), best_micro=float(ck["best_val_pair_micro"]),
                     stale=int(ck["stale_epochs"]), next_epoch=int(ck["epoch"])+1)
        if not paths["best"].is_file(): raise RuntimeError("resume missing best checkpoint")
    if state["stale"] >= PATIENCE or state["next_epoch"] > MAX_EPOCHS:
        return finalize(paths,state,scale,dataset,seed,train_stats,val_stats)
    for epoch in range(state["next_epoch"], MAX_EPOCHS+1):
        shuffled = list(train_pairs); random.Random(seed + epoch*1_000_003).shuffle(shuffled)
        head.train(); loss_sum=0.0; pair_count=0; t0=time.monotonic()
        for start in range(0,len(shuffled),PAIR_BATCH):
            batch=shuffled[start:start+PAIR_BATCH]
            rows=[p for p,_n,_k in batch]+[n for _p,n,_k in batch]
            hs,mask=collate_multi(train_cache,rows)
            hs={d:h.to(device=device,dtype=torch.float32,non_blocking=True) for d,h in hs.items()}
            mask=mask.to(device=device,non_blocking=True); n=len(batch)
            opt.zero_grad(set_to_none=True); scores=head(hs,mask)["score"]
            loss=F.softplus(-(scores[:n]-scores[n:])).mean()
            if not bool(torch.isfinite(loss)): raise FloatingPointError("nonfinite loss")
            loss.backward(); grad=torch.nn.utils.clip_grad_norm_(head.parameters(),GRAD_CLIP)
            if not bool(torch.isfinite(grad)): raise FloatingPointError("nonfinite grad")
            opt.step(); loss_sum += float(loss.detach().cpu())*n; pair_count += n
            del hs,mask,scores,loss
        val_scores=score_head(val_cache,head,device,batch_size=32)
        macro,micro=base.pair_metrics_selection(val_scores,val_pairs); elapsed=time.monotonic()-t0
        rec={"scale":scale,"dataset":dataset,"method":"cl_ldsv","seed":seed,"epoch":epoch,
             "train_loss":loss_sum/pair_count,"val_pair_macro":macro,"val_pair_micro":micro,
             "lambda":float(head.lambda_local.detach().cpu()),"lr":LR,"epoch_wall_seconds":elapsed}
        state["history"].append(rec); improved=macro>state["best_macro"]
        if improved:
            state["best_epoch"]=epoch; state["best_macro"]=macro; state["best_micro"]=micro; state["stale"]=0
        else: state["stale"]+=1
        payload=checkpoint_payload(head,opt,scale,dataset,seed,epoch,state["history"],state["best_epoch"],state["best_macro"],state["best_micro"],state["stale"])
        base.atomic_torch(paths["last"],payload)
        if improved: base.atomic_torch(paths["best"],payload)
        write_history(paths["log"],state["history"])
        print(f"EPOCH {scale}/{dataset}/cl_ldsv/seed={seed} {epoch}/{MAX_EPOCHS} val_macro={macro:.8f}",flush=True)
        if state["stale"]>=PATIENCE:
            print(f"EARLY_STOP {scale}/{dataset}/seed={seed} stale={state['stale']}",flush=True); break
        torch.cuda.empty_cache()
    return finalize(paths,state,scale,dataset,seed,train_stats,val_stats)
def require_p0_go() -> dict[str, Any]:
    path = R1_ROOT / "manifests" / "CL_LDSV_P0" / "stage_manifest.json"
    if not path.is_file():
        raise RuntimeError("P0 terminal manifest missing")
    x = json.loads(path.read_text())
    if x.get("status") != "PASS" or x.get("decision") != "GO" or x.get("test_accessed") is not False:
        raise RuntimeError("P0 GO gate failed")
    if not x.get("readonly_after", {}).get("unchanged", False):
        raise RuntimeError("P0 readonly gate failed")
    return x


def checkpoint_record(scale: str, dataset: str, seed: int) -> tuple[Path, dict[str, Any]]:
    if (scale,dataset) == ("1p5b","gsm8k"):
        paths = p0.run_paths("gsm8k", seed)
    elif (scale,dataset) == ("7b","math"):
        paths = p0.run_paths("math", seed)
    else:
        paths = run_paths(scale,dataset,seed)
    r = json.loads(paths["result"].read_text())
    if r.get("status") != "PASS" or r.get("test_accessed") is not False:
        raise RuntimeError(f"invalid frozen val result {paths['result']}")
    if not paths["best"].is_file() or r.get("best_checkpoint_sha256") != base.sha256_file(paths["best"]):
        raise RuntimeError(f"checkpoint hash mismatch {paths['best']}")
    return paths["best"], r


def minmax(x: np.ndarray) -> np.ndarray:
    lo,hi=float(x.min()),float(x.max())
    return np.zeros_like(x,dtype=np.float64) if hi<=lo else (x.astype(np.float64)-lo)/(hi-lo)


def problem_rows(metadata: Sequence[dict[str, Any]]) -> dict[str, list[int]]:
    grouped: dict[str,list[int]] = {}
    for i,row in enumerate(metadata):
        grouped.setdefault(base.problem_key(row["problem_id"]),[]).append(i)
    for key in grouped:
        grouped[key].sort(key=lambda i:int(metadata[i]["candidate_index"]))
    return grouped


def fused_best8(cache: MultiCache, canonical: Sequence[dict[str, Any]], scores: np.ndarray,
                subset_manifest: dict[str, Any], dataset: str, alpha: float) -> float:
    groups=problem_rows(cache.metadata); labels=np.asarray([int(x["label"]) for x in cache.metadata],dtype=np.int8)
    can_by_id={(base.problem_key(x["problem_id"]),int(x["candidate_index"])):x for x in canonical}
    vals=[]
    for prob in subset_manifest["datasets"][dataset]["problems"]:
        rows=groups[prob["problem_key"]]
        for subset in prob["subsets_8"]:
            sel=[rows[i] for i in subset]
            verifier=minmax(scores[sel])
            answers=[answer_group_key(can_by_id[(prob["problem_key"],int(cache.metadata[r]["candidate_index"]))]) for r in sel]
            counts=Counter(answers); vote=minmax(np.asarray([counts[a]/len(sel) for a in answers],dtype=np.float64))
            fused=alpha*verifier+(1.0-alpha)*vote; top=np.flatnonzero(fused==fused.max())
            vals.append(float(labels[np.asarray(sel)[top]].mean()))
    return float(np.mean(vals))
def full_validation_summary() -> list[dict[str, Any]]:
    rows=[]
    for scale,dataset in FULL_CELLS:
        vals=[]
        for seed in SEEDS:
            _p,r=checkpoint_record(scale,dataset,seed); vals.append(float(r["best_val_pair_macro"]))
        rows.append({"scale":scale,"dataset":dataset,"n":3,
                     "seed_42":vals[0],"seed_123":vals[1],"seed_456":vals[2],
                     "val_pair_macro_mean":statistics.mean(vals),"val_pair_macro_std":statistics.stdev(vals)})
    return rows


def freeze_alpha() -> dict[str, Any]:
    subset_path=R1_ROOT/"manifests"/"r9_e8_validation_subsets_seed2024.json"
    subsets=json.loads(subset_path.read_text())
    if subsets.get("status") != "FROZEN" or subsets.get("test_accessed") is not False or subsets.get("seed") != 2024:
        raise RuntimeError("validation subset manifest invalid")
    device=torch.device("cuda:0"); grid=[]; selections=[]; sources=[]
    for scale,dataset in FULL_CELLS:
        cache=MultiCache(scale,dataset,"val"); canonical=base.read_canonical(dataset,"val")
        base.validate_identity(cache.caches[21],dataset,"val",canonical)
        seed_scores={}
        for seed in SEEDS:
            path,_r=checkpoint_record(scale,dataset,seed); payload=torch.load(path,map_location="cpu",weights_only=False)
            head=p0.CLLDSVHead(SPECS[scale]["hidden_size"]).to(device=device,dtype=torch.float32)
            head.load_state_dict(payload["head_state_dict"],strict=True)
            seed_scores[seed]=score_head(cache,head,device,batch_size=32)
            sources.append({"scale":scale,"dataset":dataset,"seed":seed,"path":str(path),"sha256":base.sha256_file(path)})
            del head; torch.cuda.empty_cache()
        alpha_means={}
        for alpha in ALPHAS:
            values=[]
            for seed in SEEDS:
                v=fused_best8(cache,canonical,seed_scores[seed],subsets,dataset,alpha)
                values.append(v); grid.append({"scale":scale,"dataset":dataset,"seed":seed,"alpha":alpha,"val_fused_best_at_8":v})
            alpha_means[alpha]=statistics.mean(values)
        best=max(alpha_means.values()); chosen=min(a for a,v in alpha_means.items() if math.isclose(v,best,rel_tol=0.0,abs_tol=1e-15))
        selections.append({"scale":scale,"dataset":dataset,"alpha":chosen,"val_fused_best_at_8_seed_mean":best,
                           "svamp_inherits":dataset=="gsm8k"})
    out=R1_ROOT/"analysis"/"cl_ldsv_p1_val"; base.atomic_csv(out/"alpha_grid.csv",list(grid[0]),grid)
    manifest={"status":"FROZEN","schema_version":"SGLDSV_CL_LDSV_P1A_ALPHA_V1","created_utc":base.utc_now(),
              "method":"cl_ldsv","alpha_grid":list(ALPHAS),
              "definition":"alpha*minmax(CL-LDSV)+(1-alpha)*minmax(answer vote share)",
              "selection_metric":"validation fused Best@8 mean over seeds 42/123/456 and 50 frozen subsets",
              "tie_break":"smaller alpha","validation_subset_seed":2024,"test_accessed":False,
              "svamp_rule":"inherits same-scale GSM8K alpha","selections":selections,"source_checkpoints":sources,
              "validation_subsets_path":str(subset_path),"validation_subsets_sha256":base.sha256_file(subset_path),
              "protocol_sha256":PROTOCOL_SHA}
    mp=R1_ROOT/"manifests"/"CL_LDSV_P1"/"alpha_selection_frozen.json"; base.atomic_json(mp,manifest)
    return manifest
def preflight() -> dict[str, Any]:
    p0m=require_p0_go()
    if base.sha256_file(V2_ROOT/"configs"/"protocol_frozen.json") != PROTOCOL_SHA: raise RuntimeError("protocol drift")
    if base.sha256_file(V2_ROOT/"analysis"/"frozen_subsets.json") != SUBSETS_SHA: raise RuntimeError("subsets drift")
    records=[]
    for scale,dataset in SUPPLEMENTAL:
        for split in ("train","val"):
            mc=MultiCache(scale,dataset,split)
            if mc.hidden_size != SPECS[scale]["hidden_size"] or len(mc.metadata) != base.EXPECTED_COUNTS[(dataset,split)]:
                raise RuntimeError("supplemental cache gate failed")
            base.validate_identity(mc.caches[21],dataset,split)
            for d in DEPTHS:
                mp=cache_dir(scale,dataset,split,d)/"cache_manifest.json"
                records.append({"scale":scale,"dataset":dataset,"split":split,"depth":d,"path":str(mp),"sha256":base.sha256_file(mp),
                                "source":"V2_READONLY_REFERENCE" if d==21 else "R3_CACHE"})
    before={"stage":"CL-LDSV-P1A","status":"PASS","created_utc":base.utc_now(),"p0_manifest_sha256":base.sha256_file(R1_ROOT/"manifests"/"CL_LDSV_P0"/"stage_manifest.json"),
            "p0_decision":p0m["decision"],"supplemental_runs":6,"test_accessed":False,"protocol_sha256":PROTOCOL_SHA,
            "v2":base.metadata_snapshot(V2_ROOT),"models":base.metadata_snapshot(MODEL_ROOT),"cache_inputs":records}
    base.atomic_json(R1_ROOT/"status"/"cl_ldsv_p1a_preflight.json",before)
    base.atomic_json(R1_ROOT/"status"/"cl_ldsv_p1a_status.json",{"stage":"CL-LDSV-P1A","status":"RUNNING","phase":"supplemental-validation",
                     "completed_runs":0,"logical_runs":6,"test_accessed":False,"updated_utc":base.utc_now()})
    print("CL_LDSV_P1A_PREFLIGHT_PASS",flush=True); return before


def readonly_after(before: dict[str, Any]) -> dict[str, Any]:
    after={"v2":base.metadata_snapshot(V2_ROOT),"models":base.metadata_snapshot(MODEL_ROOT),
           "protocol_sha256":base.sha256_file(V2_ROOT/"configs"/"protocol_frozen.json")}
    diff={k:{"before":before.get(k),"after":after.get(k)} for k in ("v2","models","protocol_sha256") if before.get(k)!=after.get(k)}
    after["unchanged"]=not diff; after["differences"]=diff
    base.atomic_json(R1_ROOT/"status"/"cl_ldsv_p1a_readonly_after.json",after)
    if diff: raise RuntimeError(f"readonly drift {diff}")
    return after


def run_all() -> None:
    started=time.monotonic(); before=preflight(); results=[]
    for scale,dataset in SUPPLEMENTAL:
        for seed in SEEDS:
            results.append(train_one(scale,dataset,seed))
            base.atomic_json(R1_ROOT/"status"/"cl_ldsv_p1a_status.json",{"stage":"CL-LDSV-P1A","status":"RUNNING","phase":"supplemental-validation",
                             "completed_runs":len(results),"logical_runs":6,"current_scale":scale,"current_dataset":dataset,"current_seed":seed,
                             "test_accessed":False,"updated_utc":base.utc_now()})
    if len(results)!=6 or any(x.get("status")!="PASS" for x in results): raise RuntimeError("P1-A supplemental runs incomplete")
    summary=full_validation_summary(); out=R1_ROOT/"analysis"/"cl_ldsv_p1_val"
    base.atomic_csv(out/"full_matrix_val_pair_macro.csv",list(summary[0]),summary)
    alpha=freeze_alpha(); after=readonly_after(before)
    manifest={"status":"PASS","schema_version":"SGLDSV_CL_LDSV_P1A_STAGE_V1","stage":"CL-LDSV-P1A","completed_utc":base.utc_now(),
              "supplemental_runs":6,"full_matrix_cells":4,"seeds":list(SEEDS),"depths":list(DEPTHS),"test_accessed":False,
              "method_frozen":True,"alpha_selection_status":alpha["status"],"alpha_manifest":str(R1_ROOT/"manifests"/"CL_LDSV_P1"/"alpha_selection_frozen.json"),
              "readonly_after":after,"protocol_sha256":PROTOCOL_SHA,"wall_seconds":time.monotonic()-started}
    mp=R1_ROOT/"manifests"/"CL_LDSV_P1"/"p1a_stage_manifest.json"; base.atomic_json(mp,manifest)
    base.atomic_json(R1_ROOT/"status"/"cl_ldsv_p1a_status.json",{"stage":"CL-LDSV-P1A","status":"PASS","phase":"complete",
                     "detail":"CL_LDSV_P1A_VAL_MATRIX_AND_ALPHA_FROZEN","completed_runs":6,"logical_runs":6,"test_accessed":False,"updated_utc":base.utc_now()})
    print("CL_LDSV_P1A_VAL_MATRIX_AND_ALPHA_FROZEN",flush=True)


if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--run",action="store_true"); ap.add_argument("--preflight-only",action="store_true"); a=ap.parse_args()
    if a.preflight_only: preflight()
    elif a.run: run_all()
    else: ap.error("choose --run or --preflight-only")
