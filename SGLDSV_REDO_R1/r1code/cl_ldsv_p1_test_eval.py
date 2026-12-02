from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from r1code import r4_llama as base
from r1code import r6_layer_sensitivity as r6
from r1code import cl_ldsv_p0 as p0
from r1code import cl_ldsv_p1_val as p1a
from r1code import common
from vfrm.sc_grouping import answer_group_key

V2_ROOT=p1a.V2_ROOT
R1_ROOT=p1a.R1_ROOT
MODEL_ROOT=p1a.MODEL_ROOT
PROTOCOL_SHA=p1a.PROTOCOL_SHA
SUBSETS_SHA=p1a.SUBSETS_SHA
DEPTHS=(14,21,28)
SEEDS=(42,123,456)
SCALES=("1p5b","7b")
DATASETS=("gsm8k","math","svamp")
BOOTSTRAP_REPS=10_000
BOOTSTRAP_SEED=2025
TEST_NS={"1p5b":"qwen25math_clp1_test_1p5b","7b":"qwen25math_clp1_test_7b"}
SPECS=p1a.SPECS


def test_cache_dir(scale: str, dataset: str, depth: int) -> Path:
    if depth==21:
        return V2_ROOT/"caches"/f"qwen25math_{scale}"/f"{dataset}_test"
    return R1_ROOT/"caches"/TEST_NS[scale]/f"block_{depth:02d}"/f"{dataset}_test"


class MultiCacheTest:
    def __init__(self, scale: str, dataset: str):
        self.scale,self.dataset=scale,dataset
        self.caches={d:r6.Cache(test_cache_dir(scale,dataset,d),d) for d in DEPTHS}
        ref=self.caches[14]; self.metadata=ref.metadata; self.lengths=ref.lengths; self.hidden_size=ref.hidden_size
        ids0=[(base.problem_key(x["problem_id"]),int(x["candidate_index"]),int(x["label"])) for x in ref.metadata]
        off0=np.asarray(ref.offsets)
        for d in DEPTHS[1:]:
            c=self.caches[d]; ids=[(base.problem_key(x["problem_id"]),int(x["candidate_index"]),int(x["label"])) for x in c.metadata]
            if ids!=ids0 or not np.array_equal(np.asarray(c.offsets),off0):
                raise RuntimeError(f"test cross-depth alignment mismatch {scale}/{dataset}/d{d}")
            if c.hidden_size!=self.hidden_size: raise RuntimeError("test hidden width mismatch")

    def sequence(self, depth: int, row: int) -> np.ndarray:
        return self.caches[depth].sequence(row)


def collate(cache: MultiCacheTest, rows: Sequence[int]):
    lengths=[int(cache.lengths[r]) for r in rows]; maxlen=max(lengths)
    mask=torch.zeros((len(rows),maxlen),dtype=torch.bool)
    hs={d:torch.zeros((len(rows),maxlen,cache.hidden_size),dtype=torch.float32) for d in DEPTHS}
    for i,(r,n) in enumerate(zip(rows,lengths)):
        mask[i,:n]=True
        for d in DEPTHS:
            hs[d][i,:n]=torch.from_numpy(np.array(cache.sequence(d,r),dtype=np.float32,copy=True))
    return hs,mask


def score_head(cache: MultiCacheTest, head: p0.CLLDSVHead, device: torch.device, batch_size: int=24) -> np.ndarray:
    out=np.empty(len(cache.metadata),dtype=np.float64); head.eval()
    with torch.inference_mode():
        for start in range(0,len(cache.metadata),batch_size):
            end=min(len(cache.metadata),start+batch_size); hs,mask=collate(cache,list(range(start,end)))
            hs={d:h.to(device=device,dtype=torch.float32,non_blocking=True) for d,h in hs.items()}; mask=mask.to(device=device,non_blocking=True)
            v=head(hs,mask)["score"].detach().cpu().double().numpy()
            if not np.isfinite(v).all(): raise FloatingPointError("nonfinite CL-LDSV test scores")
            out[start:end]=v
    return out
def require_entry() -> tuple[dict[str,Any],dict[str,Any]]:
    ep=R1_ROOT/"manifests"/"CL_LDSV_P1"/"test_extraction_manifest.json"
    ap=R1_ROOT/"manifests"/"CL_LDSV_P1"/"alpha_selection_frozen.json"
    if not ep.is_file() or not ap.is_file(): raise RuntimeError("test extraction/alpha manifest missing")
    ex=json.loads(ep.read_text()); alpha=json.loads(ap.read_text())
    if ex.get("status")!="PASS" or ex.get("test_accessed") is not True or ex.get("test_scored") is not False:
        raise RuntimeError("test extraction gate failed")
    if alpha.get("status")!="FROZEN" or alpha.get("test_accessed") is not False:
        raise RuntimeError("alpha freeze gate failed")
    return ex,alpha


def family_for(dataset: str) -> str:
    return "gsm8k" if dataset=="svamp" else dataset


def alpha_for(alpha_manifest: dict[str,Any], scale: str, dataset: str) -> float:
    fam=family_for(dataset)
    rows=[x for x in alpha_manifest["selections"] if x["scale"]==scale and x["dataset"]==fam]
    if len(rows)!=1: raise RuntimeError(f"alpha selection missing {scale}/{fam}")
    return float(rows[0]["alpha"])


def checkpoint_for(scale: str, dataset: str, seed: int) -> Path:
    fam=family_for(dataset); p,r=p1a.checkpoint_record(scale,fam,seed)
    if r.get("test_accessed") is not False: raise RuntimeError("training checkpoint test contamination")
    return p


def write_score(path: Path, cache: MultiCacheTest, dataset: str, scale: str, seed: int, values: np.ndarray, checkpoint: Path) -> None:
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_name(f".{path.name}.tmp.{os.getpid()}")
    header={"__metadata__":{"schema_version":"SGLDSV_CL_LDSV_P1B_SCORE_V1","method":"cl_ldsv","scale":scale,"dataset":dataset,
                            "seed":seed,"candidate_rows":len(cache.metadata),"source_checkpoint":str(checkpoint),
                            "source_checkpoint_sha256":base.sha256_file(checkpoint),"protocol_sha256":PROTOCOL_SHA,
                            "test_driven_selection":False}}
    with tmp.open("w",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(header,ensure_ascii=False,separators=(",",":"))+"\n")
        for meta,v in zip(cache.metadata,values):
            f.write(json.dumps({"dataset":dataset,"split":"test","problem_id":meta["problem_id"],"candidate_index":int(meta["candidate_index"]),
                                "method":"cl_ldsv","seed":seed,"score":float(v)},ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def minmax(x: np.ndarray) -> np.ndarray:
    lo,hi=float(x.min()),float(x.max())
    return np.zeros_like(x,dtype=np.float64) if hi<=lo else (x.astype(np.float64)-lo)/(hi-lo)


def tie_value(labels: np.ndarray, scores: np.ndarray) -> float:
    top=np.flatnonzero(scores==scores.max()); return float(labels[top].mean())
def eval_matrices(metadata: Sequence[dict[str,Any]], canonical: Sequence[dict[str,Any]], scores: np.ndarray,
                  frozen_dataset: dict[str,Any], alpha: float | None) -> tuple[np.ndarray,np.ndarray | None]:
    groups: dict[str,list[int]]=defaultdict(list)
    for i,row in enumerate(metadata): groups[base.problem_key(row["problem_id"])].append(i)
    for key in groups: groups[key].sort(key=lambda i:int(metadata[i]["candidate_index"]))
    raw=np.empty((len(frozen_dataset["problems"]),4),dtype=np.float64)
    fused=np.empty_like(raw) if alpha is not None else None
    for pi,prob in enumerate(frozen_dataset["problems"]):
        key=base.problem_key(prob["problem_id"]); rows=groups[key]
        labels=np.asarray([int(metadata[i]["label"]) for i in rows],dtype=np.int8)
        local=scores[np.asarray(rows,dtype=np.int64)]
        answers=[answer_group_key(canonical[i]) for i in rows]
        for mi,n in enumerate((2,4,8)):
            rv=[]; fv=[]
            for subset in prob["subsets"][str(n)]:
                idx=np.asarray(subset,dtype=np.int64); sv=local[idx]; lab=labels[idx]
                rv.append(tie_value(lab,sv))
                if fused is not None:
                    aa=[answers[i] for i in idx]; counts=Counter(aa)
                    vote=minmax(np.asarray([counts[a]/len(aa) for a in aa],dtype=np.float64))
                    fv.append(tie_value(lab,alpha*minmax(sv)+(1.0-alpha)*vote))
            raw[pi,mi]=float(np.mean(rv))
            if fused is not None: fused[pi,mi]=float(np.mean(fv))
        raw[pi,3]=tie_value(labels,local)
        if fused is not None:
            counts=Counter(answers); vote=minmax(np.asarray([counts[a]/len(answers) for a in answers],dtype=np.float64))
            fused[pi,3]=tie_value(labels,alpha*minmax(local)+(1.0-alpha)*vote)
    return raw,fused


def metric_fields(scale: str, cache21: common.HiddenCache, scores: np.ndarray) -> dict[str,Any]:
    return common.compute_v2_metrics(scale,cache21,scores)


def e8_competitor(scale: str, dataset: str) -> tuple[str,float]:
    p=R1_ROOT/"manifests"/"r9_e8_val_selection_frozen.json"; x=json.loads(p.read_text())
    fam=family_for(dataset)
    rows=[r for r in x["selections"] if r["scale"]==scale and r["family"]==fam]
    if len(rows)!=1: raise RuntimeError("E8 competitor selection missing")
    return rows[0]["competitor_method"],float(rows[0]["competitor"]["alpha"])


def bootstrap_difference(a: np.ndarray,b: np.ndarray,seed: int=BOOTSTRAP_SEED) -> dict[str,float]:
    if a.shape!=b.shape or a.ndim!=1: raise RuntimeError("bootstrap vector mismatch")
    rng=np.random.default_rng(seed); n=len(a); draws=np.empty(BOOTSTRAP_REPS,dtype=np.float64)
    for start in range(0,BOOTSTRAP_REPS,250):
        k=min(250,BOOTSTRAP_REPS-start); idx=rng.integers(0,n,size=(k,n),endpoint=False)
        draws[start:start+k]=(a[idx]-b[idx]).mean(axis=1)
    lo,hi=np.percentile(draws,[2.5,97.5]); left=(np.count_nonzero(draws<=0)+1)/(len(draws)+1); right=(np.count_nonzero(draws>=0)+1)/(len(draws)+1)
    return {"mean_delta":float(np.mean(a-b)),"ci95_low":float(lo),"ci95_high":float(hi),"p_two_sided":float(min(1.0,2*min(left,right)))}
def holm_adjust(values: list[float]) -> list[float]:
    order=sorted(range(len(values)),key=lambda i:values[i]); out=[0.0]*len(values); running=0.0; m=len(values)
    for rank,i in enumerate(order):
        running=max(running,min(1.0,(m-rank)*values[i])); out[i]=running
    return out


def run_all() -> None:
    started=time.monotonic(); extraction,alpha_manifest=require_entry()
    if base.sha256_file(V2_ROOT/"configs"/"protocol_frozen.json")!=PROTOCOL_SHA: raise RuntimeError("protocol drift")
    if base.sha256_file(V2_ROOT/"analysis"/"frozen_subsets.json")!=SUBSETS_SHA: raise RuntimeError("frozen subsets drift")
    before={"v2":base.metadata_snapshot(V2_ROOT),"models":base.metadata_snapshot(MODEL_ROOT),"created_utc":base.utc_now(),
            "alpha_manifest_sha256":base.sha256_file(R1_ROOT/"manifests"/"CL_LDSV_P1"/"alpha_selection_frozen.json"),
            "test_extraction_manifest_sha256":base.sha256_file(R1_ROOT/"manifests"/"CL_LDSV_P1"/"test_extraction_manifest.json")}
    base.atomic_json(R1_ROOT/"status"/"cl_ldsv_p1b_eval_before.json",before)
    frozen=json.loads((V2_ROOT/"analysis"/"frozen_subsets.json").read_text())
    device=torch.device("cuda:0"); per=[]; matrices={}; comparisons=[]
    for scale in SCALES:
        for dataset in DATASETS:
            cache=MultiCacheTest(scale,dataset); cache21=common.HiddenCache(scale,dataset,"test"); canonical=base.read_canonical(dataset,"test")
            base.validate_identity(cache.caches[21],dataset,"test",canonical)
            if len(cache.metadata)!=len(cache21.metadata): raise RuntimeError("layer21 metadata count mismatch")
            alpha=alpha_for(alpha_manifest,scale,dataset)
            for seed in SEEDS:
                ckpt=checkpoint_for(scale,dataset,seed); payload=torch.load(ckpt,map_location="cpu",weights_only=False)
                head=p0.CLLDSVHead(SPECS[scale]["hidden_size"]).to(device=device,dtype=torch.float32); head.load_state_dict(payload["head_state_dict"],strict=True)
                scores=score_head(cache,head,device,batch_size=24 if scale=="1p5b" else 12)
                sp=R1_ROOT/"scores"/"cl_ldsv_p1"/scale/dataset/f"{dataset}_test__cl_ldsv__seed_{seed}.jsonl"
                write_score(sp,cache,dataset,scale,seed,scores,ckpt)
                metrics=metric_fields(scale,cache21,scores); raw,fused=eval_matrices(cache.metadata,canonical,scores,frozen["datasets"][dataset],alpha)
                expected=np.asarray([metrics["best_at_2"],metrics["best_at_4"],metrics["best_at_8"],metrics["best_at_full"]],dtype=np.float64)
                if float(np.max(np.abs(raw.mean(axis=0)-expected)))>1e-12: raise RuntimeError("raw Best@N parity failed")
                matrices[(scale,dataset,"cl_raw",seed)]=raw; matrices[(scale,dataset,"cl_fused",seed)]=fused
                per.append({"scale":scale,"backbone":SPECS[scale]["label"],"dataset":dataset,"family":family_for(dataset),"seed":seed,"alpha":alpha,
                            "best_at_2":float(metrics["best_at_2"]),"best_at_4":float(metrics["best_at_4"]),"best_at_8":float(metrics["best_at_8"]),"best_at_full":float(metrics["best_at_full"]),
                            "pair_macro":float(metrics["pair_macro"]),"auroc_candidate":float(metrics["auroc_candidate"]),
                            "lm_pair_accuracy_macro":float(metrics["length_matched_pair_accuracy_macro"]),
                            "fused_best_at_2":float(fused[:,0].mean()),"fused_best_at_4":float(fused[:,1].mean()),
                            "fused_best_at_8":float(fused[:,2].mean()),"fused_best_at_full":float(fused[:,3].mean()),
                            "score_path":str(sp),"score_sha256":base.sha256_file(sp)})
                del head; torch.cuda.empty_cache()
            comp_method,comp_alpha=e8_competitor(scale,dataset)
            for seed in SEEDS:
                sg=common.load_score_vector(scale,dataset,"sg_ldsv",seed,cache21.metadata)
                sg_raw,_=eval_matrices(cache.metadata,canonical,sg,frozen["datasets"][dataset],None); matrices[(scale,dataset,"sg_raw",seed)]=sg_raw
                cv=common.load_score_vector(scale,dataset,comp_method,seed,cache21.metadata)
                _cr,cf=eval_matrices(cache.metadata,canonical,cv,frozen["datasets"][dataset],comp_alpha); matrices[(scale,dataset,"competitor_fused",seed)]=cf
            clraw=np.stack([matrices[(scale,dataset,"cl_raw",s)] for s in SEEDS]).mean(axis=0)[:,2]
            sgraw=np.stack([matrices[(scale,dataset,"sg_raw",s)] for s in SEEDS]).mean(axis=0)[:,2]
            clf=np.stack([matrices[(scale,dataset,"cl_fused",s)] for s in SEEDS]).mean(axis=0)[:,2]
            compf=np.stack([matrices[(scale,dataset,"competitor_fused",s)] for s in SEEDS]).mean(axis=0)[:,2]
            comparisons.append({"scale":scale,"dataset":dataset,"contrast":"CL-LDSV raw - SG-LDSV raw","comparator":"sg_ldsv","comparator_alpha":None,**bootstrap_difference(clraw,sgraw)})
            comparisons.append({"scale":scale,"dataset":dataset,"contrast":"CL-LDSV+SC - frozen best-head+SC","comparator":comp_method,"comparator_alpha":comp_alpha,**bootstrap_difference(clf,compf)})
            print(f"P1B_TEST_SCORE_PASS {scale}/{dataset} alpha={alpha} competitor={comp_method}@{comp_alpha}",flush=True)
    if len(per)!=18 or len(comparisons)!=12: raise RuntimeError("P1-B result grid incomplete")
    adjusted=holm_adjust([float(x["p_two_sided"]) for x in comparisons])
    for row,padj in zip(comparisons,adjusted): row["p_holm_12"]=padj
    summary=[]
    metrics=("best_at_2","best_at_4","best_at_8","best_at_full","pair_macro","auroc_candidate","lm_pair_accuracy_macro",
             "fused_best_at_2","fused_best_at_4","fused_best_at_8","fused_best_at_full")
    for scale in SCALES:
        for dataset in DATASETS:
            rows=[r for r in per if r["scale"]==scale and r["dataset"]==dataset]
            out={"scale":scale,"backbone":SPECS[scale]["label"],"dataset":dataset,"n":3,"alpha":rows[0]["alpha"]}
            for m in metrics:
                vals=[float(r[m]) for r in rows]; out[f"{m}_mean"]=statistics.mean(vals); out[f"{m}_std"]=statistics.stdev(vals)
            summary.append(out)
    outdir=R1_ROOT/"analysis"/"cl_ldsv_p1_test"; base.atomic_csv(outdir/"per_run_metrics.csv",list(per[0]),per)
    base.atomic_csv(outdir/"summary_metrics.csv",list(summary[0]),summary)
    base.atomic_csv(outdir/"paired_bootstrap.csv",list(comparisons[0]),comparisons)
    lines=["# CL-LDSV P1-B · frozen one-shot test","","> OVERALL_STATUS: **CL_LDSV_P1B_ONE_SHOT_TEST_PASS**","",
           "- Method architecture and all four cell checkpoints were frozen before test extraction.",
           "- SC alpha was selected on validation only; SVAMP inherits the same-scale GSM8K alpha.",
           "- Test extraction uses blocks 14/28; block21 remains a V2 read-only reference.",
           "- No test-driven architecture, checkpoint, layer, or alpha selection was performed.","",
           "## Main results","","| Scale | Dataset | Raw Best@8 mean±SD | Fused Best@8 mean±SD | Pair-Macro mean±SD | AUROC mean±SD |","|---|---|---:|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {r['scale']} | {r['dataset']} | {r['best_at_8_mean']:.6f} ± {r['best_at_8_std']:.6f} | {r['fused_best_at_8_mean']:.6f} ± {r['fused_best_at_8_std']:.6f} | {r['pair_macro_mean']:.6f} ± {r['pair_macro_std']:.6f} | {r['auroc_candidate_mean']:.6f} ± {r['auroc_candidate_std']:.6f} |")
    lines += ["","## Paired Best@8 contrasts (10k problem bootstrap; Holm over 12 frozen contrasts)","","| Scale | Dataset | Contrast | Delta | 95% CI | Holm p |","|---|---|---|---:|---:|---:|"]
    for r in comparisons:
        lines.append(f"| {r['scale']} | {r['dataset']} | {r['contrast']} | {r['mean_delta']:+.6f} | [{r['ci95_low']:+.6f}, {r['ci95_high']:+.6f}] | {r['p_holm_12']:.6g} |")
    report=R1_ROOT/"reports"/"CL_LDSV_P1"/"STAGE_REPORT_CL_LDSV_P1B_TEST.md"; base.atomic_text(report,"\n".join(lines)+"\n")
    after={"v2":base.metadata_snapshot(V2_ROOT),"models":base.metadata_snapshot(MODEL_ROOT),"protocol_sha256":base.sha256_file(V2_ROOT/"configs"/"protocol_frozen.json")}
    diff={k:{"before":before.get(k),"after":after.get(k)} for k in ("v2","models") if before.get(k)!=after.get(k)}
    if after["protocol_sha256"]!=PROTOCOL_SHA: diff["protocol_sha256"]={"after":after["protocol_sha256"]}
    after["unchanged"]=not diff; after["differences"]=diff; base.atomic_json(R1_ROOT/"status"/"cl_ldsv_p1b_eval_readonly_after.json",after)
    if diff: raise RuntimeError(f"readonly drift {diff}")
    manifest={"status":"PASS","schema_version":"SGLDSV_CL_LDSV_P1B_TEST_V1","stage":"CL-LDSV-P1B-TEST","completed_utc":base.utc_now(),
              "test_accessed":True,"test_scored":True,"test_driven_selection":False,"scales":list(SCALES),"datasets":list(DATASETS),"seeds":list(SEEDS),
              "raw_run_rows":len(per),"summary_rows":len(summary),"bootstrap_contrasts":len(comparisons),"bootstrap_replicates":BOOTSTRAP_REPS,"bootstrap_seed":BOOTSTRAP_SEED,
              "alpha_manifest_sha256":before["alpha_manifest_sha256"],"test_extraction_manifest_sha256":before["test_extraction_manifest_sha256"],
              "report_path":str(report),"report_sha256":base.sha256_file(report),"readonly_after":after,"protocol_sha256":PROTOCOL_SHA,"wall_seconds":time.monotonic()-started}
    mp=R1_ROOT/"manifests"/"CL_LDSV_P1"/"test_eval_manifest.json"; base.atomic_json(mp,manifest)
    base.atomic_json(R1_ROOT/"status"/"cl_ldsv_p1b_eval_status.json",{"stage":"CL-LDSV-P1B-TEST","status":"PASS","phase":"complete","detail":"CL_LDSV_P1B_ONE_SHOT_TEST_PASS","test_accessed":True,"test_scored":True,"updated_utc":base.utc_now(),"manifest":str(mp)})
    print("CL_LDSV_P1B_ONE_SHOT_TEST_PASS",flush=True); print(f"STAGE_REPORT={report}",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--run",action="store_true"); a=ap.parse_args()
    if not a.run: ap.error("choose --run")
    run_all()
