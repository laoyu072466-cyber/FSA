import gc
import hashlib
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

import preflight_1p5b as pre

HERE=pre.HERE
CACHE=HERE/"raw_cache"
BLOCK=28
HIDDEN=1536
BATCH=4
SHARD=256
check,read,sha,atomic=pre.check,pre.read,pre.sha,pre.atomic


def hash_span(array):
    return hashlib.sha256(memoryview(np.asarray(array)).cast("B")).hexdigest()


def copy_sidecar(source,destination,digest):
    if not destination.exists():
        tmp=destination.with_name("."+destination.name+".pending")
        shutil.copyfile(source,tmp)
        check(sha(tmp)==digest,"raw sidecar copy differs")
        tmp.replace(destination)
    check(sha(destination)==digest,"raw sidecar differs")


def ordered_samples(extractor,head,group,folder):
    saved={}
    details=[]
    for a in sorted({i-i%BATCH for i in group["refs"]}):
        b=min(a+BATCH,len(group["rows"]))
        f=folder/f"sample_{a:05d}.npy"
        sig=f.with_suffix(".json")
        lengths=group["lengths"][a:b].tolist()
        if f.exists() and sig.exists():
            check(sha(f)==read(sig)["sha256"],"saved sample hash differs")
            matrix=np.load(f,allow_pickle=False)
            raw=np.split(matrix,np.cumsum(lengths)[:-1])
        else:
            raw=extractor.batch(group,a,b)
        check([len(x) for x in raw]==lengths,"real token lengths differ")
        current_g,current_s=pre.score_paths(head,*pre.collate(raw,lengths))
        original=[np.zeros_like(z) for z in raw]
        for ref,p in group["refs"].items():
            if a<=ref<b:
                original[ref-a]=np.load(p,allow_pickle=False)
        orig_g,orig_s=pre.score_paths(head,*pre.collate(original,lengths))
        for ref,p in group["refs"].items():
            if a<=ref<b:
                i=ref-a
                x,y=raw[i].astype(np.float32),original[i].astype(np.float32)
                rel=float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-12))
                gerr=float((current_g[i]-orig_g[i]).abs().max())
                serr=float((current_s[i]-orig_s[i]).abs())
                check(rel<=0.02 and torch.allclose(current_g[i],orig_g[i],rtol=1e-4,atol=1e-5)
                      and torch.allclose(current_s[i],orig_s[i],rtol=1e-4,atol=1e-5),
                      f"historical sample {ref} differs: hidden={rel}, gS={gerr}, s0={serr}")
                details.append({"row":ref,"hidden_relative_error":rel,"gS_max_abs":gerr,"s0_abs":serr,
                                "historical_sample_sha256":sha(p)})
        if not(f.exists() and sig.exists()):
            tmp=f.with_name("."+f.name+".pending")
            with tmp.open("wb") as h:
                np.save(h,np.concatenate(raw),allow_pickle=False)
                h.flush()
                os.fsync(h.fileno())
            tmp.replace(f)
            atomic(sig,{"sha256":sha(f),"start":a,"stop":b})
        saved[a]=f
    check(len(details)==3,"wrong number of historical samples")
    return saved,details


def raw_group(extractor,group,folder,samples):
    offsets=group["offsets"]
    n=len(group["rows"])
    shape=(int(offsets[-1]),HIDDEN)
    needed=shape[0]*shape[1]*2
    final=folder/"hidden.f16.mmap"
    partial=folder/"hidden.f16.mmap.partial"
    path=final if final.is_file() else partial
    if not path.exists():
        with path.open("xb") as h:
            os.posix_fallocate(h.fileno(),0,needed)
            h.flush()
            os.fsync(h.fileno())
    check(path.stat().st_size==needed,"MATH output allocation has wrong size")
    mapped=np.memmap(path,dtype="<f2",mode="r" if path==final else "r+",shape=shape)
    saved=[]
    for a in range(0,n,SHARD):
        b=min(a+SHARD,n)
        leaf=folder/f"shard_{a//SHARD:05d}.json"
        region=mapped[offsets[a]:offsets[b]]
        if leaf.is_file():
            r=read(leaf)
            check((r["start"],r["stop"],r["bytes"],r["sha256"])==(a,b,region.nbytes,hash_span(region)),
                  f"previous completed MATH raw shard {a}:{b} differs")
        else:
            check(path==partial,"finalized raw file lacks shard proof")
            digest=hashlib.sha256()
            for i in range(a,b,BATCH):
                j=min(i+BATCH,b)
                z=np.load(samples[i],allow_pickle=False) if i in samples else np.concatenate(extractor.batch(group,i,j))
                check(z.dtype==np.float16 and z.shape==(int(offsets[j]-offsets[i]),HIDDEN)
                      and np.isfinite(z).all(),f"nonfinite or invalid hidden block {i}:{j}")
                digest.update(memoryview(z).cast("B"))
                mapped[offsets[i]:offsets[j]]=z
            mapped.flush()
            with path.open("rb") as fp:
                os.fsync(fp.fileno())
            h=hash_span(region)
            check(h==digest.hexdigest(),f"new MATH shard {a}:{b} readback differs")
            r={"start":a,"stop":b,"bytes":region.nbytes,"sha256":h}
            atomic(leaf,r)
        saved.append(r)
        del region
        print("TASK27_MATH_RAW_SHARD_PASS",folder.name,f"{b}/{n}",flush=True)
    del mapped
    if path==partial:
        partial.replace(final)
    hs=sha(final)
    return {"path":str(final.relative_to(HERE)),"shape":list(shape),"bytes":needed,"sha256":hs,
            "historical_raw_sha256":group["proof"]["historical_raw_sha256"],
            "bitwise_matches_historical_raw":hs==group["proof"]["historical_raw_sha256"],
            "offsets_sha256":group["proof"]["offsets_sha256"],"candidate_meta_sha256":group["proof"]["candidate_meta_sha256"],
            "shards":saved,"rows":n}


class LegacyReadCache:
    def __init__(self,path,group):
        self.offsets=group["offsets"]
        self.lengths=group["lengths"]
        self.metadata=group["rows"]
        self.hidden_size=HIDDEN
        self.matrix=np.memmap(path,dtype="<f2",mode="r",shape=(int(self.offsets[-1]),HIDDEN))

    def sequence(self,row):
        a,b=self.offsets[row:row+2]
        return self.matrix[a:b]


def replay_val(head,group,record,head_ref):
    source=LegacyReadCache(HERE/record["path"],group)
    scores=pre.original.score_all(source,head,pre.DEVICE)
    pairs,stats=pre.original.base.build_pairs(group["rows"],42)
    ref_path=pre.ROOT/"experiments/AIJ-Task09-Three-Seed-Replication/math_seed42_pairs.json"
    frozen=read(ref_path)
    check(frozen["validation_identities"]==[list(x) for x in pairs] and frozen["validation"]==stats,
          "MATH historical validation pair identities differ")
    macro,micro=pre.original.base.pair_metrics_selection(scores,pairs)
    check((macro,micro)==(head_ref["val_pair_macro"],head_ref["val_pair_micro"]),
          f"new MATH raw misses historical Single validation: macro={macro}, micro={micro}")
    r9=pre.ROOT/"manifests/r9_e8_validation_subsets_seed2024.json"
    check(sha(r9)==pre.R9_SHA,"original R9 differs")
    plan=pre.r9_plan(group,read(r9)["datasets"]["math"])
    check(plan.shape==(158,50,8),"MATH R9 question/candidate counts differ")
    val=scores[plan]
    top=val==val.max(-1,keepdims=True)
    labels=np.asarray([k[4] for k in group["keys"]],dtype=np.int8)
    best8=float(((top*labels[plan]).sum(-1)/top.sum(-1)).mean(1).mean())
    path=HERE/"math_single_historical_val_scores.npz"
    pre.assets.atomic_npz(path,{"score":scores,"label":labels,"split":np.asarray("val"),"seed":np.asarray(42)})
    print("TASK27_MATH_HISTORICAL_VAL_PASS",macro,micro,best8,flush=True)
    return {"pair_macro":macro,"pair_micro":micro,"best8":best8,"auroc":pre.auroc(labels,scores),
            "scores_sha256":sha(path),"head_sha256":head_ref["checkpoint_sha256"],"r9_sha256":sha(r9)}


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    check(torch.cuda.is_available() and pre.SPEC.batch_size==BATCH and pre.SPEC.hidden_size==HIDDEN
          and pre.SPEC.num_blocks==BLOCK,"the authorized backbone configuration differs")
    check(pre.MODEL.resolve()==Path("/root/autodl-tmp/model/Qwen2.5-Math-1.5B"),"local model path differs")
    pf_path=HERE/"preflight_manifest.json"
    pf=read(pf_path)
    check(pf["status"]=="MATH_RAW_MISSING" and pf["test_accessed"] is False
          and pf["sources"]["preflight_sha256"]==sha(pre.__file__)
          and pf["sources"]["cde_sha256"]==sha(pre.assets.cde.__file__),"previous preflight evidence differs")
    frozen_gsm=HERE/"gsm8k/result_manifest.json"
    g=read(frozen_gsm)
    check(sha(frozen_gsm)=="08abf0c1dfab04aaaae75200aac80b61eebf4118bff1e70a4e9b67da6b00f3fd"
          and (g["status"],g["training_runs"],g["test_accessed"])==("PASS",9,False)
          and all(sha(frozen_gsm.parent/f)==h for f,h in g["outputs"].items()),"finished GSM8K evidence differs")
    groups={s:pre.identity("math",s,n) for s,n in pre.SCOPE["math"].items()}
    head,head_ref=pre.historical_head("math")
    metadata=pre.assets.cde.model_metadata(pre.MODEL)
    check(metadata["config_sha256"]==pf["model_config_sha256"] and metadata["tokenizer_files"]==pf["tokenizer_files"],
          "historical tokenizer/model metadata differ")
    for s,data in groups.items():
        old=pf["groups"]["math"][s]
        check(all(data["proof"][k]==old[k] for k in ("expected_bytes","shape","candidates",
                  "historical_raw_sha256","historical_manifest_sha256","offsets_sha256","candidate_meta_sha256",
                  "historical_samples_sha256")),"historical MATH identity differs")
        check(len({k[2] for k in data["keys"]})==(1418 if s=="train" else 158),"canonical MATH question count differs")
    reservations=sum(v["proof"]["expected_bytes"] for v in groups.values() if not v["proof"]["present"])
    already=sum(p.stat().st_blocks*512 for p in CACHE.glob("math_*/hidden.f16.mmap*"))
    free=shutil.disk_usage(HERE).free
    reserve=reservations+(2<<30)
    check(free+already>=reserve,"insufficient MATH cache disk space")
    estimate=sum(x["candidate_fwd_seconds_estimate"] for x in pf["sample_timing"].values())
    plan={"preflight_sha256":sha(pf_path),"gsm8k_stage_sha256":sha(frozen_gsm),"output_dir":str(CACHE),
          "expected_new_bytes":reservations,"available_disk_bytes":free,"reserved_bytes":reserve,
          "sample_forward_seconds_estimate":estimate,"planned_wall_minutes":[3,5],
          "target_groups":{s:data["proof"]["candidates"] for s,data in groups.items()}}
    atomic(HERE/"math_resource_plan.json",plan)
    print("TASK27_MATH_RESOURCES_PASS",plan,flush=True)
    manifest=HERE/"math_raw_manifest.json"
    if manifest.is_file():
        saved=read(manifest)
        check(saved["status"]=="PASS" and saved["preflight_sha256"]==sha(pf_path)
              and all(sha(HERE/r["path"])==r["sha256"] for r in saved["groups"].values()),
              "previous MATH raw manifest differs")
        print("TASK27_MATH_RAW_REUSE_PASS",saved["rows"],flush=True)
        return
    started=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    print("TASK27_MATH_BACKBONE_LOAD_START",flush=True)
    mdl=pre.assets.cde.load_model(pre.MODEL,pre.SPEC)
    check(mdl.config._attn_implementation=="sdpa","historical attention mode differs")
    extractor=pre.MathProbe(mdl,pre.assets.cde.load_tokenizer(pre.MODEL))
    records={}
    try:
        diagnostics={}
        for s,data in groups.items():
            folder=CACHE/f"math_{s}"
            folder.mkdir(parents=True,exist_ok=True)
            sample_dir=folder/"sample_batches"
            sample_dir.mkdir(exist_ok=True)
            files,summary=ordered_samples(extractor,head,data,sample_dir)
            diagnostics[s]=(files,summary)
            print("TASK27_MATH_SAMPLE_PASS",s,summary,flush=True)
        for s,data in groups.items():
            folder=CACHE/f"math_{s}"
            if data["proof"]["present"]:
                x=data["proof"]
                record={"path":x["path"],"shape":x["shape"],"bytes":x["expected_bytes"],"sha256":x["raw_sha256"],
                        "rows":x["candidates"],"offsets_sha256":x["offsets_sha256"],
                        "candidate_meta_sha256":x["candidate_meta_sha256"],"bitwise_matches_historical_raw":True,
                        "historical_raw_sha256":x["historical_raw_sha256"],"shards":[]}
            else:
                record=raw_group(extractor,data,folder,diagnostics[s][0])
                hist=pre.HIST/f"math_{s}"
                for name,h in (("offsets.npy","offsets_sha256"),("candidate_meta.jsonl","candidate_meta_sha256")):
                    copy_sidecar(hist/name,folder/name,record[h])
            records[s]={**record,"samples":diagnostics[s][1]}
            print("TASK27_MATH_RAW_GROUP_PASS",s,record["rows"],record["bitwise_matches_historical_raw"],flush=True)
    finally:
        extractor.handle.remove()
    del extractor,mdl
    gc.collect()
    torch.cuda.empty_cache()
    val=replay_val(head,groups["val"],records["val"],head_ref)
    atomic(manifest,{"status":"PASS","dataset":"math","test_accessed":False,"rows":sum(x["rows"] for x in records.values()),
                     "bytes":sum(x["bytes"] for x in records.values()),"groups":records,"preflight_sha256":sha(pf_path),
                     "scripts":{"math_extract.py":sha(__file__),"preflight_1p5b.py":sha(pre.__file__)},
                     "historical_val_replay":val,"seconds":time.perf_counter()-started,
                     "peak_gpu_bytes":torch.cuda.max_memory_allocated()})
    print("TASK27_MATH_RAW_CACHE_PASS",sum(x["rows"] for x in records.values()),flush=True)


if __name__=="__main__":
    main()
