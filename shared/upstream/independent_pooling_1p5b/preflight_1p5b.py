import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

import extract_summaries as assets
import train_correction as prior
from r1code import single_layer_state_set as original
from vfrm.wo07_io import auroc

HERE=Path(__file__).resolve().parent
ROOT=assets.ROOT
CANON=assets.V2
HIST=ROOT/"caches/qwen25math_multidepth_1p5b/block_28"
GEO=ROOT/"caches/geo_s2_001/qwen25math_1p5b/block_28"
DEVICE=torch.device("cuda:0")
SCOPE={"gsm8k":{"train":26967,"val":2988},"math":{"train":18133,"val":2046}}
MODEL=ROOT.parent/"SGLDSV_MODELS/backbones/Qwen2.5-Math-1.5B"
SPEC=next(s for s in assets.cde.stage_specs("R3") if s.scale=="1p5b")
R9_SHA="a925ff9311e28cf10407ccfb35a8c0bfd982a082a8a124330910707047b33946"
KEYS=("kind","dtype","dataset","split","shape","canonical_sha256","formatting_sha256","model_config_sha256",
      "tokenizer_fingerprint_sha256","readout_block_one_based","hook_module_index_zero_based","model_context",
      "truncation","shard_size_candidates","hidden_size","status","total_response_tokens")
check,read,sha,atomic=assets.check,assets.read,assets.sha,assets.atomic_json


def identity(dataset,split,count):
    p=HIST/f"{dataset}_{split}"
    cfg=read(p/"cache_manifest.json")
    source=CANON/"data_canonical"/f"{dataset}_{split}.jsonl"
    check((cfg["status"],cfg["dtype"],cfg["dataset"],cfg["split"],cfg["candidate_count"],
           cfg["hidden_size"],cfg["readout_block_one_based"],cfg["hook_module_index_zero_based"],
           cfg["model_context"],cfg["truncation"])==("PASS","float16",dataset,split,count,1536,28,27,4096,False),
          "old block28 scope or raw layout changed")
    check(cfg["canonical_path"]==str(source) and sha(source)==cfg["canonical_sha256"],"canonical input changed")
    for name in ("offsets.npy","candidate_meta.jsonl","cache_layout.json"):
        check(sha(p/name)==cfg["files"][name]["sha256"],f"{name} differs")
    off=np.load(p/"offsets.npy",allow_pickle=False)
    lengths=np.diff(off)
    check(off.dtype==np.int64 and len(off)==count+1 and off[0]==0 and np.all(lengths>0)
          and cfg["shape"]==[int(off[-1]),1536],"bad historical raw offsets")
    rows=assets.cde.load_canonical_rows(source,dataset,split)
    keys=[assets.key(row) for row in rows]
    check(len(keys)==len(set(keys))==count,"duplicate or missing candidate identities")
    with (p/"candidate_meta.jsonl").open() as f:
        for i,(line,k,n) in enumerate(zip(f,keys,lengths,strict=True)):
            row=json.loads(line)
            check((row["row"],assets.key(row),row["response_tokens"])==(i,k,n),"candidate identity or response length differs")
    refs={int(f.name[4:12]):f for f in (p/"validation").glob("row_*.npy")}
    check(set(refs)==set(cfg["sample_rows"]) and len(refs)==3,"archived block28 samples differ")
    candidates=p
    if not (p/"hidden.f16.mmap").is_file() and dataset=="gsm8k":
        candidates=GEO/f"{dataset}_{split}"
    reused=(candidates/"hidden.f16.mmap").is_file()
    hash_actual=None
    total=int(off[-1])*1536*2
    check(cfg["files"]["hidden.f16.mmap"]["bytes"]==total,"historical raw size differs")
    if reused:
        restored=read(candidates/"cache_manifest.json")
        check(all(cfg[k]==restored[k] for k in KEYS) and
              all(cfg["files"][k]==restored["files"][k] for k in ("offsets.npy","candidate_meta.jsonl","hidden.f16.mmap")),
              "alternate full cache provenance differs")
        f=candidates/"hidden.f16.mmap"
        hash_actual=sha(f)
        check(f.stat().st_size==total and hash_actual==cfg["files"]["hidden.f16.mmap"]["sha256"],
              "actual alternate raw cache differs")
        for name in ("offsets.npy","candidate_meta.jsonl"):
            check(sha(candidates/name)==cfg["files"][name]["sha256"],"alternate raw sidecar differs")
        raw=np.memmap(f,dtype="<f2",mode="r",shape=tuple(cfg["shape"]))
        for r,ref in refs.items():
            x=np.load(ref,allow_pickle=False)
            check(np.array_equal(raw[off[r]:off[r+1]],x),"alternate raw does not match preserved sample")
        print("TASK27_EXISTING_RAW_PASS",dataset,split,count,total,flush=True)
    else:
        print("TASK27_RAW_MISSING",dataset,split,count,total,flush=True)
    proof={"expected_bytes":total,"present":reused,"path":str(candidates/"hidden.f16.mmap") if reused else None,
           "raw_sha256":hash_actual,"historical_raw_sha256":cfg["files"]["hidden.f16.mmap"]["sha256"],
           "historical_manifest_sha256":sha(p/"cache_manifest.json"),"offsets_sha256":sha(p/"offsets.npy"),
           "candidate_meta_sha256":sha(p/"candidate_meta.jsonl"),"shape":cfg["shape"],"candidates":count,
           "historical_samples_sha256":{str(k):sha(v) for k,v in refs.items()}}
    return {"rows":rows,"keys":keys,"lengths":lengths,"offsets":off,"refs":refs,"cfg":cfg,"proof":proof}


def historical_head(dataset):
    selection_path=ROOT/"manifests/SINGLE_LAYER_STATE_SET/selection_frozen.json"
    selection=read(selection_path)
    check((selection["status"],selection["depth"],selection["selection_metric"],selection["tie_break"],
           selection["test_accessed"])==("FROZEN",28,"val_pair_macro","earliest_epoch",False)
          and sha(original.PROTOCOL)==selection["protocol_sha256"],"old Single protocol differs")
    row,=(x for x in selection["runs"] if (x["dataset"],x["scale"],x["seed"])==(dataset,"1p5b",42))
    path=Path(row["best_checkpoint"])
    result=read(path.parent/"run_result.json")
    h=sha(path)
    state=torch.load(path,map_location="cpu",weights_only=True)
    check((state["dataset"],state["scale"],state["seed"],state["hidden_size"],state["depth"],state["test_accessed"],
           state["epoch"])==(dataset,"1p5b",42,1536,28,False,row["best_epoch"])
          and h==row["best_checkpoint_sha256"]==result["best_checkpoint_sha256"]
          and state["protocol_sha256"]==selection["protocol_sha256"] and result["status"]=="PASS"
          and result["best_val_pair_macro"]==row["best_val_pair_macro"],"old Single checkpoint differs")
    model=original.StateSetHead(1536).eval().requires_grad_(False)
    model.load_state_dict(state["head_state_dict"],strict=True)
    return model.to(DEVICE),{"path":str(path),"checkpoint_sha256":h,"epoch":state["epoch"],
                             "val_pair_macro":result["best_val_pair_macro"],"val_pair_micro":result["best_val_pair_micro"],
                             "selection_sha256":sha(selection_path),"archive_run_sha256":sha(path.parent/"run_result.json")}


def r9_plan(group,spec):
    idx={}
    for i,key in enumerate(group["keys"]):
        idx.setdefault(key[2],{})[key[3]]=i
    check(set(idx)=={q["problem_key"] for q in spec["problems"]},"historical R9 problems differ")
    for p in spec["problems"]:
        n=p["candidate_count"]
        check(set(idx[p["problem_key"]])==set(range(n)) and len(p["subsets_8"])==50
              and all(len(s)==len(set(s))==8 and min(s)>=0 and max(s)<n for s in p["subsets_8"]),
              "historical R9 candidates differ")
    return np.asarray([[[idx[p["problem_key"]][j] for j in subset] for subset in p["subsets_8"]] for p in spec["problems"]])


def collate(raw,lengths):
    out=torch.zeros((len(raw),max(lengths),1536),device=DEVICE)
    mask=torch.arange(max(lengths),device=DEVICE)[None,:]<torch.tensor(lengths,device=DEVICE)[:,None]
    for i,z in enumerate(raw):
        out[i,:len(z)]=torch.from_numpy(z.astype(np.float32)).to(DEVICE)
    return out,mask


def score_paths(head,h,mask):
    original_input=[]
    def capture(_m,args):
        original_input.append(args[0].detach())
    handle=head.rho.register_forward_pre_hook(capture)
    try:
        direct=head(h,mask)["score"]
    finally:
        handle.remove()
    token=head.phi(head.proj_ln(head.proj(h)))
    n=mask.sum(1,keepdim=True).float()
    mean=(token*mask[...,None]).sum(1)/n
    var=((token-mean[:,None,:]).square()*mask[...,None]).sum(1)/n
    summary=torch.cat((mean,torch.sqrt(var+1e-6)),dim=1)
    score=head.rho(summary).squeeze(-1)
    check(torch.equal(summary,original_input[0]) and torch.equal(score,direct),"standalone historical MS/rho computation differs")
    return summary,score


class MathProbe:
    def __init__(self,model,tokenizer):
        self.model,self.tokenizer=model,tokenizer
        self.handle=model.model.layers[27].register_forward_hook(self.capture)
        self.h=None

    def capture(self,_module,_args,output):
        self.h=(output[0] if isinstance(output,tuple) else output).detach()

    def batch(self,group,a,b):
        rows=group["rows"][a:b]
        tok=assets.cde.tokenize_batch(self.tokenizer,[r["problem"] for r in rows],[r["solution_text"] for r in rows],4096)
        check(tok.response_lengths==group["lengths"][a:b].tolist(),"tokenized response length differs")
        inputs=tok.to(DEVICE)
        self.h=None
        self.model.model(input_ids=inputs.input_ids,attention_mask=inputs.attention_mask,
                         use_cache=False,output_hidden_states=False,return_dict=True)
        check(self.h is not None,"block28 hook not called")
        raw=self.h[inputs.response_mask].to(torch.float16).cpu().numpy()
        self.h=None
        parts=np.split(raw,np.cumsum(tok.response_lengths)[:-1])
        check(raw.shape==(sum(tok.response_lengths),1536) and np.isfinite(raw).all(),"invalid block28 response slice")
        return parts


@torch.inference_mode()
def old_validation(head,group,spec,proof):
    legacy=original.r6.Cache(Path(group["proof"]["path"]).parent,28)
    p,stats=original.base.build_pairs(group["rows"],42)
    reference=read(ROOT/"experiments/AIJ-Task09-Three-Seed-Replication/gsm8k_seed42_pairs.json")
    check(reference["validation_identities"]==[list(x) for x in p] and reference["validation"]==stats,
          "GSM8K validation pair archive drift")
    scores=original.score_all(legacy,head,DEVICE)
    macro,micro=original.base.pair_metrics_selection(scores,p)
    check(macro==proof["val_pair_macro"] and micro==proof["val_pair_micro"],"GSM8K historical validation metrics differ")
    y=np.asarray([k[4] for k in group["keys"]],dtype=np.int8)
    idx=r9_plan(group,spec)
    val=scores[idx]
    top=val==val.max(-1,keepdims=True)
    best8=float(((top*y[idx]).sum(-1)/top.sum(-1)).mean(1).mean())
    print("TASK27_GSM8K_HISTORICAL_PASS",macro,micro,best8,flush=True)
    return scores,{"pair_macro":macro,"pair_micro":micro,"best8":best8,"auroc":auroc(y,scores)}


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    check(torch.cuda.is_available() and SPEC.hidden_size==1536 and SPEC.num_blocks==28 and SPEC.batch_size==4,
          "historical runtime differs")
    r9=ROOT/"manifests/r9_e8_validation_subsets_seed2024.json"
    check(sha(r9)==R9_SHA,"frozen R9 file changed")
    p=read(r9)
    check((p["status"],p["n"],p["repeats"],p["test_accessed"])==("FROZEN",8,50,False),"R9 protocol differs")
    groups={d:{s:identity(d,s,n) for s,n in grp.items()} for d,grp in SCOPE.items()}
    heads={}
    for d in SCOPE:
        heads[d],evidence=historical_head(d)
        for s,group in groups[d].items():
            group["proof"]["head"]=evidence
        shape=r9_plan(groups[d]["val"],p["datasets"][d]).shape
        check(shape==((189 if d=="gsm8k" else 158),50,8),"frozen R9 subset counts differ")
    for d in SCOPE:
        train_orders,stats=prior.original_pair_order(groups[d]["train"]["rows"])
        arch=read(ROOT/f"experiments/AIJ-Task09-Three-Seed-Replication/{d}_seed42_pairs.json")
        check(arch["epoch_order_sha256"]==[hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in train_orders]
              and arch["train"]==stats, "historical pair order differs")
    old_scores,g_metrics=old_validation(heads["gsm8k"],groups["gsm8k"]["val"],p["datasets"]["gsm8k"],
                                         groups["gsm8k"]["val"]["proof"]["head"])
    assets.atomic_npz(HERE/"gsm8k_single_historical_val_scores.npz",{"score":old_scores})
    model_meta=assets.cde.model_metadata(MODEL)
    for d in SCOPE:
        for g in groups[d].values():
            check(model_meta["config_sha256"]==g["cfg"]["model_config_sha256"]
                  and model_meta["tokenizer_files"]==g["cfg"]["model"]["tokenizer_files"],"local model or tokenizer differs")
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    model=assets.cde.load_model(MODEL,SPEC)
    load_seconds=time.perf_counter()-start
    sampler=MathProbe(model,assets.cde.load_tokenizer(MODEL))
    proof={}
    times={}
    try:
        for d in SCOPE:
            proof[d]={}
            for s,group in groups[d].items():
                data=[]
                for i in sorted({k-k%SPEC.batch_size for k in group["refs"]}):
                    j=min(i+SPEC.batch_size,len(group["rows"]))
                    raw=sampler.batch(group,i,j)
                    lengths=group["lengths"][i:j].tolist()
                    h,m=collate(raw,lengths)
                    g,pred=score_paths(heads[d],h,m)
                    old=[np.zeros_like(x) for x in raw]
                    for k,ref in group["refs"].items():
                        if i<=k<j:
                            old[k-i]=np.load(ref,allow_pickle=False)
                    oldh,oldm=collate(old,lengths)
                    expected,expected_scores=score_paths(heads[d],oldh,oldm)
                    for k in group["refs"]:
                        if i<=k<j:
                            i0=k-i
                            ref=old[i0]
                            rel=float(np.linalg.norm(raw[i0].astype(np.float32)-ref.astype(np.float32))/
                                      max(np.linalg.norm(ref.astype(np.float32)),1e-12))
                            diff=float((g[i0]-expected[i0]).abs().max())
                            score_diff=float((pred[i0]-expected_scores[i0]).abs())
                            check(rel<=0.02 and torch.allclose(g[i0],expected[i0],rtol=1e-4,atol=1e-5)
                                  and torch.allclose(pred[i0],expected_scores[i0],rtol=1e-4,atol=1e-5),
                                  f"{d}/{s} historical block28 sample differs at {k}: hidden={rel}, gS={diff}, s0={score_diff}")
                            data.append({"row":k,"relative_hidden_error":rel,"gS_max_abs":diff,"s0_abs":score_diff})
                proof[d][s]=data
                print("TASK27_SAMPLE_REPLAY_PASS",d,s,[(r["row"],r["relative_hidden_error"],r["gS_max_abs"],r["s0_abs"])
                                                       for r in data],flush=True)

        for split,group in groups["math"].items():
            n=len(group["rows"])
            pool=np.arange(n//SPEC.batch_size)*SPEC.batch_size
            picks=np.random.default_rng(2025).choice(pool,size=24,replace=False)
            start=time.perf_counter()
            token_count=0
            for i in picks:
                data=sampler.batch(group,int(i),int(i)+SPEC.batch_size)
                token_count+=sum(map(len,data))
            torch.cuda.synchronize()
            t=time.perf_counter()-start
            times[split]={"candidates":24*SPEC.batch_size,"generated_effective_tokens":token_count,"seconds":t,
                          "candidate_fwd_seconds_estimate":t/(24*SPEC.batch_size)*n}
    finally:
        sampler.handle.remove()
    missing=[g["proof"] for d in groups.values() for g in d.values() if not g["proof"]["present"]]
    result={"status":"MATH_RAW_MISSING" if missing else "FULL_RAW_READY","scope":"Qwen2.5-Math-1.5B_GSM8K_MATH_train_val",
            "test_accessed":False,"new_training_runs":0,"new_full_cache_runs":0,"raw_preflight_forward_only":True,
            "disk_free_bytes":shutil.disk_usage(HERE).free,"gpu":torch.cuda.get_device_name(DEVICE),
            "model_load_seconds":load_seconds,"sample_probe_peak_bytes":torch.cuda.max_memory_allocated(),
            "sample_timing":times,"sample_replays":proof,"r9_sha256":sha(r9),
            "missing_rows":sum(z["candidates"] for z in missing),"missing_bytes":sum(z["expected_bytes"] for z in missing),
            "baseline_gsm8k":g_metrics,"baseline_math_historical":groups["math"]["val"]["proof"]["head"],
            "gsm8k_val_reference_sha256":sha(HERE/"gsm8k_single_historical_val_scores.npz"),
            "sources":{"preflight_sha256":sha(__file__),"cde_sha256":sha(assets.cde.__file__),
                       "original_single_sha256":sha(original.__file__)},
            "groups":{d:{s:g["proof"] for s,g in x.items()} for d,x in groups.items()},
            "model_config_sha256":model_meta["config_sha256"],"tokenizer_files":model_meta["tokenizer_files"]}
    atomic(HERE/"preflight_manifest.json",result)
    print("TASK27_PREFLIGHT_COMPLETE",result["status"],result["missing_rows"],result["missing_bytes"],times,flush=True)


if __name__=="__main__":
    main()
