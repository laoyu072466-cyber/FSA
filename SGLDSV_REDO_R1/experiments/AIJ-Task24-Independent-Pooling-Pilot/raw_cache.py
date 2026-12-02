import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

import preflight as prep

HERE = prep.HERE
ROOT = prep.ROOT
DEVICE = prep.DEVICE
SOURCE = prep.archived
assets = SOURCE.assets
check, read, sha, atomic = prep.check, prep.read, prep.sha, SOURCE.atomic_json
CACHE = HERE / "raw_cache"
WIDTH = 3584
BATCH = 2
SHARD = 256
DTYPE = np.dtype("<f2")


def load_groups():
    preflight_file = HERE / "preflight_manifest.json"
    pre = read(preflight_file)
    check((pre["status"], pre["samples_verified"], pre["test_accessed"]) == ("RAW_CACHE_MISSING", 12, False),
          "Task24 preflight differs")
    summary_file = SOURCE.T08 / "summary_manifest.json"
    summary_manifest = read(summary_file)
    check(sha(summary_file) == pre["sources"]["task08_summary_manifest_sha256"], "Task08 summary manifest changed")
    data = {}
    for dataset, splits in prep.SCOPE.items():
        qualified = pre["groups"][dataset]
        ckpt = Path(qualified["head"]["path"])
        check(sha(ckpt) == qualified["head"]["sha256"], "historical Single checkpoint changed")
        annotated = {}
        for split, count in splits.items():
            ref = qualified["groups"][split]
            source = Path(ref["path"]).parent
            check(sha(source/"cache_manifest.json") == ref["historical_cache_manifest_sha256"] and
                  sha(source/"offsets.npy") == ref["offsets_sha256"] and
                  sha(source/"candidate_meta.jsonl") == ref["candidate_meta_sha256"], "historical mask metadata changed")
            summary, rows = SOURCE.prior.load_split(SOURCE.T08, summary_manifest, dataset, split)
            offsets = np.load(source/"offsets.npy", allow_pickle=False)
            keys = [assets.key(row) for row in rows]
            lengths = np.diff(offsets)
            check(len(keys) == count and offsets.shape == (count+1,) and offsets[0] == 0
                  and np.all(lengths > 0) and int(offsets[-1]) * WIDTH * DTYPE.itemsize == ref["expected_raw_bytes"],
                  "historical scope or cache length changed")
            with (source/"candidate_meta.jsonl").open() as f:
                for i, (line,key,n) in enumerate(zip(f,keys,lengths,strict=True)):
                    row = json.loads(line)
                    check((row["row"], assets.key(row), row["response_tokens"]) == (i,key,n),
                          "historical candidate/mask sequence changed")
            snapshot = {z["row"]: source/"validation"/f"row_{z['row']:08d}.npy" for z in ref["samples"]}
            check(all(sha(snapshot[row["row"]]) == row["raw_sha256"] for row in ref["samples"]),
                  "historical reference tensor changed")
            annotated[split] = {"rows": rows, "keys": keys, "offsets": offsets, "lengths": lengths,
                                "gS": summary["gS"].numpy(), "s0": summary["s0"].numpy(),
                                "refs": snapshot, "proof": ref,
                                "meta_path": source/"candidate_meta.jsonl","offset_path": source/"offsets.npy"}
        data[dataset] = {"head": qualified["head"], "groups": annotated}
    return data, sha(preflight_file)


def raw_verify(raw, group, head, a, b):
    offset = group["offsets"][a:b+1] - group["offsets"][a]
    n = np.diff(offset).tolist()
    check(raw.dtype == DTYPE and raw.shape == (int(offset[-1]), WIDTH) and np.isfinite(raw).all(),
          f"invalid FP16 response-hidden rows {a}:{b}")
    valid = torch.arange(max(n), device=DEVICE)[None, :] < torch.tensor(n, device=DEVICE)[:,None]
    padded = torch.zeros((len(n), max(n), WIDTH), device=DEVICE)
    padded[valid] = torch.from_numpy(raw.astype(np.float32)).to(DEVICE)
    u = head.phi(head.proj_ln(head.proj(padded)))
    g = SOURCE.moments(u, valid)
    s = head.rho(g).squeeze(-1).cpu().numpy()
    g = g.cpu().numpy()
    gerr = float(np.abs(g-group["gS"][a:b]).max())
    serr = float(np.abs(s-group["s0"][a:b]).max())
    check(np.allclose(g,group["gS"][a:b],rtol=SOURCE.RTOL,atol=SOURCE.ATOL)
          and np.allclose(s,group["s0"][a:b],rtol=SOURCE.RTOL,atol=SOURCE.ATOL),
          f"history replay differs rows {a}:{b}: gS={gerr:.7g}, s0={serr:.7g}")
    return gerr,serr


class Extractor:
    def __init__(self, model, tokenizer):
        self.model, self.tokenizer = model, tokenizer
        self.captured = None
        self.handle = model.model.layers[27].register_forward_hook(self.capture)

    def capture(self, _module, _args, output):
        self.captured = (output[0] if isinstance(output,tuple) else output).detach()

    def forward(self,group,a,b):
        rows=group["rows"][a:b]
        tok=assets.cde.tokenize_batch(self.tokenizer,[r["problem"] for r in rows],
                                     [r["solution_text"] for r in rows],4096)
        check(tok.response_lengths == group["lengths"][a:b].tolist(), f"historical response lengths differ rows {a}:{b}")
        inputs=tok.to(DEVICE)
        self.captured=None
        self.model.model(input_ids=inputs.input_ids,attention_mask=inputs.attention_mask,
                         use_cache=False,output_hidden_states=False,return_dict=True)
        check(self.captured is not None, "block28 forward hook missing")
        raw=self.captured[inputs.response_mask].to(torch.float16).cpu().numpy()
        self.captured=None
        return raw


def head_from_archive(proof):
    source = prep.task20()
    saved = torch.load(proof["path"],map_location="cpu",weights_only=True)
    head=source.original.StateSetHead(WIDTH).requires_grad_(False).eval()
    head.load_state_dict(saved["head_state_dict"],strict=True)
    return head.to(DEVICE)


def bytes_sha(array):
    return hashlib.sha256(memoryview(np.asarray(array)).cast("B")).hexdigest()


def samples(extractor, group, head, folder):
    records = {}
    dest = folder/"sample_batches"
    dest.mkdir(exist_ok=True)
    for i in sorted({q - q % BATCH for q in group["refs"]}):
        j = min(i+BATCH,len(group["keys"]))
        f, record = dest/f"{i:05d}.npy", dest/f"{i:05d}.json"
        if f.exists() and record.exists():
            proof = read(record)
            check(proof["sha256"] == sha(f) and proof["stop"] == j, "saved sample invalid")
            z=np.load(f,allow_pickle=False)
        else:
            z=extractor.forward(group,i,j)
        gerr,serr=raw_verify(z,group,head,i,j)
        rel = {}
        for r, q in group["refs"].items():
            if i <= r < j:
                a,b=group["offsets"][r:r+2]-group["offsets"][i]
                actual=z[a:b].astype(np.float32)
                old=np.load(q,allow_pickle=False).astype(np.float32)
                check(actual.shape==old.shape,"raw hidden sample shape differs")
                error=float(np.linalg.norm(actual-old)/max(float(np.linalg.norm(old)),1e-12))
                check(error<=0.02,f"historical block28 sample {r} relative hidden error {error}")
                rel[str(r)]=error
        if not (f.exists() and record.exists()):
            temp=f.with_name(f".{f.name}.pending")
            with temp.open("wb") as fp:
                np.save(fp,z,allow_pickle=False)
                fp.flush()
                os.fsync(fp.fileno())
            temp.replace(f)
            atomic(record,{"sha256":sha(f),"stop":j,"historical_relative_errors":rel})
        records[i] = (f,gerr,serr)
    return records


def write_group(extractor, group, head, folder, diagnostic):
    folder.mkdir(parents=True, exist_ok=True)
    final = folder/"hidden.f16.mmap"
    partial = folder/"hidden.f16.mmap.partial"
    n, off = len(group["keys"]),group["offsets"]
    shape = (int(off[-1]),WIDTH)
    needed = int(off[-1])*WIDTH*DTYPE.itemsize
    dest = final if final.exists() else partial
    if not dest.exists():
        with dest.open("xb") as fp:
            os.posix_fallocate(fp.fileno(),0,needed)
            fp.flush()
            os.fsync(fp.fileno())
    check(dest.stat().st_size==needed,"raw file size differs")
    mapped = np.memmap(dest,dtype=DTYPE,mode="r" if final.exists() else "r+",shape=shape)
    proof_dir=folder/"shards"
    proof_dir.mkdir(exist_ok=True)
    table=[]
    try:
        for a in range(0,n,SHARD):
            b=min(a+SHARD,n)
            f=proof_dir/f"{a//SHARD:05d}.json"
            span=mapped[off[a]:off[b]]
            if f.exists():
                rec=read(f)
                check((rec["start"],rec["stop"],rec["sha256"])==(a,b,bytes_sha(span)),"raw shard resume hash differs")
            else:
                check(dest==partial,"completed raw file lacks shard evidence")
                gerr,serr=0.,0.
                for i in range(a,b,BATCH):
                    j=min(i+BATCH,b)
                    try:
                        if i in diagnostic:
                            path,ge,se = diagnostic[i]
                            z = np.load(path,allow_pickle=False)
                        else:
                            z = extractor.forward(group,i,j)
                            ge,se=raw_verify(z,group,head,i,j)
                        mapped[off[i]:off[j]]=z
                        gerr,serr=max(gerr,ge),max(serr,se)
                    except RuntimeError as e:
                        raise RuntimeError(f"{folder.name} rows {i}:{j}: {e}") from e
                mapped.flush()
                with dest.open("rb") as fd:
                    os.fsync(fd.fileno())
                rec={"start":a,"stop":b,"byte_offset":int(off[a])*WIDTH*2,
                     "bytes":span.nbytes,"sha256":bytes_sha(span),"gS_max_abs":gerr,"s0_max_abs":serr}
                atomic(f,rec)
            table.append(rec)
            print("TASK24_RAW_SHARD_PASS",folder.name,f"{b}/{n}",
                  "gS",rec["gS_max_abs"],"s0",rec["s0_max_abs"],flush=True)
            del span
    finally:
        del mapped
    if dest==partial:
        partial.replace(final)
    for name, original, digest in (("offsets.npy",group["offset_path"],group["proof"]["offsets_sha256"]),
                                  ("candidate_meta.jsonl",group["meta_path"],group["proof"]["candidate_meta_sha256"])):
        dest=folder/name
        if not dest.exists():
            shutil.copyfile(original,dest)
        check(sha(dest)==digest,f"{name} differs after copy")
    rec={
        "shape":list(shape),"dtype":"float16","rows":n,"bytes":needed,"sha256":sha(final),
        "offsets_sha256":sha(folder/"offsets.npy"),"candidate_meta_sha256":sha(folder/"candidate_meta.jsonl"),
        "historical_config_sha256":group["proof"]["historical_cache_manifest_sha256"],
        "gS_max_abs":max(z["gS_max_abs"] for z in table),"s0_max_abs":max(z["s0_max_abs"] for z in table),
        "shards":table,
    }
    print("TASK24_RAW_GROUP_PASS",folder.name,n,rec["gS_max_abs"],rec["s0_max_abs"],flush=True)
    return rec


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    groups,preflight=load_groups()
    plan_path=SOURCE.T08/"extraction_plan.json"
    prior=read(plan_path)
    path=assets.MODEL_DIR
    meta=assets.cde.model_metadata(path)
    weights={k:[(path/k).stat().st_size,(path/k).stat().st_mtime_ns]
             for k in sorted(set(read(path/"model.safetensors.index.json")["weight_map"].values()))}
    check(weights==prior["weight_files"] and meta["config_sha256"]==prior["model"]["config_sha256"]
          and meta["tokenizer_files"]==prior["model"]["tokenizer_files"] and
          (prior["forward_dtype"],prior["quantized_cache_dtype"],prior["model_context"],prior["batch_size"]) ==
          ("bfloat16","float16",4096,BATCH),"backbone or precision differs")
    manifest = CACHE/"manifest.json"
    config_path=CACHE/"frozen_configuration.json"
    cfg={"preflight_sha256":preflight,"historical_plan_sha256":sha(plan_path),"raw_code_sha256":sha(__file__),
         "heads":{d:z["head"] for d,z in groups.items()},"weights":weights,"model":meta,"block":28,"hook_index":27,
         "batch":BATCH,"shard":SHARD,"forward_dtype":"bfloat16","output_dtype":"float16","cublas":"historical_default_unset",
         "rtol":SOURCE.RTOL,"atol":SOURCE.ATOL,"test_accessed":False}
    if args.verify_only or config_path.exists():
        check(read(config_path)==cfg,"raw cache frozen configuration differs")
    else:
        CACHE.mkdir(exist_ok=True)
        atomic(config_path,cfg)
    if args.verify_only or manifest.exists():
        rec=read(manifest)
        check(rec["status"]=="PASS" and rec["configuration_sha256"]==sha(config_path),"raw manifest differs")
        for name,g in rec["groups"].items():
            f=CACHE/name/"hidden.f16.mmap"
            check(f.stat().st_size==g["bytes"] and sha(f)==g["sha256"],f"raw file {name} differs")
        print("TASK24_RAW_OFFLINE_PASS",flush=True)
        return

    expected=sum(group["proof"]["expected_raw_bytes"] for obj in groups.values() for group in obj["groups"].values())
    allocated=sum(p.stat().st_blocks*512 for p in CACHE.glob("*/hidden.f16.mmap*"))
    check(shutil.disk_usage(CACHE).free+allocated>=expected+(4<<30),"insufficient raw diskwriting space")
    started=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    print("TASK24_BACKBONE_LOAD_START",torch.cuda.get_device_name(DEVICE),flush=True)
    model=assets.cde.load_model(path,assets.SPEC)
    tokenizer=assets.cde.load_tokenizer(path)
    check(model.config._attn_implementation==prior["attention"],"historical attention implementation differs")
    extractor=Extractor(model,tokenizer)
    out={}
    try:
        heads={d:head_from_archive(info["head"]) for d,info in groups.items()}
        diagnostic={}
        for dataset, info in groups.items():
            for split, group in info["groups"].items():
                name=f"{dataset}_{split}"
                folder=CACHE/name
                folder.mkdir(exist_ok=True)
                diagnostic[name]=samples(extractor,group,heads[dataset],folder)
                print("TASK24_RAW_SAMPLE_PASS",name,len(diagnostic[name]),
                      max(x[1] for x in diagnostic[name].values()),max(x[2] for x in diagnostic[name].values()),flush=True)
        for dataset,info in groups.items():
            for split,group in info["groups"].items():
                name=f"{dataset}_{split}"
                out[name]=write_group(extractor,group,heads[dataset],CACHE/name,diagnostic[name])
    finally:
        extractor.handle.remove()
    check(len(out)==4 and sum(r["bytes"] for r in out.values())==expected,"raw cache scope differs")
    atomic(manifest,{"status":"PASS","groups":out,"configuration_sha256":sha(config_path),"test_accessed":False,
                     "rows":sum(r["rows"] for r in out.values()),"bytes":expected,
                     "seconds":time.perf_counter()-started,"peak_gpu_bytes":torch.cuda.max_memory_allocated()})
    print("TASK24_RAW_CACHE_PASS",sum(r["rows"] for r in out.values()),expected,flush=True)


if __name__=="__main__":
    main()
