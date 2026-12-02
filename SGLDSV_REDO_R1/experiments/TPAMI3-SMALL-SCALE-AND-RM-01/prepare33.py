"""Verify v33's two historical training domains and freeze all execution families."""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import torch

from small33 import *
from r1code.extraction_cde import build_verifier_text, load_tokenizer
from preflight55 import tokenize
from vc_train import tensor_hashes

PROBE_ROWS = (0,1,256,257,258)


def identical_arrays(path, **content):
    if path.exists():
        existing=arrays(path)
        check(set(existing)==set(content) and all(np.array_equal(v,existing[k]) for k,v in content.items()),
              f"Previously prepared inputs drifted {path}")
    else:
        save_arrays(path,**content)


def frozen_model(t40):
    fragment=t40["models"]["1p5b"]
    files={x:source(MODEL/x) for x in ("model.safetensors","config.json","tokenizer.json","tokenizer_config.json","vocab.json","merges.txt")}
    check(files["model.safetensors"]["sha256"]==WEIGHT_SHA,"Official 1.5B Math weight SHA-256")
    check(files["config.json"]["sha256"]==fragment["config_sha256"] and all(
        files[Path(x["path"]).name]["sha256"]==x["sha256"] for x in fragment["tokenizer_files"]),
        "Exact archive config and tokenizer")
    c=read_json(MODEL/"config.json")
    check((c["hidden_size"],c["num_hidden_layers"],c["torch_dtype"],c["max_position_embeddings"])==(WIDTH,28,"bfloat16",4096),
          "Model geometry, precision and context")
    return {"path":str(MODEL),"repo":REPO,"revision":REVISION,"files":files,"hidden_size":WIDTH,
            "readout_block":28,"hook":27,"pre_final_norm":True,
            "historical_weight_identity":"Legacy receipt omits weight SHA; same bytes gated by training-side replay.",
            "published_weights":f"https://huggingface.co/{REPO}/blob/{REVISION}/model.safetensors"}


def ids_for(rows):
    return [(str(x["problem_id"]),int(x["candidate_index"])) for x in rows]


def token_plan(tok,rows,lengths=None):
    if lengths is None:
        ls=[]
        for a in range(0,len(rows),192):
            text,starts=zip(*(build_verifier_text(x["problem"],x["solution_text"]) for x in rows[a:a+192]),strict=True)
            r=tok(list(text),add_special_tokens=True,return_offsets_mapping=True,truncation=False)["offset_mapping"]
            ls.extend(sum(hi>lo>=start for lo,hi in o) for start,o in zip(starts,r,strict=True))
        lengths=np.asarray(ls,dtype=np.int64)
    z,cross,m=tokenize(tok,rows,lengths)
    check(cross==0 and m<=4096 and np.array_equal(np.diff(z["response_offsets"]),lengths),"Full response-only tokenizer plan")
    return z, m


def bind_training(tok,t40,domain):
    proof=t40["units"]["1p5b/"+domain]
    cfg=read_json(T27/domain/"frozen_configuration.json")
    rm=read_json(T27/"math_raw_manifest.json")
    result=read_json(T27/domain/"result_manifest.json")
    check(sha(T27/domain/"frozen_configuration.json")==result["configuration_sha256"],"Task27 training configuration")
    if domain=="math":
        check(sha(T27/"math_raw_manifest.json")==cfg["sources"]["new_raw_manifest_sha256"],"Task27 MATH cache provenance")
    q=arrays(source(T40/"bindings"/"1p5b"/f"{domain}.npz",proof["binding_sha256"])["path"])
    cache={}
    local=ROOT/"inputs"/domain
    local.mkdir(parents=True,exist_ok=True)
    for split,old in proof["caches"]["data"].items():
        raw=Path(old["tensor_path"])
        canon=source(V2/"data_canonical"/f"{domain}_{split}.jsonl",old["canonical_sha256"])
        meta=source(raw.parent/"candidate_meta.jsonl",old["meta_sha256"])
        offsets=source(raw.parent/"offsets.npy",old["offset_sha256"])
        values=source(raw,old["tensor_sha256"])
        rows=read_jsonl(Path(canon["path"]))
        desc=read_jsonl(Path(meta["path"]))
        lengths=np.diff(np.load(offsets["path"],allow_pickle=False))
        check(len(rows)==old["rows"]==len(desc)==len(lengths) and len({x["problem_id"] for x in rows})==old["questions"] and
              list(old["shape"])==[int(lengths.sum()),WIDTH] and values["bytes"]==int(lengths.sum())*WIDTH*2 and
              ids_for(rows)==ids_for(desc) and all((int(x["label"]),int(d["response_tokens"]))==(int(d["label"]),int(t))
                   for x,d,t in zip(rows,desc,lengths,strict=True)),"Original candidate labels and order")
        if domain=="math":
            z=rm["groups"][split]
            check(z["bitwise_matches_historical_raw"] and z["sha256"]==values["sha256"], "Historical Task27 MATH byte match")
        else:
            z=read_json(raw.parent/"cache_manifest.json")
            check((z["readout_block_one_based"],z["hook_module_index_zero_based"],z["dtype"])==(28,27,"float16")
                  and z["model_config_sha256"]==sha(MODEL/"config.json"),"GSM cache layer and dtype")
        plan,max_len=token_plan(tok,rows,lengths)
        mask=offsets_masks(lengths)
        plan_file=local/f"{split}_tokens.npz"
        mask_file=local/f"{split}_masks.npz"
        identical_arrays(plan_file,**plan)
        identical_arrays(mask_file,offs=mask["offsets"],F=mask[VIEWS[0]],L=mask[VIEWS[1]],**mask)
        qids=np.array([str(x["problem_id"]) for x in rows])
        cids=np.array([int(x["candidate_index"]) for x in rows])
        labels=np.array([int(x["label"]) for x in rows],dtype=np.int8)
        if split=="train":
            q.update(train_problem_id=qids,train_candidate_index=cids,train_label=labels)
        else:
            check(np.array_equal(q["problem_id"],qids) and np.array_equal(q["candidate_index"],cids) and
                  np.array_equal(q["labels"],labels), "Read-only dev binding")
        cache[split]={"values":values,"offsets":offsets,"shape":old["shape"],"canonical":canon,"metadata":meta,
                      "masks":source(mask_file),"tokens":source(plan_file),"max_input":max_len,
                      "candidates":len(rows),"questions":old["questions"],"sparse_states":int(mask["offsets"][-1])}
    orders=[]
    y=q["train_label"]
    pairs_count=78404 if domain=="gsm8k" else 38611
    for i in range(1,6):
        z=q[f"order_{i}"];pos,neg=z.T
        check(z.shape==(pairs_count,2) and np.all(y[pos]==1) and np.all(y[neg]==0) and
              np.all(q["train_problem_id"][pos]==q["train_problem_id"][neg]) and
              len(np.unique(pos*len(y)+neg))==pairs_count,"Original train pair orientation and uniqueness")
        check(np.array_equal(np.sort(pos*len(y)+neg),np.sort(q["order_1"][:,0]*len(y)+q["order_1"][:,1])),"Same archived pair roster")
        orders.append(array_sha(z))
    check(tuple(cache[s]["candidates"] for s in ("train","val"))==
          ((26967,2988) if domain=="gsm8k" else (18133,2046)), "Exact historical domain sizes")
    bind=local/"binding.npz";identical_arrays(bind,**q)
    initial={}
    heads={}
    for seed in SEEDS:
        x=proof["historical_heads"][str(seed)]
        r=source(x["initial_checkpoint"],x["initial_checkpoint_sha256"])
        initial_state=torch.load(r["path"],weights_only=True,map_location="cpu")["head"]
        check(tensor_hashes(initial_state)==x["initial_tensor_sha256"] and
              sum(a.numel() for a in initial_state.values())==PARAMS,"Archived Full-LME epoch0 tensor hashes")
        initial[str(seed)]={**r,"tensor_sha256":tensor_hashes(initial_state)}
        for method in ("E","F"):
            s=x[method]
            k=source(s["checkpoint"],s["sha256"])
            z=T40/"baseline"/"1p5b"/domain/f"{seed}.npz"
            heads[f"{method}_{seed}"]={**k,"epoch":s["epoch"],"dev_archive":source(z,read_json(T40/"manifest.json")["files"][str(z.relative_to(T40))]["sha256"])}
    return {"train_dev":cache,"initial":initial,"heads":heads,"model":{"width":WIDTH,"params":PARAMS},
            "binding":source(bind),"pair_order_sha256":orders,"pairs":pairs_count,"dev_selection":"Task40 archived dev pairs reused",
            "prior_recipe":cfg["recipe"],"historical_input_bundle":source(T40/"bindings"/"1p5b"/f"{domain}.npz")}


def positive_archive(cache,pool):
    # Catalog receipts record hashes even when payloads were not retained.
    p=R1/"caches/qwen25math_clp1_test_1p5b/block_28"/FILE_POOLS[pool]
    n=p/"cache_manifest.json"
    if not n.is_file():
        return None
    q=read_json(n)
    check(q.get("readout_block_one_based",28)==28 and q.get("hook_module_index_zero_based",27)==27,"Archived target block")
    return {"receipt":source(n),"folder":str(p),"canonical_sha256":q.get("canonical_sha256"),"files":q.get("files",{})}


def bind_target(tok,pool,base):
    card=dict(base)
    b=load_population(pool,card)
    p=ROOT/"inputs"/PAPER_POOLS[pool]
    p.mkdir(parents=True,exist_ok=True)
    canonical=read_jsonl(pin(card["canonical"]))
    fields=("problem_id","candidate_index","problem","solution_text")
    text=[{k:x[k] for k in fields} for x in canonical]
    if "unlabeled" in card:
        archived=read_jsonl(pin(card["unlabeled"]))
        check(all(tuple(x[k] for k in fields)==tuple(y[k] for k in fields)
                  for x,y in zip(archived,text,strict=True)),"Target text order vs historical unlabeled")
    else:
        f=p/"texts.jsonl"
        import json
        seal_text(f,"".join(json.dumps(x,ensure_ascii=False,separators=(",",":"))+"\n" for x in text))
        card["unlabeled"]=source(f)
    check(ids_for(text)==list(zip(b["problem_id"].astype(str),b["candidate_id"].astype(int),strict=True)),"Target candidate IDs, order and text")
    plan,m=token_plan(tok,text)
    lengths=np.diff(plan["response_offsets"])
    t57=arrays(pin(base["token_plan"]))
    same_7b_plan=all(np.array_equal(t57[k],plan[k]) for k in ("ids","token_offsets","response_offsets","response_indices"))
    tg=positive_archive(card,pool)
    if tg and tg["canonical_sha256"]:
        check(tg["canonical_sha256"]==card["canonical"]["sha256"],"Historical block28 original target text SHA")
    result={**card,"candidate_order":array_sha(np.stack((b["problem_id"].astype(str),b["candidate_id"].astype(str)),axis=1)),
            "historical_block28":tg,"width":WIDTH,"shape":[int(lengths.sum()),WIDTH],
            "expected_bytes":int(lengths.sum())*WIDTH*2,"max_input":m,"input_tokens":int(plan["token_offsets"][-1]),
            "full_states":int(lengths.sum()),"pool_code":PAPER_POOLS[pool],"same_as_7b_tokenization":same_7b_plan}
    pf=p/"tokens.npz";mf=p/"positions.npz";of=p/"offsets.npy"
    mask=offsets_masks(lengths)
    identical_arrays(pf,**plan)
    identical_arrays(mf,**mask)
    if of.exists():
        check(np.array_equal(np.load(of,allow_pickle=False),plan["response_offsets"]), "Prepared offsets identically replay")
    else:
        np.save(of,plan["response_offsets"],allow_pickle=False)
    result.update(tokens=source(pf),masks_new=source(mf),offsets_new=source(of),
                  each_sparse_states=int(mask["offsets"][-1]),short_collisions=int(np.count_nonzero(lengths==1)))
    return result


def choose_existing(inputs):
    record={}
    inv=ROOT/"logs/cache_inventory.tsv"
    outside=ROOT/"logs/external_inventory.tsv"
    rows=[tuple(row.split("\t",1)) for path in (inv,outside) for row in path.read_text().splitlines()]
    exact={x["expected_bytes"] for x in inputs.values()}
    names=[Path(p) for l,p in rows if int(l) in exact]
    archived=[]
    for line in (ROOT/"logs/archive_inventory.tsv").read_text().splitlines():
        size,f=line.split("\t",1)
        if f.endswith(".zip"):
            try:
                with zipfile.ZipFile(f) as z:
                    archived.extend([f+"::"+x.filename for x in z.infolist() if x.file_size in exact and "hidden" in x.filename])
            except (OSError,zipfile.BadZipFile):
                pass
        elif int(size)>2**30:
            archived.append(f+" (size-relevant tar requires provenance review)")
    for pool,c in inputs.items():
        old=c["historical_block28"]
        known=Path(old["folder"])/"hidden.f16.mmap" if old else None
        if known and known.is_file():
            proof=old["files"]["hidden.f16.mmap"]
            r=source(known,proof["sha256"])
            off=source(known.parent/"offsets.npy",old["files"]["offsets.npy"]["sha256"])
            check(np.array_equal(np.load(off["path"]),np.load(c["offsets_new"]["path"])), "Reused response offsets")
            record[pool]={"action":"REUSE_ARCHIVED_BLOCK28","values":r,"offsets":off}
        elif pool=="svamp" and any(x.name=="ood_hidden.f16" and x.parent.name=="Q2" for x in names):
            t44=EX/"AIJ-Task44P1P2-Budget-HH-SVAMP"
            manifest=t44/"p2_sources/svamp_Q2.json"
            parts={n.strip().lstrip("*"):h for h,n in (l.split(None,1) for l in (t44/"SHA256SUMS.txt").read_text().splitlines() if l.strip())}
            receipt=source(manifest,parts[str(manifest.relative_to(t44))])
            hold=read_json(manifest)["cache"]
            raw=hold["splits"]["ood"]
            check((hold["model_identity"]["repo"],hold["revision"],hold["block"],hold["width"],hold["pre_final_norm"])==
                  (REPO,REVISION,28,WIDTH,True) and raw["shape"]==c["shape"], "Verified Math 1.5B P2/Q2 prenorm cache")
            for n,f in hold["model_identity"]["files"].items():
                source(MODEL/Path(n).name,f["sha256"])
            z=arrays(source(raw["plan"],raw["plan_sha256"])["path"])
            y=arrays(pin(c["tokens"]))
            check(all(np.array_equal(z[k],y[v]) for k,v in (("ids","ids"),("off","token_offsets"),("idx","response_indices"),("roff","response_offsets")))
                  and raw["sha256"]==old["files"]["hidden.f16.mmap"]["sha256"], "Task44/old SVAMP full token and raw SHA identity")
            record[pool]={"action":"REUSE_ARCHIVED_BLOCK28","values":source(raw["file"],raw["sha256"]),
                          "offsets":c["offsets_new"],"reuse_receipt":receipt,
                          "historical_forward_seconds":hold["backbone_seconds"],"historical_batch":hold["pilot"]["batch_size"]}
        else:
            record[pool]={"action":"RESTORE_MISSING_BLOCK28","shape":c["shape"],"expected_bytes":c["expected_bytes"]}
    exact_matches=[str(x) for x in names]
    check(not exact_matches or all(any(r.get("values",{}).get("path")==str(Path(x).resolve()) for r in record.values()) for x in exact_matches),
          f"Another potential exact-size raw cache requires provenance review: {exact_matches}")
    check(not archived,f"Archives may contain an exact raw cache: {archived}")
    seal(ROOT/"R0_CACHE_SEARCH.json",{"inventories":{k:source(ROOT/"logs"/k) for k in
         ("cache_inventory.tsv","archive_inventory.tsv","external_inventory.tsv")},"exact_matches":exact_matches,"archive_matches":archived,"targets":record})
    return record


def main():
    if LOCKS["inputs"].exists():
        load_lock("inputs")
        print("R0_REUSED",flush=True)
        return
    check((ROOT/"logs/inventory_done").is_file(),"Completed read-only mount/cache inventory")
    for p,h in SOURCE_HASH.items():
        check(sha(p)==h,f"Archived source bytes {p}")
    t40=read_json(T40/"source_manifest.json")
    model=frozen_model(t40)
    tok=load_tokenizer(MODEL)
    train={}
    for d in DOMAINS:
        try:
            train[d]=bind_training(tok,t40,d)
            print("R0_TRAIN_IDENTITY",d,[(s,c["questions"],c["candidates"],c["shape"]) for s,c in train[d]["train_dev"].items()],
                  "pairs",train[d]["pairs"],flush=True)
        except (OSError,RuntimeError,ValueError,KeyError) as exc:
            train[d]=fail(exc)
            print("R0_TRAIN_BLOCKED",d,train[d],flush=True)
    old=read_json(FZ/"inputs/receipt.json")["pools"]
    math=read_json(CLOSURE/"B_MATH_FIXED_TEST_LOCK.json")["dataset"]
    targets={p:bind_target(tok,p,math if p=="math" else old[p]) for p in POOLS}
    caches=choose_existing(targets)
    needed=sum(c.get("expected_bytes",0) for c in caches.values())
    space=require_space(needed+2**30)
    seal_lock("inputs",{"task":"TPAMI3-SMALL-SCALE-AND-RM-01 v33","task_letter":source(ROOT/"TASK_v33.md"),
        "training":train,"pools":targets,"model":model,"sources":{str(p):h for p,h in SOURCE_HASH.items()},
        "archive_search":source(ROOT/"R0_CACHE_SEARCH.json"),"free_at_precheck":space,"sealed_taipei":now()})
    print("R0_INPUTS_FROZEN",sha(LOCKS["inputs"]),"missing_cache_bytes",needed,flush=True)


if __name__=="__main__":
    main()
