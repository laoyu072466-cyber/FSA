"""Audit and train only the two authorized shared LME arms on historical MATH train/dev."""
from __future__ import annotations
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
EX=ROOT.parent
FZ=EX/"VC-LME-FROZEN-EVAL-01"
PILOT=EX/"VC-LME-PILOT-01"
sys.path.insert(0,str(FZ))
from frozen_inputs import (SEEDS, VIEWS, WIDTH, TASK57, T57_LOCK, SOURCE_LOCK, Evidence, MODEL, REVISION,
                           array_sha, arrays, atom_json, check, check_stat, now, pure_definitions, read_json,
                           read_jsonl, reconstruct_masks, save_arrays, sha, task57_mask_function, write_json)
from vc_inputs import (T09,T24,T25,T45,S1,manifest,inspect_model)

INPUT=ROOT/"B_inputs"
LOCK=ROOT/"B_MATH_TRAIN_LOCK.json"
RUNS=ROOT/"B_runs"
DONE=ROOT/"B_TRAIN_COMPLETE.json"
PRE=ROOT/"B_GPU_PREFLIGHT.json"
ARMS=("C0","C1")
SHAPES={"train":(1418,18133,38611),"val":(158,2046,4607)}


def formatter(e, task57):
    path=e.pin_record(task57["source"]["extractor"])
    return pure_definitions(path,("build_verifier_text","load_tokenizer"),{"Path":Path,"Any":object})


def replay_token_lengths(text, tokenizer, formatter, lengths):
    crossing=0
    max_tokens=0
    for start in range(0,len(text),192):
        block=text[start:start+192]
        pair=[formatter(r["problem"],r["solution_text"]) for r in block]
        out=tokenizer([item[0] for item in pair],add_special_tokens=True,return_offsets_mapping=True,truncation=False)
        for i,((_,boundary),offsets,ids,t) in enumerate(zip(pair,out["offset_mapping"],out["input_ids"],
                                                   lengths[start:start+len(block)],strict=True),start):
            check(sum(hi>lo>=boundary for lo,hi in offsets)==int(t) and len(ids)<=4096,f"MATH response tokenize row {i}")
            crossing+=sum(lo<boundary<hi for lo,hi in offsets)
            max_tokens=max(max_tokens,len(ids))
    return {"boundary_crossers_omitted":crossing,"max_token_length":max_tokens}


def assert_pair_orders(binding,s1,group,t09):
    y=binding["train_label"];q=binding["train_problem_id"];v=binding["questions"]
    counts=[];ds=[]
    for i in range(1,6):
        order=binding[f"order_{i}"]
        p,n=order.T
        check(order.shape==(38611,2) and np.all((order>=0)&(order<len(y))) and
              np.all(y[p]==1) and np.all(y[n]==0) and np.all(q[p]==q[n]) and
              len(np.unique(p*len(y)+n))==len(p),f"Historical MATH pair row order {i}")
        uq,nc=np.unique(q[p],return_counts=True)
        sizes=dict(zip(uq.tolist(),nc.tolist(),strict=True))
        check(sizes==t09["train"]["problem_pair_counts"],"Historical train pair counts")
        ds.append(array_sha(order))
        counts.append(len(order))
    check(ds==s1["original_pair_identity"]==group["pair_order_sha256"]==t09["epoch_order_sha256"],"Sealed MATH epoch pair hashes")
    y=binding["labels"];owners=binding["problem_id"]; pair=binding["val_pairs"]
    p,n,idx=pair.T
    check(pair.shape==(4607,3) and np.all(y[p]==1) and np.all(y[n]==0) and
          np.all(owners[p]==v[idx]) and np.all(owners[n]==v[idx]) and
          [[int(i),int(j),str(k)] for i,j,k in zip(p,n,v[idx],strict=True)]==t09["validation_identities"],
          "Original MATH development pair list")
    plan=binding["plan"]
    check(plan.shape==(158,50,8) and np.array_equal(owners[plan],np.broadcast_to(v[:,None,None],plan.shape)) and
          np.all(np.diff(np.sort(plan,axis=-1),axis=-1)>0),"MATH development R9")
    return ds


def split_audit(e,folder,split,b,raw,cache,t45,t45_index,mask,tokenizer,fmt):
    nq,nc,pairs=SHAPES[split]
    sr=raw["groups"][f"math_{split}"]
    mmap=e.pin_record(cache)
    check(sr["dtype"]=="float16" and sr["shape"]==cache["shape"] and sr["sha256"]==cache["sha256"] and
          sr["rows"]==nc and sr["offsets_sha256"]==cache["offsets_sha256"] and
          sr["candidate_meta_sha256"]==cache["metadata_sha256"],f"MATH raw receipt {split}")
    off=np.load(e.pin(cache["offsets"],cache["offsets_sha256"]),allow_pickle=False)
    l=np.diff(off)
    ids,ci,y=(b[f"{split}_{k}"] for k in ("problem_id","candidate_index","label"))
    check(len(off)==nc+1 and off[0]==0 and len(set(ids))==nq and
          np.array_equal(l,b[f"{split}_lengths_math"]) and np.all(l>0) and
          cache["shape"]==[int(off[-1]),WIDTH] and mmap.stat().st_size==2*WIDTH*off[-1],"Historical MATH extents")
    data=read_jsonl(e.pin(cache["canonical"],cache["canonical_sha256"]))
    meta=read_jsonl(e.pin(cache["metadata"],cache["metadata_sha256"]))
    check(len(data)==len(meta)==nc and all(
        (str(a["problem_id"]),int(a["candidate_index"]),int(a["label"]))==(str(q),int(c),int(k)) and
        (str(m["problem_id"]),int(m["candidate_index"]),int(m["label"]),int(m["response_tokens"]),m["row"])==
        (str(q),int(c),int(k),int(t),i) and (a["dataset"],a["split"],m["dataset"],m["split"])==("math",split,"math",split)
        for i,(a,m,q,c,k,t) in enumerate(zip(data,meta,ids,ci,y,l,strict=True))), f"MATH canonical identity {split}")
    token=replay_token_lengths(data,tokenizer,fmt,l)
    mask_data=e.from_manifest(T45,f"masks/math_{split}.npz",t45_index)
    frozen=arrays(mask_data)
    summary=reconstruct_masks(l,mask,folder,split)
    src=folder/f"{split}_positions.npz"
    a=arrays(src)
    check(np.array_equal(a["offsets"],frozen["offs"]) and
          np.array_equal(a[VIEWS[0]],frozen["First"]) and np.array_equal(a[VIEWS[1]],frozen["PhaseLast"]),
          f"Replay Task45 positions for all MATH rows: {split}")
    src.rename(folder/f"positions_{split}.npz")
    print("B_TRAIN_INPUT_VERIFIED",split,nq,nc,pairs,summary["states"],flush=True)
    return {"mmap":cache,"states_per_view":summary["states"],"full":summary["full"],"positions":summary,
            "q":nq,"candidates":nc,"pairs":pairs,"token_identity":token,"task45_mask_sha256":sha(mask_data),
            "candidate_ids_sha256":array_sha(np.stack((ids,ci.astype(str),y.astype(str)),axis=1))}


def prep():
    check(read_json(ROOT/"A_C1_VS_C0_POSTHOC_RESULTS.json")["status"]=="COMPLETE_POSTHOC","Run A before B")
    check(not INPUT.exists() and not LOCK.exists(),"Existing B asset needs resume or verification")
    e=Evidence()
    pilot=read_json(e.pin(PILOT/"PROTOCOL_LOCK.json",SOURCE_LOCK))
    for n,d in pilot["code_sha256"].items():
        e.pin(PILOT/n,d)
    assert all(pilot["arms"][a]["rank"]==0 for a in ARMS)
    t25=read_json(e.pin(T25/"frozen_configuration.json"))
    t24=read_json(e.pin(T24/"training_configuration.json",t25["source_archives"]["task24_configuration_sha256"]))
    c=t24["sources"]
    check(c==t25["resources"],"Task24/25 source chain")
    mf=read_json(e.pin(T24/"raw_cache"/"manifest.json",c["raw_manifest_sha256"]))
    rconf=read_json(e.pin(T24/"raw_cache"/"frozen_configuration.json",c["raw_config_sha256"]))
    e.pin(T24/"raw_cache.py",rconf["raw_code_sha256"])
    check(mf["status"]=="PASS" and mf["configuration_sha256"]==c["raw_config_sha256"],"Task24 MATH raw manifest")
    t57=read_json(e.pin(TASK57/"TASK57_PROTOCOL_LOCK.json",T57_LOCK))
    model=inspect_model(e,t57,rconf)
    s1idx=manifest(e.pin(S1/"S1_MANIFEST.sha256"))
    s1=read_json(e.from_manifest(S1,"S1_SOURCE_MANIFEST.json",s1idx))["cells"]["math"]
    binding_path=e.pin(S1/s1["binding"],s1["binding_sha256"])
    b=arrays(binding_path)
    g=c["groups"]["math"]
    check(s1["r9_sha256"]==g["r9_sha256"],"MATH R9 chain")
    e.pin(EX.parent/"manifests"/"r9_e8_validation_subsets_seed2024.json",g["r9_sha256"])
    old_pair=read_json(e.pin(T09/"math_seed42_pairs.json",g["pair_archive_sha256"]))
    orders=assert_pair_orders(b,s1,g,old_pair)
    idx=manifest(e.pin(T45/"TASK45_MANIFEST.sha256"))
    t45=read_json(e.from_manifest(T45,"TASK45_CHECKPOINTS.json",idx))
    original=arrays(e.from_manifest(T45,"portable/math/population.npz",idx))
    pm={q:i for i,q in enumerate(b["questions"])}
    check(np.array_equal(original["qid"],[pm[k] for k in b["problem_id"]]) and np.array_equal(original["plan"],b["plan"]) and
          np.array_equal(original["ci"],b["candidate_index"]) and np.array_equal(original["y"],b["labels"]),
          "Task45 MATH development population")
    mask=task57_mask_function(e.pin_record(t57["code"]["common57.py"]))
    helpers=formatter(e,t57)
    tokenizer=helpers["load_tokenizer"](MODEL)
    native={}
    for seed in map(str,SEEDS):
        ref=s1["reference"][seed]
        check(ref==t45["original"]["math"][seed],"MATH initialized historical Full-LME")
        init=e.pin(ref["initial"],ref["initial_sha256"])
        ports=e.from_manifest(T45,f"portable/math/scores_{seed}.npz",idx)
        native[seed]={"init":str(init),"init_sha256":ref["initial_sha256"],"init_tensors":ref["initial_tensors"],
                      "portable":str(ports), "views":{}}
        for a,key in zip(VIEWS,("First","PhaseLast"),strict=True):
            r=t45["runs"][f"math/{key}/{seed}"]
            check(r["params"]==469461 and r["initial_tensors"]==ref["initial_tensors"],"Old MATH head count and init")
            w=e.pin(T45/r["checkpoint"],r["checkpoint_sha256"])
            tgt=e.pin(T45/r["selected_score"],r["selected_score_sha256"])
            check(np.array_equal(arrays(tgt)["score"],arrays(ports)[f"{key}__{key}"]),"Archived MATH native dev")
            native[seed]["views"][a]={"weight":str(w),"sha256":r["checkpoint_sha256"],"dev":str(tgt)}
    with tempfile.TemporaryDirectory(prefix=".b-input-",dir=ROOT) as tmp:
        work=Path(tmp)
        splits={s:split_audit(e,work,s,b,mf,s1["cache"][s],t45,idx,mask,tokenizer,helpers["build_verifier_text"]) for s in SHAPES}
        import shutil
        shutil.copyfile(binding_path,work/"binding.npz")
        rec={"status":"VERIFIED","splits":splits,"native":native,"orders_sha256":orders,
             "r9_sha256":g["r9_sha256"],"files":e.files,"snapshot":{x.name:sha(x) for x in work.iterdir()},
             "pilot_protocol_sha256":SOURCE_LOCK,"model":model}
        write_json(work/"receipt.json",rec)
        os.rename(work,INPUT)
    lock={"id":"B_MATH_TRAIN","frozen_taipei":now(),"input_sha256":sha(INPUT/"receipt.json"),
          "training":pilot["training"],"architecture":pilot["architecture"],"seeds":list(SEEDS),"views":list(VIEWS),
          "arms":{a:pilot["arms"][a] for a in ARMS},"epoch0":"Each MATH-domain Task24/25 Full-LME epoch0, matched tensors per seed",
          "pair_order_sha256":orders,"model":model,"code_sha256":sha(Path(__file__)),"pilot_code_sha256":pilot["code_sha256"],
          "max_gpu_seconds_combined":21600.}
    atom_json(LOCK,lock)
    print("B_MATH_TRAIN_LOCK",sha(LOCK),flush=True)


def training():
    import torch
    import vc_train as train
    lock=read_json(LOCK)
    rec=read_json(INPUT/"receipt.json")
    check(sha(INPUT/"receipt.json")==lock["input_sha256"] and sha(Path(__file__))==lock["code_sha256"],"MATH TRAIN lock")
    if DONE.exists():
        check(read_json(DONE)["lock_sha256"]==sha(LOCK),"Completion receipt does not match B lock")
        print("B_TRAIN_ALREADY_SEALED",flush=True)
        return
    check(all(sha(INPUT/k)==v for k,v in rec["snapshot"].items()),"MATH training snapshot")
    for name,digest in lock["pilot_code_sha256"].items():
        check(sha(PILOT/name)==digest,f"Pilot code {name}")
    check(torch.cuda.is_available() and torch.cuda.device_count()==1,"Expected one CUDA device")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    train.ROOT=ROOT;train.RUNS=RUNS;train.INPUTS=INPUT;train.ARMS=lock["arms"]
    budget=train.GpuBudget()
    try:
        val=train.ResidentViews("val",rec["splits"]["val"],budget)
        checks={}
        initial={}
        import vc_metrics
        b=arrays(INPUT/"binding.npz")
        d=vc_metrics.Development(b)
        for seed in SEEDS:
            r=rec["native"][str(seed)]
            initial[seed]=train.load_checkpoint(r["init"],r["init_sha256"])["head"]
            check(train.tensor_hashes(initial[seed])==r["init_tensors"],"MATH epoch0 tensors")
            p,q=[train.JointLME(initial[seed],0,seed) for _ in ARMS]
            check(train.tensor_hashes(p.state_dict())==train.tensor_hashes(q.state_dict())==r["init_tensors"] and
                  sum(train.count_tensors(p).values())==sum(train.count_tensors(q).values())==469461,
                  "MATH shared head init/control match")
            train.mask_smoke(initial[seed])
            for i,v in enumerate(VIEWS):
                native=r["views"][v]
                model=train.LME().cuda()
                model.load_state_dict(train.load_checkpoint(native["weight"],native["sha256"])["head"],strict=True)
                got=train.predict(model,val,budget,view=i)
                want=arrays(native["dev"])["score"]
                diff=float(abs(got-want).max())
                check(np.array_equal(got,want),f"Archived Task45 MATH native score drift {seed}/{v}: {diff}")
                checks[f"{seed}/{v}"]=diff
        pre={"status":"MATH_NATIVE_6_EXACT","lock_sha256":sha(LOCK),"gpu":torch.cuda.get_device_name(),"torch":str(torch.__version__),
             "cuda":torch.version.cuda,"native_max_abs":checks}
        if PRE.exists():
            check(read_json(PRE)==pre,"MATH GPU preflight drift")
        else:
            atom_json(PRE,pre)
        print("B_TRAIN_GPU_PREFLIGHT 6_NATIVE_EXACT",flush=True)
        tr=train.ResidentViews("train",rec["splits"]["train"],budget)
        for a in ARMS:
            for seed in SEEDS:
                train.fit_one(a,seed,initial[seed],b,d,{"train":tr,"val":val},budget,sha(LOCK))
        result={}
        for a in ARMS:
            for s in SEEDS:
                folder=RUNS/a/f"seed_{s}"
                run=read_json(folder/"sealed_run.json")
                epoch=run["selected_epoch"]
                k=folder/f"epoch_{epoch:02d}"
                row=read_json(k/"record.json")
                check(row["identity"]==run["identity"] and sha(k/"checkpoint.pt")==row["files"]["checkpoint.pt"],"Selected MATH checkpoint")
                result[f"{a}/{s}"]={"run":str(folder/"sealed_run.json"),"run_sha256":sha(folder/"sealed_run.json"),
                                     "epoch":epoch,"checkpoint":str(k/"checkpoint.pt"),
                                     "checkpoint_sha256":row["files"]["checkpoint.pt"],"selected_dev_metrics":row["dev"],
                                     "epoch0_sha256":sha(folder/"epoch_00"/"checkpoint.pt")}
        budget.update("complete")
        atom_json(DONE,{"status":"MATH_6_HEADS_SEALED","lock_sha256":sha(LOCK),"preflight_sha256":sha(PRE),
                        "finished_taipei":now(),"gpu_session":budget.path.name,"cells":result})
    except BaseException:
        budget.update("failed")
        raise
    print("B_TRAIN_COMPLETE",sha(DONE),flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["--audit"]:
        prep()
    elif sys.argv[1:]==["--train"]:
        training()
    else:
        raise SystemExit("stage_b_train.py --audit | --train")
