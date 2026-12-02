"""Identity, coverage and immutable planning receipts for the 24-head task."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from audit24 import ROOT,EX,FZ,CLOSURE,T57,POOL,FZ_SHA,SEEDS,VIEWS,immutable
from frozen_inputs import (Evidence, MODEL, T57_LOCK, arrays,array_sha,atom_json,check,manifest,now,read_json,read_jsonl,sha,task57_mask_function)
from frozen_stats import target_population
from vc_inputs import T45
import frozen_inputs as prior_frozen
from stage_b_train import formatter,replay_token_lengths

PILOT=EX/"VC-LME-PILOT-01"
T56=EX/"AIJ-Task56-Cross-Backbone-View-Alignment"
T58=EX/"AIJ-Task58-Llama-Equal-Budget-Views"
P2=EX/"AIJ-Task44P1P2-Budget-HH-SVAMP"
BF=EX/"BASELINE-FINAL-01"
INPUT=ROOT/"INPUT_IDENTITY_LOCK.json"
TRAIN=ROOT/"TRAIN_PROTOCOL_LOCK.json"
EVAL=ROOT/"EVAL_PROTOCOL_LOCK.json"
THREE=("Full",*VIEWS)
GAPS_DB=ROOT/"J_TRAINING_COMPLETE.json"
MODEL_NAMES={"QM":"Qwen2.5-Math-7B","QB":"Qwen2.5-7B Base","LB":"Llama-3.2-3B Base","LM":"FineMath-Llama-3B"}
REVS={"QM":("Qwen/Qwen2.5-Math-7B","b101308fe89651ea5ce025f25317fea6fc07e96e",3584,469461),
      "QB":("Qwen/Qwen2.5-7B","d149729398750b98c0af14eb82c78cfe92750796",3584,469461),
      "LB":("meta-llama/Llama-3.2-3B","13afe5124825b4f3751f836b40dafda64c1ed062",3072,403925),
      "LM":("HuggingFaceTB/FineMath-Llama-3B","00337b07f25b82ff07eb264cddc45fb7a6a7c02c",3072,403925)}
B_MODELS=("J0","J1")
POOLS=("test","svamp")
T56_SHA="5352812b536811106617b7c8b567aca0f73ca1b948f02ef6edf4e932e8f073a7"
T58_SHA="9f74cef5e7a545693dc9c9e8284ab77b26545f24b28e78a3a3b6da1829675b6a"
PILOT_SHA="95e83f633e92fc76a3c3ae9f4b12aec3c593d146bc34252eed838915b5c690e8"
EXPECTED_SCAN=("target_asset_inventory.txt","all_cache_inventory.txt","archives_checked.txt","cache_links.txt")


def from_ledger(e,dir,name,ledger="SHA256SUMS.txt"):
    return e.from_manifest(dir,name,manifest(e.pin(dir/ledger)))


def ident(e,path,digest=None):
    p=e.pin(path,digest)
    return {"path":str(p),**e.files[str(p)]}


def model_check(e,name,task):
    r=task["models"][name]["backbone"]
    repo,revision,width,params=REVS[name]
    check((r["repo"],r["revision"],r["width"],r["layers"])==(repo,revision,width,28),f"Model {name}")
    for x in r["files"].values():
        e.pin_record(x)
    return {"family":name,"name":MODEL_NAMES[name],"repo":repo,"revision":revision,"width":width,
            "params":params,"directory":r["path"],"layer":28,"hook":27,"before_final_norm":True,
            "generator_dtype":"BF16","state_dtype":"FP16","readout_dtype":"FP32",
            "model_files_sha256":{k:x["sha256"] for k,x in r["files"].items()}}


def check_indices(lengths,offs,head,tail,mask):
    target=np.r_[0,np.cumsum((lengths+3)//4,dtype=np.int64)]
    check(np.array_equal(target,offs),"Integer K and mask extent")
    values={}
    for n in np.unique(lengths):
        h,t=mask(int(n),VIEWS[0]),mask(int(n),VIEWS[1])
        j=np.arange((n+3)//4)
        check(np.array_equal(h,j*n//len(j)) and np.array_equal(t,(j+1)*n//len(j)-1),
              "Independent task formula")
        values[int(n)]=(h,t,int(np.intersect1d(h,t).size))
    overlap=0
    for i,n in enumerate(lengths):
        h,t,z=values[int(n)]
        sl=slice(offs[i],offs[i+1])
        check(np.array_equal(head[sl],h) and np.array_equal(tail[sl],t),f"Historical indices row {i}")
        overlap+=z
    check(overlap==0,"Archived GSM8K overlap differs from Task45")
    return {"all_states":int(lengths.sum()),"H":int(offs[-1]),"T":int(offs[-1]),"intersection":overlap,
            "head_sha256":array_sha(head),"tail_sha256":array_sha(tail)}


def train_dev(e,m,model,b,old,pilot,task56,task58,mask,f):
    tok=f["load_tokenizer"](Path(model["directory"]))
    width=model["width"]
    refs={}
    for split in ("train","val"):
        r=pilot["splits"][split]["mmap"] if m=="QM" else ((task58["raw_base"] if m=="LB" else task56["raw"][m])["gsm8k"][split])
        raw=e.pin_record(r if m=="QM" else r["value"])
        off=e.pin(r["offsets"],r["offsets_sha256"]) if m=="QM" else e.pin_record(r["offsets"])
        if m=="QM":
            mpath=e.pin(PILOT/"inputs"/f"positions_{split}.npz",pilot["local_files"][f"positions_{split}.npz"])
            d=arrays(mpath);pair=(d["offsets"],d[VIEWS[0]],d[VIEWS[1]])
            check(all(array_sha(d[v])==pilot["splits"][split]["positions_sha256"][v] for v in VIEWS),"Pilot mask identity")
            task_path=from_ledger(e,T45,f"masks/gsm8k_{split}.npz","TASK45_MANIFEST.sha256")
            t=arrays(task_path)
            check(all(np.array_equal(v,t[k]) for v,k in zip(pair,("offs","First","PhaseLast"),strict=True)),
                  "Task45 identical masks")
        else:
            mpath=e.pin_record((task58 if m=="LB" else task56)["masks"][m]["gsm8k"][split])
            d=arrays(mpath); pair=(d["offs"],d["F"],d["L"])
        lengths=np.diff(np.load(off,allow_pickle=False))
        size=26967 if split=="train" else 2988
        q,ci,y=(b[f"{split}_{key}"] for key in ("problem_id","candidate_index","label"))
        check(len(lengths)==size and np.all(lengths>0) and r["shape"]==[int(lengths.sum()),width] and
              raw.stat().st_size==2*width*lengths.sum(),"FP16 raw extent")
        if m!="QM":
            check(np.array_equal(d["questions"][d["qid"]],q) and np.array_equal(d["ci"],ci) and
                  np.array_equal(d["length"],lengths),"Archived mask order vs canonical order")
        else:
            check(np.array_equal(lengths,b[f"{split}_lengths_math"]),"Pilot state extents")
        rec=old["splits"][split]["mmap"]
        canonical=read_jsonl(e.pin(rec["canonical"],rec["canonical_sha256"]))
        check(len(canonical)==size and all((str(x["problem_id"]),int(x["candidate_index"]),int(x["label"]))==
              (str(a),int(j),int(k)) for x,a,j,k in zip(canonical,q,ci,y,strict=True)), "Canonical train/dev candidates")
        mp=raw.parent/"candidate_meta.jsonl"
        cache_receipt={}
        if mp.is_file():
            mr=read_jsonl(e.pin(mp))
            check(len(mr)==size and all((str(x["problem_id"]),int(x["candidate_index"]),int(x["label"]),int(x["response_tokens"]))==
                (str(a),int(i),int(j),int(k)) for x,a,i,j,k in zip(mr,q,ci,y,lengths,strict=True)), "Raw candidate row identity")
            cache_receipt={"metadata":str(mp),"metadata_sha256":sha(mp)}
        token=replay_token_lengths(canonical,tok,f["build_verifier_text"],lengths)
        audit=check_indices(lengths,*pair,mask)
        refs[split]={"shape":r["shape"],"values":ident(e,raw),"offsets":ident(e,off),"masks":ident(e,mpath),
                     "views":audit,"token_plan":token,"metadata":cache_receipt}
        print("PRECHECK_TRAIN_DEV_OK",m,split,size,audit["all_states"],flush=True)
    return refs


def initial_check(e,m,pilot,t56,t58,params,width):
    import torch
    from vc_train import tensor_hashes
    refs=pilot["native"] if m=="QM" else (t58 if m=="LB" else t56)["full_heads"][m]["gsm8k"]
    result={}
    for seed in map(str,SEEDS):
        r=refs[seed]
        ck=ident(e,r["initial"],r["initial_sha256"])
        state=torch.load(ck["path"],map_location="cpu",weights_only=True)["head"]
        mine=tensor_hashes(state)
        check(state["proj.weight"].shape==(128,width) and all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in state.values())
              and sum(t.numel() for t in state.values())==params and (r["initial_tensors"] is None or mine==r["initial_tensors"]),
              f"Initial tensor geometry {m}/{seed}")
        result[seed]={**ck,"tensor_sha256":mine}
    return result


def qwenbase_tail_limit(e,task,pool):
    feature_pool="gsm8k_test" if pool=="test" else pool
    root=BF/"results"/"features"/"QB"/feature_pool
    r=read_json(from_ledger(e,BF,f"results/features/QB/{feature_pool}/RECEIPT.json"))
    x=arrays(e.pin_record(r["order"]))
    lengths=np.diff(arrays(e.pin_record(task["tokens"]["QB"][pool]["plan"]))["response_offsets"])
    data=Path(r["features"]["path"])
    packed=np.load(data,mmap_mode="r",allow_pickle=False)
    check(data.is_file() and len(lengths)==len(x["row_id"]) and np.array_equal(x["row_id"],np.arange(len(lengths)))
          and np.array_equal(x["per_layer_k"],np.minimum(lengths,16)) and packed.shape==(int(x["offsets"][-1]),3584),
          "BASELINE-FINAL tail-only archive identity")
    return {"partial_file":str(data),"archived_file_sha256":r["features"]["sha256"],
            "source_receipt_sha256":sha(root/"RECEIPT.json"),"positions":"Only last min(T,16) response positions at five layers",
            "candidates_with_K_gt_saved_tail":int(np.sum((lengths+3)//4>x["per_layer_k"]))}


def lb_svamp(e,task):
    r=read_json(from_ledger(e,P2,"p2_sources/svamp_L1.json"))
    z=r["cache"];g=z["splits"]["ood"]
    check((z["revision"],z["width"],z["block"],z["pre_final_norm"])==(REVS["LB"][1],3072,28,True),"Llama Base SVAMP archive")
    v=ident(e,g["file"],g["sha256"])
    p=ident(e,g["plan"],g["plan_sha256"])
    a=arrays(p["path"]); b=arrays(e.pin_record(task["tokens"]["LB"]["svamp"]["plan"]))
    # Both archives arose from the same candidate tokenization described in Task57.
    check(all(np.array_equal(a[x],b[y]) for x,y in (("ids","ids"),("off","token_offsets"),("idx","response_indices"),("roff","response_offsets")))
          and g["shape"]==[int(a["roff"][-1]),3072] and v["bytes"]==2*3072*a["roff"][-1],"Llama Base SVAMP offsets/tokens")
    return {"status":"VERIFIED","values":v,"token_plan":p,"shape":g["shape"]}


def check_target_pools(e,f57,old):
    out={}
    for pool in POOLS:
        q=old["pools"][pool]
        meta=f57["populations"][pool]
        check(q["binding"]==meta["replay"] and q["group_sha256"]==meta["group_hash"] and q["labels_sha256"]==meta["labels_sha256"],
              f"Historical target identity {pool}")
        b=target_population(pool,q)
        for k in ("binding","canonical","r9","unlabeled","token_plan"):
            e.pin_record(q[k])
        body=read_jsonl(Path(q["canonical"]["path"]))
        text=read_jsonl(Path(q["unlabeled"]["path"]))
        check(all(all(a[k]==z[k] for k in ("problem","solution_text","candidate_index","problem_id"))
                  for a,z in zip(body,text,strict=True)), "Canonical archive unlabeled text")
        cache=q["cache"]
        raw=e.pin_record(cache["value"])
        offsets=np.load(e.pin_record(cache["offsets"]),allow_pickle=False) if "offsets" in cache else arrays(e.pin_record(cache["plan"]))["roff"]
        token=arrays(q["token_plan"]["path"])
        x=arrays(e.pin(FZ/"inputs"/f"{pool}_positions.npz",old["local_files"][f"{pool}_positions.npz"]))
        check(np.array_equal(offsets,token["response_offsets"]) and cache["shape"]==[int(offsets[-1]),3584]
              and len(b["labels"])==q["candidates"] and raw.stat().st_size==2*3584*offsets[-1],"Qwen Math target raw span")
        audit=check_indices(np.diff(offsets),x["offsets"],x[VIEWS[0]],x[VIEWS[1]],task57_mask_function(T57/"common57.py"))
        check(audit["all_states"]==q["masks"]["full"] and audit["H"]==q["masks"]["states"] and
              all(array_sha(x[v])==q["masks"]["positions_sha256"][v] for v in VIEWS),"Qwen Math target mask")
        out[pool]={**q,"mask_file":str(FZ/"inputs"/f"{pool}_positions.npz"),"audit":audit}
    return out


def precheck():
    if INPUT.exists():
        print("INPUT_IDENTITY_ALREADY_SEALED",sha(INPUT),flush=True)
        return
    e=Evidence()
    for f in (*EXPECTED_SCAN,"device.txt"):
        e.pin(ROOT/"logs"/f)
    disk=(ROOT/"logs"/"device.txt").read_text()
    check("RTX 5090" in disk and "2.8.0" in disk,"Historical Torch backend and visible device")
    f57=read_json(e.pin(T57/"TASK57_PROTOCOL_LOCK.json",T57_LOCK))
    e.pin_record(f57["code"]["common57.py"])
    t56=read_json(e.pin(T56/"TASK56_LOCK.json",T56_SHA))
    t58=read_json(e.pin(T58/"TASK58_LOCK.json",T58_SHA))
    pv=read_json(e.pin(PILOT/"PROTOCOL_LOCK.json",PILOT_SHA))
    for name,h in pv["code_sha256"].items():e.pin(PILOT/name,h)
    p=read_json(e.pin(PILOT/"inputs"/"receipt.json",pv["inputs_sha256"]))
    b=arrays(e.pin(PILOT/"inputs"/"binding.npz",p["local_files"]["binding.npz"]))
    check([array_sha(b[f"order_{i}"]) for i in range(1,6)]==p["pair_order_sha256"] and
          b["plan"].shape==(189,50,8) and b["order_1"].shape==(78404,2) and len(np.unique(b["train_problem_id"]))==1701 and
          np.all(b["problem_id"][b["plan"]]==b["questions"][:,None,None]),"Historical GSM8K pairing and development roster")
    a=arrays(e.pin_record(t56["bindings"]["gsm8k"]))
    for k in ("questions","plan","labels","problem_id","candidate_index","val_pairs","train_problem_id","train_candidate_index","train_label",
              *(f"order_{i}" for i in range(1,6))):
        check(np.array_equal(a[k],b[k]),f"Cross-backbone GSM8K common binding {k}")
    bf_lock=read_json(e.pin(FZ/"VC_LME_FROZEN_EVAL_01_LOCK.json",FZ_SHA))
    fz=read_json(e.pin(FZ/"inputs"/"receipt.json",bf_lock["inputs_sha256"]))
    target=check_target_pools(e,f57,fz)
    pure_formatter=formatter(e,f57)
    mask=task57_mask_function(T57/"common57.py")
    identities={}
    for m in REVS:
        try:
            mod=model_check(e,m,f57)
            bases=train_dev(e,m,mod,b,p,p,t56,t58,mask,pure_formatter)
            seeds=initial_check(e,m,p,t56,t58,mod["params"],mod["width"])
        except (ValueError,FileNotFoundError,KeyError) as exc:
            identities[m]={"status":"BLOCKED_IDENTITY_MISMATCH","detail":str(exc),"model":MODEL_NAMES[m]}
            print("PRECHECK_IDENTITY_FAILURE",m,type(exc).__name__,str(exc),flush=True)
            continue
        if m=="QM":
            identities[m]={"status":"READY","model":mod,"train_dev":bases,"initial":seeds,"target":target}
        else:
            historical={}
            for pool in POOLS:
                token=f57["tokens"][m][pool]["plan"]
                q=arrays(e.pin_record(token))
                fee=read_json(from_ledger(e,T57,f"results/{pool}/{m}/GPU_RECEIPT.json"))
                check(q["response_offsets"].shape==(target[pool]["candidates"]+1,) and
                      fee["transformer_rows"]==target[pool]["candidates"] and fee["lock_sha256"]==T57_LOCK,
                      "Task57 archived target plan and inline GPU receipt")
                state=Path(fee["features"]["path"])
                with np.load(e.pin_record(fee["features"]),allow_pickle=False) as z:
                    retained={k:list(z[k].shape) for k in z.files}
                historical[pool]={"status":"BLOCKED_CACHE_MISSING","token_plan":token,"candidate_rows":target[pool]["candidates"],
                                  "Task57_inline_forward_rows":fee["transformer_rows"],"retained_features_path":str(state),
                                  "retained_feature_shapes":retained,"full_states_expected":int(q["response_offsets"][-1])}
                if m=="QB":
                    historical[pool]["tail_only"]=qwenbase_tail_limit(e,f57,pool)
            if m=="LB":
                try:
                    historical["svamp"]={**historical["svamp"],**lb_svamp(e,f57)}
                except (ValueError,FileNotFoundError,KeyError) as exc:
                    historical["svamp"]["diagnostic"]=str(exc)
            identities[m]={"status":"BLOCKED_CACHE_MISSING","model":mod,"train_dev":bases,"initial":seeds,"target":historical,
                           "detail":"Complete block-28 FP16 states or an equivalent full candidate-wise H/T slice are absent for the required GSM8K fixed pool"}
            print("PRECHECK_TARGET_BLOCKED",m,[k for k,v in historical.items() if v["status"]!="VERIFIED"],flush=True)
    timing=ident(e,CLOSURE/"C_NATIVE_TIMING_SUMMARY.csv","cdfd283445b6d5c29fec2b850bd0da6ca60b629be5583c455dad8294403319d0")
    stats=ident(e,from_ledger(e,T57,"results/TASK57_STATISTICS.json"))
    historical=ident(e,CLOSURE/"A_C1_VS_C0_POSTHOC_RESULTS.json","5cc30461a9562420fe869ec010ad8dbe1a2dda66f71ea6d9a20394a741b3f56e")
    archive=ident(e,from_ledger(e,T57,"results/SCORE_ARCHIVE.json"))
    x={"status":"INPUT_PRECHECK_SEALED","taipei":now(),"models":identities,"expected_heads":24,
       "binding":ident(e,PILOT/"inputs"/"binding.npz",p["local_files"]["binding.npz"]),
       "pair_order_sha256":p["pair_order_sha256"],"reference_sources":{"cost":timing,"Task57_absolute":stats,
        "old_C1_C0_posthoc":historical,"Task57_scores":archive},"files":e.files,"pilot_sha256":PILOT_SHA}
    atom_json(INPUT,x)
    render_precheck(x)
    print("INPUT_IDENTITY_LOCK",sha(INPUT),flush=True)


def render_precheck(x):
    a=["# 预检｜TPAMI3-SPARSE-TO-FULL-24H-01","",
       "检索了工程目录、全部相关 mmap、指向状态文件的链接以及较大归档目录。10 月备份的恢复说明排除了大状态数组。"
       "分别验证实际找到的候选、tokenizer、响应长度、层位、FP16 与历史掩码。额外的 A 目标池通常只有 Task57 的旧评分和 32 维表示。",
       "","| 骨干 | train / dev | GSM8K 目标 | SVAMP 目标 | 执行身份 |",
       "| --- | --- | --- | --- | --- |"]
    for m,c in x["models"].items():
        q="核验通过" if "train_dev" in c else "见日志"
        target=c.get("target",{})
        trainable=c["status"]
        def status(pool):
            return "核验通过" if target.get(pool,{}).get("status","VERIFIED" if trainable=="READY" else "")=="VERIFIED" else "缺缓存或未核实"
        a.append(f"| {MODEL_NAMES[m]} | {q} | {status('test')} | {status('svamp')} | `{trainable}` |")
    a+=["","Qwen Base 的五层 hidden16 缓存仅覆盖响应尾部，无法覆盖全候选的历史 BinHead25/BinTail25 索引。"
        "Llama Base 的 SVAMP 原始缓存可用，GSM8K 固定池仅发现旧缓存元数据与 Task57 逐候选评分。"
        "FineMath 的两池沿用 Task57 前向回执及旧表示，当前挂载盘缺少可重用原始状态。",
        "","资源与硬件留档 `logs/device.txt`，缓存检索留档 `logs/target_asset_inventory.txt`、"
        "`logs/all_cache_inventory.txt`、`logs/cache_links.txt`、`logs/archives_checked.txt`。",
        f"输入摘要为 `{sha(INPUT)}`。",""]
    immutable(ROOT/"PRECHECK_REPORT.md","\n".join(a))


def freeze_train():
    assets=read_json(INPUT)
    p=read_json(PILOT/"PROTOCOL_LOCK.json")
    code=("precheck24.py","audit24.py","train24.py","evaluate24.py","TASK.md")
    matrix=[]
    for m in REVS:
        arms=B_MODELS if m=="QM" else ("C0","C1")
        for arm in arms:
            for seed in SEEDS:
                matrix.append({"model":m,"arm":arm,"seed":seed,"status":assets["models"][m]["status"]})
    check(len(matrix)==24,"Authorized number of cells")
    lock={"id":"TPAMI3-SPARSE-TO-FULL-24H-01","frozen_taipei":now(),"inputs_sha256":sha(INPUT),
          "four_backbones":REVS,"code_sha256":{f:sha(ROOT/f) for f in code},
          "matrix":matrix,"initialization":"Original archived family Full-LME epoch0; same tensors per seed across the two arms",
          "exact_pilot":p["training"],"source_pilot_protocol_sha256":PILOT_SHA,
          "losses":{"C0":"mean(rH,rT)","C1":"mean(rH,rT)+0.1*mean(Huber1(H-T))",
                    "J0":"mean(rF,rH,rT)","J1":"mean(rF,rH,rT)+0.1*mean(Huber1(F-H),Huber1(F-T),Huber1(H-T))"},
          "rank":"mean softplus of negative directed positive-negative gap",
          "architecture":{k:v for k,v in p["architecture"].items() if not k.startswith("adapter")},
          "A_view_order":list(VIEWS),"B_view_order":list(THREE),
          "selection":"Earliest epoch >0 maximizing equal selected train-view mean strict dev Pair-Macro",
          "no_target_pool_use_for_selection":True,"training_orders_sha256":assets["pair_order_sha256"],
          "resources":{"warn_gpu_seconds":14400,"max_gpu_seconds":28800,"max_trained_heads":24,
                       "states_read_only":True,"backbone_forwards":0}}
    if TRAIN.exists():
        old=read_json(TRAIN)
        check({k:v for k,v in old.items() if k!="frozen_taipei"}=={k:v for k,v in lock.items() if k!="frozen_taipei"},
              "Existing training protocol differs")
    else:
        atom_json(TRAIN,lock)
    print("TRAIN_PROTOCOL_LOCK",sha(TRAIN),flush=True)


def locked():
    a=read_json(TRAIN)
    check(a["inputs_sha256"]==sha(INPUT) and all(sha(ROOT/k)==v for k,v in a["code_sha256"].items()),"Training lock hashes")
    return a,read_json(INPUT)


if __name__=="__main__":
    z=argparse.ArgumentParser()
    z.add_argument("action",choices=("precheck","freeze"))
    opts=z.parse_args()
    {"precheck":precheck,"freeze":freeze_train}[opts.action]()
