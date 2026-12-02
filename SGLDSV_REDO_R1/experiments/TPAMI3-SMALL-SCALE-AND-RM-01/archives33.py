"""Row-by-row provenance checks for native heads and the four approved RM archives."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch

from small33 import *

RM_MODELS = {
    "internlm2_1_8b_reward":("InternLM2-1.8B-Reward","general_rm","internlm_get_score","internlm/internlm2-1_8b-reward"),
    "reasonflux_prm_1p5b":("ReasonFlux-PRM-1.5B","math_prm","reasonflux_scalar","Gen-Verse/ReasonFlux-PRM-1.5B"),
    "eurus_rm_7b":("Eurus-RM-7B","reasoning_rm","eurus_scalar","openbmb/Eurus-RM-7b"),
    "skywork":("Skywork-Reward-Llama-3.1-8B-v0.2","general_rm","official_single_unpadded",
               "Skywork/Skywork-Reward-Llama-3.1-8B-v0.2"),
}
ARCHIVE = ROOT/"ARCHIVE_REUSE_RECEIPT.json"
HS_PATH = R1/"manifests/HSRM_MATCHED"
WO = V2/"manifests"
SG_CODE = R1.parent/"SG_LDSV_GITHUB_CLEAN/sg_ldsv/model.py"
SG_SRC_URL="https://github.com/laoyu072466-cyber/SG-LDSV-CODE/commit/6a1f99c6bed68c0252d8303e48d81e304afbff17"
HS_SRC_URL="https://aclanthology.org/2026.emnlp-main.1751/"
CLUE_SRC_URL="https://aclanthology.org/2026.acl-long.788/"


def jsonl_scores(path, b, label=False):
    with Path(path).open(encoding="utf-8") as f:
        meta=json.loads(next(f))["__metadata__"]
        raw=[json.loads(row) for row in f]
    check(len(raw)==len(b["labels"]) and all(
        (str(x["problem_id"]),str(x["candidate_index"]))==(str(q),str(c)) and
        (not label or int(x["label"])==int(y)) for x,q,c,y in zip(raw,b["problem_id"],b["candidate_id"],b["labels"],strict=True)),
        f"Exact score-row ID, order and available label {path}")
    vals=np.asarray([float(x["score"]) for x in raw],dtype=np.float64)
    check(np.isfinite(vals).all(),"All archived scores finite")
    return meta,vals


def check_candidate_meta(path, b, length):
    rows=read_jsonl(Path(path))
    check(len(rows)==len(b["labels"]) and all(
       (str(x["problem_id"]),str(x["candidate_index"]),int(x["label"]),int(x["response_tokens"]))==(str(q),str(k),int(y),int(n))
       for x,q,k,y,n in zip(rows,b["problem_id"],b["candidate_id"],b["labels"],length,strict=True)),f"Native archive candidate identity {path}")


def count_safetensors(mod):
    tensors=0
    for x in mod["safetensors"]:
        p=Path(mod["path"])/x["name"]
        check(p.stat().st_size==x["bytes"], "Local archived reward model shard size")
        with p.open("rb") as f:
            num=struct.unpack("<Q",f.read(8))[0]
            check(0<num<100_000_000,"Safetensors header")
            header=json.loads(f.read(num))
        tensors+=sum(int(np.prod(v["shape"],dtype=np.int64)) for k,v in header.items() if k!="__metadata__")
    return tensors


def archive_sg(p,b,lens,ledger,source_record,train_manifest):
    trained=[]
    values={}
    sg=read_json(T52/"sg/repo_revision.json")
    check(sg["commit"]=="6a1f99c6bed68c0252d8303e48d81e304afbff17" and
          sha(SG_CODE)==sg["files"]["sg_ldsv/model.py"]["sha256_local"],"Authorized SG code bytes")
    root=V2/"caches/qwen25math_1p5b"/FILE_POOLS[p]
    hist=read_json(root/"cache_manifest.json")
    check(hist["kind"]=="layer21" and hist["dtype"]=="float16" and hist["shape"]==[int(lens.sum()),WIDTH]
          and hist["canonical_sha256"]==source_record["canonical"]["sha256"],"SG native cache geometry and corpus")
    for seed in SEEDS:
        s=next(x for x in ledger if (x["dataset"],x["split"],x["method"],str(x["seed"]))==(NAMES[p].lower(),"test","sg_ldsv",str(seed)))
        path=source(s["path"],s["score_file_sha256"])
        m,v=jsonl_scores(path["path"],b)
        head=source(s["source_path"],s["checkpoint_sha256"])
        cp=torch.load(head["path"],weights_only=True,map_location="cpu")
        check(m["checkpoint_sha256"]==head["sha256"] and m["cache_data_sha256"]==s["cache_data_sha256"]
              and all(m[x]==y for x,y in (("backbone","Qwen2.5-Math-1.5B"),("dataset_family_head",DOMAIN[p]),("zero_shot_transfer",p=="svamp"),
                                            ("candidate_rows",len(v)),("protocol_frozen_sha256",train_manifest["protocol_sha256"]))) and
              s["training_manifest_sha256"]==sha(WO/"training_1p5b_manifest.json") and cp["backbone"]=="Qwen2.5-Math-1.5B"
              and cp["method"]=="sg_ldsv" and cp["hidden_size"]==WIDTH and int(cp["seed"])==seed,
              "SG-LDSV author's archived matching-width head and test score")
        check_candidate_meta(source(root/"candidate_meta.jsonl",s["candidate_meta_sha256"])["path"],b,lens)
        trained.append({"seed":seed,"score":path,"checkpoint":head,"params":sum(x.numel() for x in cp["head_state_dict"].values()),
                        "epoch":cp["best_epoch"],"historical_seconds":s.get("wall_seconds"),"source_cache_sha256":s["cache_data_sha256"]})
        values[f"SG_{seed}"]=v
    return values, {"status":"VERIFIED_HISTORICAL","definition":"Official SG-LDSV gated adjacent transitions and endpoint",
        "layer":21,"positions":"all response positions; T-1 transitions","heads":trained,"code":source(SG_CODE),
        "source_url":SG_SRC_URL,"states":int(lens.sum()),"fp16_bytes":int(lens.sum())*WIDTH*2,
        "historical_cache_manifest":source(root/"cache_manifest.json")}


def archive_hs(p,b,c,ledger,select):
    d=NAMES[p].lower(); vals={}; rows=[]
    target=arrays(pin(c["tokens"]))
    hist=source(R1/"analysis/hsrm_matched/boundaries/1p5b"/f"{d}_test.npz")
    h=arrays(hist["path"])
    check(np.array_equal(target["step_offsets"],h["offsets"]) and np.array_equal(target["step_indices"],h["indices"]),
          "Task52 delimiter and pre-boundary step locations match each target row")
    for seed in SEEDS:
        s=next(x for x in ledger if x["scale"]=="1p5b" and (x["dataset"],int(x["seed"]))==(d,seed))
        pick=next(x for x in select["records"] if x["scale"]=="1p5b" and (x["dataset"],int(x["seed"]))==(DOMAIN[p],seed))
        path=source(s["score_path"],s["score_sha256"]); cp=source(pick["checkpoint"],pick["checkpoint_sha256"])
        meta,values=jsonl_scores(path["path"],b,True)
        check(meta["checkpoint_sha256"]==cp["sha256"] and meta["protocol_sha256"]==select["protocol_sha256"] and
              meta["scale"]=="1p5b" and int(meta["seed"])==seed and pick["final_step"]==1000 and not pick["test_accessed"],
              "HSRM step readout trial and independent domain")
        w=torch.load(cp["path"],map_location="cpu",weights_only=True)
        check(w["scale"]=="1p5b" and w["dataset"]==DOMAIN[p] and w["gradient_step"]==1000 and int(w["seed"])==seed,
              "HSRM checkpoint width, domain and fixed step")
        rows.append({"seed":seed,"score":path,"checkpoint":cp,"params":sum(x.numel() for x in w["head_state_dict"].values()),
                     "step":1000,"historical_best":s["best_at_8"]})
        vals[f"HS_{seed}"]=values
    n=int(h["offsets"][-1])
    return vals, {"status":"VERIFIED_HISTORICAL","definition":"Task52 paper reimplementation, two-layer Transformer at true reencoded step boundaries",
        "layer":28,"positions":"state preceding each historical step delimiter and final response token","heads":rows,
        "boundary":hist,"source_url":HS_SRC_URL,"states":n,"fp16_bytes":n*WIDTH*2}


def archive_rm(p,b,c,records,models,old_lock):
    values={}
    scores={}
    for key,n in list(RM_MODELS.items())[:3]:
        try:
            rr=next(y for y in records if y["dataset"]==NAMES[p].lower() and y["model_tag"]==key)
            x=source(rr["score_path"],rr["score_sha256"])
            meta,v=jsonl_scores(x["path"],b)
            check(meta["model_tag"]==key and meta["official_interface"]==n[2] and
                  meta["official_model_card"]==f"https://huggingface.co/{n[3]}" and meta["protocol_frozen_sha256"]==old_lock and
                  rr["truncated"]==rr["nonfinite"]==0 and rr["smoke"]["status"]=="PASS" and
                  rr["candidate_rows"]==len(v),"Exact historical official interface and full score vector")
            values[key]=v
            scores[key]={"status":"VERIFIED_HISTORICAL","score":x,"official":meta,"model":models[key],
                         "historical_scoring_seconds":rr["wall_seconds"],"historical_batch":rr["smoke"]["effective_scoring_batch_size"],
                         "candidate_input_sha256":c["canonical"]["sha256"],"forwards_this_task":0}
        except (OSError,RuntimeError,ValueError,KeyError,StopIteration) as exc:
            scores[key]=fail(exc)
    return values,scores


def archive_sky(p,b,c,gr,grsha):
    rev="d4117fbfd81b72f41b96341238baa1e3e90a4ce1"
    if p=="svamp":
        d=SKY/"results/predictions/skywork/svamp"
        z=source(SKY/"SVAMP_STATISTICS.json","9b52704ada3d039987e68f7535681e5aa14f361495b130dc09de4c39beeaefad")
        rec=read_json(d/"RECEIPT.json")
        points=read_json(z["path"])
        x=source(d/"scores.npz","5ae21071e9b52fe723105da799b6b4fddabfefe5a38f3c3863c41e0a4ccf48a8")
        check(points["pool_binding_sha256"]==rec["binding_sha256"]==c["binding"]["sha256"] and
              rec["text_sha256"]==c["unlabeled"]["sha256"] and points["revision"]==rev,"Skywork SVAMP identity")
        historical_refs={"statistics":z,"metrics_pct":points["metrics_pct"]}
    else:
        d=GR/"results/predictions/skywork"/FILE_POOLS[p]
        rec=read_json(d/"RECEIPT.json")
        t=gr["pools"][FILE_POOLS[p]]
        label=c["label_sha256"] if p=="math" else c["labels_sha256"]
        check(rec["lock_sha256"]==grsha and rec["binding_sha256"]==t["binding"]["sha256"]
              and t["canonical"]["sha256"]==c["canonical"]["sha256"] and t["group_sha256"]==c["group_sha256"]
              and t["label_sha256"]==label,"Skywork previous corpus bind")
        x=source(d/"scores.npz",rec["scores"]["sha256"])
        historical_refs={"historical_metrics_csv":source(GR/"results/statistics/ABSOLUTE_METRICS.csv")}
    z=arrays(x["path"]);v=z["score"]
    check(np.array_equal(z["problem_id"].astype(str),b["problem_id"].astype(str)) and
          np.array_equal(z["candidate_index"].astype(str),b["candidate_id"].astype(str)) and np.isfinite(v).all()
          and rec["scores"]["sha256"]==x["sha256"] and gr["models"]["skywork"]["revision"]==rev,
          "Skywork deterministic archived vector and official checkpoint")
    return v, {"status":"VERIFIED_HISTORICAL_ONLY","score":x,"revision":rev,"historical_receipt":source(d/"RECEIPT.json"),
                "params":gr["models"]["skywork"]["params"],"historical_scoring_seconds":rec["score_s"],
                "historical_gpu":rec["gpu"],"historical_batch":1,"historical_input_tokens":rec["input_tokens"],
                "historical_peak_bytes":rec["allocated_peak"],"forwards_this_task":0,**historical_refs}


def run():
    if ARCHIVE.exists():
        print("ARCHIVE_AUDIT_REUSED",sha(ARCHIVE),flush=True)
        return
    inputs=load_lock("inputs")
    hist_source={k:source(WO/k) for k in ("scoring_1p5b_manifest.json","training_1p5b_manifest.json",
                   "wo07_model_input_lock.json","wo07_scoring.json","wo07_final_manifest.json","canonical_data_manifest.json",
                   "canonical_sha256.txt","protocol_frozen_wo03.lock.json")}
    sg=read_json(hist_source["scoring_1p5b_manifest.json"]["path"])["records"]
    sg_train=read_json(hist_source["training_1p5b_manifest.json"]["path"])
    hs=read_json(HS_PATH/"test_eval_manifest.json")
    select=read_json(HS_PATH/"selection_frozen.json")
    check(hs["selection_manifest_sha256"]==sha(HS_PATH/"selection_frozen.json"),"HSRM sealed selection")
    rm=read_json(WO/"wo07_scoring.json")["records"]
    wo_final=read_json(WO/"wo07_final_manifest.json")
    hist_source["wo07_actual_protocol"]=source(V2/"configs/protocol_frozen.json",wo_final["protocol_sha256"])
    check(wo_final["protocol_sha256"]==hist_source["wo07_actual_protocol"]["sha256"] and
          wo_final["frozen_subsets_sha256"]==sha(V2/"analysis/frozen_subsets.json"),"WO07 original candidate and R9 recipe")
    can={Path(l.split(None,1)[1]).name:l.split()[0] for l in (WO/"canonical_sha256.txt").read_text().splitlines() if l.strip()}
    grsha="1fb2583913c9fbc18608f9cf35f1d338ad74dac22dd01bf1a7f6275e13976c67"
    gr=read_json(source(GR/"PROTOCOL_LOCK.json",grsha)["path"])
    models={x["model_tag"]:x for x in read_json(WO/"wo07_model_input_lock.json")["models"] if x["model_tag"] in list(RM_MODELS)[:3]}
    for k,x in models.items():
        origin=Path(x["path"])
        if (origin/"config.json").is_file():
            check(sha(origin/"config.json")==x["config_sha256"],"Exact historical RM config identity")
        x["parameters_on_disk"]=count_safetensors(x) if all((origin/r["name"]).is_file() for r in x["safetensors"]) else None
        x["parameter_provenance"]="Local tensor headers if present; historical model-inventory SHA binds score artifacts."
    report={}
    for p in POOLS:
        c=inputs["pools"][p];b=load_population(p,c)
        name=FILE_POOLS[p]+".jsonl"
        check(c["canonical"]["sha256"]==can[name],"WO07 used intended original canonical texts")
        lens=np.diff(arrays(c["tokens"]["path"])["response_offsets"])
        data={}
        kinds={}
        for key,func in (("SG",lambda:archive_sg(p,b,lens,sg,c,sg_train)),("HS",lambda:archive_hs(p,b,c,hs["per_run"],select))):
            try:
                v,row=func();data.update(v);kinds[key]=row
            except (OSError,RuntimeError,ValueError,KeyError,StopIteration) as exc:
                kinds[key]=fail(exc,"BLOCKED_NATIVE_IMPLEMENTATION")
        v,w=archive_rm(p,b,c,rm,models,wo_final["protocol_sha256"])
        data.update(v)
        try:
            data["skywork"],w["skywork"]=archive_sky(p,b,c,gr,grsha)
        except (OSError,RuntimeError,ValueError,KeyError) as exc:
            w["skywork"]=fail(exc)
        f=ROOT/"historical"/f"{p}_scores.npz";f.parent.mkdir(exist_ok=True)
        if f.exists():
            old=arrays(f)
            check(set(old)==set(data) and all(np.array_equal(old[k],v) for k,v in data.items()),"Archive replay on CPU restart")
        else:
            save_arrays(f,**data)
        report[p]={"scores":source(f),"native":kinds,"reward":w,
                   "bindings":c["binding"],"candidate_order":c["candidate_order"],
                   "vector_sha256":{k:array_sha(x) for k,x in data.items()}}
        print("ARCHIVE_AUDIT",p,{k:x["status"] for k,x in {**kinds,**w}.items()},flush=True)
    seal(ARCHIVE,{"pools":report,"provenance":hist_source,"inputs_sha256":sha(LOCKS["inputs"]),
                  "authorized_independent_models":list(RM_MODELS),"new_rm_forwards":0})
    print("ARCHIVE_AUDIT_COMPLETE",sha(ARCHIVE),flush=True)


if __name__=="__main__":
    run()
