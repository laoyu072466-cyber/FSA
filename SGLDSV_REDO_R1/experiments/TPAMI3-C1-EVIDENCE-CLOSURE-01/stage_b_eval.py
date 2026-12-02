"""Seal the six selected MATH heads, score once, and replay masked Best@≤8 on CPU."""
from __future__ import annotations
import csv
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from stage_b_train import (ARMS,DONE,EX,FZ,INPUT,LOCK as TRAIN_LOCK,ROOT,SEEDS,VIEWS,WIDTH,TASK57,T57_LOCK,
                           Evidence, array_sha,arrays,atom_json,check,now,read_json,read_jsonl,reconstruct_masks,
                           save_arrays,sha,task57_mask_function,write_json)
from frozen_stats import auc_kernel, auc_smoke, auc_draws, question_weights, interval
from frozen_inputs import check_stat, subkeys

BF=EX/"BASELINE-FINAL-01"
GR=EX/"BASELINE-GENERAL-RM-01"
T52=EX/"AIJ-Task52-Combined-Four-Baselines"
LOCK=ROOT/"B_MATH_FIXED_TEST_LOCK.json"
SCORES=ROOT/"B_fixed_scores"
TARGET=ROOT/"B_fixed_inputs"
RESULT=ROOT/"B_MATH_FIXED_RESULTS.json"
REPORT=ROOT/"B_MATH_C0_C1_REPORT.md"
BF_DIGEST="6b5132528d578497c89823b802d9c60d3f320d7c0c076db576e10795eff4ee41"
METRICS=("pair_macro","best_le8","auroc")
NAMES={"pair_macro":"Pair-Macro","best_le8":"Best@≤8","auroc":"AUROC","disagreement":"排序符号不一致率"}
COUNTS={"4":100,"5":50,"6":200,"7":150,"8":16500}
KEYS=[f"{a}_{s}" for a in ARMS for s in SEEDS]


def best_receipt():
    train=read_json(DONE)
    check(train["status"]=="MATH_6_HEADS_SEALED" and train["lock_sha256"]==sha(TRAIN_LOCK) and
          len(train["cells"])==6,"Complete frozen MATH training is required")
    for key,row in train["cells"].items():
        p=Path(row["checkpoint"])
        fit=read_json(row["run"])
        records=[read_json(x/"record.json") for x in sorted(p.parent.parent.glob("epoch_*"))]
        best=max(records[1:],key=lambda x:x["selection"])
        check(sha(row["run"])==row["run_sha256"] and sha(p)==row["checkpoint_sha256"] and
              best["epoch"]==row["epoch"]==fit["selected_epoch"] and fit["identity"]["protocol_sha256"]==train["lock_sha256"]
              and row["selected_dev_metrics"]==best["dev"] and fit["params"]==469461,f"MATH frozen selected checkpoint {key}")
    return train


def pin_archive(e,base,rel):
    from vc_inputs import manifest
    index=manifest(e.pin(base/"SHA256SUMS.txt"))
    return e.from_manifest(base,rel,index)


def audit_and_freeze():
    if LOCK.exists():
        read_lock()
        print("B_FIXED_TEST_LOCK_REUSED",sha(LOCK),flush=True)
        return
    train=best_receipt()
    e=Evidence()
    bfl=read_json(e.pin(BF/"PROTOCOL_LOCK.json",BF_DIGEST))
    pop=bfl["targets"]["math_test"]
    bf=e.pin_record(pop["binding"])
    t=read_json(e.pin(TASK57/"TASK57_PROTOCOL_LOCK.json",T57_LOCK))
    with tempfile.TemporaryDirectory(prefix=".b-target-",dir=ROOT) as tmp:
        work=Path(tmp)
        b=subkeys(bf,("questions","problem_id","candidate_index","plan","length"))
        q,ids,c,plan,lens=(b[k] for k in ("questions","problem_id","candidate_index","plan","length"))
        valid=plan>=0
        sizes={str(n):int((valid.sum(-1)==n).sum()) for n in range(4,9)}
        orig=subkeys(e.pin_record(pop["source_binding"]),("questions","problem_id","candidate_id","plan","length"))
        check(len(q)==340 and len(ids)==len(c)==len(lens)==4174 and plan.shape==(340,50,8) and
              np.all((plan>=-1)&(plan<4174)) and sizes==pop["group_sizes"]==COUNTS and
              array_sha(plan)==pop["group_sha256"] and
              np.all(np.where(valid,ids[plan]==q[:,None,None],True)) and
              all(len(set(x[x>=0]))==sum(x>=0) for x in plan.reshape(-1,8)) and
              all(np.array_equal(b[k],orig[k]) for k in ("questions","problem_id","plan","length")) and
              np.array_equal(c,orig["candidate_id"]), "MATH fixed historical R9 and candidate IDs")
        canonical=read_jsonl(e.pin_record(pop["canonical"]))
        texts=read_jsonl(e.pin_record(pop["text"]))
        check(len(canonical)==len(texts)==4174 and all(
            (str(x["problem_id"]),int(x["candidate_index"]))==(str(i),int(j)) and
            (str(y["problem_id"]),int(y["candidate_index"]))==(str(i),int(j)) and
            all(x[k]==y[k] for k in ("problem","solution_text"))
            for x,y,i,j in zip(canonical,texts,ids,c,strict=True)),"MATH frozen raw texts")
        tokens=bfl["token_plan"]["QM/math_test"]["plan"]
        token_file=e.pin_record(tokens)
        tok=arrays(token_file)
        tokens={**e.files[str(token_file)],"path":str(token_file)}
        off=tok["response_offsets"]
        check(np.array_equal(np.diff(off),lens) and off[0]==0 and np.all(lens>0),"MATH native token span identity")
        cache=T52/"clue"/"shared_cache"/"math_test"
        comp=read_json(e.pin(cache/"COMPLETE.json"))
        archive=EX.parent/"caches"/"qwen25math_clp1_test_7b"/"block_28"/"math_test"
        orig_raw=read_json(e.pin(archive/"cache_manifest.json"))
        raw_spec=comp["files"]["hidden.f16.mmap"]
        raw=e.pin(cache/"hidden.f16.mmap",raw_spec["sha256"])
        off_path=e.pin(cache/"offsets.npy",comp["offsets_sha256"])
        meta=read_jsonl(e.pin(cache/"candidate_meta.jsonl",comp["metadata_sha256"]))
        check(comp["final28"] and orig_raw["readout_block_one_based"]==28 and
              orig_raw["hook_module_index_zero_based"]==27 and orig_raw["dtype"]=="float16" and
              orig_raw["model_config_sha256"]==t["models"]["QM"]["backbone"]["files"]["config.json"]["sha256"] and
              orig_raw["files"]["hidden.f16.mmap"]==raw_spec and
              comp["canonical_sha256"]==orig_raw["canonical_sha256"]==pop["canonical"]["sha256"] and
              np.array_equal(np.load(off_path,allow_pickle=False),off) and raw.stat().st_size==2*WIDTH*off[-1] and
              len(meta)==4174 and all((str(x["problem_id"]),int(x["candidate_index"]),int(x["response_tokens"]))==
                (str(a),int(j),int(n)) for x,a,j,n in zip(meta,ids,c,lens,strict=True)), "MATH frozen pre-final-norm state receipt")
        rule=task57_mask_function(e.pin_record(t["code"]["common57.py"]))
        masks=reconstruct_masks(lens,rule,work,"test")
        brefs={}
        for base,rel,label in ((BF,"results/statistics/ABSOLUTE_METRICS.csv","baseline_final"),
                               (GR,"results/statistics/ABSOLUTE_METRICS.csv","general_rm")):
            source=pin_archive(e,base,rel)
            brefs[label]={"path":str(source),"sha256":sha(source)}
        e.pin_record(bfl["reference_scores"]["QM/math_test"])
        value={**e.files[str(raw)],"path":str(raw)}
        offsets={**e.files[str(off_path)],"path":str(off_path)}
        data={"status":"MATH_6_FROZEN_TEST_PROTOCOL","frozen_taipei":now(),"model":read_json(TRAIN_LOCK)["model"],
              "train_lock_sha256":sha(TRAIN_LOCK),"train_complete_sha256":sha(DONE),"checkpoints":train["cells"],
              "dataset":{"pool":"historical fixed MATH","candidates":4174,"questions":340,"groups":17000,
                         "candidate_ids_sha256":array_sha(np.stack((ids,c.astype(str)),axis=1)),
                         "binding":pop["binding"],"canonical":pop["canonical"],"group_sizes":sizes,
                         "group_sha256":pop["group_sha256"],"label_sha256":pop["label_sha256"],"token_plan":tokens,
                         "cache":{"shape":[int(off[-1]),WIDTH],"value":value,"offsets":offsets},"masks":masks,
                         "references":brefs},
              "mask_file_sha256":sha(work/"test_positions.npz"),"code_sha256":sha(Path(__file__)),"batch":48,
              "seeds":list(SEEDS),"views":list(VIEWS),"primary":"C1-C0 two-view equally weighted strict per-question Pair-Macro (pp)",
              "secondary":{"pair_macro":2,"best_le8":2,"auroc":2,"C0-C1 disagreement":1},
              "statistics":{"draws":10000,"seed":302025,"rng":"PCG64","groups_unit":"original question with all 50 R9 groups and three seeds",
                            "two-sided simultaneous secondary":"Bonferroni for seven items",
                            "disagreement":"pooled same-question pair sign mismatch; single zero mismatches; double zero agrees"},
              "files":e.files}
        os.rename(work,TARGET)
    atom_json(LOCK,data)
    print("B_FIXED_TEST_LOCK",sha(LOCK),flush=True)


def read_lock():
    a=read_json(LOCK)
    check(a["status"]=="MATH_6_FROZEN_TEST_PROTOCOL" and a["code_sha256"]==sha(Path(__file__)) and
          sha(TARGET/"test_positions.npz")==a["mask_file_sha256"] and sha(DONE)==a["train_complete_sha256"] and
          sha(TRAIN_LOCK)==a["train_lock_sha256"],"MATH fixed test lock")
    return a


def score():
    import torch
    import vc_train as train
    import frozen_gpu
    a=read_lock()
    if SCORES.exists():
        checked_blob(a)
        print("B_FIXED_SCORES_REUSED",flush=True)
        return
    check(torch.cuda.is_available() and torch.cuda.device_count()==1,"MATH test CUDA device")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    train.ROOT=ROOT
    budget=train.GpuBudget()
    try:
        frozen_gpu.INPUTS=TARGET
        cache=frozen_gpu.TargetCache("test",a["dataset"])
        models=[]
        for cell in a["checkpoints"].values():
            check(sha(cell["checkpoint"])==cell["checkpoint_sha256"],"Selected MATH checkpoint drift")
        for arm in ARMS:
            for seed in SEEDS:
                cell=a["checkpoints"][f"{arm}/{seed}"]
                ck=train.load_checkpoint(cell["checkpoint"],cell["checkpoint_sha256"])
                check(ck["identity"]["seed"]==seed and ck["identity"]["arm"]==arm and ck["epoch"]==cell["epoch"],"MATH selected head")
                models.append(train.JointLME(ck["head"],0,seed).requires_grad_(False).eval().cuda())
        for view_name in VIEWS:
            check(a["dataset"]["masks"]["states"]>0 and sha(TARGET/"test_positions.npz")==a["mask_file_sha256"],f"MATH read access {view_name}")
        with tempfile.TemporaryDirectory(prefix=".b-score-",dir=ROOT) as temp:
            dest=Path(temp)
            receipt={}
            with torch.inference_mode():
                for v,name in enumerate(VIEWS):
                    start=time.monotonic()
                    x=np.empty((len(KEYS),cache.n),np.float32)
                    for i in range(0,cache.n,a["batch"]):
                        budget.check()
                        hi=min(i+a["batch"],cache.n)
                        h,mask=cache.pack(np.arange(i,hi),v)
                        scores=torch.stack([m(h,mask,v) for m in models]).cpu().numpy()
                        x[:,i:hi]=scores
                    path=dest/f"{name}.npz"
                    check(np.isfinite(x).all(),"MATH scores have nonfinite values")
                    save_arrays(path,**dict(zip(KEYS,x,strict=True)))
                    receipt[name]={"sha256":sha(path),"stream_sha256":{k:array_sha(value) for k,value in zip(KEYS,x,strict=True)},
                      "score_seconds":time.monotonic()-start}
            write_json(dest/"receipt.json",{"status":"MATH_FIXED_12_STREAMS_SEALED","lock_sha256":sha(LOCK),
                       "gpu_session":budget.path.name,"gpu":torch.cuda.get_device_name(),"view_scores":receipt,"completed":now()})
            os.rename(dest,SCORES)
        budget.update("complete")
    except BaseException:
        budget.update("failed")
        raise
    print("B_FIXED_SCORES_SEALED",sha(SCORES/"receipt.json"),flush=True)


def checked_blob(lock):
    r=read_json(SCORES/"receipt.json")
    check(r["status"]=="MATH_FIXED_12_STREAMS_SEALED" and r["lock_sha256"]==sha(LOCK),"MATH fixed scoring receipt")
    out={}
    for v in VIEWS:
        p=SCORES/f"{v}.npz"
        expect=r["view_scores"][v]
        check(sha(p)==expect["sha256"],"MATH raw score byte hash")
        a=arrays(p)
        check(set(a)==set(KEYS) and all(x.dtype==np.float32 and x.shape==(4174,) and np.isfinite(x).all() and
              array_sha(x)==expect["stream_sha256"][k] for k,x in a.items()),f"MATH score order and identity {v}")
        out[v]=a
    return r,out


def boot_data(lock):
    a=lock["dataset"]
    check(sha(a["binding"]["path"])==a["binding"]["sha256"] and sha(a["canonical"]["path"])==a["canonical"]["sha256"],"MATH binding digests")
    b=arrays(a["binding"]["path"])
    y=b["labels"]; p=b["plan"]
    check(array_sha(y)==a["label_sha256"] and array_sha(p)==a["group_sha256"] and np.isin(y,[0,1]).all(),"MATH labels and groups")
    q=b["questions"]; ids=b["problem_id"]
    qid={key:i for i,key in enumerate(q)}
    owner=np.array([qid[x] for x in ids],dtype=np.int32)
    canonical=read_jsonl(Path(a["canonical"]["path"]))
    check(all((str(r["problem_id"]),int(r["candidate_index"]),int(r["label"]))==(str(i),int(j),int(k))
              for r,i,j,k in zip(canonical,ids,b["candidate_index"],y,strict=True)), "MATH canonical test labels")
    rows=[[] for _ in q]
    for i,j in enumerate(owner):
        rows[j].append(i)
    pp=[]
    for j,x in enumerate(rows):
        indices=np.array(x,dtype=np.int64)
        z=y[indices]==1
        pp.extend((i,k,j) for i in indices[z] for k in indices[~z])
    pair=np.asarray(pp,dtype=np.int64)
    b.update(owner=owner,pairs=pair)
    return b


def point_and_draw(x,b,w,w64,fn):
    y=b["labels"];plan=b["plan"];valid=plan>=0
    g=np.where(valid,x[plan],-np.inf)
    top=(g==g.max(-1,keepdims=True))&valid
    best=((top*y[plan]).sum(-1)/top.sum(-1)).mean(1)
    ip,in_,q=b["pairs"].T
    counts=np.bincount(q,minlength=len(b["questions"]))
    mixed=counts>0
    wi=np.bincount(q,weights=x[ip]>x[in_],minlength=len(counts))
    pm=np.divide(wi,counts,out=np.zeros(len(counts)),where=mixed)
    auc,ad=auc_draws(x,b,w,fn)
    return {"pair_macro":pm[mixed].mean(),"best_le8":best.mean(),"auroc":auc},{"pair_macro":(w64@pm)/(w64@mixed),
            "best_le8":(w64@best)/len(best),"auroc":ad}


def gaps(a,b,pairs,w64,near=1e-6):
    i,j,q=pairs.T
    h=a[i].astype(float)-a[j]; t=b[i].astype(float)-b[j]
    r=np.sign(h)!=np.sign(t)
    count=np.bincount(q,minlength=w64.shape[1])
    wins=np.bincount(q,weights=r,minlength=len(count))
    metrics={"head_score_sd":float(a.std(dtype=np.float64)),"tail_score_sd":float(b.std(dtype=np.float64))}
    for v,x in (("Head",h),("Tail",t)):
        metrics[v+"_abs_median"]=float(np.median(abs(x)))
        metrics[v+"_zero_pct"]=100*float(np.mean(x==0))
        metrics[v+"_near_zero_pct"]=100*float(np.mean(abs(x)<=near))
    return float(r.mean()),(w64@wins)/(w64@count),metrics


def reference_rows(lock):
    refs=lock["dataset"]["references"]
    out=[]
    for name,entry in refs.items():
        check(sha(entry["path"])==entry["sha256"],f"MATH baseline source {name}")
        with Path(entry["path"]).open() as stream:
            rows=csv.DictReader(stream)
            for r in rows:
                if r["pool"]!="math_test" or r.get("model","QM")!="QM":
                    continue
                if name=="baseline_final" and r["method"] not in ("F","L4","S4","SG21","SG28","HS","CL","CA","LiLaVe","deepseek","mistral"):
                    continue
                if r["metric"]=="Best":
                    out.append({"source":name,"method":r["method"],"value":float(r.get("point",r.get("point_pct"))),
                                "lo":float(r.get("lo",r.get("lower95"))),"hi":float(r.get("hi",r.get("upper95"))),
                                "basis":r.get("source","Archived independent RM table")})
    check(len(out)>=8,"MATH archived baseline coverage")
    return out


def compute():
    lock=read_lock()
    score_receipt,x=checked_blob(lock)
    check((FZ/"auc57.so").is_file(),"Existing pinned AUC kernel")
    fn=auc_kernel(read_json(FZ/"inputs"/"receipt.json"));auc_smoke(fn)
    b=boot_data(lock)
    w=question_weights(len(b["questions"]),lock["statistics"]["seed"])
    w64=w.astype(float)
    pt={};draw={};absolute={}
    for arm in ARMS:
        absolute[arm]={}
        for v in VIEWS:
            node={}
            for seed in SEEDS:
                point,sample=point_and_draw(x[v][f"{arm}_{seed}"],b,w,w64,fn)
                pt[arm,v,seed]=point;draw[arm,v,seed]=sample
                node[str(seed)]={m:interval(point[m],sample[m]) for m in METRICS}
            node["mean"]={m:interval(np.mean([pt[arm,v,s][m] for s in SEEDS]),np.mean([draw[arm,v,s][m] for s in SEEDS],0))
                          for m in METRICS}
            absolute[arm][v]=node
    gp={};gd={};qc={}
    for arm in ARMS:
        qc[arm]={}
        for seed in SEEDS:
            k=f"{arm}_{seed}"
            gp[arm,seed],gd[arm,seed],info=gaps(*(x[v][k] for v in VIEWS),b["pairs"],w64)
            qc[arm][str(seed)]={**info,"disagreement_pct":100*gp[arm,seed]}
        qc[arm]["mean"]=interval(np.mean([gp[arm,s] for s in SEEDS]),np.mean([gd[arm,s] for s in SEEDS],0))
    def compare(v,m):
        if m=="disagreement":
            return [gp["C0",s]-gp["C1",s] for s in SEEDS],[gd["C0",s]-gd["C1",s] for s in SEEDS]
        return [pt["C1",v,s][m]-pt["C0",v,s][m] for s in SEEDS],[draw["C1",v,s][m]-draw["C0",v,s][m] for s in SEEDS]
    secondary=[]
    for v,m in [*((v,m) for v in VIEWS for m in METRICS),("both","disagreement")]:
        p,d=compare(v,m);pm=np.mean(p);dm=np.mean(d,0)
        secondary.append({"view":v,"metric":m,"delta":interval(pm,dm),"simultaneous":interval(pm,dm,7),"seeds_pp":[100*k for k in p]})
    x,y=(compare(v,"pair_macro") for v in VIEWS)
    main=interval(np.mean([x[0],y[0]]),np.mean([*x[1],*y[1]],axis=0))
    main["seeds_pp"]=(50*np.sum([x[0],y[0]],axis=0)).tolist()
    runs={k:read_json(v["run"]) for k,v in lock["checkpoints"].items()}
    return {"status":"COMPLETE","lock_sha256":sha(LOCK),"gpu_sha256":sha(SCORES/"receipt.json"),
            "score_receipt":score_receipt,"main":main,"secondary":secondary,"absolute":absolute,
            "score_gap":qc,"references":reference_rows(lock),"pairs":len(b["pairs"]),
            "mixed":len(np.unique(b["pairs"][:,2])),"bootstrap_sha256":array_sha(w),
            "train_seconds":{k:v["total_training_wall_s"] for k,v in runs.items()}}


def fmt(k,sgn=False):
    f="+.3f" if sgn else ".3f"
    lo,hi=k["ci95"]
    return f"{k['value']:{f}} [{lo:{f}}, {hi:{f}}]"


def render(a,r):
    d=a["dataset"];m=d["masks"]
    values=[f"{k}:{v}" for k,v in d["group_sizes"].items()]
    t=["# B｜MATH 双视图共享读出","","六个头均按原协议训练并锁定原开发最优轮。"
       f"MATH 固定历史池包含 340 题、4,174 个候选、17,000 个 4–8 候选组（{'，'.join(values)}）。"
       f"全池共有 {r['pairs']:,} 个正负配对，Pair-Macro 覆盖 {r['mixed']} 道混合题。","",
       f"等权双视图 Pair-Macro 的 C1 − C0 差值为 **{fmt(r['main'],True)} pp**，"
       "使用 10,000 次题级配对 bootstrap 的逐项 95% 区间。三种子分别为 "
       +" / ".join(f"{p:+.3f}" for p in r["main"]["seeds_pp"])+" pp。","",
       "统计沿用历史 MATH bootstrap 种子 302025，每次保留原题的 50 个冻结组和三种子。"
       "次家族含两视图 × 三性能指标与一项分歧，共七项 Bonferroni。分歧以 C0−C1 计，正值表示 C1 更低。",
       "","| 视图 | 指标 | 逐项 95%（pp） | 同时 95%（pp） | 种子 42 / 123 / 456 差 pp |",
       "| --- | --- | --- | --- | --- |"]
    for q in r["secondary"]:
        t.append(f"| {q['view']} | {NAMES[q['metric']]} | {fmt(q['delta'],True)} | {fmt(q['simultaneous'],True)} | "+
                 " / ".join(f"{x:+.3f}" for x in q["seeds_pp"])+" |")
    t.extend(["","| 臂 | 视图 | 种子 | Pair-Macro % | Best@≤8 % | AUROC % |","| --- | --- | --- | --- | --- | --- |"])
    for a1 in ARMS:
        for v in VIEWS:
            for s in (*map(str,SEEDS),"mean"):
                row=r["absolute"][a1][v][s]
                t.append(f"| {a1} | {v} | {s} | "+" | ".join(fmt(row[k]) for k in METRICS)+" |")
    t.extend(["","### 两视图分歧与分数幅度","",
              "| 臂 | 种子 | 不一致率 % | Head / Tail 得分 SD | Head / Tail 间隔绝对中位 | Head / Tail 精确零差 % | Head / Tail 近零差 % |",
              "| --- | --- | --- | --- | --- | --- | --- |"])
    for a1 in ARMS:
        for s in map(str,SEEDS):
            q=r["score_gap"][a1][s]
            t.append(f"| {a1} | {s} | {q['disagreement_pct']:.3f} | "+" | ".join(
                f"{q[x]:.5f} / {q[y]:.5f}" for x,y in (("head_score_sd","tail_score_sd"),("Head_abs_median","Tail_abs_median"),
                    ("Head_zero_pct","Tail_zero_pct"),("Head_near_zero_pct","Tail_near_zero_pct")))+" |")
        t.append(f"| {a1} | 等权 | {fmt(r['score_gap'][a1]['mean'])} | — | — | — | — |")
    t.extend(["","近零定义为绝对间隔 ≤ 1e−6。每个种子对所有同题正负对先求分歧均值。","",
              "### 同候选池历史参照","",
              "| 历史表 | 方法 | Best@≤8 %（逐项 95%） | 预算与训练口径 |","| --- | --- | --- | --- |"])
    display={"F":"Full-LME","L4":"Last25-LME","S4":"Spread25-LME","SG21":"SG-LDSV 原生 21 层",
             "SG28":"SG-LDSV 同末层","HS":"HSRM 步骤边界","CL":"CLUE 末层","CA":"CLUE 全层",
             "deepseek":"DeepSeek-ORM-8B","mistral":"Mistral-ORM-8B"}
    for e in r["references"]:
        key=e["method"]; label=display.get(key,key)
        source=("冻结骨干的历史缓存读出，沿用原生视图、训练及方法" if key in ("F","L4","S4","SG21","SG28","HS","CL","CA","LiLaVe") else
                "独立模型对完整输入前向，沿用历史口径")
        if e["source"]=="general_rm" and any(word in key for word in ("Full","Last","Spread","CLUE","HSRM","SG-","LiLaVe","Endpoint")):
            continue
        t.append(f"| {e['source']} | {label} | {e['value']:.3f} [{e['lo']:.3f}, {e['hi']:.3f}] | {source} |")
    train=read_json(INPUT/"receipt.json")
    t.extend(["",f"固定池每视图读取 {m['states']:,} / {m['full']:,} 个有效状态（{100*m['states']/m['full']:.4f}%），"
              f"交集 {m['overlap']} 个。MATH 训练每视图为 {train['splits']['train']['states_per_view']:,} 个状态，联合训练读两个视图。"
              "单视图推理使用一个共享读出头和一份索引。",
              "","| 共享头 | 原选轮 | 训练秒数 | 开发 Pair-Macro %（H / T） | checkpoint SHA-256 |",
              "| --- | --- | --- | --- | --- |"])
    for k,rec in a["checkpoints"].items():
        p=" / ".join(f"{100*rec['selected_dev_metrics'][v]['pair_macro']:.3f}" for v in VIEWS)
        t.append(f"| {k} | {rec['epoch']} | {r['train_seconds'][k]:.2f} | {p} | `{rec['checkpoint_sha256']}` |")
    board=ROOT/"gpu_sessions"
    tr=read_json(board/read_json(DONE)["gpu_session"])
    ts=read_json(board/r["score_receipt"]["gpu_session"])
    t.extend(["",f"成功封存 6/6 个训练头。训练 GPU 会话 {tr['seconds']:.2f} 秒，固定评分会话 {ts['seconds']:.2f} 秒。"
              "实际训练、指数池化与选轮记录见自动保存的逐轮 trace。","",
              f"- 训练协议 `{a['train_lock_sha256']}`",
              f"- 目标评价协议 `{r['lock_sha256']}`，封存时间 {a['frozen_taipei']}。",
              f"- 固定原文、R9 映射、标签 SHA-256 分别为 `{d['canonical']['sha256']}`、`{d['group_sha256']}`、`{d['label_sha256']}`。",
              f"- FP16 mmap SHA-256 为 `{d['cache']['value']['sha256']}`。",
              "- 固定评分 NPZ 的 SHA-256 如下。"])
    for v,q in r["score_receipt"]["view_scores"].items():
        t.append(f"  - {v} `{q['sha256']}`")
    t.extend(["","复算命令为 `CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 python -B stage_b_eval.py --scores-only`。"
              "GPU 固定池评分只执行已锁定的六个检查点。目标池此前已被研究访问。",""])
    return "\n".join(t)


def stats():
    a=read_lock()
    r=compute()
    if RESULT.exists():
        check(json.dumps(r,sort_keys=True)==json.dumps(read_json(RESULT),sort_keys=True),"MATH CPU replay")
    else:
        atom_json(RESULT,r)
    body=render(a,r)
    if REPORT.exists():
        check(REPORT.read_text()==body,"B rendered report replay")
    else:
        with REPORT.open("x",encoding="utf-8") as f:
            f.write(body)
    print("B_CPU_REPLAY_MATCH",sha(RESULT),sha(REPORT),flush=True)


if __name__=="__main__":
    dispatch={"--freeze":audit_and_freeze,"--score":score,"--scores-only":stats}
    dispatch[sys.argv[1]]()
