"""Old C1 versus old single-view Full-LME. Uses only frozen CPU score archives."""
from __future__ import annotations
import csv
import gzip
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
EX=ROOT.parent
FZ=EX/"VC-LME-FROZEN-EVAL-01"
CLOSURE=EX/"TPAMI3-C1-EVIDENCE-CLOSURE-01"
T57=EX/"AIJ-Task57-Frozen-Test-OOD"
BF=EX/"BASELINE-FINAL-01"
sys.path[:0]=[str(FZ),str(CLOSURE)]
from frozen_inputs import (SEEDS,VIEWS,T57_LOCK, Evidence, arrays,array_sha,atom_json,check,read_json,sha,manifest)
from frozen_stats import (auc_kernel,auc_smoke,interval,question_weights,streams,target_population)
import frozen_inputs as fz_inputs
import stage_b_eval as math_old

FZ_SHA="ca83782bdb161972a3db17ab2754d62415d10144a2ab786c5c2a3db22c786fad"
BF_SHA="6b5132528d578497c89823b802d9c60d3f320d7c0c076db576e10795eff4ee41"
MATH_LOCK_SHA="098fdfa106c2bfb40ba2871804b9a900f36da81abc9b51edce53f26f6c8bd7ce"
MATH_RESULT_SHA="e06c00256ab4b35ce9d87e13fb72bfd8afb7f6ec90859ab3efa90046883c4f77"
FZ_RESULT_SHA="66679ed6099a12d5fcb856034e301392d0af658fb1697c2d0e8019098527f9fb"
POOL={"test":"GSM8K 固定历史测试","svamp":"SVAMP 历史 OOD","math":"MATH 固定历史测试"}
DRAW={"test":102025,"svamp":202025,"math":302025}
ANCHOR={"test":(76.640,75.730,76.777),"svamp":(74.048,75.168,75.154),"math":(71.614,70.896,70.718)}
SCORES=ROOT/"C_OLD_FULL_RESULTS.json"
TAB=ROOT/"C_CONTRASTS.csv"
REPORT=ROOT/"C_C1_VS_OLD_FULL_POSTHOC_REPORT.md"


def immutable(path,text):
    if path.exists():
        check(path.read_text(encoding="utf-8")==text,f"Reproduced artifact changed: {path}")
    else:
        with path.open("x",encoding="utf-8") as f:
            f.write(text)


def math_full_scores(path,b):
    known={(str(q),int(i)):j for j,(q,i) in enumerate(zip(b["problem_id"],b["candidate_index"],strict=True))}
    scores={str(s):np.full(len(known),np.nan) for s in SEEDS}
    with gzip.open(path,"rt") as handle:
        for r in csv.DictReader(handle):
            if (r["dataset"],r["split"],r["model"],r["variant"])!=("math","test","Full","historical"):
                continue
            k=(r["problem_id"],int(r["candidate_id"]))
            i=known[k];s=r["seed"]
            check(np.isnan(scores[s][i]) and int(r["label"])==int(b["labels"][i]) and r["score"] and
                  "MISSING" not in r["coverage_status"],f"Task52 MATH Full score binding {k}/{s}")
            scores[s][i]=float(r["score"])
    check(all(np.isfinite(x).all() for x in scores.values()),"Task52 MATH Full3 coverage")
    return scores


def old_sources(pool):
    e=Evidence()
    f_lock, info=fz_inputs.opened()
    check(sha(FZ/"VC_LME_FROZEN_EVAL_01_LOCK.json")==FZ_SHA and sha(FZ/"CPU_RESULTS.json")==FZ_RESULT_SHA,
          "Frozen evaluation archives")
    if pool=="math":
        a=math_old.read_lock()
        e.pin(CLOSURE/"B_MATH_FIXED_TEST_LOCK.json",MATH_LOCK_SHA)
        e.pin(CLOSURE/"B_MATH_FIXED_RESULTS.json",MATH_RESULT_SHA)
        b=math_old.boot_data(a)
        gpu,views=math_old.checked_blob(a)
        base=read_json(e.pin(BF/"PROTOCOL_LOCK.json",BF_SHA))
        card=base["targets"]["math_test"]
        check(card["binding"]["sha256"]==a["dataset"]["binding"]["sha256"] and card["group_sha256"]==
              a["dataset"]["group_sha256"] and card["label_sha256"]==a["dataset"]["label_sha256"],"Same MATH fixed population")
        full_file=e.pin_record(base["reference_scores"]["QM/math_test"])
        full=math_full_scores(full_file,b)
        c1={v:{str(s):views[v][f"C1_{s}"] for s in SEEDS} for v in VIEWS}
        for v in VIEWS:
            e.pin(CLOSURE/"B_fixed_scores"/f"{v}.npz",gpu["view_scores"][v]["sha256"])
        q=a["dataset"]
        seal={"binding":q["binding"]["sha256"],"group":q["group_sha256"],"labels":q["label_sha256"],
              "checkpoint":{k:r["checkpoint_sha256"] for k,r in a["checkpoints"].items() if k.startswith("C1/")}}
    else:
        q=info["pools"][pool]
        b=target_population(pool,q)
        g=read_json(FZ/"GPU_COMPLETE.json")
        all_views, docs,_=streams(pool,q,g)
        c1=all_views["C1"]
        src=e.pin_record(q["native_archive"])
        with np.load(src,allow_pickle=False) as read:
            full={str(s):read[f"F_{s}"] for s in SEEDS}
        check(all(x.shape==b["labels"].shape and np.isfinite(x).all() for x in full.values()),"Historical Full score roster")
        for v in VIEWS:
            e.pin(docs[v]["scores_file"],docs[v]["scores_sha256"])
        seal={"binding":q["binding"]["sha256"],"group":q["group_sha256"],"labels":q["labels_sha256"],
              "checkpoint":{k:r["sha256"] for k,r in info["checkpoints"].items() if k.startswith("C1/")}}
    stats=read_json(T57/"TASK57_PROTOCOL_LOCK.json")
    check(sha(T57/"TASK57_PROTOCOL_LOCK.json")==T57_LOCK,"Task57 historical receipt")
    seal["full_weights"]={s:r["file"]["sha256"] for s,r in stats["models"]["QM"]["heads"]["F"].items()} if pool!="math" else {
        "reference":"Task52 historical MATH Full score archive and Baseline Final candidate binding"}
    seal.update(file_hashes=e.files,raw_stream_sha256={"Full":{s:array_sha(x) for s,x in full.items()},
                **{v:{s:array_sha(x) for s,x in c1[v].items()} for v in VIEWS}})
    return b,{"Full":full,**c1},seal


def math_metrics(score,b,w,w64,fn):
    p,d=math_old.point_and_draw(score,b,w,w64,fn)
    names={"pair_macro":"pair_macro","best_le8":"best","auroc":"auroc"}
    return {names[k]:(p[k],d[k]) for k in names}


def pool_compute(pool,a,fn):
    b,scores,source=a
    w=question_weights(len(b["questions"]),DRAW[pool]); w64=w.astype(np.float64)
    methods={key:{s:math_metrics(x,b,w,w64,fn) for s,x in pts.items()} for key,pts in scores.items()}
    def summarize(items,metric):
        vals=[stat[metric] for stat in items.values()]
        return interval(np.mean([x[0] for x in vals]),np.mean([x[1] for x in vals],0))
    absolute={name:{m:summarize(node,m) for m in ("best","pair_macro","auroc")} for name,node in methods.items()}
    check(all(abs(absolute[v]["best"]["value"]-n)<.001 for v,n in zip(("Full",*VIEWS),ANCHOR[pool],strict=True)),
          f"Old figures do not match task letter for {pool}")
    rows=[]
    for v in VIEWS:
        sides={}
        for m in ("best","pair_macro","auroc"):
            item={str(s):(methods[v][str(s)][m][0]-methods["Full"][str(s)][m][0],
                          methods[v][str(s)][m][1]-methods["Full"][str(s)][m][1]) for s in SEEDS}
            pt=np.mean([p for p,_ in item.values()])
            draws=np.mean([d for _,d in item.values()],axis=0)
            sides[m]={"pointwise":interval(pt,draws),"seeds_pp":[100*d[0] for d in item.values()]}
            if m=="best":
                sides[m]["simultaneous"]=interval(pt,draws,6)
        lo,hi=sides["best"]["simultaneous"]["ci95"]
        rows.append({"pool":pool,"view":v,"best_type":"Best@≤8" if pool=="math" else "Best@8",
                     "comparison":"C1-OldFull","full_best":absolute["Full"]["best"]["value"],
                     "c1_best":absolute[v]["best"]["value"],"state":"POSITIVE" if lo>0 else "NEGATIVE" if hi<0 else "UNRESOLVED",
                     **sides})
    return {"absolute":absolute,"contrasts":rows,"questions":len(b["questions"]),"candidates":len(b["labels"]),
            "seeds":list(SEEDS),"bootstrap_sha256":array_sha(w),"provenance":source}


def csv_rows(data):
    out=io.StringIO()
    w=csv.writer(out,lineterminator="\n")
    w.writerow(["pool","view","best_metric","old_full_best_pct","old_c1_best_pct","delta_pp","ci95_lo","ci95_hi",
                "sim6_lo","sim6_hi","seed42_pp","seed123_pp","seed456_pp","inference"])
    for pool in POOL:
        for x in data[pool]["contrasts"]:
            q=x["best"]
            w.writerow([pool,x["view"],x["best_type"],x["full_best"],x["c1_best"],q["pointwise"]["value"],
                       *q["pointwise"]["ci95"],*q["simultaneous"]["ci95"],*q["seeds_pp"],x["state"]])
    return out.getvalue()


def mark(x):
    return f"{x['value']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"


def summarize_report(data):
    lines=["# C｜旧双稀疏 C1 对旧单视图 Full-LME","",
           "对已见历史池的事后配对审计。每次原题重抽同步携带题内 50 组候选与三种子。"
           "GSM8K、SVAMP、MATH 各用 10,000 次重抽和历史种子 102025、202025、302025。"
           "MATH 使用固定 4–8 候选组，最高分同分按并列胜者等权。"
           "Best 的六项同时区间采用双侧 Bonferroni 百分位法。",
           "",
           "| 池 | 稀疏视图 | 指标 | 旧 Full % | 旧 C1 % | 差值和逐项 95% pp | 差值和同时 95% pp | 种子 42/123/456 pp | 同时区间判断 |",
           "| --- | --- | --- | ---: | ---: | --- | --- | --- | --- |"]
    for pool in POOL:
        for x in data[pool]["contrasts"]:
            b=x["best"]
            seeds=" / ".join(f"{z:+.3f}" for z in b["seeds_pp"])
            state={"UNRESOLVED":"方向未决","NEGATIVE":"支持下降","POSITIVE":"支持提高"}[x["state"]]
            lines.append(f"| {POOL[pool]} | {x['view']} | {x['best_type']} | {x['full_best']:.3f} | {x['c1_best']:.3f} | "
                         f"{mark(b['pointwise'])} | {mark(b['simultaneous'])} | {seeds} | {state} |")
    lines.extend(["","三个稀疏视图比较的 Best 点估计高于旧 Full。是否支持提高按同时区间判断。"
                 "跨零区间仍允许正差和负差。C1 采用正确性标签监督的 Head/Tail 联合训练，旧 Full 只用 Full 训练，"
                 "这里比较两种历史训练和读取口径的联合差异。",
                 "","| 池 | 视图 | Pair-Macro 差（逐项 95% pp） | AUROC 差（逐项 95% pp） |",
                 "| --- | --- | --- | --- |"])
    for pool in POOL:
        for q in data[pool]["contrasts"]:
            lines.append(f"| {POOL[pool]} | {q['view']} | {mark(q['pair_macro']['pointwise'])} | {mark(q['auroc']['pointwise'])} |")
    lines.extend(["","后两列为描述性逐项区间。逐候选分数原路径、数据绑定与 SHA-256 见 `C_OLD_FULL_RESULTS.json`。"
                 "CPU 复算入口为 `CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 python -B audit24.py`。",""])
    return "\n".join(lines)


def main():
    families={"status":"COMPLETE_POSTHOC","draws":10000,"seed_by_pool":DRAW,"family_size":6,
              "pointwise":.95,"bonferroni_simultaneous":.95,"method":"old C1 per view minus old single-view Full-LME",
              "code_sha256":sha(Path(__file__))}
    check((FZ/"auc57.so").is_file(),"Pinned weighted AUC CPU implementation")
    f=auc_kernel(read_json(FZ/"inputs"/"receipt.json"));auc_smoke(f)
    data={}
    for pool in POOL:
        data[pool]=pool_compute(pool,old_sources(pool),f)
        print("C_OLD_FULL_POOL_VERIFIED",pool,flush=True)
    result={**families,"pools":data}
    if SCORES.exists():
        check(json.dumps(result,sort_keys=True)==json.dumps(read_json(SCORES),sort_keys=True),"C CPU score replay mismatch")
    else:
        atom_json(SCORES,result)
    immutable(TAB,csv_rows(data))
    immutable(REPORT,summarize_report(data))
    print("C_OLD_FULL_REPLAY_MATCH",sha(SCORES),sha(TAB),sha(REPORT),flush=True)


if __name__=="__main__":
    main()
