"""CPU-only statistics on sealed v33 scores and exactly the predeclared families."""
from __future__ import annotations

import csv
import io
import sys

import numpy as np

from small33 import *
from archives33 import ARCHIVE, RM_MODELS

from frozen_stats import auc_kernel, auc_smoke, auc_draws, interval, question_weights

RESULT=ROOT/"STATISTICS.json"
ABS=ROOT/"ABSOLUTE_METRICS.csv"
CMP=ROOT/"REGISTERED_CONTRASTS.csv"
ARCH=(("E","Endpoint"),("F","Full-LME"),("CL","CLUE-Last"),("SG","SG-LDSV-L21"),("HS","HSRM-Step"))
REM=("internlm2_1_8b_reward","reasonflux_prm_1p5b")
METRICS=("best","pair_macro","auroc")


def best_label(p):
    return "Best@≤8" if p=="math" else "Best@8"


def draw_metrics(x,b,w,w64,fn):
    y=b["labels"]
    plan=b["plan"]
    valid=plan>=0
    values=np.where(valid,x[plan],-np.inf)
    winner=(values==values.max(axis=2,keepdims=True))&valid
    best=(np.sum(winner*y[plan],axis=2)/winner.sum(axis=2)).mean(axis=1)
    ip,ine,own=b["pairs"].T
    n=len(b["questions"])
    count=np.bincount(own,minlength=n)
    mixed=count>0
    wins=np.bincount(own,weights=x[ip]>x[ine],minlength=n)
    pm=np.divide(wins,count,out=np.zeros(n),where=mixed)
    auc,draw=auc_draws(x,b,w,fn)
    return {"best":(float(best.mean()),w64@best/n),
            "pair_macro":(float(pm[mixed].mean()),(w64@pm)/(w64@mixed)),"auroc":(auc,draw)}


def disagreement(h,t,b,w):
    i,j,q=b["pairs"].T
    a=h[i].astype(np.float64)-h[j]
    z=t[i].astype(np.float64)-t[j]
    flip=np.sign(a)!=np.sign(z)
    count=np.bincount(q,minlength=w.shape[1])
    wins=np.bincount(q,weights=flip,minlength=w.shape[1])
    diagnostic={"both_zero":int(np.count_nonzero((a==0)&(z==0))),"only_one_zero":int(np.count_nonzero((a==0)^(z==0))),
                "head_sd":float(h.std(dtype=np.float64)),"tail_sd":float(t.std(dtype=np.float64))}
    return (float(flip.mean()),(w@wins)/(w@count)),diagnostic


def average(values):
    n,d=zip(*values,strict=True)
    return float(np.mean(n)),np.mean(d,axis=0)


def subtract(a,b):
    return float(a[0]-b[0]),a[1]-b[1]


def contrast(p,fam,size,name,view,metric,values,seeds=None):
    one=interval(*values)
    many=interval(*values,size) if size else None
    test=many or one
    return {"pool":p,"family":fam,"m":size,"comparison":name,"view":view,"metric":metric,
            "nominal":one,"simultaneous":many,"seed_pp":{str(s):float(x*100) for s,x in seeds.items()} if seeds else {},
            "direction":"POSITIVE" if test["ci95"][0]>0 else "NEGATIVE" if test["ci95"][1]<0 else "UNRESOLVED"}


def absolute_groups(points,paths,p):
    out={}
    def add(key,spec):
        present={str(s):points[z] for s,z in spec.items() if z in points}
        if not present or len(present)!=len(spec):
            return
        m={k:average([x[k] for x in present.values()]) for k in METRICS}
        out[key]={"by_seed":{s:{k:interval(*v) for k,v in x.items()} for s,x in present.items()},
                  "mean":{k:interval(*v) for k,v in m.items()},"archive_keys":list(spec.values())}
        paths[key]=m
    for a in ARMS:
        for v in VIEWS:
            add(f"{a}/{v}",{s:f"{v}/{a}_{s}" for s in SEEDS})
    for a,key in ARCH:
        add(a,{"deterministic":"CL"} if a=="CL" else {s:f"{a}_{s}" for s in SEEDS})
    for a in (*REM,"eurus_rm_7b"):
        add(a,{"deterministic":a})
    return out


def sky_metrics(p,arc):
    if arc["status"]!="VERIFIED_HISTORICAL_ONLY":
        return None
    if p=="svamp":
        r=arc["metrics_pct"]
        return {"best":r["best8"],"pair_macro":r["pair_macro"],"auroc":r["auroc"]}
    with pin(arc["historical_metrics_csv"]).open(newline="") as f:
        rows={r["metric"]:r for r in csv.DictReader(f) if r["method"]=="skywork" and r["pool"]==FILE_POOLS[p]}
    check(len(rows)==3,"Old score references match the three official Skywork metrics")
    tags={"Best":"best","Pair-Macro":"pair_macro","AUROC":"auroc"}
    return {tags[k]:{"value":float(r["point_pct"]),"ci95":[float(r["lower95"]),float(r["upper95"])]} for k,r in rows.items()}


def load_score_inputs(inp,p,sc,arc):
    card=inp["pools"][p]
    asec=arc["pools"][p]
    check(asec["candidate_order"]==card["candidate_order"],"Historical scores bind identical targets")
    historical=arrays(pin(asec["scores"]))
    check(all(array_sha(x)==asec["vector_sha256"][k] for k,x in historical.items()),"Preserved historical vectors by SHA-256")
    real=sc["pools"][p]
    predicted={}
    if real["status"]=="COMPLETE":
        check(real["candidate_order"]==card["candidate_order"] and real["eval_sha256"]==sha(LOCKS["eval"])
              and real["select_sha256"]==sha(LOCKS["select"]),"New scores locked to target and checkpoints")
        predicted=arrays(pin(real["scores"]))
        check(all(array_sha(x)==real["vector_sha256"][k] and np.isfinite(x).all() and x.shape==(card["candidates"],)
                 for k,x in predicted.items()),"All scored candidates by source hash")
    # A blocked HSRM replay leaves the registered native comparison unfilled.
    keep={k:v for k,v in historical.items() if k!="skywork" and not k.startswith("HS_")}
    return {**keep,**predicted},real


def statistics_for(p,inp,sc,arc,fn):
    c=inp["pools"][p]
    b=load_population(p,c)
    scores,receipt=load_score_inputs(inp,p,sc,arc)
    draws=question_weights(len(b["questions"]),DRAWS[p])
    check(draws.shape==(10000,len(b["questions"])),"Locked full R9 bootstrap problem population")
    w=draws.astype(np.float64)
    points={k:draw_metrics(v,b,draws,w,fn) for k,v in scores.items()}
    groups={}
    abs_values=absolute_groups(points,groups,p)
    ast=arc["pools"][p]["reward"]["skywork"]
    old=sky_metrics(p,ast)
    if old:
        abs_values["skywork"]={"by_seed":{"deterministic":old},"mean":old,"archived":True}
    primary=None
    aux=[]
    ext=[]
    rest=[]
    dg={}
    if all(f"{a}/{v}" in groups for a in ARMS for v in VIEWS):
        def mainfix(v,m):
            return {s:subtract(points[f"{v}/C1_{s}"][m],points[f"{v}/C0_{s}"][m]) for s in SEEDS}
        aligned={s:average([mainfix(v,"pair_macro")[s] for v in VIEWS]) for s in SEEDS}
        primary=contrast(p,"primary",3,"C1-C0","mean_H_T","pair_macro",average(list(aligned.values())),{s:x[0] for s,x in aligned.items()})
        for v in VIEWS:
            for m in METRICS:
                ss=mainfix(v,m)
                aux.append(contrast(p,"secondary",21,"C1-C0",v,m,average(list(ss.values())),{s:x[0] for s,x in ss.items()}))
        gt={}
        for a in ARMS:
            gt[a]={}
            ex={}
            for s in SEEDS:
                gt[a][s],ex[str(s)]=disagreement(scores[f"{VIEWS[0]}/{a}_{s}"],scores[f"{VIEWS[1]}/{a}_{s}"],b,w)
            dg[a]={"mean":interval(*average(list(gt[a].values()))),"by_seed":{str(s):interval(*x) for s,x in gt[a].items()},"zeros":ex}
        d0={s:subtract(gt["C0"][s],gt["C1"][s]) for s in SEEDS}
        aux.append(contrast(p,"secondary",21,"C0-C1","H_T","disagreement",average(list(d0.values())),{s:x[0] for s,x in d0.items()}))
    for v in VIEWS:
        key=f"C1/{v}"
        for meth in ("CL","SG","HS"):
            if key in groups and meth in groups:
                seed={s:subtract(points[f"{v}/C1_{s}"]["best"],points[meth if meth=="CL" else f"{meth}_{s}"]["best"])[0] for s in SEEDS}
                ext.append(contrast(p,"external",18,"C1-"+meth,v,"best",subtract(groups[key]["best"],groups[meth]["best"]),seed))
            else:
                ext.append({"pool":p,"family":"external","view":v,"comparison":"C1-"+meth,"metric":"best","m":18,
                            "status":"BLOCKED_NATIVE_IMPLEMENTATION" if meth not in groups else "BLOCKED_MAIN",
                            "detail":receipt.get("methods",{}).get(meth,{}).get("detail",
                                 arc["pools"][p]["native"].get(meth,{}).get("detail","No paired effect from the sealed data"))})
        for meth in ("E","F",*REM):
            if key in groups and meth in groups:
                for m in METRICS:
                    rest.append(contrast(p,"exploratory",None,"C1-"+meth,v,m,subtract(groups[key][m],groups[meth][m])))
    return {"status":"COMPLETE" if primary else receipt.get("status","BLOCKED"),"primary":primary,"secondary":aux,"external":ext,
            "exploratory":rest,"absolute":abs_values,"gap":dg,"draw_weight_sha256":array_sha(draws),
            "counts":{"questions":len(b["questions"]),"candidates":len(b["labels"]),"r9_groups":int(np.prod(b["plan"].shape[:2]))}}


def csv_text(rows):
    if not rows:
        return "status\nNO_DATA\n"
    keys=list(dict.fromkeys(k for a in rows for k in a))
    f=io.StringIO(newline="")
    wr=csv.DictWriter(f,keys,restval="NA",lineterminator="\n")
    wr.writeheader();wr.writerows(rows)
    return f.getvalue()


def flatten(r,name,value):
    r[name+"_point"],r[name+"_lo"],r[name+"_hi"]=value["value"],*value["ci95"]


def absolute_rows(result):
    records=[]
    for p,y in result["pools"].items():
        for method,a in y["absolute"].items():
            for seed,x in [*a["by_seed"].items(),("mean",a["mean"])]:
                for k,m in x.items():
                    r={"pool":PAPER_POOLS[p],"train_domain":DOMAIN[p],"method":method,"seed":seed,
                       "metric":best_label(p) if k=="best" else k,"status":"HISTORICAL" if method in ("SG","skywork","eurus_rm_7b",*REM) else "COMPLETE"}
                    flatten(r,"percent",m);records.append(r)
    return records


def flattened_comparison(x):
    r={k:v for k,v in x.items() if k not in ("seed_pp","nominal","simultaneous")}
    r["pool"]=PAPER_POOLS[x["pool"]]
    r["metric"]=best_label(x["pool"]) if x["metric"]=="best" else x["metric"]
    if x.get("nominal"):
        flatten(r,"nominal_pp",x["nominal"])
    if x.get("simultaneous"):
        flatten(r,"simultaneous_pp",x["simultaneous"])
    for s,v in x.get("seed_pp",{}).items():
        r[f"seed{s}_pp"]=v
    return r


def comparison_rows(result):
    all_rows=[]
    for p,r in result["pools"].items():
        entries=[]
        if r["primary"]:
            entries.append(r["primary"])
        else:
            entries.append({"pool":p,"family":"primary","m":3,"comparison":"C1-C0","metric":"pair_macro","view":"mean_H_T","status":"BLOCKED_MAIN"})
        entries.extend(r["secondary"])
        if not r["secondary"]:
            entries.extend({"pool":p,"family":"secondary","m":21,"comparison":"C1-C0","metric":m,"view":v,"status":"BLOCKED_MAIN"}
                           for m,v in [(m,v) for m in METRICS for v in VIEWS]+[("disagreement","H_T")])
        entries.extend(r["external"]);entries.extend(r["exploratory"])
        all_rows.extend(map(flattened_comparison,entries))
    return all_rows


def main():
    inp=load_lock("inputs");pr=load_lock("eval")
    sel=load_lock("select")
    arc=read_json(ARCHIVE)
    sc=read_json(ROOT/"SCORES_COMPLETE.json")
    check(sc["eval_sha256"]==sha(LOCKS["eval"]) and sc["selected_sha256"]==sha(LOCKS["select"]) and
          [pr[k]["m"] for k in ("primary","secondary","external")]==[3,21,18],"Each statistical family remains locked")
    check((FZ/"auc57.so").is_file(),"Existing pinned Task57 bootstrap kernel")
    fn=auc_kernel(read_json(FZ/"inputs/receipt.json"));auc_smoke(fn)
    result={"pools":{},"head_count":sel["complete"],"streams":sc["streams"],"eval_lock_sha256":sha(LOCKS["eval"]),
            "frozen_sources":{k:source(p) for k,p in (("score_receipt",ROOT/"SCORES_COMPLETE.json"),("archive",ARCHIVE))}}
    for p in POOLS:
        y=statistics_for(p,inp,sc,arc,fn)
        result["pools"][p]=y
        print("V33_CPU_POOL",p,y["primary"]["simultaneous"] if y["primary"] else y["status"],flush=True)
    seal(RESULT,result)
    seal_text(ABS,csv_text(absolute_rows(result)))
    seal_text(CMP,csv_text(comparison_rows(result)))
    print("V33_CPU_REPLAY_MATCH",sha(RESULT),sha(ABS),sha(CMP),flush=True)


if __name__=="__main__":
    main()
