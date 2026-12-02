"""Isolated v46 output; archive classes and historical input remain read-only."""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
EX=ROOT.parent
P=EX/"P4-MECH-08"
R=EX/"P4-MECH-08-R"
C=EX/"P4-MECH-08-C"
sys.path[:0]=[str(C),str(P)]
from common_c import check,digest,ah,ref,pin,load,verify_bits,SEEDS,POOLS,SPLITS,RHO,METRICS
ARMS={"F":("M","p"),"E":("M","S0"),"A":("a","p"),"M":("M","zero"),"MS":("M","S"),"ML":("M","L")}
COMPS=tuple(ARMS)[1:]
COUNTS={"GSM8K_FIXED":(1142,17925,50812,57100),"SVAMP_OOD":(883,13941,38701,44150),"MATH_FIXED":(340,4174,8541,17000)}
LIMIT=1<<30

def out(name):
    f=(ROOT/name).resolve()
    check(f.is_relative_to(ROOT),"outside project "+str(f))
    f.parent.mkdir(parents=True,exist_ok=True)
    return f

def save(name,data):
    f=out(name);t=f.with_suffix(f.suffix+".tmp")
    t.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n");t.replace(f)
    return f

def arrays(name,data):
    f=out(name);t=f.with_suffix(".partial.npz")
    np.savez(t,**data);t.replace(f);return f

def table(name,records):
    f=out(name)
    with f.open("w",newline="") as s:
        w=csv.DictWriter(s,fieldnames=list(dict.fromkeys(k for r in records for k in r)),lineterminator="\n")
        w.writeheader();w.writerows(records)
    return f

def rows(name):
    with open(name,newline="") as f:return list(csv.DictReader(f))

def check_lock():
    cfg=load(ROOT/"PRELOCK.json")
    for n,h in load(ROOT/"CODE_LOCK.json").items():check(digest(ROOT/n)==h,"locked "+n)
    for n,h in cfg["parent_seals"].items():check(digest(EX/n/"SHA256SUMS.txt")==h,"parent "+n)
    for n,h in cfg["inherited_code"].items():check(digest(EX/n)==h,"inherited "+n)
    return cfg

def sources():
    one={r["split"]:r["summary"] for r in load(P/"K0_SCAN_SEAL.json")["splits"]}
    two=load(C/"C0_GATE.json")["derived"]
    return one,two

def raw_blocks(split,seed):
    one,two=sources();pre=f"LEARNED/{seed}/"
    with np.load(one[split]["path"],allow_pickle=False) as f,np.load(two[split]["path"],allow_pickle=False) as g:
        x={k:f[pre+k] for k in ("M","p","a","S","L")}
        x["S0"]=g[pre+"S0"]
    x["zero"]=np.zeros_like(x["M"])
    return x

def matrix(x,arm):
    a,b=ARMS[arm]
    return np.ascontiguousarray(np.column_stack((x[a],x[b])))

def decisions(lo,hi):
    return dict(noninferior=bool(lo>-1),loss=bool(hi< -1),equivalent=bool(lo>=-1 and hi<=1),
        advantage=bool(lo>1),direction="positive" if lo>0 else "negative" if hi<0 else "unresolved",
        practical_status="loss" if hi< -1 else "noninferior" if lo>-1 else "unresolved")
