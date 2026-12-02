"""P08-C isolated I/O, read-only source seals and protocol guard."""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EX = ROOT.parent
OLD, RR = EX/"P4-MECH-08", EX/"P4-MECH-08-R"
sys.path.insert(0, str(OLD))
SEEDS = (42, 123, 456)
POOLS = {"GSM8K_FIXED":"gsm8k", "SVAMP_OOD":"gsm8k", "MATH_FIXED":"math"}
SPLITS = {k:d for d in ("gsm8k","math") for k in (d+"_train",d+"_val")} | POOLS
OPS = {"S0":"S", "L0":"L"}
RHO = ("rho.0.weight","rho.0.bias","rho.2.weight","rho.2.bias")
METRICS = ("strict Pair-Macro", "Best", "AUROC")
LIMIT = 1 << 30


def check(v, message):
    if not v:
        raise RuntimeError(message)


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def ah(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def ref(p):
    p=Path(p)
    return {"path":str(p), "sha256":digest(p), "bytes":p.stat().st_size}


def pin(r):
    p=Path(r["path"])
    check(p.is_file() and p.stat().st_size==r.get("bytes",p.stat().st_size) and digest(p)==r["sha256"],"source digest "+str(p))
    return p


def load(p):
    return json.loads(Path(p).read_text())


def out(name):
    p=(ROOT/name).resolve()
    check(p.is_relative_to(ROOT),"write outside new experiment")
    p.parent.mkdir(parents=True,exist_ok=True)
    return p


def save(name,data):
    p=out(name);tmp=p.with_suffix(p.suffix+".partial")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n");os.replace(tmp,p)
    return p


def arrays(name,items,compressed=False):
    p=out(name);tmp=p.with_suffix(".partial.npz")
    (np.savez_compressed if compressed else np.savez)(tmp,**items)
    os.replace(tmp,p)
    return p


def table(name,rows):
    p=out(name); tmp=p.with_suffix(".partial.csv")
    with tmp.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n")
        w.writeheader();w.writerows(rows)
    os.replace(tmp,p);return p


def csvrows(p):
    with Path(p).open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))


def original():
    from p408_io import cpu_torch
    cpu_torch()
    import p408_extract as ext
    import p408_fit as fit
    return ext,fit


def check_lock():
    cfg=load(ROOT/"PRELOCK.json")
    for name,h in load(ROOT/"CODE_LOCK.json").items():
        check(digest(ROOT/name)==h,"new code lock "+name)
    for name,h in cfg["parent_seals"].items():
        check(digest(EX/name/"SHA256SUMS.txt")==h,"archive index identity "+name)
    for path,h in cfg["inherited_code"].items():
        check(digest(EX/path)==h,"inherited code "+path)
    return cfg


def learned_runs():
    rr=load(OLD/"K1_FITS_SEALED.json")
    return {(r["domain"],r["seed"],r["operator"]):r for r in rr["runs"] if r["state"]=="LEARNED"}


def verify_bits(x,y,where):
    x=np.asarray(x);y=np.asarray(y)
    check(x.dtype==y.dtype==np.float32 and x.shape==y.shape and np.array_equal(x.view(np.uint32),y.view(np.uint32)), "FP32 bitwise replay "+where)
