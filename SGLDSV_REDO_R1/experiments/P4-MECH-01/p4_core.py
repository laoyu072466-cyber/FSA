"""Immutable source access and original-question bootstrap for P4-MECH-01."""
from __future__ import annotations

import csv
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EX = ROOT.parent
R1 = EX.parent
OLD = R1.parent / "SGLDSV_REDO"
MP = EX / "MEAN-POOL-CONTROL-01"
ARCH = EX / "READOUT-ARCH-CONTROL-01"
T57 = EX / "AIJ-Task57-Frozen-Test-OOD"
T52 = EX / "AIJ-Task52-Combined-Four-Baselines"
BF = EX / "BASELINE-FINAL-01"
VC = EX / "VC-LME-FROZEN-EVAL-01"
CLOSE = EX / "TPAMI3-C1-EVIDENCE-CLOSURE-01"
CROSS = EX / "TPAMI3-CROSSBACKBONE-RESTORE-C1-18H-01"
LM36 = EX / "TPAMI3-LM3-MATH-C1-NATIVE-01"
POOLS = {"GSM8K_FIXED": ("gsm8k_test", "test", 1142, 17925, 57100, 102025),
         "SVAMP_OOD": ("svamp", "svamp", 883, 13941, 44150, 202025),
         "MATH_FIXED": ("math_test", None, 340, 4174, 17000, 302025)}
SEEDS = (42, 123, 456)
VIEWS = ("Full", "Last25", "Spread25")
TASK_VIEWS = ("BinHead25", "BinTail25")
R9_SHA = "be1240890b16be0be7d7ef64d6bb7036e54d5fa5a22e0e34aaa030daf17a62b8"
AUC_SHA = "a8f9b6eedc6853958c3b6303862d3b32c658abe41ef007255db2c6bdf1e28e4e"
ROW_FIELDS = ("module", "family", "backbone", "pool", "frontend", "view", "seed", "stratum",
              "statistic", "unit", "averaging", "questions", "pairs", "candidates",
              "estimate", "ci_low", "ci_high", "draws", "status", "note")


def require(x, message):
    if not x:
        raise ValueError(message)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ah(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def ref(p):
    p = Path(p)
    return {"path": str(p), "bytes": p.stat().st_size, "sha256": sha(p)}


def pin(a, full=True):
    p = Path(a["path"])
    st = p.stat()
    require(st.st_size == a.get("bytes", st.st_size), f"File extent differs for {p}")
    if full:
        require(sha(p) == a["sha256"], f"File SHA-256 differs for {p}")
    elif "mtime_ns" in a:
        require(st.st_mtime_ns == a["mtime_ns"], f"Source time differs for {p}")
    return p


def js(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def npz(p):
    with np.load(p, allow_pickle=False) as f:
        return dict(f)


def path_for_new(p):
    p = Path(p)
    if not p.is_absolute():
        p = ROOT / p
    require(p.resolve().is_relative_to(ROOT), f"Cannot write outside task {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save(p, value):
    p = path_for_new(p)
    tmp = p.with_suffix(p.suffix + ".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(p)


def save_npz(p, **a):
    p = path_for_new(p)
    tmp = p.with_suffix(p.suffix + ".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **a)
    tmp.replace(p)
    return ref(p)


def csv_file(p, rows, fields=None):
    p = path_for_new(p)
    tmp = p.with_suffix(p.suffix+".partial")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, tuple(rows[0]) if fields is None else fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)


def csv_rows(p):
    with Path(p).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def jsonl(p):
    with Path(p).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def cpu_receipt():
    ctrl = Path("/sys/fs/cgroup")
    return {n: (ctrl/n).read_text().strip() for n in ("cpu.max", "memory.max", "memory.current") if (ctrl/n).exists()} | {
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "device_nodes": [str(p) for p in Path("/dev").glob("nvidia[0-9]*")],
        "numpy": np.__version__, "disk_free": shutil.disk_usage(ROOT).free,
    }


def case(pool):
    a = js(ROOT/"SOURCE_LOCK.json")["pools"][pool]
    return a, npz(pin(a["pack"]))


def make_pairs(owner, labels, n):
    rows = [[] for _ in range(n)]
    for i, q in enumerate(owner):
        rows[q].append(i)
    out = []
    for q, ids in enumerate(rows):
        pos = [i for i in ids if labels[i]]
        neg = [i for i in ids if not labels[i]]
        out.extend((i, j, q) for i in pos for j in neg)
    return np.asarray(out, dtype=np.int64).reshape(-1, 3)


def bootstrap(n, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    w = np.empty((10000, n), dtype=np.int16)
    for i in range(0, len(w), 128):
        b = w[i:i+128]
        r = rng.integers(0, n, size=b.shape)+n*np.arange(len(b))[:, None]
        b[:] = np.bincount(r.ravel(), minlength=b.size).reshape(b.shape)
    require(np.all(w.sum(1) == n), "Original-question bootstrap integrity")
    return w


def auc_kernel():
    src, lib = ROOT/"auc57.cpp", ROOT/"auc57.so"
    require(sha(T57/"auc57.cpp") == AUC_SHA, "Historical AUC C++")
    if not src.exists():
        shutil.copyfile(T57/"auc57.cpp", src)
    require(sha(src) == AUC_SHA, "Pinned local AUC copy")
    if not lib.exists():
        temp = lib.with_suffix(".tmp.so")
        subprocess.run(["g++","-std=c++17","-O3","-DNDEBUG","-fPIC","-shared",str(src),"-o",str(temp)],check=True)
        temp.replace(lib)
    fn = ctypes.CDLL(str(lib)).question_auc
    ip = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    wp = np.ctypeslib.ndpointer(np.int16, flags="C_CONTIGUOUS")
    dp = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = (wp, ctypes.c_size_t, ctypes.c_size_t, ip, ctypes.c_size_t, ip, ctypes.c_size_t, ip, ip, dp)
    fn.restype = None
    return fn


class Analysis:
    def __init__(self, pool, binding):
        self.pool = pool
        self.b = binding
        self.y = binding["labels"]
        self.g = binding["plan"]
        self.n = len(binding["questions"])
        self.rows = len(self.y)
        self.q = binding["owner"].astype(np.int32)
        self.i, self.j, self.pair_q = binding["pairs"].T
        self.w = bootstrap(self.n, POOLS[pool][-1])
        self.w64 = self.w.astype(np.float64)
        self.base = np.bincount(self.pair_q, minlength=self.n)

    def per_question(self, num, den, averaging="macro"):
        num, den = np.asarray(num,dtype=float), np.asarray(den,dtype=float)
        require(num.shape == den.shape == (self.n,), "Aligned question-level numerator/denominator")
        valid = den > 0
        if not valid.any():
            return np.nan, np.full(10000, np.nan)
        if averaging == "macro":
            num = np.divide(num, den, out=np.zeros(self.n), where=valid)
            den = valid.astype(float)
        draw_den = self.w64@den
        d = np.divide(self.w64@num, draw_den, out=np.full(len(self.w),np.nan), where=draw_den>0)
        return float(num.sum()/den.sum()), d

    def pairs(self, v, take=None, averaging="macro"):
        v = np.asarray(v,dtype=float)
        if v.ndim == 2:
            v = np.mean(v,axis=0)
        chosen = np.isfinite(v) if take is None else (take & np.isfinite(v))
        den = np.bincount(self.pair_q[chosen],minlength=self.n)
        num = np.bincount(self.pair_q[chosen],weights=v[chosen],minlength=self.n)
        return self.per_question(num,den,averaging), int(np.count_nonzero(den)), int(den.sum())

    def candidates(self, v):
        v = np.asarray(v,dtype=float)
        ok = np.isfinite(v)
        n = np.bincount(self.q[ok],minlength=self.n)
        s = np.bincount(self.q[ok],weights=v[ok],minlength=self.n)
        return self.per_question(s,n), int(np.count_nonzero(n)), int(n.sum())

    def auc(self, x, fn):
        yes = self.y == 1
        pos, neg = x[yes], x[~yes]
        order = np.argsort(neg, kind="stable")
        h = np.searchsorted(neg[order], pos, side="left").astype(np.int32)
        t = np.searchsorted(neg[order], pos, side="right").astype(np.int32)
        p = float((h+t).sum(dtype=np.int64)/(2*len(pos)*len(neg)))
        sample = np.empty(len(self.w))
        fn(self.w,len(self.w),self.n,self.q[yes],len(pos),self.q[~yes][order],len(neg),h,t,sample)
        require(np.isfinite(sample).all(), "AUC resampling undefined")
        return p, sample

    def metrics(self, scores, fn):
        ok = self.g>=0
        s = np.where(ok,scores[self.g],-np.inf)
        tops = ok & (s==s.max(axis=2,keepdims=True))
        b = ((tops*self.y[self.g]).sum(axis=2)/tops.sum(axis=2)).mean(axis=1)
        return {"Best": self.per_question(b,np.ones(self.n)), "strict Pair-Macro": self.pairs(scores[self.i]>scores[self.j])[0],
                "AUROC": self.auc(scores,fn)}


def mean(entries):
    return float(np.mean([e[0] for e in entries])), np.mean([e[1] for e in entries],axis=0)


def diff(a,b):
    return a[0]-b[0], a[1]-b[1]


def row(data, **metadata):
    p, draws = data
    out = {k: metadata.get(k, "") for k in ROW_FIELDS}
    scale = 100 if out["unit"] in ("percent", "pp") else 1
    out["estimate"] = p*scale if np.isfinite(p) else ""
    ok = np.isfinite(draws)
    resolvable = ok.sum() == len(draws) and not metadata.get("low_n",False)
    out["draws"] = len(draws)
    out["status"] = "EXPLORATORY" if resolvable else "UNRESOLVED_LOW_COVERAGE"
    out["ci_low"],out["ci_high"] = (np.quantile(draws,[.025,.975])*scale).tolist() if resolvable else ("","")
    return out


def slice_q(b, selected):
    chosen = np.sort(np.asarray(selected,dtype=np.int64))
    keep = np.flatnonzero(np.isin(b["owner"],chosen))
    index = np.full(len(b["owner"]),-1,dtype=np.int64)
    index[keep] = np.arange(len(keep))
    owner = np.searchsorted(chosen,b["owner"][keep]).astype(np.int32)
    g = b["plan"][chosen]
    plan = np.where(g>=0,index[g],-1)
    require(np.all(plan[g>=0]>=0), "Keep complete original R9 questions in the pilot")
    return keep, {"questions":b["questions"][chosen],"owner":owner,"plan":plan,"labels":b["labels"][keep],
                  "pairs":make_pairs(owner,b["labels"][keep],len(chosen))}
