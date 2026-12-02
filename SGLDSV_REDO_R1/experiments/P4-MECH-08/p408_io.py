"""Read-only source references and an isolated P08 output tree."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
EX = ROOT.parent
P02, P07 = EX / "P4-MECH-02", EX / "P4-MECH-07"
T24 = EX / "AIJ-Task24-Independent-Pooling-Pilot"
T25 = EX / "AIJ-Task25-Independent-Pooling-Three-Seed"
T22 = EX / "AIJ-Task22-Pooling-Benchmark"
T18 = EX / "AIJ-Task18-Single-TopK-Pilot"


def read(p):
    return Path(p).read_text(encoding="utf-8")


def load(p):
    return json.loads(read(p))


PROTOCOL = ROOT / "PROTOCOL.json"
CFG = load(PROTOCOL)
DOMAINS = CFG["domains"]
SEEDS = tuple(CFG["seeds"])
STATES = tuple(CFG["states"])
OPS = tuple(CFG["operators"])
POOLS = {pool: d for d, pools in DOMAINS.items() for pool in pools}
SPLITS = {s:d for d, pools in DOMAINS.items() for s in (d+"_train", d+"_val", *pools)}
BINDING = ("problem_id", "candidate_index", "labels", "offsets")
PAIR_KEYS = ("questions", "owner", "plan", "pairs")
RHO = ("rho.0.weight", "rho.0.bias", "rho.2.weight", "rho.2.bias")
FRONT = ("proj.weight", "proj_ln.weight", "proj_ln.bias", "phi.0.weight", "phi.0.bias")


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ah(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def reference(p):
    p = Path(p)
    return {"path": str(p), "bytes": p.stat().st_size, "sha256": sha(p)}


def pin(r, full=True):
    p = Path(r["path"])
    check(p.is_file(), f"missing asset {p}")
    if "bytes" in r:
        check(p.stat().st_size == r["bytes"], f"file size {p}")
    if full:
        check(sha(p) == r["sha256"], f"SHA-256 {p}")
    return p


def manifest(path):
    return {name: h for h, name in (line.split("  ", 1) for line in read(path).splitlines() if line)}


def out(name):
    p = ROOT / name
    check(p.resolve().is_relative_to(ROOT), f"output scope {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def put(name, data):
    p = out(name)
    tmp = p.with_suffix(p.suffix + ".partial")
    tmp.write_text(data, encoding="utf-8")
    tmp.replace(p)
    return p


def save(name, data):
    return put(name, json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n")


def table(name, rows):
    check(len(rows)>0, f"empty table {name}")
    p = out(name)
    tmp = p.with_suffix(p.suffix + ".partial")
    with tmp.open("w", newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(p)
    return p


def save_arrays(name, arrays, compressed=False):
    p = out(name)
    tmp = p.with_suffix(".partial.npz")
    write = np.savez_compressed if compressed else np.savez
    write(tmp, **arrays)
    tmp.replace(p)
    return p


def telemetry(start):
    s = resource.getrusage(resource.RUSAGE_SELF)
    return {"wall_seconds":time.monotonic()-start,"user_cpu_seconds":s.ru_utime,
            "system_cpu_seconds":s.ru_stime,"peak_rss_kib":s.ru_maxrss}


def cpu_torch():
    import torch

    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "CPU-only process environment")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)


def load_binding(path, split):
    with np.load(path, allow_pickle=False) as f:
        keys = BINDING if split.endswith("_train") else (*BINDING, *PAIR_KEYS)
        return {k: f[k] for k in keys}


def verify_bindings(b, other, label):
    for key, value in b.items():
        check(np.array_equal(value, other[key]), f"{label}/{key}")


def paired(score, pairs):
    i, j, q = pairs.T
    den = np.bincount(q)
    w = score[i] > score[j]
    num = np.bincount(q, weights=w, minlength=len(den))
    active = den > 0
    return float(np.mean(num[active]/den[active])), float(np.mean(w)), int((score[i]==score[j]).sum())
