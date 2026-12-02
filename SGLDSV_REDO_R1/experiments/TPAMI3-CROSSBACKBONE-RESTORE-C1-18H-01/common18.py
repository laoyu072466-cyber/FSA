"""Shared source bindings and atomic receipts for the authorized restoration."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EX = ROOT.parent
OLD = EX / "TPAMI3-SPARSE-TO-FULL-24H-01"
PILOT = EX / "VC-LME-PILOT-01"
T57 = EX / "AIJ-Task57-Frozen-Test-OOD"
T55 = EX / "AIJ-Task55-Four-Backbone-Baselines"
FZ = EX / "VC-LME-FROZEN-EVAL-01"
CLOSURE = EX / "TPAMI3-C1-EVIDENCE-CLOSURE-01"
sys.path[:0] = [str(f) for f in (OLD, FZ, CLOSURE, PILOT, T57, T55, EX.parent)]

from frozen_inputs import Evidence, arrays, array_sha, check, check_stat, now, read_json, read_jsonl, sha
from audit24 import DRAW, POOL, T57_LOCK, mark
from precheck24 import MODEL_NAMES, REVS

MODELS = ("QB", "LB", "LM")
POOLS = ("test", "svamp")
VIEWS = ("BinHead25", "BinTail25")
ARMS = ("C0", "C1")
SEEDS = (42, 123, 456)
INPUT = ROOT / "INPUT_IDENTITY_LOCK.json"
RESTORE = ROOT / "RESTORE_PROTOCOL_LOCK.json"
TRAIN = ROOT / "TRAIN_PROTOCOL_LOCK.json"
EVAL = ROOT / "EVAL_STATS_LOCK.json"
PROBE = ROOT / "R0_PROBE_RESULTS.json"
RESTORED = ROOT / "R1_CACHE_MANIFEST.json"
REPLAY = ROOT / "R1_NATIVE_REPLAY_MANIFEST.json"
SELECTED = ROOT / "SELECTED_CHECKPOINTS_LOCK.json"
SCORED = ROOT / "A_SCORING_COMPLETE.json"
RESULT = ROOT / "A_CROSS_BACKBONE_RESULTS.json"
PREVIOUS = "d0a3aec68678d662dfb6ddde82a7f3d4a444bef700870c448e980403975e5638"
FLOOR = 30 * 2**30
RESERVE = 2 * 2**30
TASK_ID = "TPAMI3-CROSSBACKBONE-RESTORE-C1-18H-01"


class Blocked(RuntimeError):
    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code


def ref(path):
    x = Path(path).resolve(strict=True)
    s = x.stat()
    return {"path": str(x), "sha256": sha(x), "bytes": s.st_size, "mtime_ns": s.st_mtime_ns}


def pin(record, digest=True):
    x = check_stat(record)
    if digest:
        check(sha(x) == record["sha256"], f"Digest mismatch: {x}")
    return x


def seal_text(path, text):
    if path.exists():
        check(path.read_text(encoding="utf-8") == text, f"Sealed data changed: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        tmp.write(text)
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        os.link(tmp.name, path)
    finally:
        os.unlink(tmp.name)


def seal(path, content):
    seal_text(path, json.dumps(content, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def locked(path, expected=None):
    check(path.is_file(), f"Missing lock {path}")
    if expected is not None:
        check(sha(path) == expected, f"Lock digest {path}")
    d = read_json(path)
    for name, value in d.get("code_sha256", {}).items():
        check(sha(ROOT / name) == value, f"Locked source {name}")
    return d


def require_disk(needed=0):
    free = shutil.disk_usage(ROOT).free
    if free < FLOOR + needed:
        raise Blocked("BLOCKED_STORAGE", f"Available {free} B; needs {needed} B beyond the {FLOOR} B floor")
    return free


def failure(exc):
    if isinstance(exc, Blocked):
        code = exc.code
    elif type(exc).__name__ == "OutOfMemoryError" or "CUDA out of memory" in str(exc):
        code = "BLOCKED_OOM"
    elif isinstance(exc, OSError) and exc.errno == 28:
        code = "BLOCKED_STORAGE"
    else:
        code = "BLOCKED_SOURCE_IDENTITY"
    return {"status": code, "detail": f"{type(exc).__name__}: {exc}"}


@contextlib.contextmanager
def timed(phase, model=None, pool=None):
    name = ROOT / "gpu_sessions" / f"{time.time_ns()}-{phase}.json"
    start = time.monotonic()
    row = {"phase": phase, "model": model, "pool": pool, "started_taipei": now(), "pid": os.getpid()}
    try:
        yield row
    except BaseException as e:
        row.update(failure(e))
        raise
    else:
        row["status"] = "COMPLETE"
    finally:
        row["seconds"] = time.monotonic() - start
        seal(name, row)


def target57():
    p = T57 / "TASK57_PROTOCOL_LOCK.json"
    check(sha(p) == T57_LOCK, "Task57 digest")
    return read_json(p)


def offsets_masks(lengths):
    k = (lengths + 3) // 4
    offset = np.r_[0, np.cumsum(k, dtype=np.int64)]
    j = np.arange(int(offset[-1]), dtype=np.int64) - np.repeat(offset[:-1], k)
    n, widths = np.repeat(lengths, k), np.repeat(k, k)
    h, t = j * n // widths, (j + 1) * n // widths - 1
    check(np.all(h >= 0) and np.all(t < n) and np.array_equal(h == t, n == 1), "Integer bin positions and collision boundaries")
    return {"offsets": offset, VIEWS[0]: h, VIEWS[1]: t}
