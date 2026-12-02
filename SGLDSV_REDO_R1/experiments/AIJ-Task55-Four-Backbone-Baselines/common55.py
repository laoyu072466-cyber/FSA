"""Task55's sealed paths, identities and data helpers."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


D = Path(__file__).resolve().parent
EX = D.parent
ROOT = EX.parent
STORAGE = ROOT.parent
OLD = STORAGE / "SGLDSV_REDO"
CAN = OLD / "data_canonical"
T42 = EX / "AIJ-Task42A-Qwen-Base-Math-Control"
T44 = EX / "AIJ-Task44P1P2-Budget-HH-SVAMP"
T52 = EX / "AIJ-Task52-Combined-Four-Baselines"
T54 = EX / "AIJ-Task54-Llama-FineMath-Paired"
SGROOT = STORAGE / "SG_LDSV_GITHUB_CLEAN"
HSRC = ROOT / "r1code/hsrm_matched.py"
R4 = ROOT / "r1code/r4_llama.py"
CLUE52 = T52 / "clue/clue52.py"
LOCK = D / "TASK55_LOCK.json"
INPUT = D / "inputs"
RESULT = D / "results"
LOG = D / "logs"
DATA = ("gsm8k", "math")
SPLITS = ("train", "val")
MODELS = ("QB", "QM", "LB", "LM")
NEW = ("QB", "LB", "LM")
MODELNAMES = {"QB": "Qwen2.5-7B Base", "QM": "Qwen2.5-Math-7B",
              "LB": "Llama-3.2-3B Base", "LM": "FineMath-Llama-3B"}
METHODS = ("E", "F", "L4", "S4", "CL", "CA", "SG28", "SG21", "HS")
NAMES = dict(zip(METHODS, ("Endpoint", "Full-LME", "Last25", "Spread25", "CLUE 末层", "CLUE 全层",
                          "SG-LDSV 同末层", "SG-LDSV 原生层", "HSRM 步骤边界")))
INTERNAL = METHODS[:4]
NEURAL = ("SG28", "SG21", "HS")
SEEDS = (42, 123, 456)
WIDTH = {"QB": 3584, "QM": 3584, "LB": 3072, "LM": 3072}
N = {"gsm8k": (26967, 2988, 1701, 189, 78404, 8773), "math": (18133, 2046, 1418, 158, 38611, 4607)}
METRICS = ("Best@8", "Pair-Macro", "AUROC")
FAMILIES = {"Qwen": ("QB", "QM"), "Llama": ("LB", "LM")}
T52_METHOD = {
    ("Endpoint", "historical"): "E", ("Full", "historical"): "F", ("Last25", "historical"): "L4",
    ("Spread25", "historical"): "S4", ("CLUE", "lastlayer_response_span"): "CL",
    ("CLUE", "all_layers_response_span"): "CA", ("SG-LDSV", "matched_layer_28"): "SG28",
    ("SG-LDSV", "native_layer_21"): "SG21", ("HSRM", "paper_reimplementation_reencoded_step_boundaries"): "HS",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def byte_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def identity(path, expected=None):
    path = Path(path)
    digest = sha(path)
    require(expected is None or digest == expected, f"SHA-256 {path}")
    stat = path.stat()
    return {"path": str(path), "sha256": digest, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def checked(record, full=True):
    path = Path(record["path"])
    require(path.stat().st_size == record["bytes"], f"asset byte count {path}")
    if full:
        require(sha(path) == record["sha256"], f"asset SHA-256 {path}")
    else:
        require(path.stat().st_mtime_ns == record["mtime_ns"], f"asset modification time {path}")
    return path


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def save(path, **data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("wb") as file:
        np.savez_compressed(file, **data)
    tmp.replace(path)
    return identity(path)


def records(path):
    with Path(path).open() as file:
        return [json.loads(line) for line in file if line.strip()]


def csv_rows(path):
    with Path(path).open(newline="") as file:
        return list(csv.DictReader(file))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configure_paths(*paths):
    for path in reversed(paths):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def stage_path(model, dataset):
    return RESULT / model / dataset


def open_raw(source):
    path = checked(source["value"], full=False)
    off = np.load(checked(source["offsets"]), allow_pickle=False)
    require(off[-1] == source["shape"][0] and np.diff(off).min() > 0, f"raw offsets {path}")
    return np.memmap(path, dtype="<f2", mode="r", shape=tuple(source["shape"])), off


def binding(lock, dataset):
    return arrays(checked(lock["bindings"][dataset]))


def split_keys(b, split):
    return (b[f"{split}_problem_id"].astype(str), b[f"{split}_candidate_index"], b[f"{split}_label"])


def metric_points(score, b):
    from scipy.stats import rankdata
    s = score[b["plan"]]
    top = s == s.max(axis=2, keepdims=True)
    best = ((top * b["labels"][b["plan"]]).sum(axis=2) / top.sum(axis=2)).mean()
    ip, ine, q = b["val_pairs"].T
    pairs = np.bincount(q, weights=score[ip] > score[ine]) / np.bincount(q)
    y = b["labels"].astype(bool)
    p, n = y.sum(), (~y).sum()
    auc = (rankdata(score)[y].sum() - p * (p + 1) / 2) / (p * n)
    return (float(best), float(pairs.mean()), float(auc))


def read_lock(software=None):
    lock = read(LOCK)
    require(lock["status"] == "TASK55_FROZEN_BEFORE_NEW_DEVELOPMENT_SCORING", "Task55 lock status")
    for name in (() if software is None else ("common55.py", software)):
        checked(lock["software"][name])
    return lock
