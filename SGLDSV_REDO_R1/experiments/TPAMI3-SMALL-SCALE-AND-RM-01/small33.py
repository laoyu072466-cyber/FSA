"""Shared paths, integrity checks and dataset views for v33."""
from __future__ import annotations

import contextlib
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EX = ROOT.parent
R1 = EX.parent
V2 = R1.parent / "SGLDSV_REDO"
T27 = EX / "AIJ-Task27-1p5B-Independent-Pooling"
T40 = EX / "AIJ-Task40-Sparse25-StageA"
T52 = EX / "AIJ-Task52-Combined-Four-Baselines"
T55 = EX / "AIJ-Task55-Four-Backbone-Baselines"
T57 = EX / "AIJ-Task57-Frozen-Test-OOD"
FZ = EX / "VC-LME-FROZEN-EVAL-01"
PILOT = EX / "VC-LME-PILOT-01"
CLOSURE = EX / "TPAMI3-C1-EVIDENCE-CLOSURE-01"
CROSS = EX / "TPAMI3-CROSSBACKBONE-RESTORE-C1-18H-01"
SKY = EX / "TPAMI3-SKYWORK-SVAMP-01"
GR = EX / "BASELINE-GENERAL-RM-01"
MODEL = R1.parent / "model/Qwen2.5-Math-1.5B"
REVISION = "4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2"
REPO = "Qwen/Qwen2.5-Math-1.5B"
WEIGHT_SHA = "f7aa8d665ab44d3b461bed742fe93cdcedc15d2e31e50dc372c126e6f720857b"
sys.path[:0] = [str(p) for p in (CROSS, FZ, CLOSURE, PILOT, T55, T52/"clue", R1)]

from common18 import seal_text, seal, ref, failure, Blocked, offsets_masks
from frozen_inputs import array_sha, arrays, check, read_json, read_jsonl, save_arrays, sha, now
from frozen_stats import target_population
import stage_b_eval as old_math

DOMAINS = ("gsm8k", "math")
POOLS = ("test", "svamp", "math")
SEEDS = (42,123,456)
VIEWS = ("BinHead25","BinTail25")
ARMS = ("C0","C1")
PAPER_POOLS = {"test":"GSM8K_FIXED","svamp":"SVAMP_OOD","math":"MATH_FIXED"}
NAMES = {"test":"GSM8K","svamp":"SVAMP","math":"MATH"}
FILE_POOLS = {"test":"gsm8k_test","svamp":"svamp_test","math":"math_test"}
DOMAIN = {"test":"gsm8k","svamp":"gsm8k","math":"math"}
DRAWS = {"test":102025,"svamp":202025,"math":302025}
WIDTH = 1536
PARAMS = 207317
LOCKS = {k:ROOT/(n+".json") for k,n in (
    ("inputs","INPUT_IDENTITY_LOCK"),("restore","RESTORE_PROTOCOL_LOCK"),("methods","METHODS_REGISTER"),
    ("train","TRAIN_PROTOCOL_LOCK"),("eval","EVAL_STATS_LOCK"),("select","SELECTED_CHECKPOINTS_LOCK"),
)}
FLOOR = 30*2**30

# Files pinned to earlier runs: exact byte identity for source, model and source schemas.
SOURCE_HASH = {
    T40/"source_manifest.json":"5b961f58c9d183a32e9e5445cb299a73b82782d2f4bb07c2aa2276d3bfb83cd1",
    T40/"manifest.json":"71d111e051ac0c5792540485e79802a299bf858baf9509aad6d50e4a69f5ee62",
    T27/"math_raw_manifest.json":"46150f34ec455d4cae44e0b09e0186e115636c9683db0c84ab6cdb43555faa86",
    T52/"clue/clue52.py":"6b666fce1d18ec279c030de2e78670ed5f883378eb2167ca43315df7ab7dff01",
    T52/"hsrm/HSRM_PUBLIC_REVISION.json":"f41952349d2d8d1864485d775bda5db6365d29b499b039e5b2b58313724a653a",
    T52/"sg/repo_revision.json":"76e38b10ed75660630172d3717b85ebfe0094b31ca09d6c9294fe298e143c489",
    R1/"r1code/hsrm_matched.py":"29e50a1e156ceefe23f5af816937ca22b8ecd36a50fcdde36443e4feb7b53069",
    R1/"r1code/extraction_cde.py":"3c915fd8eb7695fa20a202553d6ab486363be1237876d36809daa8a316372a54",
    T55/"preflight55.py":"6c52091935c66841c8bcdc6fb22734ac1a50fd47ca9b7829aa8cf04879f77d79",
    FZ/"inputs/receipt.json":"3d9ca2cf0475236528cc36090c9c3bb117dd6b339adb2b5ebc66d37e673e0927",
    FZ/"frozen_stats.py":"eaecbeb2b8c23fd559a93362e33c8e5b1b4572ece71caf44c5dabcc45e5389a6",
    FZ/"frozen_inputs.py":"548d7f1b56dcc2ca6f58ef1f762bd4ab6de211489f6caecd2250808d5b390db2",
    T57/"TASK57_PROTOCOL_LOCK.json":"09521cfedd4e490d4baf5212bf85de440cc0a8983879b9c8540a233bfc51c452",
    CLOSURE/"B_MATH_FIXED_TEST_LOCK.json":"098fdfa106c2bfb40ba2871804b9a900f36da81abc9b51edce53f26f6c8bd7ce",
    CROSS/"train18.py":"cfa2580283170037e932827525055bb9bb173fb956c757d5a283e56174bd412b",
    CROSS/"common18.py":"59c832656b33e3f5e2794601bf673c1cd8e62096ccfb81533f90ddd96f0e71a0",
    R1/"manifests/HSRM_MATCHED/selection_frozen.json":"7d6b48fbfe4b8b0f37eb530aa77dd24e199e8252b06d10572a5a9fe2634b6c81",
    R1/"manifests/HSRM_MATCHED/test_eval_manifest.json":"0a38d11c4b71ca7e57a658499326cd153c61f823b67a7186bba139cdb48b4340",
    R1/"manifests/HSRM_MATCHED/protocol_frozen.json":"28e4546aec1aa8c8108e552207d0e57c75b9a60502fb5299bb169f3ae43dbb5f",
}


def source(path, digest=None):
    out = ref(path)
    if digest is not None:
        check(out["sha256"] == digest, f"Source SHA-256 {path}")
    return out


def pin(rec, digest=True):
    path=Path(rec["path"])
    st=path.stat()
    check(st.st_size==rec["bytes"] and ("mtime_ns" not in rec or st.st_mtime_ns==rec["mtime_ns"]), f"Source extent {path}")
    if digest:
        check(sha(path)==rec["sha256"],f"Source SHA-256 {path}")
    return path


def seal_lock(key, obj):
    p=LOCKS[key]
    seal(p,obj)
    seal_text(p.with_suffix(".sha256"), f"{sha(p)}  {p.name}\n")


def load_lock(key):
    p=LOCKS[key]
    check(p.is_file() and p.with_suffix(".sha256").read_text().split()[0]==sha(p), f"Intact {p.name}")
    obj=read_json(p)
    for n,h in obj.get("code_sha256",{}).items():
        check(sha(ROOT/n)==h, f"Frozen code {n}")
    return obj


def require_space(needed=0):
    free=shutil.disk_usage(ROOT).free
    if free<FLOOR+needed:
        raise Blocked("BLOCKED_STORAGE",f"Free {free} B, requested {needed} B plus floor {FLOOR} B")
    return free


def load_population(pool, card):
    if pool=="math":
        z=old_math.boot_data({"dataset":card})
        g=z["plan"]
        check(g.shape==(340,50,8) and len(z["labels"])==4174
              and dict(zip(*np.unique((g>=0).sum(axis=2),return_counts=True)))=={4:100,5:50,6:200,7:150,8:16500},
              "Historical variable-sized MATH groups")
        z["candidate_id"]=z["candidate_index"].astype(str)
        return z
    return target_population(pool,card)


def memmap(rec, digest=False):
    off=np.load(pin(rec["offsets"],digest),allow_pickle=False)
    values=pin(rec["values"],digest)
    check(rec["shape"]==[int(off[-1]),WIDTH] and values.stat().st_size==int(off[-1])*WIDTH*2, "Raw FP16 extent")
    return np.memmap(values,mode="r",dtype="<f2",shape=tuple(rec["shape"])),off


@contextlib.contextmanager
def gpu_session(stage, name):
    p=ROOT/"gpu_sessions"/f"{stage}_{name}_{time.time_ns()}.json"
    s=time.monotonic()
    row={"stage":stage,"name":name,"started":now()}
    try:
        yield row
    except BaseException as exc:
        row.update(failure(exc))
        raise
    else:
        row["status"]="COMPLETE"
    finally:
        row["seconds"]=time.monotonic()-s
        seal(p,row)


def fail(exc, default="BLOCKED_IDENTITY"):
    v=failure(exc)
    if v["status"]=="BLOCKED_SOURCE_IDENTITY":
        v["status"]=default
    return v
