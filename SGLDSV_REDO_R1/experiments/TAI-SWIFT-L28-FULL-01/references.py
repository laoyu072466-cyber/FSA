"""Read-only extraction of sealed Full-LME, C1 and L21 point estimates."""
import csv
import gzip
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from preflight import EX, LEGACY, LM, MODELS, P2, POOLS, ROOT, SEEDS, SM, X, check, read, save, sha
from measures import METRICS, NAMES, Pool

FZ = EX / "VC-LME-FROZEN-EVAL-01"
OLD = EX / "TPAMI3-SPARSE-TO-FULL-24H-01"
BF = EX / "BASELINE-FINAL-01"
TASK57 = EX / "AIJ-Task57-Frozen-Test-OOD"
METHODS = ("Full-LME", "C1-H", "C1-T")
VIEWS = ("Full", "BinHead25", "BinTail25")
inputs = {}


@lru_cache(None)
def record(path):
    p = Path(path)
    inputs[str(p)] = sha(p)
    return read(p)


def pin(ref):
    p = Path(ref["path"])
    if str(p) not in inputs:
        inputs[str(p)] = sha(p)
    check(inputs[str(p)] == ref["sha256"], "historical source SHA " + str(p))
    return p


def archive_vector(ref, name, expected_vectors=None):
    p = pin(ref)
    with np.load(p, allow_pickle=False) as f:
        x = f[name]
    if expected_vectors is not None:
        check(hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() == expected_vectors[name], "sealed vector " + name)
    return x


def math_full(pool):
    ref = record(BF / "PROTOCOL_LOCK.json")["reference_scores"]["QM/math_test"]
    p = pin(ref)
    a = {s: np.full(len(pool.y), np.nan) for s in SEEDS}
    with gzip.open(p, "rt") as f:
        for row in csv.DictReader(f):
            if (row["dataset"], row["split"], row["model"], row["variant"]) != ("math", "test", "Full", "historical"):
                continue
            j = pool.index[(str(row["problem_id"]), int(row["candidate_id"]))]
            seed = int(row["seed"])
            check(np.isnan(a[seed][j]) and int(row["label"]) == pool.y[j] and "MISSING" not in row["coverage_status"], "QM7 MATH Full labels")
            a[seed][j] = float(row["score"])
    return a


@lru_cache(None)
def old_csv(path):
    p = Path(path)
    inputs[str(p)] = sha(p)
    with p.open() as f:
        return list(csv.DictReader(f))


def receipt_method(model, ds, p, method, seed):
    pool = POOLS[ds][1]
    view = VIEWS[METHODS.index(method)]
    if model == "QM7":
        if method == "Full-LME":
            if ds == "math":
                return p.math_full[seed]
            ref = record(FZ / "inputs/receipt.json")["pools"][pool]["native_archive"]
            return archive_vector(ref, f"F_{seed}")
        folder = P2 / "target_scores" / POOLS[ds][0] / pool
        meta = record(folder / "receipt.json")
        check(meta["binding_sha"] == p.binding_sha and meta["ids"] == len(p.y), "original C1 binding")
        return archive_vector({"path":str(folder / "scores.npz"), "sha256":meta["file_sha"]},
                              f"{view}_H1_{seed}", meta["sha_by_stream"])
    if model == "LM3" and ds != "math":
        lock = record(X / "INPUT_IDENTITY_LOCK.json")
        if method == "Full-LME":
            return archive_vector(lock["models"]["LM"]["targets"][pool]["native_scores"], f"F_{seed}")
        meta = record(X / "A_scores/LM" / pool / view / "RECEIPT.json")
        check(meta["candidate_order_sha256"] == lock["models"]["LM"]["targets"][pool]["candidate_order_sha256"] and
              meta["candidates"] == len(p.y), "C1 binding identity")
        return archive_vector(meta["scores"], f"C1_{seed}", meta["stream_sha256"])
    meta = record(LM / "SCORES_COMPLETE.json") if model == "LM3" else record(SM / "SCORES_COMPLETE.json")["pools"][pool]
    check(meta["candidate_count"] == len(p.y), "frozen native rows")
    return archive_vector(meta["scores"], f"F_{seed}" if method == "Full-LME" else f"{view}/C1_{seed}", meta["vector_sha256"])


def official(model, ds, method):
    pool = POOLS[ds][1]
    view = VIEWS[METHODS.index(method)]
    if model == "QM7":
        cells = record(OLD / "C_OLD_FULL_RESULTS.json")["pools"][pool]["absolute"][view]
        return [cells[k]["value"] for k in ("best", "pair_macro", "auroc")]
    if model == "LM3" and ds != "math":
        if method == "Full-LME":
            cells = record(TASK57 / "results/TASK57_STATISTICS.json")["absolute"][pool]["LM/F"]["result"]
            return [cells[k][0] for k in ("Best@8", "Pair-Macro", "AUROC")]
        cells = record(X / "A_CROSS_BACKBONE_RESULTS.json")["pools"]["LM"][pool]["absolute"]["C1"][view]["mean"]
        return [cells[k]["value"] for k in ("best8", "pair_macro", "auroc")]
    if model == "LM3":
        file = LM / ("LM3_MATH_NATIVE_BASELINES.csv" if method == "Full-LME" else "LM3_MATH_C0_C1_ABSOLUTE.csv")
        matches = [r for r in old_csv(file) if r["seed"] == "mean" and
                   (r.get("method") == "F" if method == "Full-LME" else (r.get("arm"), r.get("view")) == ("C1", view))]
        keys = ("Best@≤8", "strict Pair-Macro", "AUROC")
    else:
        matches = [r for r in old_csv(SM / "ABSOLUTE_METRICS.csv") if r["seed"] == "mean" and
                   r["pool"] == NAMES[ds] and r["method"] == ("F" if method == "Full-LME" else "C1/" + view)]
        keys = ("Best@≤8" if ds == "math" else "Best@8", "pair_macro", "auroc")
    return [float(next(r["percent_point"] for r in matches if r["metric"] == k)) for k in keys]


def collect():
    gate = read(ROOT / "PREFLIGHT.json")
    rows, means = [], []
    for m in MODELS:
        for ds in POOLS:
            spec = gate["specs"][m + "/" + ds + "_test"]
            p = Pool(spec)
            p.binding_sha = spec["binding_sha"]
            if m == "QM7" and ds == "math":
                p.math_full = math_full(p)
            for method in METHODS + (() if m == "LM3" else ("SWIFT-L21",)):
                three = []
                for s in SEEDS:
                    if method == "SWIFT-L21":
                        scale = "7b" if m == "QM7" else "1p5b"
                        path = LEGACY / "scores" / scale / ds / f"{ds}_test__swift_l21__seed_{s}.jsonl"
                        x, side, _ = p.raw(path, "swift_l21", s, ds)
                        inputs[str(path)] = side["score_file_sha256"]
                        inputs[str(path)+".manifest.json"] = sha(str(path)+".manifest.json")
                        cm = record(Path(side["cache_data_path"]).parent / "cache_manifest.json")
                        check(cm["kind"] == "layer21" and side["candidate_meta_sha256"] == spec["meta_sha"], "legacy L21 layer/IDs")
                    else:
                        x = receipt_method(m, ds, p, method, s)
                    vals = p.measure(x)
                    row = dict(model=m, pool=NAMES[ds], method=method, seed=s, **{k: vals[k] for k in METRICS})
                    rows.append(row)
                    three.append([vals[k] for k in METRICS])
                mean = np.mean(three, axis=0)
                if method == "SWIFT-L21":
                    table = old_csv(LEGACY / "analysis" / ("eval_" + scale) / "summary_metrics.csv")
                    cell = next(r for r in table if r["dataset"] == ds and r["method"] == "swift_l21")
                    certified = [100 * float(cell[k]) for k in ("best_at_8_mean", "pair_macro_mean", "auroc_candidate_mean")]
                else:
                    certified = official(m, ds, method)
                check(np.allclose(mean, certified, rtol=0, atol=2e-9), f"old report mismatch {m}/{ds}/{method}: {mean} {certified}")
                means.append(dict(model=m, pool=NAMES[ds], method=method, **dict(zip(METRICS, mean.tolist(), strict=True))))
            print("REFERENCE_CELL_PASS", m, ds, flush=True)
    check(len(rows) == 99 and len(means) == 33, "27 comparator cells plus six old SWIFT layer cells")
    save(ROOT / "REFERENCE_AUDIT.json", {"status":"PASS", "source_sha256":inputs, "seed_rows":rows, "means":means})


if __name__ == "__main__":
    collect()
