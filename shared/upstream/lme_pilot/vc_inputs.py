"""Audit and bind the sealed GSM8K train/dev inputs without loading any target data."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np


ROOT = Path(__file__).resolve().parent
EX = ROOT.parent
PROJECT = EX.parent
T09 = EX / "AIJ-Task09-Three-Seed-Replication"
T22 = EX / "AIJ-Task22-Pooling-Benchmark"
T24 = EX / "AIJ-Task24-Independent-Pooling-Pilot"
T25 = EX / "AIJ-Task25-Independent-Pooling-Three-Seed"
S1 = EX / "AIJ-Task44S1-QwenMath7B-LowBudget"
T45 = EX / "AIJ-Task45-Equal-Budget-Views"
T46 = EX / "AIJ-Task46-Phase25-Alignment"
T47 = EX / "AIJ-Task47-Discriminative-Subspace"
T57 = EX / "AIJ-Task57-Frozen-Test-OOD"
MODEL = Path("/root/autodl-tmp/model/Qwen2.5-Math-7B")
REVISION = "b101308fe89651ea5ce025f25317fea6fc07e96e"
SEEDS = (42, 123, 456)
VIEWS = ("BinHead25", "BinTail25")
NATIVE = ("First", "PhaseLast")
BRIDGE_TAGS = ("F", "L")
COUNTS = {"train": (1701, 26967, 78404), "val": (189, 2988, 8773)}
WIDTH = 3584


def check(test, message):
    if not test:
        raise ValueError(message)


def now():
    return datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data, mode="x"):
    with Path(path).open(mode, encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def save_arrays(path, **data):
    with Path(path).open("xb") as handle:
        np.savez_compressed(handle, **data)


def load_code(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def manifest(path):
    return {name: digest for digest, name in
            (line.split(maxsplit=1) for line in path.read_text().splitlines() if line.strip())}


class Evidence:
    def __init__(self):
        self.files = {}

    def pin(self, path, digest=None):
        path = Path(path)
        key = str(path)
        if key not in self.files:
            before = path.stat()
            actual = sha(path)
            after = path.stat()
            check((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                  f"Input changed while hashing: {path}")
            self.files[key] = {"sha256": actual, "bytes": after.st_size, "mtime_ns": after.st_mtime_ns}
        if digest is not None:
            check(self.files[key]["sha256"] == digest, f"SHA-256 differs: {path}")
        return path

    def pin_record(self, record):
        path = self.pin(record["path"], record["sha256"])
        actual = self.files[str(path)]
        for field in ("bytes", "mtime_ns"):
            if field in record:
                check(actual[field] == record[field], f"{field} differs: {path}")
        return path

    def from_manifest(self, directory, name, index):
        return self.pin(directory / name, index[name])


def inspect_model(evidence, task57, raw_config):
    record = task57["models"]["QM"]["backbone"]
    check((record["repo"], record["revision"], record["width"], record["layers"]) ==
          ("Qwen/Qwen2.5-Math-7B", REVISION, WIDTH, 28), "Task57 model identity")
    alias = Path(raw_config["model"]["path"])
    check(alias.resolve(strict=True) == MODEL.resolve(strict=True) == Path(record["path"]).resolve(strict=True),
          "Task24 and Task57 model paths resolve to different assets")
    check((raw_config["block"], raw_config["hook_index"], raw_config["forward_dtype"],
           raw_config["output_dtype"], raw_config["test_accessed"]) ==
          (28, 27, "bfloat16", "float16", False), "Task24 state extraction configuration")
    weights = raw_config["weights"]
    check(len(weights) == 4 and set(weights) == {f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)},
          "Unexpected weight shard set")
    for name, item in record["files"].items():
        check(Path(item["path"]).resolve(strict=True) == (MODEL / name).resolve(strict=True),
              f"Task57 model file path: {name}")
        evidence.pin_record(item)
        if name in weights:
            check(weights[name] == [item["bytes"], item["mtime_ns"]], f"Task24 shard binding: {name}")
    check(set(weights) <= set(record["files"]), "Missing pinned weight shard")
    check(record["files"]["config.json"]["sha256"] == raw_config["model"]["config_sha256"],
          "Task24/57 model config hash")
    for token_file in raw_config["model"]["tokenizer_files"]:
        name = Path(token_file["path"]).name
        check(token_file["sha256"] == record["files"][name]["sha256"], f"Tokenizer binding: {name}")
    return {"repo": record["repo"], "revision": REVISION, "block": 28, "hook_index": 27,
            "forward_dtype": "bfloat16", "cache_dtype": "float16", "readout_dtype": "float32",
            "original_revision_note": raw_config["model"]["phaseb_source"]["revision"],
            "path": str(MODEL), "legacy_path": str(alias),
            "weights_sha256": {key: record["files"][key]["sha256"] for key in weights}}


def verify_pairs(b, archive, source):
    train_q = b["train_problem_id"]
    train_y = b["train_label"]
    train_qs, train_qid = np.unique(train_q, return_inverse=True)
    check(len(train_qs) == COUNTS["train"][0] and archive["train"]["capped_problem_count"] == 0,
          "Unexpected training question or cap population")
    tn = np.bincount(train_qid)
    tp = np.bincount(train_qid, weights=train_y).astype(np.int64)
    by_q = dict(zip(train_qs.tolist(), (tp * (tn - tp)).tolist(), strict=True))
    check(by_q == archive["train"]["problem_pair_counts"], "Train pairs per question")
    digests = []
    for epoch in range(1, 6):
        order = b[f"order_{epoch}"]
        check(order.shape == (COUNTS["train"][2], 2) and order.dtype == np.int64, "Train pair shape")
        p, n = order.T
        check(np.all((order >= 0) & (order < len(train_y))) and np.all(train_q[p] == train_q[n]) and
              np.all(train_y[p] == 1) and np.all(train_y[n] == 0) and
              len(np.unique(p * len(train_y) + n)) == len(order), f"Invalid training pair stream {epoch}")
        digests.append(array_sha(order))
    check(digests == archive["epoch_order_sha256"] == source["original_pair_identity"], "Historical pair order")

    y, q, qid, plan = b["labels"], b["questions"], b["problem_id"], b["plan"]
    check(plan.shape == (189, 50, 8) and np.all(qid[plan] == q[:, None, None]) and
          np.all(np.diff(np.sort(plan, axis=-1), axis=-1) > 0), "R9 population or membership")
    pairs = b["val_pairs"]
    p, n, vq = pairs.T
    check(pairs.shape == (COUNTS["val"][2], 3) and np.all((pairs[:, :2] >= 0) & (pairs[:, :2] < len(y))) and
          np.all(y[p] == 1) and np.all(y[n] == 0) and np.all(qid[p] == q[vq]) and np.all(qid[n] == q[vq]) and
          len(np.unique(p * len(y) + n)) == len(pairs), "Development pair identities")
    check([[int(i), int(j), str(k)] for i, j, k in zip(p, n, q[vq], strict=True)] ==
          archive["validation_identities"], "Task09 development pair order")
    check(np.bincount(vq, minlength=len(q)).tolist() ==
          [archive["validation"]["problem_pair_counts"][item] for item in q], "Dev pairs per question")
    return digests


def task57_mask_function(path):
    # Execute only the sealed pure mask calculation, without loading Task57's scorer or pools.
    tree = ast.parse(path.read_bytes())
    definition = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "mask_indices")
    scope = {"np": np, "require": check}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), scope)
    return scope["mask_indices"]


def inspect_split(evidence, staging, split, b, source, raw_record, mask_path, task45_masks, task57_mask):
    count_questions, count_candidates, _ = COUNTS[split]
    cache = source["cache"][split]
    batch_dir = T24 / "raw_cache" / f"gsm8k_{split}"
    mmap = evidence.pin_record(cache)
    check(mmap == batch_dir / "hidden.f16.mmap", f"Unexpected mmap path: {split}")
    check(cache["shape"] == raw_record["shape"] and cache["sha256"] == raw_record["sha256"]
          and cache["bytes"] == raw_record["bytes"] and raw_record["dtype"] == "float16", f"Task24/S1 cache {split}")
    offsets_file = evidence.pin(batch_dir / "offsets.npy", raw_record["offsets_sha256"])
    meta = evidence.pin(batch_dir / "candidate_meta.jsonl", raw_record["candidate_meta_sha256"])
    check((cache["offsets"], cache["metadata"]) == (str(offsets_file), str(meta)) and
          cache["offsets_sha256"] == raw_record["offsets_sha256"] and
          cache["metadata_sha256"] == raw_record["candidate_meta_sha256"], f"Cache sidecars: {split}")
    canonical = PROJECT.parent / "SGLDSV_REDO" / "data_canonical" / f"gsm8k_{split}.jsonl"
    check(str(canonical) == cache["canonical"], f"Unexpected canonical source: {split}")
    evidence.pin(canonical, cache["canonical_sha256"])

    offsets = np.load(offsets_file, allow_pickle=False)
    lengths = b[f"{split}_lengths_math"]
    q, ci, label = (b[f"{split}_{field}"] for field in ("problem_id", "candidate_index", "label"))
    check(offsets[0] == 0 and len(offsets) == count_candidates + 1 and np.array_equal(np.diff(offsets), lengths)
          and np.all(lengths > 0) and int(offsets[-1]) == cache["shape"][0] and cache["shape"][1] == WIDTH and
          len(np.unique(q)) == count_questions and len(set(zip(q.tolist(), ci.tolist()))) == count_candidates
          and np.all((label == 0) | (label == 1)), f"Candidate lengths, IDs or labels: {split}")
    identity = hashlib.sha256()
    with meta.open(encoding="utf-8") as handle:
        for i, (line, question, candidate, y, length) in enumerate(zip(handle, q, ci, label, lengths, strict=True)):
            data = json.loads(line)
            want = (i, "gsm8k", split, str(question), int(candidate), int(y), int(length))
            seen = tuple(data[key] for key in ("row", "dataset", "split", "problem_id", "candidate_index",
                                               "label", "response_tokens"))
            check((seen[0], seen[1], seen[2], str(seen[3]), int(seen[4]), int(seen[5]), int(seen[6])) == want,
                  f"Cache and binding candidate differ: {split} row {i}")
            identity.update((json.dumps(want, ensure_ascii=False, separators=(",", ":")) + "\n").encode())

    old = arrays(mask_path)
    k = (lengths + 3) // 4
    selected_off = np.r_[np.int64(0), np.cumsum(k, dtype=np.int64)]
    check(np.array_equal(selected_off, old["offs"]), f"Mask lengths: {split}")
    intersection = 0
    per_length = {}
    for length in np.unique(np.r_[lengths, np.arange(1, 17)]):
        length = int(length)
        hist = task45_masks.positions(length, bytes(32))
        n_read = (length + 3) // 4
        edge = np.arange(n_read + 1, dtype=np.int64) * length // n_read
        a, z = edge[:-1], edge[1:] - 1
        for name, historical, actual in zip(VIEWS, NATIVE, (a, z), strict=True):
            check(np.array_equal(hist[historical], actual)
                  and np.array_equal(task57_mask(length, name), actual)
                  and len(actual) == n_read and actual[0] >= 0 and actual[-1] < length
                  and np.all(np.diff(actual) > 0), f"Mask rule mismatch: {name}, T={length}")
        per_length[length] = (a, z, int(np.intersect1d(a, z, assume_unique=True).size))
    overlap_candidates = 0
    for i, length in enumerate(lengths):
        part = slice(selected_off[i], selected_off[i + 1])
        head, tail, shared = per_length[int(length)]
        check(np.array_equal(head, old["First"][part]) and np.array_equal(tail, old["PhaseLast"][part]),
              f"Task45 mask mismatch for {split} row {i}")
        intersection += shared
        overlap_candidates += int(shared > 0)
    out = staging / f"positions_{split}.npz"
    save_arrays(out, offsets=selected_off, BinHead25=old["First"], BinTail25=old["PhaseLast"])
    states = int(selected_off[-1])
    print("INPUT_SPLIT_VERIFIED", split, count_candidates, states, flush=True)
    return {"candidates": count_candidates, "questions": count_questions, "full_states": int(offsets[-1]),
            "states_per_view": states, "actual_read_ratio": states / int(offsets[-1]),
            "mean_states_per_view": states / count_candidates, "max_states_per_view": int(k.max()),
            "min_response_length": int(lengths.min()), "same_position_count": intersection,
            "candidates_with_overlap": overlap_candidates, "candidate_binding_sha256": identity.hexdigest(),
            "positions_sha256": {view: array_sha(old[key]) for view, key in zip(VIEWS, NATIVE, strict=True)},
            "mmap": cache}


def inspect_native(evidence, staging, task45, task45_index, task46, task57, source, population):
    scores = {}
    refs = {}
    for seed in SEEDS:
        sid = str(seed)
        rel = f"portable/gsm8k/scores_{seed}.npz"
        published = arrays(evidence.from_manifest(T45, rel, task45_index))
        independent = {task: arrays(evidence.pin(task / "reference45" / f"scores_{seed}.npz"))
                       for task in (T46, T47)}
        original = source["reference"][sid]
        check(original == task45["original"]["gsm8k"][sid], f"Task45 Full epoch0 reference differs: {seed}")
        init = evidence.pin(original["initial"], original["initial_sha256"])
        check(init.is_relative_to(T24 if seed == 42 else T25), f"Unexpected epoch0 source for {seed}")
        refs[sid] = {"initial": str(init), "initial_sha256": original["initial_sha256"],
                     "initial_tensors": original["initial_tensors"], "views": {}}
        for name, key, tag in zip(VIEWS, NATIVE, BRIDGE_TAGS, strict=True):
            cell = task45["runs"][f"gsm8k/{key}/{sid}"]
            seal = f"heads/gsm8k/seed_{seed}/{key}/sealed_run.json"
            receipt = read_json(evidence.from_manifest(T45, seal, task45_index))
            check(receipt == cell and cell["seed"] == seed and cell["arm"] == key and cell["params"] == 469461 and
                  cell["initial_tensors"] == original["initial_tensors"] and
                  cell["initial_head_sha256"] == original["initial_head_sha256"], f"Task45 native ID: {seed} {name}")
            epoch = cell["selected_epoch"]
            winner = max(cell["trace"][1:], key=lambda row: row["pair_macro"])
            check(epoch == winner["epoch"] >= 1, f"Task45 selection trace: {seed} {name}")
            checkpoint = evidence.pin(T45 / cell["checkpoint"], cell["checkpoint_sha256"])
            epoch_zero = evidence.pin(T45 / cell["trace"][0]["checkpoint"], cell["trace"][0]["checkpoint_sha256"])
            dev = evidence.pin(T45 / cell["selected_score"], cell["selected_score_sha256"])
            bridge = task46["source_checkpoints"][f"{sid}/{tag}"]
            reference = task57["bridges"]["QM"]
            check(Path(bridge["checkpoint"]) == checkpoint == Path(reference["heads"][f"{tag}/{sid}"]["path"])
                  and cell["checkpoint_sha256"] == bridge["sha256"] == reference["heads"][f"{tag}/{sid}"]["sha256"]
                  and bridge["epoch"] == epoch, f"Task45/46/57 checkpoint identity: {seed} {name}")
            source_dev = reference["dev"][f"{tag}/{sid}"]
            check(Path(source_dev["path"]) == T47 / "engine" / "scores" / f"dev_{tag}_{seed}.npz",
                  "Unexpected Task47 development score path")
            task47 = arrays(evidence.pin_record(source_dev))
            native = arrays(dev)["score"]
            diagonal = f"{key}__{key}"
            check(native.shape == (COUNTS["val"][1],) and native.dtype == np.float32 and np.isfinite(native).all()
                  and np.array_equal(native, published[diagonal])
                  and all(np.array_equal(native, clone[diagonal]) for clone in independent.values())
                  and all(np.array_equal(task47[field], population[field]) for field in ("qid", "ci", "questions")),
                  f"Native score provenance: {seed} {name}")
            err = float(np.max(np.abs(native.astype(np.float64) - task47["Native"])))
            check(err <= 1e-5, f"Task47 development replay differs: {seed} {name}: {err:g}")
            scores[f"{seed}_{name}"] = native
            refs[sid]["views"][name] = {"epoch": epoch, "checkpoint": str(checkpoint),
                                       "checkpoint_sha256": cell["checkpoint_sha256"],
                                       "epoch_zero": str(epoch_zero), "score_file": str(dev),
                                       "score_sha256": cell["selected_score_sha256"],
                                       "task47_native_max_abs": err,
                                       "archived_metrics": {metric: winner[metric] for metric in
                                                            ("pair_macro", "best8", "auroc")}}
            print("NATIVE_ASSET_VERIFIED", seed, name, "epoch", epoch, flush=True)
    save_arrays(staging / "native_scores.npz", **scores)
    return refs


def verify_local_inputs():
    folder = ROOT / "inputs"
    receipt = read_json(folder / "receipt.json")
    for name, digest in receipt["local_files"].items():
        check(sha(folder / name) == digest, f"Pilot input snapshot differs: {name}")
    return receipt


def main():
    if (ROOT / "inputs").exists():
        verify_local_inputs()
        print("INPUTS_ALREADY_VERIFIED", flush=True)
        return

    started = now()
    evidence = Evidence()
    a24 = T24 / "training_configuration.json"
    t25 = read_json(evidence.pin(T25 / "frozen_configuration.json"))
    t24 = read_json(evidence.pin(a24, t25["source_archives"]["task24_configuration_sha256"]))
    check(t24["sources"] == t25["resources"], "Task24/25 scopes disagree")
    check(sha(T24 / "train.py") == sha(T25 / "task24_train.py") == t24["script_hashes"]["train.py"],
          "Task24/25 historical trainer identity")
    evidence.pin(T24 / "train.py", t24["script_hashes"]["train.py"])
    evidence.pin(T22 / "pooling.py", t24["sources"]["Task22_original_pooling_sha256"])
    recipe = t24["recipe"]
    check(recipe == t25["training_recipe"] and
          (recipe["batch_pairs"], recipe["epoch_max"], recipe["grad_clip"], recipe["loss"], recipe["lr"],
           recipe["optimizer"], recipe["patience"], recipe["weight_decay"]) ==
          (32, 5, 1.0, "pair_softplus", .001, "AdamW", 2, .0001), "Historical training recipe")
    raw_manifest = read_json(evidence.pin(T24 / "raw_cache" / "manifest.json", t24["sources"]["raw_manifest_sha256"]))
    raw_config_file = T24 / "raw_cache" / "frozen_configuration.json"
    raw_config = read_json(evidence.pin(raw_config_file, raw_manifest["configuration_sha256"]))
    evidence.pin(raw_config_file, t24["sources"]["raw_config_sha256"])
    evidence.pin(T24 / "raw_cache.py", raw_config["raw_code_sha256"])
    evidence.pin(T24 / "preflight_manifest.json", raw_config["preflight_sha256"])
    check(raw_manifest["status"] == "PASS" and not raw_manifest["test_accessed"], "Task24 raw-cache receipt")

    task57_lock_path = T57 / "TASK57_PROTOCOL_LOCK.json"
    task57_digest = evidence.pin(T57 / "TASK57_PROTOCOL_SHA256.txt").read_text().split()[0]
    task57 = read_json(evidence.pin(task57_lock_path, task57_digest))
    check(task57["status"] == "TASK57_FROZEN_BEFORE_TARGET_SCORING", "Task57 frozen protocol")
    task57_mask = task57_mask_function(evidence.pin_record(task57["code"]["common57.py"]))
    model = inspect_model(evidence, task57, raw_config)
    print("MODEL_SHARDS_VERIFIED", model["revision"], flush=True)

    source_record = read_json(evidence.pin(S1 / "S1_SOURCE_MANIFEST.json"))
    source = source_record["cells"]["gsm8k"]
    evidence.pin(raw_config_file, source_record["legacy_model_archive"]["archive_sha256"])
    historical = t24["sources"]["groups"]["gsm8k"]
    r9_file = PROJECT / "manifests" / "r9_e8_validation_subsets_seed2024.json"
    evidence.pin(r9_file, source["r9_sha256"])
    evidence.pin(r9_file, historical["r9_sha256"])
    pair_archive = read_json(evidence.pin(T09 / "gsm8k_seed42_pairs.json", historical["pair_archive_sha256"]))
    binding = evidence.pin(S1 / "bindings" / "gsm8k.npz", source["binding_sha256"])
    b = arrays(binding)
    pair_digests = verify_pairs(b, pair_archive, source)
    check(pair_digests == historical["pair_order_sha256"], "Task24 pair order")
    print("TRAIN_ORDER_AND_DEV_PAIRS_VERIFIED", flush=True)

    t45_index = manifest(evidence.pin(T45 / "TASK45_MANIFEST.sha256"))
    task45 = read_json(evidence.from_manifest(T45, "TASK45_CHECKPOINTS.json", t45_index))
    t45_mask_path = evidence.from_manifest(T45, "masks45.py", t45_index)
    task45_masks = load_code("historical_masks45", t45_mask_path)
    prelock = evidence.from_manifest(T45, "PREREGISTRATION.txt", t45_index)
    check(task45["prelock"] == sha(prelock), "Task45 freeze digest")
    t46_index = manifest(evidence.pin(T46 / "TASK46_PACKAGE.sha256"))
    task46 = read_json(evidence.from_manifest(T46, "features/EXTRACTION.json", t46_index))
    population = arrays(evidence.from_manifest(T45, "portable/gsm8k/population.npz", t45_index))
    question_index = {item: i for i, item in enumerate(b["questions"])}
    same = {"questions": b["questions"], "qid": np.array([question_index[q] for q in b["problem_id"]]),
            "ci": b["candidate_index"], "y": b["labels"], "plan": b["plan"], "length": b["val_lengths_math"]}
    check(all(np.array_equal(population[key], val) for key, val in same.items()),
          "Task45 and S1 developer population")
    for task in (T46, T47):
        reference = arrays(evidence.pin(task / "reference45" / "population.npz"))
        check(set(reference) == set(population) and
              all(np.array_equal(reference[key], val) for key, val in population.items()), f"Population differs: {task}")

    with tempfile.TemporaryDirectory(prefix=".inputs-", dir=ROOT) as temporary:
        staging = Path(temporary)
        splits = {}
        for split in ("train", "val"):
            name = f"masks/gsm8k_{split}.npz"
            mask = evidence.from_manifest(T45, name, t45_index)
            splits[split] = inspect_split(evidence, staging, split, b, source,
                                          raw_manifest["groups"][f"gsm8k_{split}"], mask, task45_masks, task57_mask)
        check(np.array_equal(population["off"], np.r_[0, np.cumsum(b["val_lengths_math"])]), "Dev offsets")
        native = inspect_native(evidence, staging, task45, t45_index, task46, task57, source, population)
        shutil.copyfile(binding, staging / "binding.npz")
        receipt = {"status": "INPUTS_VERIFIED", "started": started, "verified": now(), "model": model,
                   "splits": splits, "native": native, "pair_order_sha256": pair_digests,
                   "r9_sha256": historical["r9_sha256"], "historical_recipe": recipe,
                   "dev_pairs": COUNTS["val"][2], "historical_files": evidence.files,
                   "local_files": {path.name: sha(path) for path in staging.iterdir()}}
        write_json(staging / "receipt.json", receipt)
        os.rename(staging, ROOT / "inputs")
    print("INPUTS_VERIFIED", sha(ROOT / "inputs" / "receipt.json"), flush=True)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
