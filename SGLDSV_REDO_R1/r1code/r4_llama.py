from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

V2_ROOT = Path("/root/autodl-tmp/SGLDSV_REDO")
R1_ROOT = Path("/root/autodl-tmp/SGLDSV_REDO_R1")
sys.path.insert(0, str(V2_ROOT))

from vfrm.heads import create_head, has_trainable_lambda, trainable_parameter_count
from vfrm.evaluate import compute_metrics
from vfrm.sc_grouping import answer_group_key

PROTOCOL_SHA = "29a1131a746c5f969469021bf970a8dfd02d651bc4435d0e4b4da6d6082c673b"
SUBSETS_SHA = "be1240890b16be0be7d7ef64d6bb7036e54d5fa5a22e0e34aaa030daf17a62b8"
CR = "CR-42"
METHODS = ("orm", "ldsv", "delta_gated_ldsv", "sg_ldsv")
SEEDS = (42, 123, 456)
FAMILIES = ("gsm8k", "math")
TEST_DATASETS = ("gsm8k", "math", "svamp")
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
PAIR_BATCH_SIZE = 32
MAX_EPOCHS = 5
PATIENCE = 2
GRADIENT_CLIP = 1.0
PAIR_CAP = 256
BESTN_VALUES = (2, 4, 8)
FUSION_ALPHA = 0.5
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 2025
RIDGE = 0.01
LN_EPS = 1e-5
EXPECTED_COUNTS = {
    ("gsm8k", "train"): 26967, ("gsm8k", "val"): 2988, ("gsm8k", "test"): 17925,
    ("math", "train"): 18133, ("math", "val"): 2046, ("math", "test"): 4174,
    ("svamp", "test"): 13941,
}
EXPECTED_PROBLEMS = {"gsm8k": 1142, "math": 340, "svamp": 883}
MODELS = {
    "llama32_3b": {"label": "Llama-3.2-3B", "hidden_size": 3072, "block": 21, "qwen_scale": "1p5b"},
    "llama31_8b": {"label": "Llama-3.1-8B", "hidden_size": 4096, "block": 24, "qwen_scale": "7b"},
}
METRIC_FIELDS = (
    "best_at_2", "best_at_4", "best_at_8", "best_at_full",
    "pair_micro", "pair_macro", "length_corr_signed", "length_corr_abs",
    "length_matched_pair_accuracy_macro", "length_matched_coverage", "auroc_candidate",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temp.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def atomic_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def atomic_torch(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(value, temp)
    os.replace(temp, path)


def problem_key(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def metadata_snapshot(root: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    count = 0
    for path in sorted(root.rglob("*"), key=lambda p: str(p)):
        if not path.is_file() and not path.is_symlink():
            continue
        st = path.lstat()
        rel = str(path.relative_to(root))
        digest.update(f"{rel}\0{st.st_mode}\0{st.st_size}\0{st.st_mtime_ns}\0{st.st_ino}\n".encode("utf-8", "surrogateescape"))
        count += 1
    return {"file_count": count, "metadata_sha256": digest.hexdigest()}


class Cache:
    def __init__(self, group_dir: Path):
        self.group_dir = group_dir
        manifest_path = group_dir / "cache_manifest.json"
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("status") != "PASS" or self.manifest.get("kind") != "response_hidden":
            raise RuntimeError(f"invalid R1 response-hidden cache: {group_dir}")
        if self.manifest.get("dtype") != "float16":
            raise RuntimeError(f"cache dtype != float16: {group_dir}")
        self.hidden_size = int(self.manifest["hidden_size"])
        self.candidate_count = int(self.manifest["candidate_count"])
        self.total_tokens = int(self.manifest["total_response_tokens"])
        if self.manifest.get("shape") != [self.total_tokens, self.hidden_size]:
            raise RuntimeError(f"cache shape mismatch: {group_dir}")
        self.offsets = np.load(group_dir / "offsets.npy", allow_pickle=False, mmap_mode="r")
        self.metadata = [json.loads(line) for line in (group_dir / "candidate_meta.jsonl").read_text(encoding="utf-8").splitlines() if line]
        if len(self.metadata) != self.candidate_count or self.offsets.shape != (self.candidate_count + 1,):
            raise RuntimeError(f"cache metadata/offset mismatch: {group_dir}")
        if int(self.offsets[-1]) != self.total_tokens:
            raise RuntimeError(f"cache token total mismatch: {group_dir}")
        self.hidden = np.memmap(
            group_dir / "hidden.f16.mmap", dtype=np.dtype("<f2"), mode="r",
            shape=(self.total_tokens, self.hidden_size),
        )
        self.lengths = np.diff(self.offsets).astype(np.int64)
        if bool(np.any(self.lengths <= 0)):
            raise RuntimeError(f"cache has empty response: {group_dir}")

    def sequence(self, row: int) -> np.ndarray:
        start, end = int(self.offsets[row]), int(self.offsets[row + 1])
        return np.asarray(self.hidden[start:end])

    def endpoint_rows(self, rows: Sequence[int]) -> np.ndarray:
        selected = np.asarray(rows, dtype=np.int64)
        tokens = np.asarray(self.offsets[selected + 1] - 1, dtype=np.int64)
        return np.asarray(self.hidden[tokens], dtype=np.float32)


def cache_path(namespace: str, dataset: str, split: str) -> Path:
    return R1_ROOT / "caches" / namespace / f"{dataset}_{split}"


def read_canonical(dataset: str, split: str) -> list[dict[str, Any]]:
    path = V2_ROOT / "data_canonical" / f"{dataset}_{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line]


def validate_identity(cache: Cache, dataset: str, split: str, canonical_rows: list[dict[str, Any]] | None = None) -> None:
    rows = canonical_rows if canonical_rows is not None else read_canonical(dataset, split)
    if len(rows) != len(cache.metadata):
        raise RuntimeError(f"canonical/cache count mismatch {dataset}/{split}")
    for i, (meta, can) in enumerate(zip(cache.metadata, rows)):
        observed = (meta.get("dataset"), meta.get("split"), problem_key(meta.get("problem_id")), int(meta.get("candidate_index")), int(meta.get("label")))
        expected = (can.get("dataset"), can.get("split"), problem_key(can.get("problem_id")), int(can.get("candidate_index")), int(can.get("label")))
        if observed != expected:
            raise RuntimeError(f"canonical/cache identity mismatch {dataset}/{split} row={i}")


def build_pairs(metadata: Sequence[dict[str, Any]], seed: int) -> tuple[list[tuple[int, int, str]], dict[str, Any]]:
    grouped: dict[str, dict[int, list[int]]] = defaultdict(lambda: {0: [], 1: []})
    for row, item in enumerate(metadata):
        label = int(item["label"])
        if label not in (0, 1):
            raise RuntimeError(f"invalid label row={row}")
        grouped[problem_key(item["problem_id"])][label].append(row)
    pairs: list[tuple[int, int, str]] = []
    mixed = all_correct = all_wrong = capped = uncapped = 0
    counts: dict[str, int] = {}
    for key in sorted(grouped):
        pos, neg = grouped[key][1], grouped[key][0]
        if not pos:
            all_wrong += 1
            continue
        if not neg:
            all_correct += 1
            continue
        mixed += 1
        cart = [(p, n) for p in pos for n in neg]
        uncapped += len(cart)
        if len(cart) > PAIR_CAP:
            digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
            local_seed = int.from_bytes(digest[:8], "big")
            selected = sorted(random.Random(local_seed).sample(range(len(cart)), PAIR_CAP))
            cart = [cart[i] for i in selected]
            capped += 1
        counts[key] = len(cart)
        pairs.extend((p, n, key) for p, n in cart)
    if not pairs:
        raise RuntimeError("pair dataset empty")
    return pairs, {
        "seed": seed, "cap_per_problem": PAIR_CAP, "problem_count": len(grouped),
        "mixed_problem_count": mixed, "all_correct_problem_count": all_correct,
        "all_wrong_problem_count": all_wrong, "capped_problem_count": capped,
        "uncapped_pair_count": uncapped, "final_pair_count": len(pairs),
        "problem_pair_counts": counts,
    }


def collate(cache: Cache, rows: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = [int(cache.lengths[row]) for row in rows]
    max_len = max(lengths)
    H = torch.zeros((len(rows), max_len, cache.hidden_size), dtype=torch.float32)
    mask = torch.zeros((len(rows), max_len), dtype=torch.bool)
    for i, (row, length) in enumerate(zip(rows, lengths)):
        value = np.array(cache.sequence(row), dtype=np.float32, copy=True)
        H[i, :length] = torch.from_numpy(value)
        mask[i, :length] = True
    return H, mask


def pair_metrics_selection(scores: np.ndarray, pairs: Sequence[tuple[int, int, str]]) -> tuple[float, float]:
    by_problem: dict[str, list[float]] = defaultdict(list)
    for p, n, key in pairs:
        by_problem[key].append(float(scores[p] > scores[n]))
    macro = float(np.mean([np.mean(v) for v in by_problem.values()]))
    micro = float(np.mean([x for v in by_problem.values() for x in v]))
    return macro, micro


def checkpoint_payload(*, head: torch.nn.Module, optimizer: torch.optim.Optimizer, namespace: str,
                       model_label: str, hidden_size: int, family: str, method: str, seed: int,
                       epoch: int, history: list[dict[str, Any]], best_epoch: int,
                       best_macro: float, best_micro: float, stale: int) -> dict[str, Any]:
    return {
        "schema_version": "SGLDSV_R4_LLAMA_TRAIN_CHECKPOINT_CR42_V1",
        "stage": "R-4", "ruling": CR, "namespace": namespace, "backbone": model_label,
        "hidden_size": hidden_size, "family": family, "method": method, "seed": seed,
        "epoch": epoch, "head_state_dict": head.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(), "history": history,
        "best_epoch": best_epoch, "best_val_pair_macro": best_macro,
        "best_val_pair_micro": best_micro, "stale_epochs": stale,
        "protocol_sha256": PROTOCOL_SHA, "selection_metric": "val_pair_macro",
        "tie_break": "earliest_epoch",
    }


def run_paths(namespace: str, family: str, method: str, seed: int) -> dict[str, Path]:
    root = R1_ROOT / "checkpoints" / "r4_llama" / namespace / family / method / f"seed_{seed}"
    return {
        "root": root, "best": root / "best.pt", "last": root / "last.pt",
        "result": root / "run_result.json",
        "log": R1_ROOT / "logs" / "r4_train" / namespace / f"{family}_{method}_seed_{seed}.jsonl",
    }


def write_history(path: Path, history: Sequence[dict[str, Any]]) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in history)
    atomic_text(path, text)


def score_heads(cache: Cache, heads: dict[str, torch.nn.Module], device: torch.device,
                batch_size: int = 48, capture_gates: bool = False) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    scores = {name: np.empty(len(cache.metadata), dtype=np.float64) for name in heads}
    gates: dict[str, list[np.ndarray]] = defaultdict(list)
    for head in heads.values():
        head.eval()
    with torch.inference_mode():
        for start in range(0, len(cache.metadata), batch_size):
            end = min(len(cache.metadata), start + batch_size)
            H, mask = collate(cache, list(range(start, end)))
            H = H.to(device=device, dtype=torch.float32, non_blocking=True)
            mask = mask.to(device=device, non_blocking=True)
            for name, head in heads.items():
                output = head(H, mask)
                values = output["score"].detach().cpu().to(torch.float64).numpy()
                if not np.isfinite(values).all():
                    raise FloatingPointError(f"nonfinite score for {name}")
                scores[name][start:end] = values
                if capture_gates and "gate_values" in output:
                    valid = output["transition_mask"].bool()
                    gates[name].append(output["gate_values"][valid].detach().cpu().float().numpy())
    gate_summary: dict[str, dict[str, float]] = {}
    for name, chunks in gates.items():
        x = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
        if x.size:
            gate_summary[name] = {
                "n": int(x.size), "mean": float(x.mean()), "std": float(x.std(ddof=0)),
                "p05": float(np.percentile(x, 5)), "p25": float(np.percentile(x, 25)),
                "p50": float(np.percentile(x, 50)), "p75": float(np.percentile(x, 75)),
                "p95": float(np.percentile(x, 95)),
                "saturation_le_0p05": float(np.mean(x <= 0.05)),
                "saturation_ge_0p95": float(np.mean(x >= 0.95)),
            }
    return scores, gate_summary


def finalize_training_result(paths: dict[str, Path], state: dict[str, Any], namespace: str,
                             model_label: str, hidden_size: int, family: str, method: str,
                             seed: int, pair_stats: dict[str, Any], val_pair_stats: dict[str, Any]) -> dict[str, Any]:
    history = state["history"]
    best_epoch = state["best_epoch"]
    best = torch.load(paths["best"], map_location="cpu", weights_only=False)
    if int(best["epoch"]) != best_epoch:
        raise RuntimeError(f"best checkpoint epoch mismatch {namespace}/{family}/{method}/{seed}")
    result = {
        "status": "PASS", "schema_version": "SGLDSV_R4_LLAMA_TRAIN_RESULT_CR42_V1",
        "stage": "R-4", "ruling": CR, "namespace": namespace, "backbone": model_label,
        "hidden_size": hidden_size, "method": method, "dataset_family": family, "seed": seed,
        "trainable_parameters": state["parameter_count"], "train_pairs": pair_stats,
        "validation_pairs": val_pair_stats, "epochs_completed": len(history),
        "best_epoch": best_epoch, "best_val_pair_macro": state["best_macro"],
        "best_val_pair_micro": state["best_micro"], "final_lambda": history[-1].get("lambda"),
        "best_epoch_diagnostics": next((row.get("diagnostics", {}) for row in history if int(row["epoch"]) == best_epoch), {}),
        "wall_seconds": float(sum(float(row["epoch_wall_seconds"]) for row in history)),
        "early_stopped": len(history) < MAX_EPOCHS, "protocol_sha256": PROTOCOL_SHA,
        "selection_split": "validation", "test_accessed_during_training": False,
        "best_checkpoint": str(paths["best"]), "last_checkpoint": str(paths["last"]),
        "log_path": str(paths["log"]), "best_checkpoint_sha256": sha256_file(paths["best"]),
        "last_checkpoint_sha256": sha256_file(paths["last"]), "log_sha256": sha256_file(paths["log"]),
        "nan_count": 0,
    }
    atomic_json(paths["result"], result)
    return result


def train_group(namespace: str, family: str, seed: int) -> list[dict[str, Any]]:
    spec = MODELS[namespace]
    train_cache = Cache(cache_path(namespace, family, "train"))
    val_cache = Cache(cache_path(namespace, family, "val"))
    if train_cache.hidden_size != spec["hidden_size"] or val_cache.hidden_size != spec["hidden_size"]:
        raise RuntimeError("hidden width mismatch")
    train_pairs, train_pair_stats = build_pairs(train_cache.metadata, seed)
    val_pairs, val_pair_stats = build_pairs(val_cache.metadata, seed)
    device = torch.device("cuda:0")
    states: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []
    for method in METHODS:
        paths = run_paths(namespace, family, method, seed)
        if paths["result"].is_file():
            result = json.loads(paths["result"].read_text(encoding="utf-8"))
            if (result.get("status") == "PASS" and result.get("protocol_sha256") == PROTOCOL_SHA
                    and result.get("method") == method and result.get("seed") == seed
                    and paths["best"].is_file() and result.get("best_checkpoint_sha256") == sha256_file(paths["best"])):
                print(f"SKIP completed {namespace}/{family}/{method}/seed={seed}", flush=True)
                results.append(result)
                continue
            raise RuntimeError(f"inconsistent existing R4 result: {paths['result']}")
        seed_everything(seed)
        head = create_head(method, d=spec["hidden_size"]).to(device=device, dtype=torch.float32)
        optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        state = {
            "head": head, "optimizer": optimizer, "history": [], "best_epoch": 0,
            "best_macro": -math.inf, "best_micro": -math.inf, "stale": 0, "next_epoch": 1,
            "parameter_count": trainable_parameter_count(head), "paths": paths,
        }
        if paths["last"].is_file():
            ckpt = torch.load(paths["last"], map_location="cpu", weights_only=False)
            observed = (ckpt.get("namespace"), ckpt.get("family"), ckpt.get("method"), ckpt.get("seed"),
                        ckpt.get("hidden_size"), ckpt.get("protocol_sha256"))
            expected = (namespace, family, method, seed, spec["hidden_size"], PROTOCOL_SHA)
            if observed != expected:
                raise RuntimeError(f"incompatible resume checkpoint: {paths['last']}")
            head.load_state_dict(ckpt["head_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            state.update({
                "history": list(ckpt["history"]), "best_epoch": int(ckpt["best_epoch"]),
                "best_macro": float(ckpt["best_val_pair_macro"]), "best_micro": float(ckpt["best_val_pair_micro"]),
                "stale": int(ckpt["stale_epochs"]), "next_epoch": int(ckpt["epoch"]) + 1,
            })
            if not paths["best"].is_file():
                raise RuntimeError(f"resume missing best checkpoint: {paths['best']}")
            print(f"RESUME {namespace}/{family}/{method}/seed={seed} epoch={state['next_epoch']}", flush=True)
        states[method] = state

    for method, state in list(states.items()):
        if state["stale"] >= PATIENCE or state["next_epoch"] > MAX_EPOCHS:
            results.append(finalize_training_result(
                state["paths"], state, namespace, spec["label"], spec["hidden_size"],
                family, method, seed, train_pair_stats, val_pair_stats,
            ))
            del states[method]

    for epoch in range(1, MAX_EPOCHS + 1):
        active = [m for m, s in states.items() if s["next_epoch"] == epoch and s["stale"] < PATIENCE]
        if not active:
            continue
        shuffled = list(train_pairs)
        random.Random(seed + epoch * 1_000_003).shuffle(shuffled)
        loss_sums = {m: 0.0 for m in active}
        pair_counts = {m: 0 for m in active}
        epoch_start = time.monotonic()
        for m in active:
            states[m]["head"].train()
        for bstart in range(0, len(shuffled), PAIR_BATCH_SIZE):
            batch = shuffled[bstart:bstart + PAIR_BATCH_SIZE]
            rows = [p for p, _n, _k in batch] + [n for _p, n, _k in batch]
            H, mask = collate(train_cache, rows)
            H = H.to(device=device, dtype=torch.float32, non_blocking=True)
            mask = mask.to(device=device, non_blocking=True)
            count = len(batch)
            for method in active:
                state = states[method]
                opt = state["optimizer"]
                opt.zero_grad(set_to_none=True)
                out = state["head"](H, mask)
                values = out["score"]
                loss = F.softplus(-(values[:count] - values[count:])).mean()
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"nonfinite loss {namespace}/{family}/{method}/{seed}/{epoch}")
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(state["head"].parameters(), GRADIENT_CLIP)
                if not bool(torch.isfinite(grad)):
                    raise FloatingPointError("nonfinite grad")
                opt.step()
                loss_sums[method] += float(loss.detach().cpu()) * count
                pair_counts[method] += count
            del H, mask
        val_scores, val_gates = score_heads(
            val_cache, {m: states[m]["head"] for m in active}, device, batch_size=64, capture_gates=True
        )
        epoch_elapsed = time.monotonic() - epoch_start
        for method in active:
            state = states[method]
            macro, micro = pair_metrics_selection(val_scores[method], val_pairs)
            train_loss = loss_sums[method] / pair_counts[method]
            diagnostics = val_gates.get(method, {})
            record = {
                "method": method, "backbone": spec["label"], "dataset_family": family,
                "seed": seed, "epoch": epoch, "train_loss": train_loss,
                "val_pair_macro": macro, "val_pair_micro": micro,
                "lambda": float(state["head"].lambda_local.detach().cpu()) if has_trainable_lambda(state["head"]) else None,
                "lr": LEARNING_RATE, "learning_rate": LEARNING_RATE,
                "epoch_wall_seconds": epoch_elapsed, "diagnostics": diagnostics,
            }
            state["history"].append(record)
            improved = macro > state["best_macro"]
            if improved:
                state["best_epoch"] = epoch
                state["best_macro"] = macro
                state["best_micro"] = micro
                state["stale"] = 0
            else:
                state["stale"] += 1
            payload = checkpoint_payload(
                head=state["head"], optimizer=state["optimizer"], namespace=namespace,
                model_label=spec["label"], hidden_size=spec["hidden_size"], family=family,
                method=method, seed=seed, epoch=epoch, history=state["history"],
                best_epoch=state["best_epoch"], best_macro=state["best_macro"],
                best_micro=state["best_micro"], stale=state["stale"],
            )
            atomic_torch(state["paths"]["last"], payload)
            if improved:
                atomic_torch(state["paths"]["best"], payload)
            write_history(state["paths"]["log"], state["history"])
            state["next_epoch"] = epoch + 1
            print(
                f"EPOCH {namespace}/{family}/{method}/seed={seed} {epoch}/{MAX_EPOCHS} "
                f"loss={train_loss:.8f} val_macro={macro:.8f} val_micro={micro:.8f}",
                flush=True,
            )
        for method in list(active):
            state = states[method]
            if state["stale"] >= PATIENCE or epoch == MAX_EPOCHS:
                if state["stale"] >= PATIENCE:
                    print(f"EARLY_STOP {namespace}/{family}/{method}/seed={seed} stale={state['stale']}", flush=True)
                results.append(finalize_training_result(
                    state["paths"], state, namespace, spec["label"], spec["hidden_size"],
                    family, method, seed, train_pair_stats, val_pair_stats,
                ))
                del states[method]
        torch.cuda.empty_cache()
    if states:
        raise RuntimeError(f"unfinished states: {list(states)}")
    if len(results) != len(METHODS):
        raise RuntimeError(f"group result count mismatch {namespace}/{family}/{seed}: {len(results)}")
    return results


def freeze_selection() -> dict[str, Any]:
    records = []
    for namespace, spec in MODELS.items():
        for family in FAMILIES:
            for method in METHODS:
                for seed in SEEDS:
                    paths = run_paths(namespace, family, method, seed)
                    result = json.loads(paths["result"].read_text(encoding="utf-8"))
                    if result.get("status") != "PASS" or result.get("protocol_sha256") != PROTOCOL_SHA:
                        raise RuntimeError(f"training result not PASS: {paths['result']}")
                    ckpt = torch.load(paths["best"], map_location="cpu", weights_only=False)
                    if (int(ckpt["epoch"]) != int(result["best_epoch"])
                            or float(ckpt["best_val_pair_macro"]) != float(result["best_val_pair_macro"])):
                        raise RuntimeError(f"selection/checkpoint mismatch: {paths['best']}")
                    records.append({
                        "namespace": namespace, "backbone": spec["label"], "family": family,
                        "method": method, "seed": seed, "selection_metric": "val_pair_macro",
                        "best_epoch": int(result["best_epoch"]),
                        "best_val_pair_macro": float(result["best_val_pair_macro"]),
                        "checkpoint": str(paths["best"]), "checkpoint_sha256": sha256_file(paths["best"]),
                    })
    if len(records) != 48:
        raise RuntimeError(f"selection record count {len(records)} != 48")
    manifest = {
        "status": "FROZEN", "schema_version": "SGLDSV_R4_LLAMA_SELECTION_CR42_V1",
        "stage": "R-4", "ruling": CR, "created_utc": utc_now(),
        "methods": list(METHODS), "families": list(FAMILIES), "seeds": list(SEEDS),
        "model_count": 2, "logical_training_runs": 48,
        "checkpoint_metric": "val_pair_macro", "checkpoint_tie_break": "earliest_epoch",
        "test_accessed_before_freeze": False, "protocol_sha256": PROTOCOL_SHA,
        "records": records,
    }
    path = R1_ROOT / "manifests" / "R4" / "val_selection_frozen.json"
    atomic_json(path, manifest)
    manifest["manifest_path"] = str(path)
    manifest["manifest_sha256"] = sha256_file(path)
    return manifest


def score_path(namespace: str, dataset: str, method: str, seed: int | None) -> Path:
    seed_text = "seed_null" if seed is None else f"seed_{seed}"
    return R1_ROOT / "scores" / "r4_llama" / namespace / dataset / f"{dataset}_test__{method}__{seed_text}.jsonl"


def write_score(path: Path, cache: Cache, dataset: str, method: str, seed: int | None,
                scores: np.ndarray, source: Path, source_sha: str, namespace: str,
                family: str, zero_shot: bool) -> dict[str, Any]:
    if scores.shape != (len(cache.metadata),) or not np.isfinite(scores).all():
        raise RuntimeError("invalid score vector")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    header = {"__metadata__": {
        "schema_version": "SGLDSV_R4_LLAMA_SCORE_CR42_V1", "stage": "R-4", "ruling": CR,
        "namespace": namespace, "dataset_family_head": family, "zero_shot_transfer": zero_shot,
        "protocol_frozen_sha256": PROTOCOL_SHA, "source_path": str(source),
        "source_sha256": source_sha, "test_driven_selection": False,
        "val_selection_manifest": str(R1_ROOT / "manifests" / "R4" / "val_selection_frozen.json"),
    }}
    with temp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(header, ensure_ascii=False, separators=(",", ":")) + "\n")
        for meta, value in zip(cache.metadata, scores):
            row = {
                "dataset": dataset, "split": "test", "problem_id": meta["problem_id"],
                "candidate_index": int(meta["candidate_index"]), "method": method,
                "seed": seed, "score": float(value),
            }
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)
    manifest = {
        "status": "PASS", "path": str(path), "score_file_sha256": sha256_file(path),
        "namespace": namespace, "dataset": dataset, "method": method, "seed": seed,
        "candidate_rows": len(cache.metadata), "source_path": str(source),
        "source_sha256": source_sha, "protocol_sha256": PROTOCOL_SHA,
        "family": family, "zero_shot": zero_shot, "nonfinite_count": 0,
    }
    atomic_json(path.with_name(path.name + ".manifest.json"), manifest)
    return manifest


def load_scores(path: Path, cache: Cache, method: str, seed: int | None) -> np.ndarray:
    values = np.empty(len(cache.metadata), dtype=np.float64)
    with path.open("r", encoding="utf-8") as handle:
        header = json.loads(handle.readline())
        if header.get("__metadata__", {}).get("protocol_frozen_sha256") != PROTOCOL_SHA:
            raise RuntimeError(f"score header protocol mismatch: {path}")
        count = 0
        for count, line in enumerate(handle, 1):
            row = json.loads(line)
            meta = cache.metadata[count - 1]
            if (row["dataset"] != meta["dataset"] or row["split"] != "test"
                    or problem_key(row["problem_id"]) != problem_key(meta["problem_id"])
                    or int(row["candidate_index"]) != int(meta["candidate_index"])
                    or row["method"] != method or row["seed"] != seed):
                raise RuntimeError(f"score identity mismatch: {path}:{count+1}")
            values[count - 1] = float(row["score"])
    if count != len(cache.metadata) or not np.isfinite(values).all():
        raise RuntimeError(f"score row count/finite mismatch: {path}")
    return values


def score_all_heads(selection: dict[str, Any]) -> list[dict[str, Any]]:
    if selection.get("status") != "FROZEN":
        raise RuntimeError("selection not frozen")
    records = []
    gate_rows = []
    device = torch.device("cuda:0")
    selected = {(r["namespace"], r["family"], r["method"], int(r["seed"])): r for r in selection["records"]}
    for namespace, spec in MODELS.items():
        for dataset in TEST_DATASETS:
            family = "gsm8k" if dataset == "svamp" else dataset
            cache = Cache(cache_path(namespace, dataset, "test"))
            canonical = read_canonical(dataset, "test")
            validate_identity(cache, dataset, "test", canonical)
            heads: dict[str, torch.nn.Module] = {}
            identities: dict[str, tuple[str, int, Path, str]] = {}
            for method in METHODS:
                for seed in SEEDS:
                    rec = selected[(namespace, family, method, seed)]
                    path = Path(rec["checkpoint"])
                    if sha256_file(path) != rec["checkpoint_sha256"]:
                        raise RuntimeError(f"selected checkpoint drift: {path}")
                    payload = torch.load(path, map_location="cpu", weights_only=False)
                    head = create_head(method, d=spec["hidden_size"]).to(device=device, dtype=torch.float32)
                    head.load_state_dict(payload["head_state_dict"], strict=True)
                    key = f"{method}__seed_{seed}"
                    heads[key] = head
                    identities[key] = (method, seed, path, rec["checkpoint_sha256"])
            matrix, gates = score_heads(cache, heads, device, batch_size=48, capture_gates=True)
            for key, values in matrix.items():
                method, seed, path, digest = identities[key]
                output = score_path(namespace, dataset, method, seed)
                records.append(write_score(
                    output, cache, dataset, method, seed, values, path, digest, namespace,
                    family, dataset == "svamp",
                ))
                if key in gates:
                    gate_rows.append({
                        "namespace": namespace, "backbone": spec["label"], "dataset": dataset,
                        "family": family, "method": method, "seed": seed, **gates[key],
                    })
            print(f"SCORE_PASS {namespace}/{dataset} heads={len(heads)} candidates={len(cache.metadata)}", flush=True)
            del heads, matrix
            torch.cuda.empty_cache()
    if len(records) != 72:
        raise RuntimeError(f"score file count {len(records)} != 72")
    atomic_csv(
        R1_ROOT / "analysis" / "r4_llama" / "gate_stats_test.csv",
        ["namespace", "backbone", "dataset", "family", "method", "seed", "n", "mean", "std", "p05", "p25", "p50", "p75", "p95", "saturation_le_0p05", "saturation_ge_0p95"],
        gate_rows,
    )
    return records


def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    if hi <= lo:
        return np.zeros_like(x, dtype=np.float64)
    return (x.astype(np.float64) - lo) / (hi - lo)


def tie_expected(labels: np.ndarray, scores: np.ndarray) -> float:
    maximum = float(scores.max())
    return float(labels[scores == maximum].mean())


def pure_sc(labels: np.ndarray, answers: Sequence[str]) -> float:
    counts = Counter(answers)
    top = max(counts.values())
    winners = [k for k, v in counts.items() if v == top]
    vals = []
    for winner in winners:
        idx = np.asarray([i for i, key in enumerate(answers) if key == winner], dtype=np.int64)
        vals.append(float(labels[idx].mean()))
    return float(np.mean(vals))


def make_problem_plans(canonical_rows: list[dict[str, Any]], frozen_dataset: dict[str, Any]) -> list[dict[str, Any]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(canonical_rows):
        grouped[problem_key(row["problem_id"])].append(i)
    plans = []
    for problem in frozen_dataset["problems"]:
        key = problem_key(problem["problem_id"])
        rows = sorted(grouped[key], key=lambda i: int(canonical_rows[i]["candidate_index"]))
        labels = np.asarray([int(canonical_rows[i]["label"]) for i in rows], dtype=np.int8)
        answers = [answer_group_key(canonical_rows[i]) for i in rows]
        subplans = {}
        for n in BESTN_VALUES:
            items = []
            for subset in problem["subsets"][str(n)]:
                idx = np.asarray(subset, dtype=np.int64)
                local_answers = [answers[i] for i in idx]
                vote_counts = Counter(local_answers)
                vote_share = np.asarray([vote_counts[a] / len(local_answers) for a in local_answers], dtype=np.float64)
                items.append((idx, minmax(vote_share), pure_sc(labels[idx], local_answers)))
            subplans[n] = items
        full_counts = Counter(answers)
        full_votes = np.asarray([full_counts[a] / len(answers) for a in answers], dtype=np.float64)
        plans.append({
            "rows": np.asarray(rows, dtype=np.int64), "labels": labels, "answers": answers,
            "subplans": subplans, "full_vote": minmax(full_votes), "full_sc": pure_sc(labels, answers),
        })
    return plans


def eval_problem_matrices(plans: list[dict[str, Any]], scores: np.ndarray | None) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray]:
    raw = np.empty((len(plans), 4), dtype=np.float64) if scores is not None else None
    fused = np.empty((len(plans), 4), dtype=np.float64) if scores is not None else None
    sc = np.empty((len(plans), 4), dtype=np.float64)
    for pidx, plan in enumerate(plans):
        local = scores[plan["rows"]] if scores is not None else None
        for midx, n in enumerate(BESTN_VALUES):
            raw_vals, fused_vals, sc_vals = [], [], []
            for idx, vote_norm, sc_value in plan["subplans"][n]:
                sc_vals.append(sc_value)
                if local is not None:
                    selected = local[idx]
                    raw_vals.append(tie_expected(plan["labels"][idx], selected))
                    combined = FUSION_ALPHA * minmax(selected) + (1.0 - FUSION_ALPHA) * vote_norm
                    fused_vals.append(tie_expected(plan["labels"][idx], combined))
            sc[pidx, midx] = float(np.mean(sc_vals))
            if raw is not None and fused is not None:
                raw[pidx, midx] = float(np.mean(raw_vals))
                fused[pidx, midx] = float(np.mean(fused_vals))
        sc[pidx, 3] = plan["full_sc"]
        if local is not None and raw is not None and fused is not None:
            raw[pidx, 3] = tie_expected(plan["labels"], local)
            combined = FUSION_ALPHA * minmax(local) + (1.0 - FUSION_ALPHA) * plan["full_vote"]
            fused[pidx, 3] = tie_expected(plan["labels"], combined)
    return raw, fused, sc


def layernorm_rows(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float32)
    mean = x.mean(axis=1, keepdims=True, dtype=np.float32)
    centered = x - mean
    var = np.mean(centered * centered, axis=1, keepdims=True, dtype=np.float32)
    out = centered / np.sqrt(var + np.float32(LN_EPS))
    if not np.isfinite(out).all():
        raise FloatingPointError("nonfinite layernorm")
    return out.astype(np.float32, copy=False)


def fit_whitened_direction(cache: Cache) -> tuple[np.ndarray, dict[str, Any]]:
    grouped: dict[str, dict[int, list[int]]] = defaultdict(lambda: {0: [], 1: []})
    for row, item in enumerate(cache.metadata):
        grouped[problem_key(item["problem_id"])][int(item["label"])].append(row)
    deltas = []
    all_correct = all_wrong = 0
    for key in sorted(grouped):
        pos, neg = grouped[key][1], grouped[key][0]
        if not pos:
            all_wrong += 1
            continue
        if not neg:
            all_correct += 1
            continue
        xp = layernorm_rows(cache.endpoint_rows(pos)).mean(axis=0, dtype=np.float64)
        xn = layernorm_rows(cache.endpoint_rows(neg)).mean(axis=0, dtype=np.float64)
        deltas.append(xp - xn)
    D = np.asarray(deltas, dtype=np.float64)
    if len(D) < 2:
        raise RuntimeError("not enough mixed problems for whitened probe")
    mu = D.mean(axis=0)
    centered = D - mu
    U = centered / math.sqrt(len(D) - 1)
    gram = U @ U.T
    B = np.eye(len(D), dtype=np.float64) + gram / RIDGE
    rhs = U @ mu
    solved_small = np.linalg.solve(B, rhs)
    w = mu / RIDGE - (U.T @ solved_small) / (RIDGE * RIDGE)
    norm = float(np.linalg.norm(w))
    if not math.isfinite(norm) or norm <= 0:
        raise RuntimeError("invalid whitened direction norm")
    w = (w / norm).astype(np.float32)
    return w, {
        "problem_count": len(grouped), "mixed_problem_count": len(D),
        "all_correct_problem_count": all_correct, "all_wrong_problem_count": all_wrong,
        "ridge": RIDGE, "covariance": "centered sample covariance, denominator N-1",
        "solver": "Woodbury identity; algebraically equivalent to solve((Sigma+0.01I),mu)",
        "w_norm": float(np.linalg.norm(w.astype(np.float64))),
    }


def score_direction(cache: Cache, w: np.ndarray, chunk: int = 2048) -> np.ndarray:
    out = np.empty(len(cache.metadata), dtype=np.float64)
    for start in range(0, len(cache.metadata), chunk):
        end = min(len(cache.metadata), start + chunk)
        x = layernorm_rows(cache.endpoint_rows(range(start, end)))
        out[start:end] = x @ w
    if not np.isfinite(out).all():
        raise FloatingPointError("nonfinite direction scores")
    return out


def run_directions(frozen: dict[str, Any], plan_cache: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    for namespace, spec in MODELS.items():
        for family in FAMILIES:
            train_cache = Cache(cache_path(namespace, family, "train"))
            w, fit_stats = fit_whitened_direction(train_cache)
            model_path = R1_ROOT / "analysis" / "r4_llama" / "directions" / namespace / family / "lda_pbrs.npz"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = model_path.with_name(f".{model_path.name}.tmp.{os.getpid()}.npz")
            np.savez(tmp, w=w)
            os.replace(tmp, model_path)
            manifest = {
                "status": "PASS", "schema_version": "SGLDSV_R4_WHITENED_DIRECTION_CR42_V1",
                "namespace": namespace, "backbone": spec["label"], "family": family,
                "feature": "parameter_free_LN(last_response_hidden)", "ln_eps": LN_EPS,
                "definition": "unit((Sigma+0.01I)^-1 mu); d_i=mean_pos-mean_neg within train problem",
                "test_accessed_during_fit": False, "model_path": str(model_path),
                "model_sha256": sha256_file(model_path), "fit_stats": fit_stats,
                "protocol_sha256": PROTOCOL_SHA,
            }
            atomic_json(model_path.with_suffix(".manifest.json"), manifest)
            for dataset in TEST_DATASETS:
                route_family = "gsm8k" if dataset == "svamp" else dataset
                if route_family != family:
                    continue
                cache = Cache(cache_path(namespace, dataset, "test"))
                scores = score_direction(cache, w)
                metrics = compute_metrics(
                    metadata=cache.metadata, scores=scores,
                    frozen_dataset=frozen["datasets"][dataset],
                )
                raw, fused, _sc = eval_problem_matrices(plan_cache[(namespace, dataset)], scores)
                assert raw is not None and fused is not None
                rows.append({
                    "namespace": namespace, "backbone": spec["label"], "dataset": dataset,
                    "family": family, "method": "lda_pbrs", "seed": None,
                    **{k: metrics[k] for k in METRIC_FIELDS},
                    "fused_best_at_2": float(fused[:, 0].mean()),
                    "fused_best_at_4": float(fused[:, 1].mean()),
                    "fused_best_at_8": float(fused[:, 2].mean()),
                    "fused_best_at_full": float(fused[:, 3].mean()),
                })
    atomic_csv(
        R1_ROOT / "analysis" / "r4_llama" / "direction_probe_metrics.csv",
        list(rows[0].keys()), rows,
    )
    return rows


def holm_adjust(raw: list[float]) -> list[float]:
    order = sorted(range(len(raw)), key=lambda i: raw[i])
    adjusted = [0.0] * len(raw)
    running = 0.0
    total = len(raw)
    for rank, idx in enumerate(order):
        candidate = min(1.0, (total - rank) * raw[idx])
        running = max(running, candidate)
        adjusted[idx] = running
    return adjusted


def two_sided_sign_p(draws: np.ndarray) -> float:
    return min(1.0, 2.0 * min(float(np.mean(draws <= 0.0)), float(np.mean(draws >= 0.0))))


def evaluate_all(selection: dict[str, Any]) -> dict[str, Any]:
    frozen_path = V2_ROOT / "analysis" / "frozen_subsets.json"
    if sha256_file(frozen_path) != SUBSETS_SHA:
        raise RuntimeError("frozen subsets drift")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    per_run: list[dict[str, Any]] = []
    matrices: dict[tuple[str, str, str, int, str], np.ndarray] = {}
    sc_matrices: dict[tuple[str, str], np.ndarray] = {}
    plan_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for namespace, spec in MODELS.items():
        for dataset in TEST_DATASETS:
            cache = Cache(cache_path(namespace, dataset, "test"))
            canonical = read_canonical(dataset, "test")
            validate_identity(cache, dataset, "test", canonical)
            plans = make_problem_plans(canonical, frozen["datasets"][dataset])
            plan_cache[(namespace, dataset)] = plans
            _r, _f, sc = eval_problem_matrices(plans, None)
            sc_matrices[(namespace, dataset)] = sc
            for method in METHODS:
                family = "gsm8k" if dataset == "svamp" else dataset
                for seed in SEEDS:
                    path = score_path(namespace, dataset, method, seed)
                    scores = load_scores(path, cache, method, seed)
                    metrics = compute_metrics(metadata=cache.metadata, scores=scores, frozen_dataset=frozen["datasets"][dataset])
                    raw, fused, sc_check = eval_problem_matrices(plans, scores)
                    assert raw is not None and fused is not None
                    if float(np.max(np.abs(raw.mean(axis=0) - np.asarray([
                        metrics["best_at_2"], metrics["best_at_4"], metrics["best_at_8"], metrics["best_at_full"]
                    ])))) > 1e-12:
                        raise RuntimeError("Best@N per-problem parity failed")
                    if not np.array_equal(sc, sc_check):
                        raise RuntimeError("SC matrix drift")
                    matrices[(namespace, dataset, method, seed, "verifier")] = raw
                    matrices[(namespace, dataset, method, seed, "fusion")] = fused
                    row = {
                        "namespace": namespace, "backbone": spec["label"], "dataset": dataset,
                        "family": family, "method": method, "seed": seed,
                        **{k: metrics[k] for k in METRIC_FIELDS},
                        "fused_best_at_2": float(fused[:, 0].mean()),
                        "fused_best_at_4": float(fused[:, 1].mean()),
                        "fused_best_at_8": float(fused[:, 2].mean()),
                        "fused_best_at_full": float(fused[:, 3].mean()),
                    }
                    per_run.append(row)
                    print(f"EVAL {namespace}/{dataset}/{method}/seed={seed} Best@8={row['best_at_8']:.8f}", flush=True)
    if len(per_run) != 72:
        raise RuntimeError(f"per-run eval rows {len(per_run)} != 72")

    summary = []
    for namespace, spec in MODELS.items():
        for dataset in TEST_DATASETS:
            for method in METHODS:
                selected = [r for r in per_run if r["namespace"] == namespace and r["dataset"] == dataset and r["method"] == method]
                row = {"namespace": namespace, "backbone": spec["label"], "dataset": dataset, "method": method, "n": 3}
                for metric in METRIC_FIELDS:
                    vals = [float(r[metric]) for r in selected]
                    row[f"{metric}_mean"] = statistics.mean(vals)
                    row[f"{metric}_std"] = statistics.stdev(vals)
                for metric in ("fused_best_at_2", "fused_best_at_4", "fused_best_at_8", "fused_best_at_full"):
                    vals = [float(r[metric]) for r in selected]
                    row[f"{metric}_mean"] = statistics.mean(vals)
                    row[f"{metric}_std"] = statistics.stdev(vals)
                summary.append(row)
    if len(summary) != 24:
        raise RuntimeError("summary grid != 24")

    bootstrap_rows = []
    comparison_rows = []
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for namespace, spec in MODELS.items():
        for dataset in TEST_DATASETS:
            problem_count = EXPECTED_PROBLEMS[dataset]
            indices = rng.integers(0, problem_count, size=(BOOTSTRAP_REPLICATES, problem_count), dtype=np.int32)
            draw_sha = hashlib.sha256(indices.tobytes(order="C")).hexdigest()
            counts = np.empty((BOOTSTRAP_REPLICATES, problem_count), dtype=np.float32)
            for i in range(BOOTSTRAP_REPLICATES):
                counts[i] = np.bincount(indices[i], minlength=problem_count)
            draw_lookup: dict[tuple[str, str], np.ndarray] = {}
            mean_vectors: dict[tuple[str, str], np.ndarray] = {}
            for method in METHODS:
                for variant in ("verifier", "fusion"):
                    stack = np.stack([matrices[(namespace, dataset, method, seed, variant)] for seed in SEEDS], axis=0)
                    mean_matrix = stack.mean(axis=0)
                    mean_vectors[(method, variant)] = mean_matrix
                    for midx, metric in enumerate(("best_at_2", "best_at_4", "best_at_8", "best_at_full")):
                        draws = (counts @ mean_matrix[:, midx].astype(np.float32)) / np.float32(problem_count)
                        low, high = np.percentile(draws.astype(np.float64), [2.5, 97.5], method="linear")
                        bootstrap_rows.append({
                            "namespace": namespace, "backbone": spec["label"], "dataset": dataset,
                            "method": method, "variant": variant, "metric": metric,
                            "estimate": float(mean_matrix[:, midx].mean()), "ci_low": float(low),
                            "ci_high": float(high), "replicates": BOOTSTRAP_REPLICATES,
                            "seed": BOOTSTRAP_SEED, "draw_indices_sha256": draw_sha,
                        })
                        if metric == "best_at_8":
                            draw_lookup[(method, variant)] = draws
            sc = sc_matrices[(namespace, dataset)]
            sc_draws = (counts @ sc[:, 2].astype(np.float32)) / np.float32(problem_count)
            if dataset in ("gsm8k", "math"):
                comparisons = [
                    ("P1", "sg_ldsv", "verifier", "orm", "verifier", "sg_ldsv - orm"),
                    ("P2", "sg_ldsv", "verifier", "ldsv", "verifier", "sg_ldsv - ldsv"),
                    ("P3", "sg_ldsv", "verifier", "delta_gated_ldsv", "verifier", "sg_ldsv - delta_gated_ldsv"),
                    ("P4", "sg_ldsv", "fusion", "sc", "sc", "(sg_ldsv+SC) - SC"),
                ]
                family_rows = []
                for cid, ma, va, mb, vb, label in comparisons:
                    a_draws = draw_lookup[(ma, va)]
                    if mb == "sc":
                        b_draws = sc_draws
                        a_vec = mean_vectors[(ma, va)][:, 2]
                        b_vec = sc[:, 2]
                    else:
                        b_draws = draw_lookup[(mb, vb)]
                        a_vec = mean_vectors[(ma, va)][:, 2]
                        b_vec = mean_vectors[(mb, vb)][:, 2]
                    diff = a_draws - b_draws
                    low, high = np.percentile(diff.astype(np.float64), [2.5, 97.5], method="linear")
                    family_rows.append({
                        "namespace": namespace, "backbone": spec["label"], "dataset": dataset,
                        "comparison_id": cid, "contrast": label,
                        "observed_difference": float(np.mean(a_vec - b_vec)),
                        "ci_low": float(low), "ci_high": float(high),
                        "raw_p": two_sided_sign_p(diff),
                        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                        "bootstrap_seed": BOOTSTRAP_SEED, "paired_problem_resampling": True,
                    })
                adjusted = holm_adjust([r["raw_p"] for r in family_rows])
                for row, p in zip(family_rows, adjusted):
                    row["holm_p"] = p
                    row["reject_holm_0p05"] = p <= 0.05
                comparison_rows.extend(family_rows)

    direction_rows = run_directions(frozen, plan_cache)

    out = R1_ROOT / "analysis" / "r4_llama"
    atomic_csv(out / "per_run_metrics.csv", list(per_run[0].keys()), per_run)
    atomic_csv(out / "summary_metrics.csv", list(summary[0].keys()), summary)
    atomic_csv(out / "bootstrap_ci.csv", list(bootstrap_rows[0].keys()), bootstrap_rows)
    atomic_csv(out / "primary_comparisons_holm.csv", list(comparison_rows[0].keys()), comparison_rows)

    qwen_rows = build_qwen_comparison(summary)
    atomic_csv(out / "qwen_comparison_best8.csv", list(qwen_rows[0].keys()), qwen_rows)
    report = render_report(selection, per_run, summary, qwen_rows, comparison_rows, direction_rows)
    report_path = R1_ROOT / "reports" / "R4" / "STAGE_REPORT_R4.md"
    atomic_text(report_path, report)

    result = {
        "status": "PASS", "schema_version": "SGLDSV_R4_LLAMA_EVAL_CR42_V1",
        "stage": "R-4", "ruling": CR, "created_utc": utc_now(),
        "training_runs": 48, "score_files": 72, "per_run_metrics": len(per_run),
        "summary_cells": len(summary), "methods": list(METHODS), "datasets": list(TEST_DATASETS),
        "seeds": list(SEEDS), "sc_alpha": FUSION_ALPHA,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED,
        "holm_policy": "four CR-42 primary contrasts, adjusted separately within each model x training dataset; SVAMP descriptive only",
        "direction_probe": "whitened (Sigma+0.01I)^-1 mean problem delta, train-only fit",
        "frozen_subsets_sha256": SUBSETS_SHA, "protocol_sha256": PROTOCOL_SHA,
        "selection_manifest_sha256": selection["manifest_sha256"],
        "report_path": str(report_path), "report_sha256": sha256_file(report_path),
        "qwen_comparison_rows": len(qwen_rows),
    }
    atomic_json(R1_ROOT / "manifests" / "R4" / "evaluation_manifest.json", result)
    return result


def build_qwen_comparison(summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    paths = {
        "1p5b": V2_ROOT / "analysis" / "eval_1p5b" / "summary_metrics.csv",
        "7b": V2_ROOT / "analysis" / "eval_7b" / "summary_metrics.csv",
    }
    frozen_rows = {}
    for scale, path in paths.items():
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                frozen_rows[(scale, row["dataset"], row["method"])] = row
    rows = []
    for row in summary:
        scale = MODELS[row["namespace"]]["qwen_scale"]
        q = frozen_rows[(scale, row["dataset"], row["method"])]
        llama_mean = float(row["best_at_8_mean"])
        llama_std = float(row["best_at_8_std"])
        q_mean = float(q["best_at_8_mean"])
        q_std = float(q["best_at_8_std"])
        rows.append({
            "llama_model": row["backbone"],
            "qwen_model": "Qwen2.5-Math-1.5B" if scale == "1p5b" else "Qwen2.5-Math-7B",
            "dataset": row["dataset"], "method": row["method"],
            "llama_best8_mean": llama_mean, "llama_best8_std": llama_std,
            "qwen_best8_mean": q_mean, "qwen_best8_std": q_std,
            "delta_llama_minus_qwen": llama_mean - q_mean,
        })
    return rows


def fmt_pm(mean: float, std: float) -> str:
    return f"{mean:.6f} ± {std:.6f}"


def render_report(selection: dict[str, Any], per_run: list[dict[str, Any]], summary: list[dict[str, Any]],
                  qwen_rows: list[dict[str, Any]], comparisons: list[dict[str, Any]],
                  direction_rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Stage R-4 · Llama second-model-family training + evaluation",
        "",
        f"- Ruling: **{CR}**",
        "- Four heads: ORM / LDSV / Delta-Gated-LDSV / SG-LDSV; Delta-MLP excluded by CR-42.",
        "- Training grid: 4 heads × 2 families × 3 seeds × 2 Llama backbones = **48 logical runs**.",
        "- Training families: GSM8K and MATH. SVAMP is zero-shot transfer from the GSM8K head and does not add a training run.",
        f"- Frozen protocol SHA256: `{PROTOCOL_SHA}`",
        f"- Frozen 50-subset SHA256: `{SUBSETS_SHA}`",
        "- Checkpoint selection: validation Pair-Macro, earliest epoch on ties; test data accessed only after the 48 selected checkpoints were frozen.",
        "- V2 hyperparameters reused verbatim: AdamW, lr=1e-3, weight decay=1e-4, pair batch=32, max epochs=5, patience=2, pair cap=256, no scheduler, no AMP.",
        "- Readouts: Llama-3.2-3B block 21 (d=3072); Llama-3.1-8B block 24 (d=4096).",
        "- SC fusion: alpha=0.5; verifier and vote-share independently min-max normalized within each selected subset.",
        "- Statistics: 10,000 paired problem-cluster bootstrap replicates; three training seeds averaged before problem resampling; Holm within each model×training-dataset family; SVAMP descriptive only.",
        "- Direction probe: train-only whitened direction `unit((Sigma+0.01I)^-1 mu)` using per-problem positive-minus-negative endpoint deltas after parameter-free LayerNorm.",
        "",
        "## Test Best@8 summary",
        "",
        "| Model | Dataset | Head | Best@8 mean ± SD |",
        "|---|---|---|---:|",
    ]
    for row in summary:
        lines.append(f"| {row['backbone']} | {row['dataset']} | {row['method']} | {fmt_pm(row['best_at_8_mean'], row['best_at_8_std'])} |")
    lines += [
        "",
        "## Qwen2.5-Math corresponding-cell comparison",
        "",
        "| Llama | Qwen counterpart | Dataset | Head | Llama Best@8 | Qwen Best@8 | Δ Llama−Qwen |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for row in qwen_rows:
        lines.append(
            f"| {row['llama_model']} | {row['qwen_model']} | {row['dataset']} | {row['method']} | "
            f"{fmt_pm(row['llama_best8_mean'], row['llama_best8_std'])} | "
            f"{fmt_pm(row['qwen_best8_mean'], row['qwen_best8_std'])} | {row['delta_llama_minus_qwen']:+.6f} |"
        )
    lines += [
        "",
        "## Primary paired bootstrap + Holm",
        "",
        "| Model | Dataset | ID | Contrast | Δ Best@8 | 95% CI | raw p | Holm p | reject 0.05 |",
        "|---|---|---|---|---:|---:|---:|---:|---|",
    ]
    for row in comparisons:
        lines.append(
            f"| {row['backbone']} | {row['dataset']} | {row['comparison_id']} | {row['contrast']} | "
            f"{row['observed_difference']:+.6f} | [{row['ci_low']:.6f}, {row['ci_high']:.6f}] | "
            f"{row['raw_p']:.6g} | {row['holm_p']:.6g} | {row['reject_holm_0p05']} |"
        )
    lines += [
        "",
        "## Whitened direction probe",
        "",
        "| Model | Dataset | Best@8 | Pair-Macro | AUROC | Fused Best@8 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in direction_rows:
        lines.append(
            f"| {row['backbone']} | {row['dataset']} | {row['best_at_8']:.6f} | "
            f"{row['pair_macro']:.6f} | {row['auroc_candidate']:.6f} | {row['fused_best_at_8']:.6f} |"
        )
    lines += [
        "",
        "## Gate statistics",
        "",
        "Test-set SG-LDSV gate distributions are stored in `analysis/r4_llama/gate_stats_test.csv` with mean/std, p05/p25/p50/p75/p95 and saturation fractions <=0.05 and >=0.95 for every model×dataset×seed cell.",
        "",
        "## Artifact paths",
        "",
        f"- Frozen selection: `{selection['manifest_path']}`",
        "- Per-run metrics: `/root/autodl-tmp/SGLDSV_REDO_R1/analysis/r4_llama/per_run_metrics.csv`",
        "- Summary metrics: `/root/autodl-tmp/SGLDSV_REDO_R1/analysis/r4_llama/summary_metrics.csv`",
        "- Qwen comparison: `/root/autodl-tmp/SGLDSV_REDO_R1/analysis/r4_llama/qwen_comparison_best8.csv`",
        "- Bootstrap CIs: `/root/autodl-tmp/SGLDSV_REDO_R1/analysis/r4_llama/bootstrap_ci.csv`",
        "- Holm table: `/root/autodl-tmp/SGLDSV_REDO_R1/analysis/r4_llama/primary_comparisons_holm.csv`",
        "- Gate stats: `/root/autodl-tmp/SGLDSV_REDO_R1/analysis/r4_llama/gate_stats_test.csv`",
        "- Direction metrics: `/root/autodl-tmp/SGLDSV_REDO_R1/analysis/r4_llama/direction_probe_metrics.csv`",
        "",
        "## Protocol / audit notes",
        "",
        "- The 48 runs are independent logical optimizer/checkpoint trajectories. Cache collation is shared across the four heads only as an execution optimization; each head has its own optimizer, checkpoints, early-stop state and validation selection.",
        "- P3 replaces the historical V2 SWIFT comparison with the CR-42-selected Delta-Gated-LDSV comparator; the family still contains four preregistered contrasts. This is a direct consequence of CR-42 selecting the four R-4 heads.",
        "- Frozen Best@N subsets are reused by problem/candidate identity. Llama tokenization changes response lengths, so Llama candidate metadata bytes are not required to equal Qwen metadata bytes.",
        "- V2 inputs and model files are guarded by before/after metadata fingerprints; no V2 writes are authorized.",
        "",
        "OPEN_QUESTIONS: none.",
        "",
    ]
    return "\n".join(lines)


def preflight() -> dict[str, Any]:
    protocol = V2_ROOT / "configs" / "protocol_frozen.json"
    subsets = V2_ROOT / "analysis" / "frozen_subsets.json"
    if sha256_file(protocol) != PROTOCOL_SHA:
        raise RuntimeError("protocol SHA mismatch")
    if sha256_file(subsets) != SUBSETS_SHA:
        raise RuntimeError("frozen subsets SHA mismatch")
    frozen = json.loads(subsets.read_text(encoding="utf-8"))
    if frozen.get("repeats") != 50 or frozen.get("n_values") != [2, 4, 8]:
        raise RuntimeError("frozen subset protocol mismatch")
    if len(METHODS) * len(FAMILIES) * len(SEEDS) * len(MODELS) != 48:
        raise RuntimeError("CR-42 run arithmetic mismatch")
    if "delta_mlp" in METHODS:
        raise RuntimeError("CR-42 forbids Delta-MLP in R-4")
    for namespace, spec in MODELS.items():
        for family in FAMILIES:
            for split in ("train", "val"):
                cache = Cache(cache_path(namespace, family, split))
                if cache.hidden_size != spec["hidden_size"]:
                    raise RuntimeError(f"{namespace} width mismatch")
                if int(cache.manifest["readout_block_one_based"]) != int(spec["block"]):
                    raise RuntimeError(f"{namespace} block mismatch")
                if len(cache.metadata) != EXPECTED_COUNTS[(family, split)]:
                    raise RuntimeError(f"{namespace}/{family}/{split} count mismatch")
                validate_identity(cache, family, split)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    free = shutil.disk_usage(R1_ROOT).free
    if free < 20 * 2**30:
        raise RuntimeError(f"R4 disk gate failed: free={free/2**30:.2f} GiB < 20 GiB")
    model_root = Path("/root/autodl-tmp/SGLDSV_MODELS")
    before = {
        "stage": "R-4", "ruling": CR, "action": "before", "created_utc": utc_now(),
        "v2": metadata_snapshot(V2_ROOT), "models": metadata_snapshot(model_root),
        "protocol_sha256": PROTOCOL_SHA, "frozen_subsets_sha256": SUBSETS_SHA,
        "free_gib": free / 2**30, "gpu": torch.cuda.get_device_name(0),
        "methods": list(METHODS), "training_run_arithmetic": 48,
    }
    atomic_json(R1_ROOT / "status" / "r4_readonly_before.json", before)
    atomic_json(R1_ROOT / "status" / "r4_preflight.json", {**before, "status": "PASS"})
    print(f"R4_CR42_PREFLIGHT_PASS runs=48 free_gib={free/2**30:.2f} gpu={before['gpu']}", flush=True)
    return before


def readonly_after(before: dict[str, Any]) -> dict[str, Any]:
    model_root = Path("/root/autodl-tmp/SGLDSV_MODELS")
    after = {
        "stage": "R-4", "ruling": CR, "action": "after", "created_utc": utc_now(),
        "v2": metadata_snapshot(V2_ROOT), "models": metadata_snapshot(model_root),
        "protocol_sha256": sha256_file(V2_ROOT / "configs" / "protocol_frozen.json"),
        "frozen_subsets_sha256": sha256_file(V2_ROOT / "analysis" / "frozen_subsets.json"),
    }
    differences = {
        key: {"before": before.get(key), "after": after.get(key)}
        for key in ("v2", "models", "protocol_sha256", "frozen_subsets_sha256")
        if before.get(key) != after.get(key)
    }
    after["unchanged"] = not differences
    after["differences"] = differences
    atomic_json(R1_ROOT / "status" / "r4_readonly_after.json", after)
    if differences:
        raise RuntimeError(f"R4 readonly guard failed: {differences}")
    print(f"R4_READONLY_GUARD_PASS v2_files={after['v2']['file_count']} model_files={after['models']['file_count']}", flush=True)
    return after


def append_codebase_execution() -> None:
    path = R1_ROOT / "CODEBASE_INDEX.md"
    marker = "| R-4 | R4_LLAMA_CR42_PASS |"
    text = path.read_text(encoding="utf-8")
    if marker not in text:
        text += f"\n| R-4 | R4_LLAMA_CR42_PASS | {utc_now()} |\n"
        atomic_text(path, text)


def run_all() -> None:
    started = time.monotonic()
    before = preflight()
    all_results = []
    for namespace in MODELS:
        for family in FAMILIES:
            for seed in SEEDS:
                all_results.extend(train_group(namespace, family, seed))
    if len(all_results) != 48:
        raise RuntimeError(f"training results {len(all_results)} != 48")
    selection = freeze_selection()
    print(f"R4_SELECTION_FROZEN runs={len(selection['records'])} sha256={selection['manifest_sha256']}", flush=True)
    score_records = score_all_heads(selection)
    evaluation = evaluate_all(selection)
    after = readonly_after(before)
    manifest = {
        "status": "PASS", "schema_version": "SGLDSV_R4_LLAMA_STAGE_CR42_V1",
        "stage": "R-4", "ruling": CR, "completed_utc": utc_now(),
        "methods": list(METHODS), "training_families": list(FAMILIES),
        "evaluation_datasets": list(TEST_DATASETS), "seeds": list(SEEDS),
        "logical_training_runs": 48, "score_files": len(score_records),
        "protocol_sha256": PROTOCOL_SHA, "frozen_subsets_sha256": SUBSETS_SHA,
        "selection_manifest_sha256": selection["manifest_sha256"],
        "evaluation_manifest": str(R1_ROOT / "manifests" / "R4" / "evaluation_manifest.json"),
        "evaluation_manifest_sha256": sha256_file(R1_ROOT / "manifests" / "R4" / "evaluation_manifest.json"),
        "readonly_after": after, "wall_seconds": time.monotonic() - started,
    }
    atomic_json(R1_ROOT / "manifests" / "R4" / "stage_manifest.json", manifest)
    append_codebase_execution()
    atomic_json(R1_ROOT / "status" / "r4_status.json", {
        "status": "PASS", "gate": "R4_LLAMA_CR42_PASS", "completed_utc": utc_now(),
        "stage_manifest": str(R1_ROOT / "manifests" / "R4" / "stage_manifest.json"),
        "report": str(R1_ROOT / "reports" / "R4" / "STAGE_REPORT_R4.md"),
    })
    print("R4_LLAMA_CR42_PASS", flush=True)
    print(f"STAGE_REPORT={evaluation['report_path']}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        preflight()
        return 0
    if args.run:
        run_all()
        return 0
    parser.error("choose --preflight-only or --run")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
