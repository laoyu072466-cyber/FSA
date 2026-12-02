from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .cache_io import atomic_write_json, atomic_write_text, sha256_file
from .pair_dataset import HiddenCacheDataset
from .wo04_config import (
    ALL_EVAL_METHODS,
    BESTN_REPEATS,
    BESTN_VALUES,
    EXPECTED_FROZEN_SUBSETS_SHA256,
    EXPECTED_TEST_COUNTS,
    EXPECTED_TEST_PROBLEMS,
    LENGTH_MATCHED_RATIO,
    PROJECT_ROOT,
    SCORE_FIELDS,
    SEEDLESS_METHODS,
    SUBSET_SEED,
    evaluation_specs,
    layer_cache,
    score_path,
)


METRIC_FIELDS = (
    "best_at_2",
    "best_at_4",
    "best_at_8",
    "best_at_full",
    "pair_micro",
    "pair_macro",
    "length_corr_signed",
    "length_corr_abs",
    "length_matched_pair_accuracy_macro",
    "length_matched_coverage",
    "auroc_candidate",
)


def _score_manifest_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".manifest.json")


def _problem_key(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _problem_id_as_int(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("boolean problem_id is not valid for V2 frozen subset seed")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped and stripped.lstrip("+-").isdigit():
            return int(stripped)
    raise ValueError(f"V2 §43 requires int(problem_id), got {value!r}")


def _group_metadata(metadata: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    values: dict[str, Any] = {}
    for row, item in enumerate(metadata):
        key = _problem_key(item["problem_id"])
        grouped[key].append(row)
        values[key] = item["problem_id"]
    result = []
    for key in sorted(grouped, key=lambda item: (_problem_id_as_int(values[item]), item)):
        rows = sorted(grouped[key], key=lambda row: int(metadata[row]["candidate_index"]))
        indices = [int(metadata[row]["candidate_index"]) for row in rows]
        if indices != list(range(len(rows))):
            raise RuntimeError(f"candidate_index not contiguous within problem {values[key]!r}")
        result.append({"problem_id": values[key], "problem_key": key, "rows": rows})
    return result


def _subset_source_hashes() -> dict[str, str]:
    return {
        dataset: sha256_file(layer_cache(dataset) / "candidate_meta.jsonl")
        for dataset in ("gsm8k", "math", "svamp")
    }


def load_or_create_frozen_subsets() -> tuple[dict[str, Any], dict[str, Any]]:
    path = PROJECT_ROOT / "analysis" / "frozen_subsets.json"
    lock_path = PROJECT_ROOT / "manifests" / "frozen_subsets.lock.json"
    source_hashes = _subset_source_hashes()
    if path.is_file() or lock_path.is_file():
        if not path.is_file() or not lock_path.is_file():
            raise RuntimeError("partial frozen_subsets artifact; refusing regeneration")
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if lock.get("sha256") != sha256_file(path):
            raise RuntimeError("frozen_subsets.json differs from immutable lock")
        if lock.get("source_candidate_meta_sha256") != source_hashes:
            raise RuntimeError("frozen subsets source candidate metadata changed")
        value = json.loads(path.read_text(encoding="utf-8"))
        _validate_frozen_subsets(value)
        return value, {**lock, "created_now": False, "bitwise_reused": True}
    datasets: dict[str, Any] = {}
    for dataset in ("gsm8k", "math", "svamp"):
        cache = HiddenCacheDataset(layer_cache(dataset))
        groups = _group_metadata(cache.metadata)
        if len(groups) != EXPECTED_TEST_PROBLEMS[dataset]:
            raise RuntimeError(f"{dataset}: problem count mismatch for frozen subsets")
        problem_records = []
        for group in groups:
            problem_id_int = _problem_id_as_int(group["problem_id"])
            candidate_count = len(group["rows"])
            subsets: dict[str, list[list[int]]] = {}
            for n in BESTN_VALUES:
                rng = random.Random(SUBSET_SEED + problem_id_int * 1_000_003 + n * 1_009)
                subsets[str(n)] = [
                    rng.sample(list(range(candidate_count)), min(n, candidate_count))
                    for _ in range(BESTN_REPEATS)
                ]
            problem_records.append(
                {
                    "problem_id": group["problem_id"],
                    "candidate_count": candidate_count,
                    "candidate_indices": list(range(candidate_count)),
                    "subsets": subsets,
                }
            )
        datasets[dataset] = {
            "candidate_count": len(cache),
            "problem_count": len(groups),
            "candidate_meta_sha256": source_hashes[dataset],
            "problems": problem_records,
        }
    value = {
        "schema_version": "SGLDSV_FROZEN_SUBSETS_V2_WO04",
        "subset_seed": SUBSET_SEED,
        "repeats": BESTN_REPEATS,
        "n_values": list(BESTN_VALUES),
        "algorithm": "random.Random(2024 + int(problem_id)*1000003 + N*1009).sample(range(K), min(N,K))",
        "datasets": datasets,
    }
    _validate_frozen_subsets(value)
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    lock = {
        "status": "FROZEN",
        "path": str(path),
        "sha256": sha256_file(path),
        "source_candidate_meta_sha256": source_hashes,
        "subset_seed": SUBSET_SEED,
        "repeats": BESTN_REPEATS,
        "n_values": list(BESTN_VALUES),
    }
    atomic_write_json(lock_path, lock)
    return value, {**lock, "created_now": True, "bitwise_reused": False}


def _validate_frozen_subsets(value: dict[str, Any]) -> None:
    if value.get("subset_seed") != SUBSET_SEED or value.get("repeats") != BESTN_REPEATS:
        raise RuntimeError("frozen subset protocol mismatch")
    if value.get("n_values") != list(BESTN_VALUES):
        raise RuntimeError("frozen subset N values mismatch")
    if set(value.get("datasets", {})) != {"gsm8k", "math", "svamp"}:
        raise RuntimeError("frozen subset datasets mismatch")
    for dataset, record in value["datasets"].items():
        if record.get("candidate_count") != EXPECTED_TEST_COUNTS[dataset]:
            raise RuntimeError(f"{dataset}: frozen subset candidate count mismatch")
        if record.get("problem_count") != EXPECTED_TEST_PROBLEMS[dataset]:
            raise RuntimeError(f"{dataset}: frozen subset problem count mismatch")
        if len(record.get("problems", [])) != EXPECTED_TEST_PROBLEMS[dataset]:
            raise RuntimeError(f"{dataset}: frozen subset problem records mismatch")
        seen = set()
        for problem in record["problems"]:
            key = _problem_key(problem["problem_id"])
            if key in seen:
                raise RuntimeError(f"{dataset}: duplicate problem in frozen subsets")
            seen.add(key)
            count = int(problem["candidate_count"])
            if problem.get("candidate_indices") != list(range(count)):
                raise RuntimeError("frozen candidate indices mismatch")
            for n in BESTN_VALUES:
                subsets = problem.get("subsets", {}).get(str(n))
                if not isinstance(subsets, list) or len(subsets) != BESTN_REPEATS:
                    raise RuntimeError("frozen repeat count mismatch")
                for subset in subsets:
                    if len(subset) != min(n, count) or len(set(subset)) != len(subset):
                        raise RuntimeError("invalid frozen subset size/duplicates")
                    if any(index < 0 or index >= count for index in subset):
                        raise RuntimeError("frozen subset index out of range")


def _load_scores(
    *, dataset: str, method: str, seed: int | None, metadata: list[dict[str, Any]], frozen: dict[str, Any]
) -> np.ndarray:
    path = score_path(dataset, method, seed)
    sidecar_path = _score_manifest_path(path)
    if not path.is_file() or not sidecar_path.is_file():
        raise FileNotFoundError(f"score artifact missing: {path}")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if sidecar.get("status") != "PASS" or sidecar.get("score_file_sha256") != sha256_file(path):
        raise RuntimeError(f"score manifest/hash failed: {path}")
    if sidecar.get("protocol_sha256") != frozen["protocol_sha256"]:
        raise RuntimeError(f"score protocol hash mismatch: {path}")
    scores = np.empty(len(metadata), dtype=np.float64)
    with path.open("r", encoding="utf-8") as handle:
        header = json.loads(handle.readline())
        header_meta = header.get("__metadata__")
        if not isinstance(header_meta, dict):
            raise RuntimeError(f"score metadata header missing: {path}")
        if header_meta.get("protocol_frozen_sha256") != frozen["protocol_sha256"]:
            raise RuntimeError(f"score header protocol mismatch: {path}")
        for row_index, (line, expected_meta) in enumerate(zip(handle, metadata)):
            row = json.loads(line)
            if tuple(row) != SCORE_FIELDS:
                raise RuntimeError(f"score fields mismatch {path}:{row_index + 2}")
            expected_key = (
                dataset, "test", _problem_key(expected_meta["problem_id"]), int(expected_meta["candidate_index"])
            )
            observed_key = (
                row["dataset"], row["split"], _problem_key(row["problem_id"]), int(row["candidate_index"])
            )
            if observed_key != expected_key:
                raise RuntimeError(f"score/candidate_meta key mismatch {path}:{row_index + 2}")
            if row["method"] != method or row["seed"] != seed:
                raise RuntimeError(f"score method/seed mismatch {path}:{row_index + 2}")
            score = float(row["score"])
            if not math.isfinite(score):
                raise FloatingPointError(f"non-finite score {path}:{row_index + 2}")
            scores[row_index] = score
        extra = handle.readline()
        if extra:
            raise RuntimeError(f"score has extra rows: {path}")
    if row_index + 1 != len(metadata):
        raise RuntimeError(f"score candidate row count mismatch: {path}")
    return scores


def _tie_expected(labels: np.ndarray, scores: np.ndarray, rows: list[int]) -> float:
    selected_scores = scores[rows]
    maximum = selected_scores.max()
    top = [row for row in rows if scores[row] == maximum]
    return float(labels[top].mean())


def _pair_metrics(labels: np.ndarray, scores: np.ndarray, groups: list[dict[str, Any]]) -> tuple[float, float]:
    total_value = 0.0
    total_pairs = 0
    macro_values = []
    for group in groups:
        positives = [row for row in group["rows"] if labels[row] == 1]
        negatives = [row for row in group["rows"] if labels[row] == 0]
        if not positives or not negatives:
            continue
        value = 0.0
        count = 0
        for positive in positives:
            for negative in negatives:
                difference = scores[positive] - scores[negative]
                value += 1.0 if difference > 0 else 0.5 if difference == 0 else 0.0
                count += 1
        total_value += value
        total_pairs += count
        macro_values.append(value / count)
    if not macro_values or total_pairs == 0:
        raise RuntimeError("pair metrics have no informative problems")
    return total_value / total_pairs, float(np.mean(macro_values))


def _length_matched(
    labels: np.ndarray, lengths: np.ndarray, scores: np.ndarray, groups: list[dict[str, Any]]
) -> tuple[float, float, int, int]:
    all_pairs = 0
    kept_pairs = 0
    macro_values = []
    for group in groups:
        positives = [row for row in group["rows"] if labels[row] == 1]
        negatives = [row for row in group["rows"] if labels[row] == 0]
        if not positives or not negatives:
            continue
        problem_value = 0.0
        problem_kept = 0
        for positive in positives:
            for negative in negatives:
                all_pairs += 1
                denominator = max(int(lengths[positive]), int(lengths[negative]))
                if denominator <= 0:
                    raise RuntimeError("non-positive response length")
                ratio = abs(int(lengths[positive]) - int(lengths[negative])) / denominator
                if ratio <= LENGTH_MATCHED_RATIO:
                    difference = scores[positive] - scores[negative]
                    problem_value += 1.0 if difference > 0 else 0.5 if difference == 0 else 0.0
                    problem_kept += 1
                    kept_pairs += 1
        if problem_kept:
            macro_values.append(problem_value / problem_kept)
    if not macro_values or all_pairs == 0 or kept_pairs == 0:
        raise RuntimeError("length-matched pairs are empty")
    return float(np.mean(macro_values)), kept_pairs / all_pairs, kept_pairs, all_pairs


def _auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = int(labels.sum())
    negatives = int(len(labels) - positives)
    if positives == 0 or negatives == 0:
        raise RuntimeError("AUROC requires both labels")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and scores[order[end]] == scores[order[start]]:
            end += 1
        average_rank = ((start + 1) + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end
    rank_sum_pos = float(ranks[labels == 1].sum())
    return (rank_sum_pos - positives * (positives + 1) / 2.0) / (positives * negatives)


def compute_metrics(
    *,
    metadata: list[dict[str, Any]],
    scores: np.ndarray,
    frozen_dataset: dict[str, Any],
) -> dict[str, Any]:
    labels = np.asarray([int(row["label"]) for row in metadata], dtype=np.int8)
    lengths = np.asarray([int(row["response_tokens"]) for row in metadata], dtype=np.int64)
    groups = _group_metadata(metadata)
    frozen_by_key = {_problem_key(row["problem_id"]): row for row in frozen_dataset["problems"]}
    result: dict[str, Any] = {}
    for n in BESTN_VALUES:
        total = 0.0
        count = 0
        for group in groups:
            frozen_problem = frozen_by_key[group["problem_key"]]
            for subset in frozen_problem["subsets"][str(n)]:
                rows = [group["rows"][index] for index in subset]
                total += _tie_expected(labels, scores, rows)
                count += 1
        result[f"best_at_{n}"] = total / count
    result["best_at_full"] = float(
        np.mean([_tie_expected(labels, scores, group["rows"]) for group in groups])
    )
    result["pair_micro"], result["pair_macro"] = _pair_metrics(labels, scores, groups)
    if float(scores.std(ddof=0)) == 0.0 or float(lengths.std(ddof=0)) == 0.0:
        raise RuntimeError("Pearson correlation undefined for constant score/length")
    corr = float(np.corrcoef(scores, lengths.astype(np.float64))[0, 1])
    result["length_corr_signed"] = corr
    result["length_corr_abs"] = abs(corr)
    matched, coverage, kept, total = _length_matched(labels, lengths, scores, groups)
    result["length_matched_pair_accuracy_macro"] = matched
    result["length_matched_coverage"] = coverage
    result["length_matched_kept_pairs"] = kept
    result["length_matched_all_pairs"] = total
    result["auroc_candidate"] = _auroc(labels, scores)
    result["auroc_scope_statement"] = (
        "candidate-level AUROC does not account for problem grouping and is not a primary metric"
    )
    if any(not math.isfinite(float(result[key])) for key in METRIC_FIELDS):
        raise FloatingPointError("non-finite evaluation metric")
    return result


def _atomic_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def evaluate_all_scores() -> dict[str, Any]:
    from .score import load_frozen_training_state

    frozen_state = load_frozen_training_state()
    frozen_path = PROJECT_ROOT / "analysis" / "frozen_subsets.json"
    frozen_lock = PROJECT_ROOT / "manifests" / "frozen_subsets.lock.json"
    if not frozen_path.is_file() or not frozen_lock.is_file():
        raise RuntimeError("WO-04A forbids frozen-subset generation; accepted WO-04 artifact is missing")
    if sha256_file(frozen_path) != EXPECTED_FROZEN_SUBSETS_SHA256:
        raise RuntimeError("WO-04A frozen_subsets.json SHA differs from CR-14A")
    subsets, subset_state = load_or_create_frozen_subsets()
    first_sha = sha256_file(PROJECT_ROOT / "analysis" / "frozen_subsets.json")
    _, second_state = load_or_create_frozen_subsets()
    second_sha = sha256_file(PROJECT_ROOT / "analysis" / "frozen_subsets.json")
    if first_sha != second_sha or not second_state["bitwise_reused"]:
        raise RuntimeError("frozen_subsets second-load bitwise reuse failed")
    per_run: list[dict[str, Any]] = []
    score_hashes: list[dict[str, Any]] = []
    for dataset in ("gsm8k", "math", "svamp"):
        cache = HiddenCacheDataset(layer_cache(dataset))
        if len(cache) != EXPECTED_TEST_COUNTS[dataset]:
            raise RuntimeError(f"{dataset}: evaluation candidate count mismatch")
        specs = list(evaluation_specs())
        for method, seed in specs:
            scores = _load_scores(
                dataset=dataset,
                method=method,
                seed=seed,
                metadata=cache.metadata,
                frozen=frozen_state,
            )
            metrics = compute_metrics(
                metadata=cache.metadata,
                scores=scores,
                frozen_dataset=subsets["datasets"][dataset],
            )
            per_run.append({"dataset": dataset, "method": method, "seed": seed, **metrics})
            path = score_path(dataset, method, seed)
            score_hashes.append({"path": str(path), "sha256": sha256_file(path)})
            print(f"evaluate {dataset}/{method}/seed={seed}: Best@8={metrics['best_at_8']:.8f}", flush=True)
    if len(per_run) != 114:
        raise RuntimeError(f"evaluation run rows {len(per_run)} != 114")
    summary: list[dict[str, Any]] = []
    for dataset in ("gsm8k", "math", "svamp"):
        for method in ALL_EVAL_METHODS:
            selected = [row for row in per_run if row["dataset"] == dataset and row["method"] == method]
            expected_n = 1 if method in SEEDLESS_METHODS else 3
            if len(selected) != expected_n:
                raise RuntimeError(f"summary cell missing: {dataset}/{method}")
            row: dict[str, Any] = {"dataset": dataset, "method": method, "n": expected_n}
            for metric in METRIC_FIELDS:
                values = [float(item[metric]) for item in selected]
                row[f"{metric}_mean"] = statistics.mean(values)
                row[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
            row["length_matched_kept_pairs"] = selected[0]["length_matched_kept_pairs"]
            row["length_matched_all_pairs"] = selected[0]["length_matched_all_pairs"]
            summary.append(row)
    if len(summary) != len(ALL_EVAL_METHODS) * 3:
        raise RuntimeError("summary grid incomplete")
    output_dir = PROJECT_ROOT / "analysis" / "eval_1p5b"
    output_dir.mkdir(parents=True, exist_ok=True)
    per_run_fields = ["dataset", "method", "seed", *METRIC_FIELDS, "length_matched_kept_pairs", "length_matched_all_pairs", "auroc_scope_statement"]
    _atomic_csv(output_dir / "per_run_metrics.csv", per_run_fields, per_run)
    summary_fields = ["dataset", "method", "n"] + [f"{metric}_{suffix}" for metric in METRIC_FIELDS for suffix in ("mean", "std")] + ["length_matched_kept_pairs", "length_matched_all_pairs"]
    _atomic_csv(output_dir / "summary_metrics.csv", summary_fields, summary)
    atomic_write_text(output_dir / "per_run_metrics.md", render_per_run_markdown(per_run))
    atomic_write_text(output_dir / "summary_metrics.md", render_summary_markdown(summary))
    result = {
        "status": "PASS",
        "schema_version": "SGLDSV_EVALUATION_1P5B_WO04A_CR14A_V1",
        "per_run_count": len(per_run),
        "summary_grid_rows": len(summary),
        "methods": list(ALL_EVAL_METHODS),
        "datasets": ["gsm8k", "math", "svamp"],
        "metrics": list(METRIC_FIELDS),
        "per_run": per_run,
        "summary": summary,
        "frozen_subsets": {
            **subset_state,
            "sha256_first_load": first_sha,
            "sha256_second_load": second_sha,
            "second_load_bitwise_reuse": True,
        },
        "protocol_sha256": frozen_state["protocol_sha256"],
        "training_manifest_sha256": frozen_state["training_manifest_sha256"],
        "pbrs_training_manifest_sha256": sha256_file(
            PROJECT_ROOT / "manifests" / "pbrs_training_1p5b_manifest.json"
        ),
        "score_hashes": score_hashes,
        "bootstrap_performed": False,
        "p_values_computed": False,
        "self_consistency_performed": False,
        "checkpoint_selection_from_test": False,
        "auroc_limitation": "candidate-level AUROC does not account for problem grouping and is not a primary metric",
    }
    atomic_write_json(output_dir / "evaluation_results.json", result)
    return result


def render_per_run_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# WO-04A · 1.5B per-run descriptive metrics with PBRS insertion",
        "",
        "No bootstrap or p-values. AUROC is candidate-level only and does not account for problem grouping.",
        "",
        "| Dataset | Method | Seed | Best@2 | Best@4 | Best@8 | Full | Pair-Macro | Pair-Micro | r_len | abs(r_len) | LM Pair | Coverage | AUROC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        seed = "null" if row["seed"] is None else str(row["seed"])
        lines.append(
            f"| {row['dataset']} | {row['method']} | {seed} | {row['best_at_2']:.6f} | "
            f"{row['best_at_4']:.6f} | {row['best_at_8']:.6f} | {row['best_at_full']:.6f} | "
            f"{row['pair_macro']:.6f} | {row['pair_micro']:.6f} | {row['length_corr_signed']:.6f} | {row['length_corr_abs']:.6f} | "
            f"{row['length_matched_pair_accuracy_macro']:.6f} | {row['length_matched_coverage']:.6f} | "
            f"{row['auroc_candidate']:.6f} |"
        )
    return "\n".join(lines) + "\n"


def render_summary_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# WO-04A · 1.5B descriptive summary with PBRS insertion (mean ± sample SD across seeds)",
        "",
        "CLUE and LDA-PBRS are seedless (`n=1`, SD=0). Best@8 is primary. No bootstrap or p-values.",
        "",
        "| Dataset | Method | n | Best@2 | Best@4 | Best@8 | Full | Pair-Macro | Pair-Micro | r_len | abs(r_len) | LM Pair | Coverage | AUROC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    short = {
        "best_at_2": "Best@2", "best_at_4": "Best@4", "best_at_8": "Best@8", "best_at_full": "Full",
        "pair_macro": "Pair-Macro", "pair_micro": "Pair-Micro", "length_corr_signed": "r_len", "length_corr_abs": "|r_len|",
        "length_matched_pair_accuracy_macro": "LM Pair", "length_matched_coverage": "Coverage", "auroc_candidate": "AUROC",
    }
    ordered = list(short)
    for row in rows:
        values = [f"{row[f'{metric}_mean']:.6f} ± {row[f'{metric}_std']:.6f}" for metric in ordered]
        lines.append(f"| {row['dataset']} | {row['method']} | {row['n']} | " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "> AUROC limitation: candidate-level AUROC does not account for problem grouping and is not a primary metric.",
            "",
        ]
    )
    return "\n".join(lines)
