from __future__ import annotations

import json
import math
import statistics
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .sc_grouping import answer_group_key
from .wo06_config import (
    BASE_METHODS,
    BESTN_REPEATS,
    BESTN_VALUES,
    DATASETS,
    EXPECTED_CANDIDATES,
    EXPECTED_FROZEN_SUBSETS_SHA256,
    EXPECTED_FUSION_SUMMARY_ROWS,
    EXPECTED_PROBLEMS,
    EXPECTED_PROTOCOL_SHA256,
    FUSION_ALPHA,
    METRICS,
    PROJECT_ROOT,
    SCORE_FIELDS,
    SEEDLESS_METHODS,
    canonical_path,
    run_specs,
    score_path,
)
from .wo06_io import (
    atomic_save_npz,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    code_bundle_sha256,
    code_commit,
    problem_key,
    score_sidecar,
    sha256_file,
)


@dataclass(frozen=True)
class ProblemGroup:
    problem_id: Any
    problem_key: str
    rows: tuple[int, ...]
    labels: np.ndarray
    answer_groups: tuple[str, ...]
    subsets: dict[str, list[list[int]]]


@dataclass(frozen=True)
class DatasetBundle:
    dataset: str
    canonical_rows: list[dict[str, Any]]
    groups: list[ProblemGroup]


@dataclass(frozen=True)
class SubsetPlan:
    indices: np.ndarray
    labels: np.ndarray
    vote_norm: np.ndarray
    sc_expected: float


@dataclass(frozen=True)
class ProblemPlan:
    rows: np.ndarray
    repeats: tuple[tuple[SubsetPlan, ...], ...]
    full: SubsetPlan


def _load_input_lock() -> dict[str, Any]:
    path = PROJECT_ROOT / "manifests" / "wo06_score_input_lock.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("status") != "FROZEN" or value.get("score_file_count") != 69:
        raise RuntimeError("WO-06 input lock missing/incomplete")
    if value.get("frozen_subsets_sha256") != EXPECTED_FROZEN_SUBSETS_SHA256:
        raise RuntimeError("WO-06 input lock frozen-subset SHA mismatch")
    if value.get("protocol_sha256") != EXPECTED_PROTOCOL_SHA256:
        raise RuntimeError("WO-06 input lock protocol SHA mismatch")
    return value


def _iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise RuntimeError(f"{path}:{line_number}: JSONL row is not an object")
            yield row


def _load_bundle(dataset: str, frozen: dict[str, Any], lock: dict[str, Any]) -> DatasetBundle:
    path = canonical_path(dataset)
    canonical_hashes = lock.get("canonical_files", {})
    if canonical_hashes.get(str(path)) != sha256_file(path):
        raise RuntimeError(f"canonical input changed after lock: {path}")
    rows = list(_iter_jsonl(path))
    if len(rows) != EXPECTED_CANDIDATES[dataset]:
        raise RuntimeError(f"{dataset}: canonical candidate count mismatch")
    grouped: dict[str, list[int]] = defaultdict(list)
    values: dict[str, Any] = {}
    for row_index, row in enumerate(rows):
        if row.get("dataset") != dataset or row.get("split") != "test":
            raise RuntimeError(f"{dataset}: canonical dataset/split mismatch row={row_index}")
        label = int(row["label"])
        if label not in (0, 1):
            raise RuntimeError(f"{dataset}: invalid label row={row_index}")
        key = problem_key(row["problem_id"])
        grouped[key].append(row_index)
        values[key] = row["problem_id"]
    frozen_dataset = frozen["datasets"][dataset]
    frozen_by_key = {problem_key(row["problem_id"]): row for row in frozen_dataset["problems"]}
    if set(grouped) != set(frozen_by_key) or len(grouped) != EXPECTED_PROBLEMS[dataset]:
        raise RuntimeError(f"{dataset}: canonical/frozen problem identities mismatch")
    groups = []
    for key, candidate_rows in grouped.items():
        candidate_rows.sort(key=lambda index: int(rows[index]["candidate_index"]))
        indices = [int(rows[index]["candidate_index"]) for index in candidate_rows]
        if indices != list(range(len(indices))):
            raise RuntimeError(f"{dataset}: non-contiguous candidate_index problem={values[key]!r}")
        frozen_problem = frozen_by_key[key]
        if frozen_problem.get("candidate_count") != len(candidate_rows):
            raise RuntimeError(f"{dataset}: frozen candidate count mismatch problem={values[key]!r}")
        if frozen_problem.get("candidate_indices") != indices:
            raise RuntimeError(f"{dataset}: frozen candidate indices mismatch problem={values[key]!r}")
        for n in BESTN_VALUES:
            subsets = frozen_problem["subsets"][str(n)]
            if len(subsets) != BESTN_REPEATS:
                raise RuntimeError("frozen subset repeat count changed")
        groups.append(
            ProblemGroup(
                problem_id=values[key],
                problem_key=key,
                rows=tuple(candidate_rows),
                labels=np.asarray([int(rows[index]["label"]) for index in candidate_rows], dtype=np.int8),
                answer_groups=tuple(answer_group_key(rows[index]) for index in candidate_rows),
                subsets=frozen_problem["subsets"],
            )
        )
    if len(groups) != EXPECTED_PROBLEMS[dataset]:
        raise RuntimeError(f"{dataset}: problem count mismatch")
    return DatasetBundle(dataset=dataset, canonical_rows=rows, groups=groups)


def _load_scores(
    *,
    bundle: DatasetBundle,
    method: str,
    seed: int | None,
    lock: dict[str, Any],
) -> np.ndarray:
    path = score_path(bundle.dataset, method, seed)
    sidecar = score_sidecar(path)
    locked = lock["score_files"].get(str(path))
    locked_sidecar = lock["score_sidecars"].get(str(sidecar))
    if locked != sha256_file(path) or locked_sidecar != sha256_file(sidecar):
        raise RuntimeError(f"score or sidecar changed after WO-06 input lock: {path}")
    sidecar_value = json.loads(sidecar.read_text(encoding="utf-8"))
    if (
        sidecar_value.get("status") != "PASS"
        or sidecar_value.get("candidate_rows") != len(bundle.canonical_rows)
        or sidecar_value.get("method") != method
        or sidecar_value.get("seed") != seed
        or sidecar_value.get("score_file_sha256") != locked
    ):
        raise RuntimeError(f"invalid score sidecar identity/count: {path}")
    scores = np.empty(len(bundle.canonical_rows), dtype=np.float64)
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        header = json.loads(handle.readline())
        metadata = header.get("__metadata__")
        if not isinstance(metadata, dict) or metadata.get("protocol_frozen_sha256") != EXPECTED_PROTOCOL_SHA256:
            raise RuntimeError(f"score metadata/protocol missing: {path}")
        for count, line in enumerate(handle, 1):
            if count > len(bundle.canonical_rows):
                raise RuntimeError(f"score has extra candidate rows: {path}")
            row = json.loads(line)
            if tuple(row) != SCORE_FIELDS:
                raise RuntimeError(f"score fields mismatch: {path}:{count + 1}")
            expected = bundle.canonical_rows[count - 1]
            observed_key = (
                row["dataset"],
                row["split"],
                problem_key(row["problem_id"]),
                int(row["candidate_index"]),
            )
            expected_key = (
                bundle.dataset,
                "test",
                problem_key(expected["problem_id"]),
                int(expected["candidate_index"]),
            )
            if observed_key != expected_key or row["method"] != method or row["seed"] != seed:
                raise RuntimeError(f"score/canonical identity mismatch: {path}:{count + 1}")
            value = float(row["score"])
            if not math.isfinite(value):
                raise FloatingPointError(f"non-finite score: {path}:{count + 1}")
            scores[count - 1] = value
    if count != len(bundle.canonical_rows):
        raise RuntimeError(f"score candidate rows {count} != {len(bundle.canonical_rows)}: {path}")
    return scores


def _tie_expected(labels: np.ndarray, scores: np.ndarray) -> float:
    maximum = float(scores.max())
    return float(labels[scores == maximum].mean())


def pure_sc_expected(labels: np.ndarray, answer_groups: Sequence[str]) -> float:
    counts = Counter(answer_groups)
    maximum = max(counts.values())
    winners = [key for key, count in counts.items() if count == maximum]
    values = []
    for winner in winners:
        selected = np.asarray([index for index, key in enumerate(answer_groups) if key == winner])
        values.append(float(labels[selected].mean()))
    return float(np.mean(values))


def _minmax(values: np.ndarray) -> np.ndarray:
    low = float(values.min())
    high = float(values.max())
    if high <= low:
        return np.zeros_like(values, dtype=np.float64)
    return (values.astype(np.float64) - low) / (high - low)


def fused_expected(
    labels: np.ndarray,
    verifier_scores: np.ndarray,
    answer_groups: Sequence[str],
) -> float:
    counts = Counter(answer_groups)
    vote_share = np.asarray([counts[key] / len(answer_groups) for key in answer_groups], dtype=np.float64)
    combined = FUSION_ALPHA * _minmax(verifier_scores) + (1.0 - FUSION_ALPHA) * _minmax(vote_share)
    return _tie_expected(labels, combined)


def _make_subset_plan(group: ProblemGroup, indices: Sequence[int]) -> SubsetPlan:
    index_array = np.asarray(indices, dtype=np.int64)
    labels = group.labels[index_array]
    answers = [group.answer_groups[index] for index in indices]
    counts = Counter(answers)
    vote_share = np.asarray([counts[key] / len(answers) for key in answers], dtype=np.float64)
    return SubsetPlan(
        indices=index_array,
        labels=labels,
        vote_norm=_minmax(vote_share),
        sc_expected=pure_sc_expected(labels, answers),
    )


def prepare_problem_plan(group: ProblemGroup) -> ProblemPlan:
    repeats = tuple(
        tuple(_make_subset_plan(group, subset) for subset in group.subsets[str(n)])
        for n in BESTN_VALUES
    )
    full = _make_subset_plan(group, list(range(len(group.rows))))
    return ProblemPlan(rows=np.asarray(group.rows, dtype=np.int64), repeats=repeats, full=full)


def evaluate_plan(
    plan: ProblemPlan,
    global_scores: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray]:
    verifier = np.empty(4, dtype=np.float64) if global_scores is not None else None
    fused = np.empty(4, dtype=np.float64) if global_scores is not None else None
    sc = np.empty(4, dtype=np.float64)
    local_scores = global_scores[plan.rows] if global_scores is not None else None
    for metric_index, subset_plans in enumerate(plan.repeats):
        sc[metric_index] = float(np.mean([subset.sc_expected for subset in subset_plans]))
        if verifier is not None and fused is not None and local_scores is not None:
            verifier_values = []
            fused_values = []
            for subset in subset_plans:
                selected_scores = local_scores[subset.indices]
                verifier_values.append(_tie_expected(subset.labels, selected_scores))
                combined = FUSION_ALPHA * _minmax(selected_scores) + (1.0 - FUSION_ALPHA) * subset.vote_norm
                fused_values.append(_tie_expected(subset.labels, combined))
            verifier[metric_index] = float(np.mean(verifier_values))
            fused[metric_index] = float(np.mean(fused_values))
    sc[3] = plan.full.sc_expected
    if verifier is not None and fused is not None and local_scores is not None:
        full_scores = local_scores[plan.full.indices]
        verifier[3] = _tie_expected(plan.full.labels, full_scores)
        full_combined = FUSION_ALPHA * _minmax(full_scores) + (1.0 - FUSION_ALPHA) * plan.full.vote_norm
        fused[3] = _tie_expected(plan.full.labels, full_combined)
    return verifier, fused, sc


def evaluate_problem(
    group: ProblemGroup,
    global_scores: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray]:
    return evaluate_plan(prepare_problem_plan(group), global_scores)


def _group_audit(bundle: DatasetBundle) -> dict[str, Any]:
    answer_group_counts = []
    candidate_counts = []
    unparsed = 0
    conflicting = 0
    total_groups = 0
    parsed_candidates = 0
    for group in bundle.groups:
        by_answer: dict[str, list[int]] = defaultdict(list)
        for answer, label in zip(group.answer_groups, group.labels.tolist()):
            by_answer[answer].append(label)
            if answer.startswith("__UNPARSED__:"):
                unparsed += 1
            else:
                parsed_candidates += 1
        answer_group_counts.append(len(by_answer))
        candidate_counts.append(len(group.rows))
        total_groups += len(by_answer)
        conflicting += sum(1 for values in by_answer.values() if set(values) == {0, 1})
    def distribution(values: Sequence[int]) -> dict[str, float | int]:
        array = np.asarray(values, dtype=np.float64)
        return {"min": int(array.min()), "median": float(np.median(array)), "max": int(array.max())}
    return {
        "dataset": bundle.dataset,
        "candidates": len(bundle.canonical_rows),
        "problems": len(bundle.groups),
        "parsed_answer_key_candidates": parsed_candidates,
        "parsed_answer_key_coverage": parsed_candidates / len(bundle.canonical_rows),
        "unparsed_unique_candidate_groups": unparsed,
        "answer_groups": total_groups,
        "answer_groups_per_problem": distribution(answer_group_counts),
        "candidates_per_problem": distribution(candidate_counts),
        "conflicting_answer_groups": conflicting,
        "conflicting_answer_group_rate": conflicting / total_groups if total_groups else 0.0,
        "grouping_source": "WO-01 frozen canonical answer_key via vfrm.sc_grouping.answer_group_key",
        "math_equivalence_policy": (
            "exact match of WO-01 normalized boxed text; no symbolic equivalence"
            if bundle.dataset == "math"
            else None
        ),
    }


def _render_table(title: str, rows: list[dict[str, Any]], summary: bool) -> str:
    lines = [title, ""]
    if summary:
        lines.extend(
            [
                "| Dataset | Method | Variant | n | Best@2 | Best@4 | Best@8 | Full |",
                "|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in rows:
            values = [f"{row[f'{metric}_mean']:.6f} ± {row[f'{metric}_std']:.6f}" for metric in METRICS]
            lines.append(
                f"| {row['dataset']} | {row['method']} | {row['variant']} | {row['n']} | "
                + " | ".join(values)
                + " |"
            )
    else:
        lines.extend(
            [
                "| Dataset | Method | Variant | Seed | Best@2 | Best@4 | Best@8 | Full |",
                "|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in rows:
            seed = "null" if row["seed"] is None else str(row["seed"])
            lines.append(
                f"| {row['dataset']} | {row['method']} | {row['variant']} | {seed} | "
                + " | ".join(f"{row[metric]:.6f}" for metric in METRICS)
                + " |"
            )
    return "\n".join(lines) + "\n"


def _validate_wo04a_metric_parity(summary_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Use the accepted WO-04A table only as a parity oracle, never as a score source."""
    path = PROJECT_ROOT / "analysis" / "eval_7b" / "summary_metrics.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        accepted = list(csv.DictReader(handle))
    if len(accepted) != len(BASE_METHODS) * len(DATASETS):
        raise RuntimeError("accepted WO-06 descriptive summary is not 27 rows")
    accepted_map = {(row["dataset"], row["method"]): row for row in accepted}
    max_abs_diff = 0.0
    cells = 0
    for row in summary_rows:
        if row["variant"] != "verifier":
            continue
        prior = accepted_map.get((row["dataset"], row["method"]))
        if prior is None:
            raise RuntimeError(f"WO-04A parity cell missing: {row['dataset']}/{row['method']}")
        for metric in METRICS:
            for suffix in ("mean", "std"):
                diff = abs(float(row[f"{metric}_{suffix}"]) - float(prior[f"{metric}_{suffix}"]))
                max_abs_diff = max(max_abs_diff, diff)
                cells += 1
    if cells != len(BASE_METHODS) * len(DATASETS) * len(METRICS) * 2 or max_abs_diff > 1e-12:
        raise RuntimeError(f"WO-06 verifier metric parity failed: cells={cells} max_abs_diff={max_abs_diff}")
    return {
        "status": "PASS",
        "role": "validation oracle only; all WO-06 metrics were recomputed from the 69 score JSONL files",
        "path": str(path),
        "sha256": sha256_file(path),
        "cells_checked": cells,
        "max_abs_diff": max_abs_diff,
    }


def run_sc_fusion() -> dict[str, Any]:
    lock = _load_input_lock()
    frozen_path = PROJECT_ROOT / "analysis" / "frozen_subsets.json"
    if sha256_file(frozen_path) != EXPECTED_FROZEN_SUBSETS_SHA256:
        raise RuntimeError("frozen_subsets.json changed before SC fusion")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if frozen.get("repeats") != BESTN_REPEATS or frozen.get("n_values") != list(BESTN_VALUES):
        raise RuntimeError("frozen subset protocol mismatch")
    output_dir = PROJECT_ROOT / "analysis" / "sc_fusion_7b"
    output_dir.mkdir(parents=True, exist_ok=True)
    per_run_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    audits = []
    oracle_checks = []
    npz_arrays: dict[str, np.ndarray] = {}
    per_problem_index: dict[str, Any] = {"schema_version": "SGLDSV_SC_PER_PROBLEM_WO06_V1", "metrics": list(METRICS), "datasets": {}, "records": []}

    for dataset in DATASETS:
        bundle = _load_bundle(dataset, frozen, lock)
        audits.append(_group_audit(bundle))
        plans = [prepare_problem_plan(group) for group in bundle.groups]
        problem_ids = [group.problem_id for group in bundle.groups]
        per_problem_index["datasets"][dataset] = {"problem_ids": problem_ids, "problem_count": len(problem_ids)}
        sc_matrix = np.stack([evaluate_plan(plan, None)[2] for plan in plans], axis=0)
        sc_metrics = sc_matrix.mean(axis=0)
        sc_row = {"dataset": dataset, "method": "sc", "variant": "sc", "seed": None, **dict(zip(METRICS, sc_metrics.tolist()))}
        per_run_rows.append(sc_row)
        run_matrices: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
        for method, seed in run_specs():
            scores = _load_scores(bundle=bundle, method=method, seed=seed, lock=lock)
            verifier_matrix = np.empty((len(bundle.groups), 4), dtype=np.float64)
            fused_matrix = np.empty((len(bundle.groups), 4), dtype=np.float64)
            for problem_index, plan in enumerate(plans):
                verifier, fused, _sc = evaluate_plan(plan, scores)
                if verifier is None or fused is None:
                    raise RuntimeError("internal SC fusion matrix missing")
                verifier_matrix[problem_index] = verifier
                fused_matrix[problem_index] = fused
            for output_method, variant, matrix in (
                (method, "verifier", verifier_matrix),
                (f"{method}+sc", "fusion", fused_matrix),
            ):
                metrics = matrix.mean(axis=0)
                per_run_rows.append(
                    {"dataset": dataset, "method": output_method, "variant": variant, "seed": seed, **dict(zip(METRICS, metrics.tolist()))}
                )
                run_matrices[(output_method, variant)].append(matrix)
        run_matrices[("sc", "sc")].append(sc_matrix)

        for output_method in [*BASE_METHODS, *(f"{method}+sc" for method in BASE_METHODS), "sc"]:
            variant = "sc" if output_method == "sc" else "fusion" if output_method.endswith("+sc") else "verifier"
            selected_runs = [
                row for row in per_run_rows
                if row["dataset"] == dataset and row["method"] == output_method and row["variant"] == variant
            ]
            expected_n = 1 if output_method in {"sc", "clue", "lda_pbrs", "clue+sc", "lda_pbrs+sc"} else 3
            if len(selected_runs) != expected_n:
                raise RuntimeError(f"summary run count mismatch {dataset}/{output_method}")
            summary: dict[str, Any] = {"dataset": dataset, "method": output_method, "variant": variant, "n": expected_n}
            for metric in METRICS:
                values = [float(row[metric]) for row in selected_runs]
                summary[f"{metric}_mean"] = statistics.mean(values)
                summary[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
            summary_rows.append(summary)
            matrices = run_matrices[(output_method, variant)]
            mean_matrix = np.mean(np.stack(matrices, axis=0), axis=0)
            key = f"m{len(per_problem_index['records']):03d}"
            npz_arrays[key] = mean_matrix.astype(np.float64)
            per_problem_index["records"].append(
                {"npz_key": key, "dataset": dataset, "method": output_method, "variant": variant, "seed_aggregation": "mean_before_problem_bootstrap", "n_runs": len(matrices)}
            )

        oracle = float(np.mean([float(group.labels.max()) for group in bundle.groups]))
        sc_full = float(sc_metrics[3])
        if sc_full > oracle + 1e-12:
            raise RuntimeError(f"{dataset}: SC Best@Full exceeds pass@Full oracle")
        oracle_checks.append(
            {"dataset": dataset, "sc_best_at_full": sc_full, "pass_at_full_oracle": oracle, "sc_le_oracle": True, "oracle_definition": "problem correctness if any full-pool candidate label=1; WO-01 pass@16-compatible"}
        )

    if len(summary_rows) != EXPECTED_FUSION_SUMMARY_ROWS:
        raise RuntimeError(f"fusion summary rows {len(summary_rows)} != {EXPECTED_FUSION_SUMMARY_ROWS}")
    if len(per_run_rows) != 141:
        raise RuntimeError(f"fusion per-run rows {len(per_run_rows)} != 141")
    wo04a_metric_parity = _validate_wo04a_metric_parity(summary_rows)
    per_run_fields = ["dataset", "method", "variant", "seed", *METRICS]
    summary_fields = ["dataset", "method", "variant", "n"] + [f"{metric}_{suffix}" for metric in METRICS for suffix in ("mean", "std")]
    atomic_write_csv(output_dir / "per_run_best_metrics.csv", per_run_fields, per_run_rows)
    atomic_write_csv(output_dir / "fusion_summary.csv", summary_fields, summary_rows)
    atomic_write_text(output_dir / "per_run_best_metrics.md", _render_table("# WO-06 per-run Best@N / SC fusion", per_run_rows, False))
    atomic_write_text(output_dir / "fusion_summary.md", _render_table("# WO-06 7B SC/fusion descriptive summary", summary_rows, True))
    atomic_save_npz(output_dir / "per_problem_metrics.npz", **npz_arrays)
    atomic_write_json(output_dir / "per_problem_index.json", per_problem_index)
    atomic_write_json(output_dir / "answer_group_audit.json", {"status": "PASS", "datasets": audits, "math_cr09": "boxed normalized canonical text exact match; no symbolic equivalence"})
    atomic_write_json(output_dir / "sc_oracle_check.json", {"status": "PASS", "datasets": oracle_checks})
    deltas = []
    for dataset in DATASETS:
        for method in BASE_METHODS:
            base = next(row for row in summary_rows if row["dataset"] == dataset and row["method"] == method)
            fused = next(row for row in summary_rows if row["dataset"] == dataset and row["method"] == f"{method}+sc")
            deltas.append(
                {"dataset": dataset, "method": method, "base_best_at_8": base["best_at_8_mean"], "fused_best_at_8": fused["best_at_8_mean"], "delta_best_at_8": fused["best_at_8_mean"] - base["best_at_8_mean"]}
            )
    atomic_write_csv(output_dir / "fusion_best8_deltas.csv", ["dataset", "method", "base_best_at_8", "fused_best_at_8", "delta_best_at_8"], deltas)
    result = {
        "status": "PASS",
        "schema_version": "SGLDSV_SC_FUSION_WO06_V1",
        "summary_rows": len(summary_rows),
        "per_run_rows": len(per_run_rows),
        "datasets": list(DATASETS),
        "base_methods": list(BASE_METHODS),
        "output_methods_per_dataset": 19,
        "alpha": FUSION_ALPHA,
        "frozen_subsets_sha256": sha256_file(frozen_path),
        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "input_lock_sha256": sha256_file(PROJECT_ROOT / "manifests" / "wo06_score_input_lock.json"),
        "code_commit": code_commit(),
        "code_bundle_sha256": code_bundle_sha256(),
        "answer_group_audit": audits,
        "oracle_checks": oracle_checks,
        "fusion_best8_deltas": deltas,
        "wo04a_verifier_metric_parity": wo04a_metric_parity,
        "fusion_vote_normalization": "within each (problem, subset): minmax(vote_share); constant vector -> 0",
        "math_cr09": "exact match of WO-01 normalized boxed canonical answer_key; no symbolic equivalence",
        "self_consistency_grouping_rebuilt": False,
        "training_performed": False,
        "score_files_modified": False,
        "frozen_subsets_modified": False,
    }
    atomic_write_json(output_dir / "sc_fusion_results.json", result)
    return result
