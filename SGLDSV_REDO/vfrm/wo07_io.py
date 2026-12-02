from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .wo07_config import BEST_NS, FROZEN_SUBSETS_SHA256, PROJECT_ROOT, SCORE_FIELDS, SUBSET_REPEATS


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_json(path: Path, value: Any) -> None:
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def atomic_csv(path: Path, fields: Sequence[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RuntimeError(f"{path}:{number}: JSONL row is not an object")
            yield value


def load_canonical(path: Path) -> list[dict[str, Any]]:
    rows = list(iter_jsonl(path))
    required = {"dataset", "split", "problem_id", "candidate_index", "problem", "solution_text", "label", "answer_key"}
    for index, row in enumerate(rows):
        if not required.issubset(row) or row["split"] != "test" or int(row["label"]) not in (0, 1) or not row["solution_text"]:
            raise RuntimeError(f"invalid canonical row {path}:{index + 1}")
    return rows


def problem_key(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def grouped_rows(rows: Sequence[dict[str, Any]]) -> list[tuple[str, list[int]]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[problem_key(row["problem_id"])].append(index)
    return sorted(groups.items())


def load_frozen() -> dict[str, Any]:
    path = PROJECT_ROOT / "analysis" / "frozen_subsets.json"
    if sha256_file(path) != FROZEN_SUBSETS_SHA256:
        raise RuntimeError("frozen_subsets.json SHA256 drift")
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("repeats") != SUBSET_REPEATS or value.get("n_values") != list(BEST_NS):
        raise RuntimeError("frozen subset protocol mismatch")
    return value


def tie_expected(labels: np.ndarray, scores: np.ndarray) -> float:
    maximum = float(np.max(scores))
    return float(labels[scores == maximum].mean())


def per_problem_best(rows: Sequence[dict[str, Any]], scores: np.ndarray, frozen_dataset: dict[str, Any]) -> np.ndarray:
    if scores.shape != (len(rows),) or not np.isfinite(scores).all():
        raise RuntimeError("invalid scores")
    groups = dict(grouped_rows(rows))
    result = np.empty((len(frozen_dataset["problems"]), 4), dtype=np.float64)
    for pindex, problem in enumerate(frozen_dataset["problems"]):
        local = sorted(groups[problem_key(problem["problem_id"])], key=lambda i: int(rows[i]["candidate_index"]))
        labels = np.asarray([int(rows[i]["label"]) for i in local], dtype=np.int8)
        local_scores = scores[local]
        for nindex, n in enumerate(BEST_NS):
            values = [tie_expected(labels[np.asarray(subset)], local_scores[np.asarray(subset)]) for subset in problem["subsets"][str(n)]]
            result[pindex, nindex] = float(np.mean(values))
        result[pindex, 3] = tie_expected(labels, local_scores)
    return result


def pair_metrics(rows: Sequence[dict[str, Any]], scores: np.ndarray, lengths: np.ndarray) -> dict[str, float]:
    macro = []
    matched_macro = []
    total_value = total_pairs = matched_pairs = 0.0
    for _key, indices in grouped_rows(rows):
        positive = [i for i in indices if int(rows[i]["label"]) == 1]
        negative = [i for i in indices if int(rows[i]["label"]) == 0]
        if not positive or not negative:
            continue
        values = []
        matched = []
        for left in positive:
            for right in negative:
                delta = float(scores[left] - scores[right])
                value = 1.0 if delta > 0 else 0.0 if delta < 0 else 0.5
                values.append(value)
                total_value += value
                total_pairs += 1
                relative = abs(float(lengths[left] - lengths[right])) / max(float(lengths[left]), float(lengths[right]))
                if relative <= 0.10:
                    matched.append(value)
                    matched_pairs += 1
        macro.append(float(np.mean(values)))
        if matched:
            matched_macro.append(float(np.mean(matched)))
    return {
        "pair_macro": float(np.mean(macro)),
        "pair_micro": float(total_value / total_pairs),
        "length_matched_pair_macro": float(np.mean(matched_macro)) if matched_macro else float("nan"),
        "length_matched_coverage": float(matched_pairs / total_pairs),
        "pair_count": int(total_pairs),
        "length_matched_pair_count": int(matched_pairs),
    }


def pearson(scores: np.ndarray, lengths: np.ndarray) -> float:
    left = scores.astype(np.float64) - float(scores.mean())
    right = lengths.astype(np.float64) - float(lengths.mean())
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return 0.0 if denominator == 0 else float(np.dot(left, right) / denominator)


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    positives = labels == 1
    n_pos = int(positives.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def read_score(path: Path, rows: Sequence[dict[str, Any]], method: str, seed: int | None) -> np.ndarray:
    result = np.empty(len(rows), dtype=np.float64)
    with path.open("r", encoding="utf-8") as handle:
        header = json.loads(handle.readline())
        if not isinstance(header.get("__metadata__"), dict):
            raise RuntimeError(f"missing score header: {path}")
        count = 0
        for count, line in enumerate(handle, 1):
            if count > len(rows):
                raise RuntimeError(f"extra score row: {path}")
            item = json.loads(line)
            expected = rows[count - 1]
            if tuple(item) != SCORE_FIELDS:
                raise RuntimeError(f"score schema mismatch: {path}:{count + 1}")
            if (
                item["dataset"] != expected["dataset"] or item["split"] != "test"
                or problem_key(item["problem_id"]) != problem_key(expected["problem_id"])
                or int(item["candidate_index"]) != int(expected["candidate_index"])
                or item["method"] != method or item["seed"] != seed
            ):
                raise RuntimeError(f"score identity mismatch: {path}:{count + 1}")
            result[count - 1] = float(item["score"])
    if count != len(rows) or not np.isfinite(result).all():
        raise RuntimeError(f"score count/finite mismatch: {path}")
    return result


def holm_adjust(raw: Sequence[float]) -> list[float]:
    order = sorted(range(len(raw)), key=lambda i: raw[i])
    output = [0.0] * len(raw)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(raw) - rank) * float(raw[index])))
        output[index] = running
    return output


def two_sided_p(draws: np.ndarray) -> float:
    return min(1.0, 2.0 * min(float(np.mean(draws <= 0)), float(np.mean(draws >= 0))))
