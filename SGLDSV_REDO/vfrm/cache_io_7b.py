from __future__ import annotations

import hashlib
import json
import os
import random
import statistics
import time
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

from .formatting import tokenize_verifier_batch


HIDDEN_SIZE = 3584
NUM_BLOCKS = 28
CACHE_DTYPE = np.dtype("<f2")
LAYER21_GROUPS = (
    ("gsm8k", "train"),
    ("gsm8k", "val"),
    ("gsm8k", "test"),
    ("math", "train"),
    ("math", "val"),
    ("math", "test"),
    ("svamp", "test"),
)
CLUE_GROUPS = (
    ("gsm8k", "train"),
    ("gsm8k", "test"),
    ("math", "train"),
    ("math", "test"),
    ("svamp", "test"),
)


def now_utc() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def atomic_write_text(path: str | Path, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, target)


def atomic_write_bytes(path: str | Path, value: bytes) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)


def atomic_write_json(path: str | Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def atomic_save_npy(path: str | Path, array: np.ndarray) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_region(path: str | Path, start_byte: int, length: int) -> str:
    if start_byte < 0 or length < 0:
        raise ValueError("negative sha256 region")
    digest = hashlib.sha256()
    remaining = length
    with Path(path).open("rb") as handle:
        handle.seek(start_byte)
        while remaining:
            chunk = handle.read(min(8 * 1024 * 1024, remaining))
            if not chunk:
                raise IOError(f"short read hashing {path}: remaining={remaining}")
            digest.update(chunk)
            remaining -= len(chunk)
    return digest.hexdigest()


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    source = Path(path)
    with source.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception as exc:
                raise ValueError(f"{source}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{source}:{line_number}: row is not object")
            yield row


def load_canonical_rows(path: str | Path, dataset: str, split: str) -> list[dict[str, Any]]:
    required = {
        "dataset",
        "split",
        "problem_id",
        "candidate_index",
        "problem",
        "solution_text",
        "label",
    }
    rows: list[dict[str, Any]] = []
    keys: set[tuple[str, str, str, int]] = set()
    for row_number, row in enumerate(iter_jsonl(path)):
        missing = required.difference(row)
        if missing:
            raise ValueError(f"canonical row {row_number}: missing {sorted(missing)}")
        if row["dataset"] != dataset or row["split"] != split:
            raise ValueError(
                f"canonical row {row_number}: group mismatch "
                f"{row['dataset']}/{row['split']} != {dataset}/{split}"
            )
        if row["label"] not in (0, 1):
            raise ValueError(f"canonical row {row_number}: label is not 0/1")
        if not isinstance(row["solution_text"], str) or not row["solution_text"]:
            raise ValueError(f"canonical row {row_number}: empty solution_text")
        key = (dataset, split, json.dumps(row["problem_id"], sort_keys=True), int(row["candidate_index"]))
        if key in keys:
            raise ValueError(f"duplicate canonical key: {key}")
        keys.add(key)
        rows.append(row)
    return rows


def deterministic_sample_rows(group_id: str, candidate_count: int, count: int = 3) -> list[int]:
    if candidate_count < count:
        raise ValueError(f"{group_id}: fewer than {count} candidates")
    seed = int(hashlib.sha256(("WO06:" + group_id).encode()).hexdigest()[:16], 16)
    return sorted(random.Random(seed).sample(range(candidate_count), count))


def _write_candidate_meta(path: Path, rows: Sequence[dict[str, Any]], lengths: Sequence[int]) -> None:
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for index, (row, length) in enumerate(zip(rows, lengths)):
            item = {
                "row": index,
                "dataset": row["dataset"],
                "split": row["split"],
                "problem_id": row["problem_id"],
                "candidate_index": int(row["candidate_index"]),
                "label": int(row["label"]),
                "response_tokens": int(length),
            }
            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _ensure_raw_file(path: Path, expected_bytes: int) -> None:
    if path.exists():
        actual = path.stat().st_size
        if actual != expected_bytes:
            raise RuntimeError(f"cache file size mismatch: {path}: {actual} != {expected_bytes}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.truncate(expected_bytes)
        handle.flush()
        os.fsync(handle.fileno())


def plan_layer21_cache(
    *,
    canonical_path: Path,
    group_dir: Path,
    rows: Sequence[dict[str, Any]],
    tokenizer: Any,
    dataset: str,
    split: str,
    expected_candidates: int,
    expected_response_tokens: int,
    model_context: int,
    shard_size: int,
    token_batch_size: int = 256,
) -> dict[str, Any]:
    group_id = f"{dataset}_{split}"
    group_dir.mkdir(parents=True, exist_ok=True)
    (group_dir / "shards").mkdir(exist_ok=True)
    (group_dir / "validation").mkdir(exist_ok=True)
    layout_path = group_dir / "cache_layout.json"
    canonical_sha = sha256_file(canonical_path)
    if layout_path.is_file():
        layout = json.loads(layout_path.read_text(encoding="utf-8"))
        expected_fields = {
            "kind": "layer21",
            "group_id": group_id,
            "canonical_sha256": canonical_sha,
            "candidate_count": expected_candidates,
            "total_response_tokens": expected_response_tokens,
            "hidden_size": HIDDEN_SIZE,
            "dtype": "float16",
            "shard_size_candidates": shard_size,
        }
        mismatches = [
            f"{key}: {layout.get(key)!r} != {value!r}"
            for key, value in expected_fields.items()
            if layout.get(key) != value
        ]
        if mismatches:
            raise RuntimeError(f"{group_id}: existing cache layout conflict: " + "; ".join(mismatches))
        offsets_path = group_dir / "offsets.npy"
        meta_path = group_dir / "candidate_meta.jsonl"
        if sha256_file(offsets_path) != layout["files"]["offsets.npy"]["sha256"]:
            raise RuntimeError(f"{group_id}: offsets.npy hash mismatch")
        if sha256_file(meta_path) != layout["files"]["candidate_meta.jsonl"]["sha256"]:
            raise RuntimeError(f"{group_id}: candidate_meta.jsonl hash mismatch")
        offsets = np.load(offsets_path, allow_pickle=False)
        if offsets.shape != (expected_candidates + 1,) or int(offsets[-1]) != expected_response_tokens:
            raise RuntimeError(f"{group_id}: offsets shape/total mismatch")
        _ensure_raw_file(
            group_dir / "hidden.f16.mmap",
            expected_response_tokens * HIDDEN_SIZE * CACHE_DTYPE.itemsize,
        )
        return layout

    if len(rows) != expected_candidates:
        raise RuntimeError(f"{group_id}: canonical candidates={len(rows)} != WO-00={expected_candidates}")
    response_lengths: list[int] = []
    full_lengths: list[int] = []
    boundary_crossers = 0
    started = time.monotonic()
    for start in range(0, len(rows), token_batch_size):
        batch = rows[start : start + token_batch_size]
        encoded = tokenize_verifier_batch(
            tokenizer,
            [row["problem"] for row in batch],
            [row["solution_text"] for row in batch],
            model_context=model_context,
        )
        response_lengths.extend(encoded.response_lengths)
        full_lengths.extend(encoded.full_lengths)
        boundary_crossers += encoded.boundary_crossers
    total_response = int(sum(response_lengths))
    if total_response != expected_response_tokens:
        raise RuntimeError(
            f"{group_id}: response tokens={total_response} != WO-00={expected_response_tokens}; STOP"
        )
    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(np.asarray(response_lengths, dtype=np.int64))
    offsets_path = group_dir / "offsets.npy"
    meta_path = group_dir / "candidate_meta.jsonl"
    atomic_save_npy(offsets_path, offsets)
    _write_candidate_meta(meta_path, rows, response_lengths)
    shard_count = (len(rows) + shard_size - 1) // shard_size
    layout = {
        "schema_version": "SGLDSV_CACHE_V2_WO06_7B",
        "kind": "layer21",
        "group_id": group_id,
        "dataset": dataset,
        "split": split,
        "canonical_path": str(canonical_path),
        "canonical_sha256": canonical_sha,
        "candidate_count": len(rows),
        "total_response_tokens": total_response,
        "hidden_size": HIDDEN_SIZE,
        "shape": [total_response, HIDDEN_SIZE],
        "dtype": "float16",
        "model_context": model_context,
        "truncation": False,
        "empty_response_mask_count": 0,
        "boundary_crossing_tokens_excluded": boundary_crossers,
        "response_length": {
            "min": int(min(response_lengths)),
            "median": float(statistics.median(response_lengths)),
            "max": int(max(response_lengths)),
        },
        "full_length_max": int(max(full_lengths)),
        "shard_size_candidates": shard_size,
        "shard_count": shard_count,
        "sample_rows": deterministic_sample_rows(group_id + ":layer21", len(rows)),
        "token_planning_wall_seconds": time.monotonic() - started,
        "files": {
            "offsets.npy": {"sha256": sha256_file(offsets_path), "bytes": offsets_path.stat().st_size},
            "candidate_meta.jsonl": {"sha256": sha256_file(meta_path), "bytes": meta_path.stat().st_size},
        },
        "created_utc": now_utc(),
    }
    atomic_write_json(layout_path, layout)
    _ensure_raw_file(
        group_dir / "hidden.f16.mmap",
        total_response * HIDDEN_SIZE * CACHE_DTYPE.itemsize,
    )
    return layout


def plan_clue_cache(
    *,
    canonical_path: Path,
    group_dir: Path,
    layer21_group_dir: Path,
    rows: Sequence[dict[str, Any]],
    dataset: str,
    split: str,
    expected_candidates: int,
    expected_response_tokens: int,
    shard_size: int,
) -> dict[str, Any]:
    group_id = f"{dataset}_{split}"
    layer_layout = json.loads((layer21_group_dir / "cache_layout.json").read_text(encoding="utf-8"))
    if (
        layer_layout.get("candidate_count") != expected_candidates
        or layer_layout.get("total_response_tokens") != expected_response_tokens
        or layer_layout.get("canonical_sha256") != sha256_file(canonical_path)
    ):
        raise RuntimeError(f"{group_id}: CLUE plan disagrees with layer21 token plan")
    group_dir.mkdir(parents=True, exist_ok=True)
    (group_dir / "shards").mkdir(exist_ok=True)
    (group_dir / "validation").mkdir(exist_ok=True)
    layout_path = group_dir / "cache_layout.json"
    canonical_sha = layer_layout["canonical_sha256"]
    expected_fields = {
        "kind": "clue_endpoint_delta",
        "group_id": group_id,
        "canonical_sha256": canonical_sha,
        "candidate_count": expected_candidates,
        "total_response_tokens": expected_response_tokens,
        "hidden_size": HIDDEN_SIZE,
        "num_block_outputs": NUM_BLOCKS,
        "dtype": "float16",
        "shard_size_candidates": shard_size,
    }
    if layout_path.is_file():
        layout = json.loads(layout_path.read_text(encoding="utf-8"))
        mismatches = [
            f"{key}: {layout.get(key)!r} != {value!r}"
            for key, value in expected_fields.items()
            if layout.get(key) != value
        ]
        if mismatches:
            raise RuntimeError(f"{group_id}: existing CLUE layout conflict: " + "; ".join(mismatches))
        if sha256_file(group_dir / "candidate_meta.jsonl") != layout["files"]["candidate_meta.jsonl"]["sha256"]:
            raise RuntimeError(f"{group_id}: CLUE candidate_meta hash mismatch")
        _ensure_raw_file(
            group_dir / "features.f16.mmap",
            expected_candidates * NUM_BLOCKS * HIDDEN_SIZE * CACHE_DTYPE.itemsize,
        )
        return layout
    lengths = np.diff(np.load(layer21_group_dir / "offsets.npy", allow_pickle=False)).tolist()
    _write_candidate_meta(group_dir / "candidate_meta.jsonl", rows, lengths)
    shard_count = (len(rows) + shard_size - 1) // shard_size
    layout = {
        "schema_version": "SGLDSV_CACHE_V2_WO06_7B",
        **expected_fields,
        "dataset": dataset,
        "split": split,
        "canonical_path": str(canonical_path),
        "shape": [expected_candidates, NUM_BLOCKS, HIDDEN_SIZE],
        "feature": "last_response_block_output_minus_first_response_block_output",
        "embedding_layer_included": False,
        "truncation": False,
        "empty_response_mask_count": 0,
        "shard_count": shard_count,
        "sample_rows": deterministic_sample_rows(group_id + ":clue", len(rows)),
        "files": {
            "candidate_meta.jsonl": {
                "sha256": sha256_file(group_dir / "candidate_meta.jsonl"),
                "bytes": (group_dir / "candidate_meta.jsonl").stat().st_size,
            }
        },
        "created_utc": now_utc(),
    }
    atomic_write_json(layout_path, layout)
    _ensure_raw_file(
        group_dir / "features.f16.mmap",
        expected_candidates * NUM_BLOCKS * HIDDEN_SIZE * CACHE_DTYPE.itemsize,
    )
    return layout


def shard_bounds(layout: dict[str, Any], shard_index: int) -> tuple[int, int]:
    start = shard_index * int(layout["shard_size_candidates"])
    end = min(int(layout["candidate_count"]), start + int(layout["shard_size_candidates"]))
    if start >= end:
        raise IndexError(f"invalid shard index {shard_index}")
    return start, end


def shard_paths(group_dir: Path, shard_index: int) -> tuple[Path, Path]:
    stem = f"shard_{shard_index:05d}"
    return group_dir / "shards" / f"{stem}.running", group_dir / "shards" / f"{stem}.done"


def region_for_shard(
    kind: str,
    layout: dict[str, Any],
    group_dir: Path,
    start_row: int,
    end_row: int,
) -> tuple[Path, int, int]:
    if kind == "layer21":
        offsets = np.load(group_dir / "offsets.npy", allow_pickle=False, mmap_mode="r")
        start_item = int(offsets[start_row]) * HIDDEN_SIZE
        end_item = int(offsets[end_row]) * HIDDEN_SIZE
        return group_dir / "hidden.f16.mmap", start_item * 2, (end_item - start_item) * 2
    if kind == "clue_endpoint_delta":
        row_items = NUM_BLOCKS * HIDDEN_SIZE
        return (
            group_dir / "features.f16.mmap",
            start_row * row_items * 2,
            (end_row - start_row) * row_items * 2,
        )
    raise ValueError(f"unknown cache kind {kind}")


def verify_done_marker(group_dir: Path, layout: dict[str, Any], shard_index: int) -> bool:
    running, done = shard_paths(group_dir, shard_index)
    if not done.is_file():
        return False
    marker = json.loads(done.read_text(encoding="utf-8"))
    start, end = shard_bounds(layout, shard_index)
    if marker.get("shard_index") != shard_index or marker.get("row_start") != start or marker.get("row_end") != end:
        raise RuntimeError(f"{layout['group_id']}: malformed done marker {done}")
    data_path, byte_start, byte_length = region_for_shard(layout["kind"], layout, group_dir, start, end)
    actual = sha256_region(data_path, byte_start, byte_length)
    if actual != marker.get("range_sha256"):
        raise RuntimeError(f"{layout['group_id']}: completed shard hash mismatch: {done.name}")
    if running.exists():
        running.unlink()
    return True


def start_shard(group_dir: Path, layout: dict[str, Any], shard_index: int) -> tuple[int, int]:
    running, done = shard_paths(group_dir, shard_index)
    if done.exists():
        raise RuntimeError(f"refusing to overwrite completed shard: {done}")
    if running.exists():
        running.unlink()
    start, end = shard_bounds(layout, shard_index)
    atomic_write_json(
        running,
        {
            "status": "RUNNING_UNTRUSTED_UNTIL_DONE",
            "shard_index": shard_index,
            "row_start": start,
            "row_end": end,
            "started_utc": now_utc(),
            "resume_rule": "entire assigned range is overwritten before .done",
        },
    )
    return start, end


def finish_shard(
    group_dir: Path,
    layout: dict[str, Any],
    shard_index: int,
    *,
    wall_seconds: float,
    peak_memory_allocated: int,
    peak_memory_reserved: int,
) -> dict[str, Any]:
    running, done = shard_paths(group_dir, shard_index)
    start, end = shard_bounds(layout, shard_index)
    data_path, byte_start, byte_length = region_for_shard(layout["kind"], layout, group_dir, start, end)
    marker = {
        "status": "DONE",
        "shard_index": shard_index,
        "row_start": start,
        "row_end": end,
        "candidate_count": end - start,
        "data_file": data_path.name,
        "byte_start": byte_start,
        "byte_length": byte_length,
        "range_sha256": sha256_region(data_path, byte_start, byte_length),
        "wall_seconds": wall_seconds,
        "peak_memory_allocated_bytes": int(peak_memory_allocated),
        "peak_memory_reserved_bytes": int(peak_memory_reserved),
        "nonfinite_count": 0,
        "finished_utc": now_utc(),
    }
    atomic_write_json(done, marker)
    if running.exists():
        running.unlink()
    return marker


def progress_from_done(group_dir: Path, layout: dict[str, Any]) -> dict[str, Any]:
    done_markers: list[dict[str, Any]] = []
    for shard_index in range(int(layout["shard_count"])):
        _, done = shard_paths(group_dir, shard_index)
        if done.is_file():
            marker = json.loads(done.read_text(encoding="utf-8"))
            done_markers.append(marker)
    done_rows = sum(int(item["candidate_count"]) for item in done_markers)
    progress = {
        "status": "COMPLETE" if len(done_markers) == int(layout["shard_count"]) else "RUNNING",
        "kind": layout["kind"],
        "group_id": layout["group_id"],
        "done_shards": len(done_markers),
        "total_shards": int(layout["shard_count"]),
        "done_candidates": done_rows,
        "total_candidates": int(layout["candidate_count"]),
        "accumulated_wall_seconds": float(sum(float(item.get("wall_seconds", 0)) for item in done_markers)),
        "peak_memory_allocated_bytes": max(
            [int(item.get("peak_memory_allocated_bytes", 0)) for item in done_markers] or [0]
        ),
        "peak_memory_reserved_bytes": max(
            [int(item.get("peak_memory_reserved_bytes", 0)) for item in done_markers] or [0]
        ),
        "updated_utc": now_utc(),
    }
    atomic_write_json(group_dir / "progress.json", progress)
    return progress


def save_reference(group_dir: Path, row: int, value: np.ndarray) -> Path:
    path = group_dir / "validation" / f"row_{row:08d}.reference.f16.npy"
    value = np.asarray(value, dtype=CACHE_DTYPE)
    if path.exists():
        existing = np.load(path, allow_pickle=False)
        if existing.shape != value.shape or not np.array_equal(existing, value):
            raise RuntimeError(f"reference changed on resume: {path}")
    else:
        atomic_save_npy(path, value)
    return path


def _random_reread_checks(group_dir: Path, layout: dict[str, Any]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    if layout["kind"] == "layer21":
        offsets = np.load(group_dir / "offsets.npy", allow_pickle=False, mmap_mode="r")
        cache = np.memmap(
            group_dir / "hidden.f16.mmap",
            dtype=CACHE_DTYPE,
            mode="r",
            shape=(int(layout["total_response_tokens"]), HIDDEN_SIZE),
        )
        for row in layout["sample_rows"]:
            reference_path = group_dir / "validation" / f"row_{row:08d}.reference.f16.npy"
            reference = np.load(reference_path, allow_pickle=False)
            reread = np.asarray(cache[int(offsets[row]) : int(offsets[row + 1])])
            if reference.shape != reread.shape:
                raise RuntimeError(f"sample shape mismatch row={row}")
            diff = float(np.max(np.abs(reference.astype(np.float32) - reread.astype(np.float32))))
            bytewise_equal = reference.tobytes(order="C") == reread.tobytes(order="C")
            checks.append({"row": row, "shape": list(reread.shape), "max_abs_diff": diff, "bytewise_equal": bytewise_equal})
    else:
        cache = np.memmap(
            group_dir / "features.f16.mmap",
            dtype=CACHE_DTYPE,
            mode="r",
            shape=(int(layout["candidate_count"]), NUM_BLOCKS, HIDDEN_SIZE),
        )
        for row in layout["sample_rows"]:
            reference_path = group_dir / "validation" / f"row_{row:08d}.reference.f16.npy"
            reference = np.load(reference_path, allow_pickle=False)
            reread = np.asarray(cache[row])
            if reference.shape != reread.shape:
                raise RuntimeError(f"sample shape mismatch row={row}")
            diff = float(np.max(np.abs(reference.astype(np.float32) - reread.astype(np.float32))))
            bytewise_equal = reference.tobytes(order="C") == reread.tobytes(order="C")
            checks.append({"row": row, "shape": list(reread.shape), "max_abs_diff": diff, "bytewise_equal": bytewise_equal})
    if len(checks) != 3 or any(item["max_abs_diff"] != 0.0 or item["bytewise_equal"] is not True for item in checks):
        raise RuntimeError(f"{layout['group_id']}: random reread exact check failed")
    return checks


def finalize_cache(group_dir: Path, layout: dict[str, Any]) -> dict[str, Any]:
    manifest_path = group_dir / "cache_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for name, record in manifest.get("files", {}).items():
            path = group_dir / name
            if not path.is_file() or path.stat().st_size != int(record["bytes"]):
                raise RuntimeError(f"{layout['group_id']}: finalized file size/missing: {name}")
            if sha256_file(path) != record["sha256"]:
                raise RuntimeError(f"{layout['group_id']}: finalized cache hash mismatch: {name}")
        for record in manifest.get("reference_files", []):
            path = Path(record["path"])
            if not path.is_file() or sha256_file(path) != record["sha256"]:
                raise RuntimeError(f"{layout['group_id']}: reference hash mismatch: {path}")
        checks = _random_reread_checks(group_dir, layout)
        if manifest.get("random_reread_checks") != checks:
            raise RuntimeError(f"{layout['group_id']}: finalized reread audit changed")
        return manifest
    for shard_index in range(int(layout["shard_count"])):
        if not verify_done_marker(group_dir, layout, shard_index):
            raise RuntimeError(f"{layout['group_id']}: shard {shard_index} not complete")
    progress = progress_from_done(group_dir, layout)
    done_nonfinite = 0
    for shard_index in range(int(layout["shard_count"])):
        _running, done_path = shard_paths(group_dir, shard_index)
        done_nonfinite += int(json.loads(done_path.read_text(encoding="utf-8")).get("nonfinite_count", -1))
    if done_nonfinite != 0:
        raise RuntimeError(f"{layout['group_id']}: shard nonfinite count={done_nonfinite}")
    checks = _random_reread_checks(group_dir, layout)
    data_name = "hidden.f16.mmap" if layout["kind"] == "layer21" else "features.f16.mmap"
    file_names = [data_name, "candidate_meta.jsonl", "cache_layout.json", "progress.json"]
    if layout["kind"] == "layer21":
        file_names.append("offsets.npy")
    files = {
        name: {"bytes": (group_dir / name).stat().st_size, "sha256": sha256_file(group_dir / name)}
        for name in file_names
    }
    reference_files = []
    for row in layout["sample_rows"]:
        path = group_dir / "validation" / f"row_{row:08d}.reference.f16.npy"
        reference_files.append({"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    wall = float(progress["accumulated_wall_seconds"])
    manifest = {
        "status": "PASS",
        "schema_version": "SGLDSV_CACHE_V2_WO06_7B",
        "kind": layout["kind"],
        "group_id": layout["group_id"],
        "dataset": layout["dataset"],
        "split": layout["split"],
        "shape": layout["shape"],
        "dtype": "float16",
        "candidate_count": layout["candidate_count"],
        "total_response_tokens": layout["total_response_tokens"],
        "response_length": layout.get("response_length"),
        "shard_count": layout["shard_count"],
        "truncated_count": 0,
        "empty_response_mask_count": 0,
        "nonfinite_count": 0,
        "random_reread_checks": checks,
        "wall_seconds": wall,
        "throughput_candidates_per_second": (
            float(layout["candidate_count"]) / wall if wall > 0 else None
        ),
        "peak_memory_allocated_bytes": progress["peak_memory_allocated_bytes"],
        "peak_memory_reserved_bytes": progress["peak_memory_reserved_bytes"],
        "canonical_sha256": layout["canonical_sha256"],
        "files": files,
        "reference_files": reference_files,
        "finished_utc": now_utc(),
    }
    atomic_write_json(manifest_path, manifest)
    return manifest


def layer21_memmap(group_dir: Path, layout: dict[str, Any], mode: str = "r+") -> np.memmap:
    return np.memmap(
        group_dir / "hidden.f16.mmap",
        dtype=CACHE_DTYPE,
        mode=mode,
        shape=(int(layout["total_response_tokens"]), HIDDEN_SIZE),
    )


def clue_memmap(group_dir: Path, layout: dict[str, Any], mode: str = "r+") -> np.memmap:
    return np.memmap(
        group_dir / "features.f16.mmap",
        dtype=CACHE_DTYPE,
        mode=mode,
        shape=(int(layout["candidate_count"]), NUM_BLOCKS, HIDDEN_SIZE),
    )
