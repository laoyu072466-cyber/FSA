from __future__ import annotations

import hashlib
import json
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from .cache_io_7b import HIDDEN_SIZE, atomic_save_npy, atomic_write_json, sha256_file
from .formatting import tokenize_verifier_batch


PAIR_CAP_PER_PROBLEM = 256
MARKER_RADIUS = 2


def _problem_key(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class PairRecord:
    positive_row: int
    negative_row: int
    problem_key: str


def build_problem_pairs(
    metadata: Sequence[dict[str, Any]],
    *,
    seed: int,
    cap: int = PAIR_CAP_PER_PROBLEM,
) -> tuple[list[PairRecord], dict[str, Any]]:
    grouped: dict[str, dict[int, list[int]]] = defaultdict(lambda: {0: [], 1: []})
    for row, item in enumerate(metadata):
        label = int(item["label"])
        if label not in (0, 1):
            raise ValueError(f"metadata row={row}: label not 0/1")
        grouped[_problem_key(item["problem_id"])][label].append(row)
    pairs: list[PairRecord] = []
    problem_pair_counts: dict[str, int] = {}
    mixed = 0
    all_correct = 0
    all_wrong = 0
    capped = 0
    uncapped_total = 0
    for problem_key in sorted(grouped):
        positives = grouped[problem_key][1]
        negatives = grouped[problem_key][0]
        if not positives:
            all_wrong += 1
            continue
        if not negatives:
            all_correct += 1
            continue
        mixed += 1
        cartesian = [(positive, negative) for positive in positives for negative in negatives]
        uncapped_total += len(cartesian)
        if len(cartesian) > cap:
            digest = hashlib.sha256(f"{seed}:{problem_key}".encode("utf-8")).digest()
            local_seed = int.from_bytes(digest[:8], "big")
            selected = sorted(random.Random(local_seed).sample(range(len(cartesian)), cap))
            cartesian = [cartesian[index] for index in selected]
            capped += 1
        problem_pair_counts[problem_key] = len(cartesian)
        pairs.extend(PairRecord(pos, neg, problem_key) for pos, neg in cartesian)
    if not pairs:
        raise RuntimeError("pair dataset is empty")
    return pairs, {
        "seed": seed,
        "cap_per_problem": cap,
        "problem_count": len(grouped),
        "mixed_problem_count": mixed,
        "all_correct_problem_count": all_correct,
        "all_wrong_problem_count": all_wrong,
        "capped_problem_count": capped,
        "uncapped_pair_count": uncapped_total,
        "final_pair_count": len(pairs),
        "problem_pair_counts": problem_pair_counts,
    }


class HiddenCacheDataset:
    def __init__(self, group_dir: str | Path):
        self.group_dir = Path(group_dir)
        manifest_path = self.group_dir / "cache_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"cache manifest missing: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("status") != "PASS" or self.manifest.get("kind") != "layer21":
            raise RuntimeError(f"cache is not completed layer21: {self.group_dir}")
        if self.manifest.get("dtype") != "float16":
            raise RuntimeError("layer21 cache dtype is not float16")
        self.offsets = np.load(self.group_dir / "offsets.npy", allow_pickle=False, mmap_mode="r")
        self.metadata = [json.loads(line) for line in (self.group_dir / "candidate_meta.jsonl").read_text(encoding="utf-8").splitlines() if line]
        candidate_count = int(self.manifest["candidate_count"])
        total_tokens = int(self.manifest["total_response_tokens"])
        if len(self.metadata) != candidate_count or self.offsets.shape != (candidate_count + 1,):
            raise RuntimeError("cache metadata/offset count mismatch")
        if int(self.offsets[-1]) != total_tokens:
            raise RuntimeError("cache offsets total mismatch")
        self.hidden = np.memmap(
            self.group_dir / "hidden.f16.mmap",
            dtype=np.dtype("<f2"),
            mode="r",
            shape=(total_tokens, HIDDEN_SIZE),
        )
        self.lengths = np.diff(self.offsets).astype(np.int64)
        if np.any(self.lengths <= 0):
            raise RuntimeError("cache contains empty response")

    def __len__(self) -> int:
        return len(self.metadata)

    def candidate_key(self, row: int) -> tuple[str, str, str, int]:
        item = self.metadata[row]
        return (
            str(item["dataset"]),
            str(item["split"]),
            _problem_key(item["problem_id"]),
            int(item["candidate_index"]),
        )

    def sequence(self, row: int) -> np.ndarray:
        start, end = int(self.offsets[row]), int(self.offsets[row + 1])
        return np.asarray(self.hidden[start:end])


class MarkerSupportStore:
    def __init__(self, directory: str | Path, expected_cache: HiddenCacheDataset):
        self.directory = Path(directory)
        manifest_path = self.directory / "support_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"HSTV support manifest missing: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("status") != "PASS":
            raise RuntimeError("HSTV support manifest is not PASS")
        for name, record in self.manifest.get("files", {}).items():
            path = self.directory / name
            if not path.is_file() or sha256_file(path) != record.get("sha256"):
                raise RuntimeError(f"HSTV support file/hash mismatch: {path}")
        self.offsets = np.load(self.directory / "transition_offsets.npy", allow_pickle=False, mmap_mode="r")
        if self.offsets.shape != (len(expected_cache) + 1,):
            raise RuntimeError("HSTV transition offsets candidate count mismatch")
        total = int(self.offsets[-1])
        self.support = np.memmap(
            self.directory / "support.u8.mmap", dtype=np.uint8, mode="r", shape=(total,)
        )
        if self.manifest.get("candidate_meta_sha256") != sha256_file(expected_cache.group_dir / "candidate_meta.jsonl"):
            raise RuntimeError("HSTV support candidate-key alignment hash mismatch")

    def candidate(self, row: int) -> np.ndarray:
        start, end = int(self.offsets[row]), int(self.offsets[row + 1])
        return np.asarray(self.support[start:end], dtype=np.bool_)


def collate_candidates(
    cache: HiddenCacheDataset,
    rows: Sequence[int],
    support_store: MarkerSupportStore | None = None,
) -> tuple[Any, Any, Any | None]:
    import torch

    if not rows:
        raise ValueError("cannot collate empty candidate list")
    lengths = [int(cache.lengths[row]) for row in rows]
    maximum = max(lengths)
    H = torch.zeros((len(rows), maximum, HIDDEN_SIZE), dtype=torch.float32)
    mask = torch.zeros((len(rows), maximum), dtype=torch.bool)
    transition_support = (
        torch.zeros((len(rows), max(maximum - 1, 0)), dtype=torch.bool)
        if support_store is not None
        else None
    )
    for batch_row, (row, length) in enumerate(zip(rows, lengths)):
        value = np.array(cache.sequence(row), dtype=np.float32, copy=True)
        H[batch_row, :length] = torch.from_numpy(value)
        mask[batch_row, :length] = True
        if support_store is not None:
            support = support_store.candidate(row)
            if len(support) != max(length - 1, 0):
                raise RuntimeError(f"HSTV support length mismatch for row={row}")
            if len(support):
                transition_support[batch_row, : len(support)] = torch.from_numpy(
                    np.array(support, dtype=np.bool_, copy=True)
                )
    return H, mask, transition_support


def token_is_hstv_marker(decoded: str) -> bool:
    value = decoded.lower()
    stripped = value.strip()
    return any(
        (
            "\n" in value,
            "=" in value,
            "####" in value,
            "answer" in value,
            "final" in value,
            "therefore" in value,
            "thus" in value,
            "hence" in value,
            stripped == "so",
            stripped == "then",
            any(character.isdigit() and character.isascii() for character in value),
            any(symbol in value for symbol in ("+", "-", "*", "/", "×", "÷")),
        )
    )


def transition_support_from_token_markers(markers: Sequence[bool], radius: int = 2) -> np.ndarray:
    if len(markers) < 2:
        return np.zeros((0,), dtype=np.bool_)
    marker_array = np.asarray(markers, dtype=np.bool_)
    transition = marker_array[:-1] | marker_array[1:]
    support = np.zeros_like(transition)
    for shift in range(-radius, radius + 1):
        if shift < 0:
            support[:shift] |= transition[-shift:]
        elif shift > 0:
            support[shift:] |= transition[:-shift]
        else:
            support |= transition
    if not bool(support.any()):
        support[:] = True
    return support


def _iter_canonical(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: non-object canonical row")
            yield row


def build_marker_support_cache(
    *,
    canonical_path: Path,
    hidden_cache: HiddenCacheDataset,
    tokenizer: Any,
    output_dir: Path,
    token_batch_size: int = 128,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "support_manifest.json"
    meta_sha = sha256_file(hidden_cache.group_dir / "candidate_meta.jsonl")
    canonical_sha = sha256_file(canonical_path)
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("canonical_sha256") != canonical_sha or manifest.get("candidate_meta_sha256") != meta_sha:
            raise RuntimeError("existing HSTV support cache conflicts with canonical/hidden cache")
        for name, record in manifest["files"].items():
            path = output_dir / name
            if not path.is_file() or sha256_file(path) != record["sha256"]:
                raise RuntimeError(f"HSTV support hash mismatch: {path}")
        return manifest
    rows = list(_iter_canonical(canonical_path))
    if len(rows) != len(hidden_cache):
        raise RuntimeError("canonical/cache candidate count mismatch for HSTV support")
    for index, (row, meta) in enumerate(zip(rows, hidden_cache.metadata)):
        canonical_key = (
            str(row["dataset"]), str(row["split"]), _problem_key(row["problem_id"]), int(row["candidate_index"])
        )
        if canonical_key != hidden_cache.candidate_key(index):
            raise RuntimeError(f"canonical/cache key mismatch at row={index}")
    transition_lengths = np.maximum(hidden_cache.lengths - 1, 0)
    transition_offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    transition_offsets[1:] = np.cumsum(transition_lengths)
    atomic_save_npy(output_dir / "transition_offsets.npy", transition_offsets)
    support_path = output_dir / "support.u8.mmap"
    support_tmp = support_path.with_name(f".{support_path.name}.tmp.{os.getpid()}")
    with support_tmp.open("xb") as handle:
        handle.truncate(int(transition_offsets[-1]))
    support_mmap = np.memmap(
        support_tmp, dtype=np.uint8, mode="r+", shape=(int(transition_offsets[-1]),)
    )
    key_path = output_dir / "candidate_keys.jsonl"
    key_tmp = key_path.with_name(f".{key_path.name}.tmp.{os.getpid()}")
    decoded_token_cache: dict[int, str] = {}
    fallback_candidates = 0
    marked_transition_count = 0
    with key_tmp.open("w", encoding="utf-8", newline="\n") as key_handle:
        for batch_start in range(0, len(rows), token_batch_size):
            batch_rows = rows[batch_start : batch_start + token_batch_size]
            encoded = tokenize_verifier_batch(
                tokenizer,
                [row["problem"] for row in batch_rows],
                [row["solution_text"] for row in batch_rows],
                model_context=4096,
            )
            for local_index, row in enumerate(batch_rows):
                global_row = batch_start + local_index
                response_ids = encoded.input_ids[local_index][encoded.response_mask[local_index]].tolist()
                if len(response_ids) != int(hidden_cache.lengths[global_row]):
                    raise RuntimeError(f"HSTV tokenizer/cache response length mismatch row={global_row}")
                decoded = []
                for token_id in response_ids:
                    token_id = int(token_id)
                    if token_id not in decoded_token_cache:
                        decoded_token_cache[token_id] = tokenizer.decode(
                            [token_id],
                            skip_special_tokens=False,
                            clean_up_tokenization_spaces=False,
                        )
                    decoded.append(decoded_token_cache[token_id])
                markers = [token_is_hstv_marker(value) for value in decoded]
                raw_transition = (
                    np.asarray(markers[:-1], dtype=np.bool_) | np.asarray(markers[1:], dtype=np.bool_)
                    if len(markers) >= 2
                    else np.zeros((0,), dtype=np.bool_)
                )
                if len(raw_transition) and not bool(raw_transition.any()):
                    fallback_candidates += 1
                support = transition_support_from_token_markers(markers, radius=MARKER_RADIUS)
                start, end = int(transition_offsets[global_row]), int(transition_offsets[global_row + 1])
                if len(support) != end - start:
                    raise RuntimeError("transition support internal length mismatch")
                support_mmap[start:end] = support.astype(np.uint8)
                marked_transition_count += int(support.sum())
                key_handle.write(
                    json.dumps(
                        {
                            "row": global_row,
                            "dataset": row["dataset"],
                            "split": row["split"],
                            "problem_id": row["problem_id"],
                            "candidate_index": int(row["candidate_index"]),
                            "response_tokens": len(response_ids),
                            "supported_transitions": int(support.sum()),
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
        key_handle.flush()
        os.fsync(key_handle.fileno())
    os.replace(key_tmp, key_path)
    support_mmap.flush()
    del support_mmap
    os.replace(support_tmp, support_path)
    files = {}
    for name in ("transition_offsets.npy", "support.u8.mmap", "candidate_keys.jsonl"):
        path = output_dir / name
        files[name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    manifest = {
        "status": "PASS",
        "schema_version": "SGLDSV_HSTV_SUPPORT_V1",
        "canonical_path": str(canonical_path),
        "canonical_sha256": canonical_sha,
        "hidden_cache_dir": str(hidden_cache.group_dir),
        "candidate_meta_sha256": meta_sha,
        "candidate_count": len(rows),
        "total_response_tokens": int(hidden_cache.lengths.sum()),
        "total_transitions": int(transition_offsets[-1]),
        "supported_transition_count": marked_transition_count,
        "fallback_candidate_count": fallback_candidates,
        "marker_rules": 12,
        "radius": MARKER_RADIUS,
        "single_token_decode": True,
        "files": files,
    }
    atomic_write_json(manifest_path, manifest)
    return manifest
