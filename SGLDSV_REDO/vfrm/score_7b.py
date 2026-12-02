from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from .cache_io_7b import atomic_write_json, sha256_file
from .heads import HSTV_METHODS, attach_transition_support, create_head
from .pair_dataset_7b import (
    HiddenCacheDataset,
    MarkerSupportStore,
    build_marker_support_cache,
    collate_candidates,
)
from .wo06_config import (
    BACKBONE,
    EXPECTED_TEST_COUNTS,
    METHODS,
    PROJECT_ROOT,
    RELEASE_ID,
    SCORE_FIELDS,
    SEEDS,
    canonical,
    clue_cache,
    layer_cache,
    score_path,
    support_cache,
)


def _stable_problem_id(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _code_bundle_sha256() -> str:
    paths = [
        PROJECT_ROOT / "vfrm" / name
        for name in (
            "heads.py", "pair_dataset_7b.py", "score_7b.py", "evaluate_7b.py",
            "wo06_config.py", "pbrs_7b.py", "train_7b.py", "clue_7b.py",
        )
    ] + [
        PROJECT_ROOT / "scripts" / "15_train_main_7b.py",
        PROJECT_ROOT / "scripts" / "16_train_pbrs_7b.py",
        PROJECT_ROOT / "scripts" / "17_score_7b.py",
        PROJECT_ROOT / "scripts" / "18_evaluate_7b.py",
    ]
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(PROJECT_ROOT)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _code_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        value = result.stdout.strip()
        if len(value) == 40 and all(character in "0123456789abcdef" for character in value.lower()):
            return value
    except (OSError, subprocess.SubprocessError):
        pass
    return f"NO_GIT_REPOSITORY:{RELEASE_ID}"


def load_frozen_training_state() -> dict[str, Any]:
    protocol_path = PROJECT_ROOT / "configs" / "protocol_frozen.json"
    training_manifest_path = PROJECT_ROOT / "manifests" / "training_7b_manifest.json"
    if not protocol_path.is_file() or not training_manifest_path.is_file():
        raise FileNotFoundError("WO-06/TRAIN protocol or training manifest missing")
    protocol_sha = sha256_file(protocol_path)
    manifest = json.loads(training_manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "PASS":
        raise RuntimeError("WO-06/TRAIN training manifest is not PASS")
    if manifest.get("protocol_sha256") != protocol_sha:
        raise RuntimeError("WO-06/TRAIN manifest protocol sha256 differs from current protocol")
    artifact_hashes: dict[str, str] = {}
    for record in manifest.get("run_artifacts", []):
        if record.get("kind") == "best_checkpoint":
            artifact_hashes[str(Path(record["path"]).resolve())] = record["sha256"]
    if len(artifact_hashes) != len(METHODS) * 2 * len(SEEDS):
        raise RuntimeError(f"WO-06/TRAIN manifest best checkpoint count != 36: {len(artifact_hashes)}")
    clue_hashes = {
        family: value["sha256"] for family, value in manifest.get("clue_checkpoints", {}).items()
    }
    if set(clue_hashes) != {"gsm8k", "math"}:
        raise RuntimeError("WO-06/TRAIN manifest lacks two CLUE centroids")
    return {
        "protocol_path": protocol_path,
        "protocol_sha256": protocol_sha,
        "training_manifest_path": training_manifest_path,
        "training_manifest_sha256": sha256_file(training_manifest_path),
        "artifact_hashes": artifact_hashes,
        "clue_hashes": clue_hashes,
        "code_commit": _code_commit(),
        "code_release": RELEASE_ID,
        "code_bundle_sha256": _code_bundle_sha256(),
    }


def _validate_checkpoint(
    *,
    path: Path,
    family: str,
    method: str,
    seed: int,
    frozen: dict[str, Any],
) -> dict[str, Any]:
    resolved = str(path.resolve())
    expected_sha = frozen["artifact_hashes"].get(resolved)
    if expected_sha is None:
        raise RuntimeError(f"best checkpoint is not frozen in WO-06/TRAIN manifest: {path}")
    actual_sha = sha256_file(path)
    if actual_sha != expected_sha:
        raise RuntimeError(f"best checkpoint sha256 mismatch: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    expected = (family, method, seed, frozen["protocol_sha256"])
    observed = (
        checkpoint.get("family"),
        checkpoint.get("method"),
        checkpoint.get("seed"),
        checkpoint.get("protocol_sha256"),
    )
    if observed != expected:
        raise RuntimeError(f"checkpoint identity/protocol mismatch: {path}: {observed} != {expected}")
    if "head_state_dict" not in checkpoint:
        raise RuntimeError(f"checkpoint lacks head_state_dict: {path}")
    return {"checkpoint": checkpoint, "sha256": actual_sha}


def _score_manifest_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".manifest.json")


def _existing_score_valid(
    *,
    path: Path,
    dataset: str,
    method: str,
    seed: int | None,
    candidate_count: int,
    candidate_meta_sha256: str,
    source_sha256: str,
    cache_data_sha256: str,
    frozen: dict[str, Any],
) -> bool:
    sidecar = _score_manifest_path(path)
    if not path.is_file() and not sidecar.is_file():
        return False
    if path.is_file() and not sidecar.is_file():
        # A crash can occur after the atomic score rename and before its sidecar.
        # This WO-06-owned orphan is not accepted and will be recomputed atomically.
        return False
    if not path.is_file() or not sidecar.is_file():
        raise RuntimeError(f"partial score artifact; refusing silent overwrite: {path}")
    manifest = json.loads(sidecar.read_text(encoding="utf-8"))
    expected = {
        "status": "PASS",
        "dataset": dataset,
        "split": "test",
        "method": method,
        "seed": seed,
        "candidate_rows": candidate_count,
        "candidate_meta_sha256": candidate_meta_sha256,
        "source_sha256": source_sha256,
        "cache_data_sha256": cache_data_sha256,
        "protocol_sha256": frozen["protocol_sha256"],
        "code_bundle_sha256": frozen["code_bundle_sha256"],
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise RuntimeError(f"existing score manifest conflict {path}: {key}")
    if manifest.get("score_file_sha256") != sha256_file(path):
        raise RuntimeError(f"existing score sha256 mismatch: {path}")
    return True


def _write_score_file(
    *,
    path: Path,
    metadata: list[dict[str, Any]],
    dataset: str,
    method: str,
    seed: int | None,
    scores: np.ndarray,
    source_kind: str,
    source_path: Path,
    source_sha256: str,
    candidate_meta_sha256: str,
    cache_data_path: Path,
    cache_data_sha256: str,
    family: str,
    zero_shot: bool,
    frozen: dict[str, Any],
    wall_seconds: float,
) -> dict[str, Any]:
    if scores.shape != (len(metadata),) or not np.isfinite(scores).all():
        raise RuntimeError(f"invalid score vector for {dataset}/{method}/{seed}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    header = {
        "__metadata__": {
            "schema_version": "SGLDSV_SCORE_JSONL_V2_WO04",
            "candidate_row_fields": list(SCORE_FIELDS),
            "code_commit": frozen["code_commit"],
            "code_release": frozen["code_release"],
            "code_bundle_sha256": frozen["code_bundle_sha256"],
            "source_kind": source_kind,
            "source_path": str(source_path),
            "source_sha256": source_sha256,
            "checkpoint_sha256": source_sha256 if source_kind == "wo03_best_checkpoint" else None,
            "centroid_sha256": source_sha256 if source_kind == "wo03_clue_train_only_centroid" else None,
            "protocol_frozen_sha256": frozen["protocol_sha256"],
            "wo03_training_manifest_sha256": frozen["training_manifest_sha256"],
            "candidate_meta_sha256": candidate_meta_sha256,
            "cache_data_path": str(cache_data_path),
            "cache_data_sha256": cache_data_sha256,
            "backbone": BACKBONE,
            "dataset_family_head": family,
            "zero_shot_transfer": zero_shot,
            "candidate_rows": len(metadata),
            "test_driven_selection": False,
            "retraining": False,
            "self_consistency": False,
        }
    }
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(header, ensure_ascii=False, separators=(",", ":")) + "\n")
        for item, score in zip(metadata, scores):
            row = {
                "dataset": dataset,
                "split": "test",
                "problem_id": item["problem_id"],
                "candidate_index": int(item["candidate_index"]),
                "method": method,
                "seed": seed,
                "score": float(score),
            }
            if tuple(row) != SCORE_FIELDS:
                raise RuntimeError("internal score field/order mismatch")
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    score_sha = sha256_file(path)
    manifest = {
        "status": "PASS",
        "schema_version": "SGLDSV_SCORE_FILE_MANIFEST_WO04_V1",
        "path": str(path),
        "score_file_sha256": score_sha,
        "dataset": dataset,
        "split": "test",
        "method": method,
        "seed": seed,
        "candidate_rows": len(metadata),
        "unique_candidate_keys": len(
            {(dataset, "test", _stable_problem_id(row["problem_id"]), int(row["candidate_index"])) for row in metadata}
        ),
        "candidate_meta_sha256": candidate_meta_sha256,
        "cache_data_path": str(cache_data_path),
        "cache_data_sha256": cache_data_sha256,
        "source_kind": source_kind,
        "source_path": str(source_path),
        "source_sha256": source_sha256,
        "checkpoint_sha256": source_sha256 if source_kind == "wo03_best_checkpoint" else None,
        "centroid_sha256": source_sha256 if source_kind == "wo03_clue_train_only_centroid" else None,
        "protocol_sha256": frozen["protocol_sha256"],
        "training_manifest_sha256": frozen["training_manifest_sha256"],
        "code_commit": frozen["code_commit"],
        "code_release": frozen["code_release"],
        "code_bundle_sha256": frozen["code_bundle_sha256"],
        "family": family,
        "zero_shot": zero_shot,
        "score_min": float(scores.min()),
        "score_max": float(scores.max()),
        "score_mean": float(scores.mean()),
        "nonfinite_count": 0,
        "wall_seconds": wall_seconds,
    }
    if manifest["unique_candidate_keys"] != len(metadata):
        raise RuntimeError("score candidate keys are not unique")
    atomic_write_json(_score_manifest_path(path), manifest)
    return manifest


def ensure_test_support(dataset: str, hidden: HiddenCacheDataset) -> MarkerSupportStore:
    output = support_cache(dataset)
    manifest_path = output / "support_manifest.json"
    if not manifest_path.is_file():
        from transformers import AutoTokenizer

        from .config import load_paths_yaml, validate_and_resolve_paths

        paths = validate_and_resolve_paths(load_paths_yaml(PROJECT_ROOT / "configs" / "paths.yaml"))
        tokenizer = AutoTokenizer.from_pretrained(
            paths["models"]["qwen_math_7b"],
            local_files_only=True,
            use_fast=True,
            trust_remote_code=False,
        )
        if not tokenizer.is_fast:
            raise RuntimeError("HSTV test support requires local fast tokenizer")
        build_marker_support_cache(
            canonical_path=canonical(dataset),
            hidden_cache=hidden,
            tokenizer=tokenizer,
            output_dir=output,
        )
    return MarkerSupportStore(output, hidden)


def score_trainable_route(
    *,
    dataset: str,
    family: str,
    zero_shot: bool,
    frozen: dict[str, Any],
    batch_size: int,
) -> list[dict[str, Any]]:
    if not torch.cuda.is_available():
        raise RuntimeError("WO-06 trainable-head scoring requires CUDA")
    cache = HiddenCacheDataset(layer_cache(dataset))
    expected = EXPECTED_TEST_COUNTS[dataset]
    if len(cache) != expected:
        raise RuntimeError(f"{dataset}: cache candidate count {len(cache)} != {expected}")
    meta_path = cache.group_dir / "candidate_meta.jsonl"
    meta_sha = sha256_file(meta_path)
    hidden_path = cache.group_dir / "hidden.f16.mmap"
    expected_hidden_sha = cache.manifest.get("files", {}).get("hidden.f16.mmap", {}).get("sha256")
    hidden_sha = sha256_file(hidden_path)
    if hidden_sha != expected_hidden_sha:
        raise RuntimeError(f"{dataset}: layer21 cache data sha256 mismatch")
    pending: list[tuple[str, int, Path]] = []
    complete: list[dict[str, Any]] = []
    for method in METHODS:
        for seed in SEEDS:
            checkpoint_path = PROJECT_ROOT / "checkpoints" / "qwen25math_7b" / family / method / f"seed_{seed}" / "best.pt"
            expected_sha = frozen["artifact_hashes"].get(str(checkpoint_path.resolve()))
            if expected_sha is None:
                raise RuntimeError(f"route checkpoint absent from WO-06/TRAIN manifest: {checkpoint_path}")
            if not checkpoint_path.is_file() or sha256_file(checkpoint_path) != expected_sha:
                raise RuntimeError(f"route checkpoint current bytes differ from WO-06/TRAIN manifest: {checkpoint_path}")
            output = score_path(dataset, method, seed)
            if _existing_score_valid(
                path=output,
                dataset=dataset,
                method=method,
                seed=seed,
                candidate_count=expected,
                candidate_meta_sha256=meta_sha,
                source_sha256=expected_sha,
                cache_data_sha256=hidden_sha,
                frozen=frozen,
            ):
                complete.append(json.loads(_score_manifest_path(output).read_text(encoding="utf-8")))
            else:
                pending.append((method, seed, checkpoint_path))
    if not pending:
        print(f"SKIP completed trainable scores {dataset}", flush=True)
        return complete
    support = ensure_test_support(dataset, cache) if any(method in HSTV_METHODS for method, _, _ in pending) else None
    device = torch.device("cuda:0")
    heads: list[tuple[str, int, Path, str, torch.nn.Module]] = []
    for method, seed, checkpoint_path in pending:
        audited = _validate_checkpoint(
            path=checkpoint_path, family=family, method=method, seed=seed, frozen=frozen
        )
        head = create_head(method, d=3584).to(device=device, dtype=torch.float32)
        head.load_state_dict(audited["checkpoint"]["head_state_dict"], strict=True)
        head.eval()
        heads.append((method, seed, checkpoint_path, audited["sha256"], head))
        del audited["checkpoint"]
    score_matrix = np.empty((len(heads), expected), dtype=np.float64)
    started = time.monotonic()
    with torch.inference_mode():
        for start in range(0, expected, batch_size):
            end = min(expected, start + batch_size)
            rows = list(range(start, end))
            H, mask, transition_support = collate_candidates(cache, rows, support)
            H = H.to(device=device, dtype=torch.float32, non_blocking=True)
            mask = mask.to(device=device, non_blocking=True)
            transition_gpu = (
                transition_support.to(device=device, non_blocking=True)
                if transition_support is not None
                else None
            )
            for head_index, (method, _seed, _path, _sha, head) in enumerate(heads):
                selected_mask = mask
                if method in HSTV_METHODS:
                    if transition_gpu is None:
                        raise RuntimeError("HSTV support was not prepared")
                    selected_mask = attach_transition_support(mask, transition_gpu)
                values = head(H, selected_mask)["score"].detach().cpu().to(torch.float64).numpy()
                if not np.isfinite(values).all():
                    raise FloatingPointError(f"non-finite score {dataset}/{method}/{_seed}")
                score_matrix[head_index, start:end] = values
            if end == expected or end % 1024 < batch_size:
                print(f"score {dataset}: candidates {end}/{expected}, pending_heads={len(heads)}", flush=True)
    scoring_wall = time.monotonic() - started
    for index, (method, seed, checkpoint_path, checkpoint_sha, _head) in enumerate(heads):
        output = score_path(dataset, method, seed)
        complete.append(
            _write_score_file(
                path=output,
                metadata=cache.metadata,
                dataset=dataset,
                method=method,
                seed=seed,
                scores=score_matrix[index],
                source_kind="wo03_best_checkpoint",
                source_path=checkpoint_path,
                source_sha256=checkpoint_sha,
                candidate_meta_sha256=meta_sha,
                cache_data_path=hidden_path,
                cache_data_sha256=hidden_sha,
                family=family,
                zero_shot=zero_shot,
                frozen=frozen,
                wall_seconds=scoring_wall,
            )
        )
    del heads, score_matrix
    torch.cuda.empty_cache()
    return complete


def score_clue_route(
    *,
    dataset: str,
    family: str,
    zero_shot: bool,
    frozen: dict[str, Any],
    chunk_size: int = 256,
) -> dict[str, Any]:
    group = clue_cache(dataset)
    manifest_path = group / "cache_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = EXPECTED_TEST_COUNTS[dataset]
    if (
        manifest.get("status") != "PASS"
        or manifest.get("kind") != "clue_endpoint_delta"
        or manifest.get("shape") != [expected, 28, 3584]
    ):
        raise RuntimeError(f"invalid CLUE test cache: {group}")
    meta_path = group / "candidate_meta.jsonl"
    metadata = [json.loads(line) for line in meta_path.read_text(encoding="utf-8").splitlines() if line]
    if len(metadata) != expected:
        raise RuntimeError("CLUE candidate_meta count mismatch")
    meta_sha = sha256_file(meta_path)
    layer_meta_sha = sha256_file(layer_cache(dataset) / "candidate_meta.jsonl")
    if meta_sha != layer_meta_sha:
        raise RuntimeError(f"CLUE {dataset}: candidate_meta differs from layer21 evaluation order")
    centroid_path = PROJECT_ROOT / "checkpoints" / f"clue_centroids_7b_{family}.pt"
    centroid_sha = sha256_file(centroid_path)
    if centroid_sha != frozen["clue_hashes"].get(family):
        raise RuntimeError(f"CLUE centroid sha256 mismatch: {centroid_path}")
    output = score_path(dataset, "clue", None)
    feature_path = group / "features.f16.mmap"
    expected_feature_sha = manifest.get("files", {}).get("features.f16.mmap", {}).get("sha256")
    features_sha = sha256_file(feature_path)
    if features_sha != expected_feature_sha:
        raise RuntimeError(f"CLUE {dataset}: feature cache sha256 mismatch")
    if _existing_score_valid(
        path=output,
        dataset=dataset,
        method="clue",
        seed=None,
        candidate_count=expected,
        candidate_meta_sha256=meta_sha,
        source_sha256=centroid_sha,
        cache_data_sha256=features_sha,
        frozen=frozen,
    ):
        print(f"SKIP completed CLUE scores {dataset}", flush=True)
        return json.loads(_score_manifest_path(output).read_text(encoding="utf-8"))
    payload = torch.load(centroid_path, map_location="cpu", weights_only=False)
    if payload.get("family") != family or payload.get("input_split") != "train":
        raise RuntimeError("CLUE centroid identity/train-only guard failed")
    pos = payload["centroid_pos"].float().numpy()
    neg = payload["centroid_neg"].float().numpy()
    if pos.shape != (28, 3584) or neg.shape != (28, 3584):
        raise RuntimeError("CLUE centroid shape mismatch")
    values = np.memmap(feature_path, dtype=np.dtype("<f2"), mode="r", shape=(expected, 28, 3584))
    scores = np.empty(expected, dtype=np.float64)
    started = time.monotonic()
    for start in range(0, expected, chunk_size):
        end = min(expected, start + chunk_size)
        batch = np.asarray(values[start:end], dtype=np.float32)
        norm = np.linalg.norm(batch, axis=-1, keepdims=True)
        if bool(np.any(norm <= 1e-12)):
            raise RuntimeError(f"CLUE {dataset}: zero-norm candidate layer delta")
        batch = batch / norm
        d_pos = np.linalg.norm(batch - pos[None, :, :], axis=-1).mean(axis=1)
        d_neg = np.linalg.norm(batch - neg[None, :, :], axis=-1).mean(axis=1)
        scores[start:end] = (d_neg - d_pos).astype(np.float64)
    return _write_score_file(
        path=output,
        metadata=metadata,
        dataset=dataset,
        method="clue",
        seed=None,
        scores=scores,
        source_kind="wo03_clue_train_only_centroid",
        source_path=centroid_path,
        source_sha256=centroid_sha,
        candidate_meta_sha256=meta_sha,
        cache_data_path=feature_path,
        cache_data_sha256=features_sha,
        family=family,
        zero_shot=zero_shot,
        frozen=frozen,
        wall_seconds=time.monotonic() - started,
    )
