from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import random
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np


EXPECTED_PROTOCOL_SHA256 = "29a1131a746c5f969469021bf970a8dfd02d651bc4435d0e4b4da6d6082c673b"
EXPECTED_SUBSETS_SHA256 = "be1240890b16be0be7d7ef64d6bb7036e54d5fa5a22e0e34aaa030daf17a62b8"
EXPECTED_PHASEB_MANIFEST_SHA256 = "1d06a29b6202156ec2c680b11243b8d109c93f5069329684d048cd8eda75d6df"
FORMAT_TEMPLATE = "Problem:\n{problem}\n\nSolution:\n{solution}"
CACHE_DTYPE = np.dtype("<f2")
SCHEMA_VERSION = "SGLDSV_R1_RESPONSE_HIDDEN_V1"
SHARD_SIZE_DEFAULT = 256

EXPECTED_CANDIDATES: dict[tuple[str, str], int] = {
    ("gsm8k", "train"): 26_967,
    ("gsm8k", "val"): 2_988,
    ("gsm8k", "test"): 17_925,
    ("math", "train"): 18_133,
    ("math", "val"): 2_046,
    ("math", "test"): 4_174,
    ("svamp", "test"): 13_941,
}
ALL_GROUPS: tuple[tuple[str, str], ...] = tuple(EXPECTED_CANDIDATES)
TRAIN_VAL_GROUPS: tuple[tuple[str, str], ...] = (
    ("gsm8k", "train"),
    ("gsm8k", "val"),
    ("math", "train"),
    ("math", "val"),
)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_region(path: str | Path, start_byte: int, length: int) -> str:
    if start_byte < 0 or length < 0:
        raise ValueError("negative sha256 region")
    digest = hashlib.sha256()
    remaining = length
    with Path(path).open("rb") as handle:
        handle.seek(start_byte)
        while remaining:
            block = handle.read(min(8 * 1024 * 1024, remaining))
            if not block:
                raise IOError(f"short read while hashing {path}: remaining={remaining}")
            digest.update(block)
            remaining -= len(block)
    return digest.hexdigest()


def release_file_cache(path: str | Path) -> None:
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    try:
        with Path(path).open("rb") as handle:
            os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


class WritePolicy:
    def __init__(self, encoded_allowlist: str, r1_root: str | Path):
        self.r1_root = Path(r1_root).resolve()
        values = [value for value in encoded_allowlist.split(":") if value]
        if not values:
            raise ValueError("write allowlist is empty")
        self.allowed = tuple(Path(value).resolve(strict=False) for value in values)
        for value in self.allowed:
            if value != self.r1_root and self.r1_root not in value.parents:
                raise ValueError(f"write allowlist escapes R1 root: {value}")

    def require(self, path: str | Path) -> Path:
        target = Path(path).resolve(strict=False)
        for allowed in self.allowed:
            if target == allowed or (allowed.suffix == "" and allowed in target.parents):
                return target
        raise PermissionError(f"R1_WRITE_POLICY_FAIL path={target}")

    def mkdir(self, path: str | Path) -> Path:
        target = self.require(path)
        target.mkdir(parents=True, exist_ok=True)
        return target


def atomic_write_bytes(policy: WritePolicy, path: str | Path, value: bytes) -> None:
    target = policy.require(path)
    policy.mkdir(target.parent)
    temporary = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    policy.require(temporary)
    with temporary.open("xb") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)


def atomic_write_text(policy: WritePolicy, path: str | Path, value: str) -> None:
    atomic_write_bytes(policy, path, value.encode("utf-8"))


def atomic_write_json(policy: WritePolicy, path: str | Path, value: Any) -> None:
    atomic_write_text(
        policy,
        path,
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


def atomic_save_npy(policy: WritePolicy, path: str | Path, value: np.ndarray) -> None:
    target = policy.require(path)
    policy.mkdir(target.parent)
    temporary = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    policy.require(temporary)
    with temporary.open("xb") as handle:
        np.save(handle, value, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    source = Path(path)
    with source.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except Exception as exc:
                raise ValueError(f"{source}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{source}:{line_number}: row is not an object")
            yield value


def problem_key(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def candidate_key(row: Mapping[str, Any]) -> tuple[str, str, str, int]:
    return (
        str(row["dataset"]),
        str(row["split"]),
        problem_key(row["problem_id"]),
        int(row["candidate_index"]),
    )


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
    for index, row in enumerate(iter_jsonl(path)):
        missing = required.difference(row)
        if missing:
            raise ValueError(f"canonical row={index}: missing={sorted(missing)}")
        if row["dataset"] != dataset or row["split"] != split:
            raise ValueError(f"canonical row={index}: group mismatch")
        if row["label"] not in (0, 1):
            raise ValueError(f"canonical row={index}: label is not 0/1")
        if not isinstance(row["solution_text"], str) or not row["solution_text"]:
            raise ValueError(f"canonical row={index}: empty solution_text")
        key = candidate_key(row)
        if key in keys:
            raise ValueError(f"duplicate canonical key={key}")
        keys.add(key)
        rows.append(row)
    expected = EXPECTED_CANDIDATES[(dataset, split)]
    if len(rows) != expected:
        raise RuntimeError(f"{dataset}/{split}: candidates={len(rows)} != {expected}")
    return rows


def canonical_path(v2_root: Path, dataset: str, split: str) -> Path:
    return v2_root / "data_canonical" / f"{dataset}_{split}.jsonl"


def v2_cache_dir(v2_root: Path, scale: str, dataset: str, split: str) -> Path:
    namespace = "qwen25math_1p5b" if scale == "1p5b" else "qwen25math_7b"
    return v2_root / "caches" / namespace / f"{dataset}_{split}"


def validate_canonical_alignment(
    v2_root: Path,
    scale: str,
    dataset: str,
    split: str,
    rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    group = v2_cache_dir(v2_root, scale, dataset, split)
    manifest_path = group / "cache_manifest.json"
    meta_path = group / "candidate_meta.jsonl"
    offsets_path = group / "offsets.npy"
    for path in (manifest_path, meta_path, offsets_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "PASS":
        raise RuntimeError(f"V2 cache is not PASS: {group}")
    metadata = list(iter_jsonl(meta_path))
    if len(metadata) != len(rows):
        raise RuntimeError(f"V2 candidate_meta length mismatch: {group}")
    for index, (canonical_row, meta_row) in enumerate(zip(rows, metadata)):
        if candidate_key(canonical_row) != candidate_key(meta_row):
            raise RuntimeError(f"V2 canonical/cache key mismatch group={group} row={index}")
        if int(canonical_row["label"]) != int(meta_row["label"]):
            raise RuntimeError(f"V2 canonical/cache label mismatch group={group} row={index}")
    offsets = np.load(offsets_path, allow_pickle=False, mmap_mode="r")
    if offsets.shape != (len(rows) + 1,):
        raise RuntimeError(f"V2 offsets shape mismatch: {offsets_path}")
    return {
        "cache_manifest_path": str(manifest_path),
        "cache_manifest_sha256": sha256_file(manifest_path),
        "candidate_meta_path": str(meta_path),
        "candidate_meta_sha256": sha256_file(meta_path),
        "offsets_path": str(offsets_path),
        "offsets_sha256": sha256_file(offsets_path),
        "response_lengths": np.diff(offsets).astype(np.int64),
        "total_response_tokens": int(offsets[-1]),
    }


def build_verifier_text(problem: object, solution: object) -> tuple[str, int]:
    problem_text = "" if problem is None else str(problem)
    solution_text = "" if solution is None else str(solution)
    prefix = f"Problem:\n{problem_text}\n\nSolution:\n"
    return prefix + solution_text, len(prefix)


@dataclass
class TokenizedBatch:
    input_ids: Any
    attention_mask: Any
    response_mask: Any
    response_lengths: list[int]
    full_lengths: list[int]
    boundary_crossers: int

    def to(self, device: Any) -> "TokenizedBatch":
        return TokenizedBatch(
            input_ids=self.input_ids.to(device),
            attention_mask=self.attention_mask.to(device),
            response_mask=self.response_mask.to(device),
            response_lengths=self.response_lengths,
            full_lengths=self.full_lengths,
            boundary_crossers=self.boundary_crossers,
        )


def tokenize_batch(
    tokenizer: Any,
    problems: Sequence[object],
    solutions: Sequence[object],
    model_context: int,
) -> TokenizedBatch:
    import torch

    if len(problems) != len(solutions) or not problems:
        raise ValueError("problems and solutions must be equal non-empty sequences")
    if not bool(getattr(tokenizer, "is_fast", False)):
        raise RuntimeError("V2 response-span protocol requires a fast tokenizer")
    built = [build_verifier_text(problem, solution) for problem, solution in zip(problems, solutions)]
    texts = [value[0] for value in built]
    response_starts = [value[1] for value in built]
    encoded = tokenizer(
        texts,
        add_special_tokens=True,
        return_offsets_mapping=True,
        truncation=False,
        padding=True,
        return_tensors="pt",
    )
    offsets = encoded.pop("offset_mapping")
    if not isinstance(offsets, torch.Tensor):
        offsets = torch.as_tensor(offsets, dtype=torch.long)
    attention = encoded["attention_mask"].bool()
    starts = torch.tensor(response_starts, dtype=offsets.dtype).view(-1, 1)
    response = (
        (offsets[..., 1] > offsets[..., 0])
        & (offsets[..., 0] >= starts)
        & attention
    )
    crossers = (
        (offsets[..., 0] < starts)
        & (starts < offsets[..., 1])
        & attention
    )
    full_lengths = [int(value) for value in attention.sum(dim=1).tolist()]
    response_lengths = [int(value) for value in response.sum(dim=1).tolist()]
    if any(value > model_context for value in full_lengths):
        raise RuntimeError(f"full token length exceeds context={model_context}; truncation prohibited")
    if any(value <= 0 for value in response_lengths):
        raise RuntimeError("empty response mask detected")
    return TokenizedBatch(
        input_ids=encoded["input_ids"],
        attention_mask=encoded["attention_mask"],
        response_mask=response,
        response_lengths=response_lengths,
        full_lengths=full_lengths,
        boundary_crossers=int(crossers.sum().item()),
    )


def deterministic_sample_rows(identity: str, candidate_count: int, count: int = 3) -> list[int]:
    if candidate_count < count:
        raise ValueError("not enough candidates for reread sample")
    seed = int(hashlib.sha256(("CDE:" + identity).encode()).hexdigest()[:16], 16)
    return sorted(random.Random(seed).sample(range(candidate_count), count))


def model_metadata(model_path: Path) -> dict[str, Any]:
    config_path = model_path / "config.json"
    source_path = model_path / ".sgldsv_phaseb_source.json"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    if source_path.is_file():
        source = json.loads(source_path.read_text(encoding="utf-8"))
        source_kind = "phase_b_frozen_source_record"
        source_sha256: str | None = sha256_file(source_path)
        source_path_value: str | None = str(source_path)
        phaseb_manifest = model_path.parent / "PHASEB_MODEL_DOWNLOAD_MANIFEST.json"
        if not phaseb_manifest.is_file() or sha256_file(phaseb_manifest) != EXPECTED_PHASEB_MANIFEST_SHA256:
            raise RuntimeError(f"Phase-B model manifest unavailable or changed: {phaseb_manifest}")
        phaseb_payload = json.loads(phaseb_manifest.read_text(encoding="utf-8"))
        matches = [item for item in phaseb_payload.get("models", []) if item.get("label") == model_path.name]
        if len(matches) != 1:
            raise RuntimeError(f"Phase-B model record cardinality for {model_path.name}: {len(matches)}")
        phaseb_model_record: dict[str, Any] | None = matches[0]
        if phaseb_model_record.get("config_sha256") != sha256_file(config_path):
            raise RuntimeError(f"Phase-B config hash mismatch: {model_path}")
        for record in phaseb_model_record.get("weight_files", []):
            weight_path = model_path / Path(record["path"]).name
            if not weight_path.is_file() or weight_path.stat().st_size != int(record["bytes"]):
                raise RuntimeError(f"Phase-B weight missing/size mismatch: {weight_path}")
            if sha256_file(weight_path) != record["sha256"]:
                raise RuntimeError(f"Phase-B weight hash mismatch: {weight_path}")
            release_file_cache(weight_path)
    else:
        # The two Qwen2.5-Math backbones pre-date Phase B.  Their immutable
        # local paths/configs are already referenced by accepted V2 manifests,
        # so absence of the later Phase-B sidecar is expected, not synthesized.
        source = {
            "schema_version": "SGLDSV_PREEXISTING_V2_BACKBONE_REFERENCE_V1",
            "label": model_path.name,
            "source_kind": "preexisting_v2_backbone",
            "local_path": str(model_path),
            "revision": "NOT_ARCHIVED_IN_V2",
        }
        source_kind = "preexisting_v2_backbone_reference"
        source_sha256 = sha256_bytes(json.dumps(source, sort_keys=True).encode("utf-8"))
        source_path_value = None
        phaseb_model_record = None
    tokenizer_names = (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.model",
    )
    tokenizer_files = []
    for name in tokenizer_names:
        path = model_path / name
        if path.is_file():
            tokenizer_files.append(
                {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            )
    return {
        "path": str(model_path),
        "config_sha256": sha256_file(config_path),
        "source_record_kind": source_kind,
        "phaseb_source_path": source_path_value,
        "phaseb_source_sha256": source_sha256,
        "phaseb_source": source,
        "phaseb_manifest_model_record": phaseb_model_record,
        "tokenizer_files": tokenizer_files,
    }


def tokenizer_fingerprint(tokenizer: Any, metadata: Mapping[str, Any]) -> dict[str, Any]:
    chat_template = getattr(tokenizer, "chat_template", None)
    try:
        tokenizers_version = importlib.metadata.version("tokenizers")
    except importlib.metadata.PackageNotFoundError:
        tokenizers_version = "NOT_INSTALLED"
    return {
        "tokenizer_class": type(tokenizer).__name__,
        "is_fast": bool(getattr(tokenizer, "is_fast", False)),
        "vocab_size": int(getattr(tokenizer, "vocab_size", -1)),
        "padding_side": str(getattr(tokenizer, "padding_side", "")),
        "pad_token_id": getattr(tokenizer, "pad_token_id", None),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
        "chat_template_used": False,
        "chat_template_sha256": (
            sha256_bytes(chat_template.encode("utf-8")) if isinstance(chat_template, str) else None
        ),
        "transformers_version": importlib.metadata.version("transformers"),
        "tokenizers_version": tokenizers_version,
        "tokenizer_files": metadata["tokenizer_files"],
    }


def load_tokenizer(model_path: Path) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )
    if not bool(getattr(tokenizer, "is_fast", False)):
        raise RuntimeError(f"fast tokenizer unavailable: {model_path}")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise RuntimeError(f"tokenizer lacks pad/eos token: {model_path}")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


@dataclass(frozen=True)
class ModelSpec:
    label: str
    namespace: str
    model_dir_name: str
    scale: str
    model_type: str
    hidden_size: int
    num_blocks: int
    readout_blocks: tuple[int, ...]
    groups: tuple[tuple[str, str], ...]
    batch_size: int
    stage: str
    condition: str


def validate_model_config(model_path: Path, spec: ModelSpec) -> tuple[Any, int]:
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(
        str(model_path), local_files_only=True, trust_remote_code=False
    )
    observed = (
        str(getattr(config, "model_type", "")),
        int(getattr(config, "hidden_size", -1)),
        int(getattr(config, "num_hidden_layers", -1)),
    )
    expected = (spec.model_type, spec.hidden_size, spec.num_blocks)
    if observed != expected:
        raise RuntimeError(f"{spec.label}: config={observed} != expected={expected}")
    for block in spec.readout_blocks:
        if block < 1 or block > spec.num_blocks:
            raise RuntimeError(f"{spec.label}: invalid one-based block={block}")
    context = int(getattr(config, "max_position_embeddings", -1))
    if context < 2048:
        raise RuntimeError(f"{spec.label}: invalid context={context}")
    return config, context


def load_model(model_path: Path, spec: ModelSpec) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.bfloat16,
    )
    model.eval().cuda()
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if not hasattr(model, "model") or not hasattr(model.model, "layers"):
        raise RuntimeError(f"{spec.label}: unsupported causal-LM block path")
    if len(model.model.layers) != spec.num_blocks:
        raise RuntimeError(f"{spec.label}: loaded block count mismatch")
    dtypes = {p.dtype for p in model.parameters() if p.is_floating_point()}
    if dtypes != {torch.bfloat16}:
        raise RuntimeError(f"{spec.label}: floating parameter dtypes={dtypes}, expected bf16")
    return model


def write_candidate_meta(
    policy: WritePolicy,
    path: Path,
    rows: Sequence[dict[str, Any]],
    lengths: Sequence[int],
) -> None:
    lines = []
    for index, (row, length) in enumerate(zip(rows, lengths)):
        lines.append(
            json.dumps(
                {
                    "row": index,
                    "dataset": row["dataset"],
                    "split": row["split"],
                    "problem_id": row["problem_id"],
                    "candidate_index": int(row["candidate_index"]),
                    "label": int(row["label"]),
                    "response_tokens": int(length),
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
    atomic_write_text(policy, path, "\n".join(lines) + "\n")


def _existing_layout_check(
    layout: Mapping[str, Any],
    expected: Mapping[str, Any],
    group_dir: Path,
) -> None:
    mismatches = [
        f"{key}={layout.get(key)!r} != {value!r}"
        for key, value in expected.items()
        if layout.get(key) != value
    ]
    if mismatches:
        raise RuntimeError(f"existing layout conflict {group_dir}: {'; '.join(mismatches)}")
    for name in ("offsets.npy", "candidate_meta.jsonl"):
        path = group_dir / name
        record = layout.get("files", {}).get(name, {})
        if not path.is_file() or sha256_file(path) != record.get("sha256"):
            raise RuntimeError(f"layout metadata hash mismatch: {path}")


def plan_layout(
    *,
    policy: WritePolicy,
    group_dir: Path,
    rows: Sequence[dict[str, Any]],
    lengths: Sequence[int],
    full_lengths: Sequence[int],
    boundary_crossers: int,
    canonical_file: Path,
    spec: ModelSpec,
    block: int,
    model_context: int,
    tokenizer_record: Mapping[str, Any],
    model_record: Mapping[str, Any],
    v2_reference: Mapping[str, Any],
    shard_size: int,
) -> dict[str, Any]:
    if len(rows) != len(lengths) or len(rows) != len(full_lengths):
        raise ValueError("row/token-plan length mismatch")
    total_tokens = int(sum(lengths))
    identity = f"{spec.stage}:{spec.label}:block{block}:{rows[0]['dataset']}:{rows[0]['split']}"
    expected = {
        "schema_version": SCHEMA_VERSION,
        "stage": spec.stage,
        "condition": spec.condition,
        "model_label": spec.label,
        "namespace": spec.namespace,
        "dataset": rows[0]["dataset"],
        "split": rows[0]["split"],
        "candidate_count": len(rows),
        "total_response_tokens": total_tokens,
        "hidden_size": spec.hidden_size,
        "dtype": "float16",
        "readout_block_one_based": block,
        "hook_module_index_zero_based": block - 1,
        "shard_size_candidates": shard_size,
        "canonical_sha256": sha256_file(canonical_file),
        "model_config_sha256": model_record["config_sha256"],
        "model_source_sha256": model_record["phaseb_source_sha256"],
        "tokenizer_fingerprint_sha256": sha256_bytes(
            json.dumps(tokenizer_record, sort_keys=True).encode("utf-8")
        ),
        "formatting_sha256": sha256_bytes(FORMAT_TEMPLATE.encode("utf-8")),
    }
    layout_path = group_dir / "cache_layout.json"
    if layout_path.is_file():
        layout = json.loads(layout_path.read_text(encoding="utf-8"))
        _existing_layout_check(layout, expected, group_dir)
        offsets = np.load(group_dir / "offsets.npy", allow_pickle=False)
        if offsets.shape != (len(rows) + 1,) or int(offsets[-1]) != total_tokens:
            raise RuntimeError(f"existing offsets mismatch: {group_dir}")
        return layout

    policy.mkdir(group_dir)
    policy.mkdir(group_dir / "shards")
    policy.mkdir(group_dir / "validation")
    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(np.asarray(lengths, dtype=np.int64))
    atomic_save_npy(policy, group_dir / "offsets.npy", offsets)
    write_candidate_meta(policy, group_dir / "candidate_meta.jsonl", rows, lengths)
    comparison = compare_tokenization(np.asarray(lengths, dtype=np.int64), v2_reference)
    layout = {
        **expected,
        "kind": "response_hidden",
        "group_id": identity,
        "canonical_path": str(canonical_file),
        "shape": [total_tokens, spec.hidden_size],
        "model_context": model_context,
        "truncation": False,
        "empty_response_mask_count": 0,
        "boundary_crossing_tokens_excluded": int(boundary_crossers),
        "response_length": {
            "min": int(min(lengths)),
            "median": float(statistics.median(lengths)),
            "max": int(max(lengths)),
        },
        "full_length_max": int(max(full_lengths)),
        "shard_count": math.ceil(len(rows) / shard_size),
        "sample_rows": deterministic_sample_rows(identity, len(rows)),
        "tokenizer": tokenizer_record,
        "model": model_record,
        "v2_alignment_reference": {
            key: value for key, value in v2_reference.items() if key != "response_lengths"
        },
        "tokenization_comparison_to_v2": comparison,
        "files": {
            "offsets.npy": {
                "bytes": (group_dir / "offsets.npy").stat().st_size,
                "sha256": sha256_file(group_dir / "offsets.npy"),
            },
            "candidate_meta.jsonl": {
                "bytes": (group_dir / "candidate_meta.jsonl").stat().st_size,
                "sha256": sha256_file(group_dir / "candidate_meta.jsonl"),
            },
        },
        "created_utc": now_utc(),
    }
    atomic_write_json(policy, layout_path, layout)
    return layout


def compare_tokenization(lengths: np.ndarray, v2_reference: Mapping[str, Any]) -> dict[str, Any]:
    accepted = np.asarray(v2_reference["response_lengths"], dtype=np.int64)
    if accepted.shape != lengths.shape:
        raise RuntimeError("tokenization comparison candidate count mismatch")
    delta = lengths - accepted
    return {
        "v2_total_response_tokens": int(accepted.sum()),
        "new_total_response_tokens": int(lengths.sum()),
        "same_response_length_candidates": int(np.count_nonzero(delta == 0)),
        "different_response_length_candidates": int(np.count_nonzero(delta != 0)),
        "mean_delta_tokens": float(delta.mean()),
        "min_delta_tokens": int(delta.min()),
        "max_delta_tokens": int(delta.max()),
        "absolute_delta_tokens_sum": int(np.abs(delta).sum()),
    }


def plan_token_lengths(
    tokenizer: Any,
    rows: Sequence[dict[str, Any]],
    model_context: int,
    token_batch_size: int = 256,
) -> tuple[list[int], list[int], int]:
    response_lengths: list[int] = []
    full_lengths: list[int] = []
    boundary_crossers = 0
    for start in range(0, len(rows), token_batch_size):
        selected = rows[start : start + token_batch_size]
        batch = tokenize_batch(
            tokenizer,
            [row["problem"] for row in selected],
            [row["solution_text"] for row in selected],
            model_context,
        )
        response_lengths.extend(batch.response_lengths)
        full_lengths.extend(batch.full_lengths)
        boundary_crossers += batch.boundary_crossers
    return response_lengths, full_lengths, boundary_crossers


def ensure_hidden_file(policy: WritePolicy, group_dir: Path, layout: Mapping[str, Any]) -> Path:
    path = policy.require(group_dir / "hidden.f16.mmap")
    expected_bytes = int(layout["total_response_tokens"]) * int(layout["hidden_size"]) * 2
    if path.exists():
        if path.stat().st_size != expected_bytes:
            raise RuntimeError(f"hidden cache size mismatch: {path}")
        return path
    with path.open("xb") as handle:
        handle.truncate(expected_bytes)
        handle.flush()
        os.fsync(handle.fileno())
    return path


def shard_bounds(layout: Mapping[str, Any], shard: int) -> tuple[int, int]:
    size = int(layout["shard_size_candidates"])
    start = shard * size
    end = min(int(layout["candidate_count"]), start + size)
    if start < 0 or start >= end:
        raise ValueError(f"invalid shard={shard}")
    return start, end


def shard_marker_path(group_dir: Path, shard: int) -> Path:
    return group_dir / "shards" / f"shard_{shard:06d}.done.json"


def verify_shard_marker(group_dir: Path, layout: Mapping[str, Any], shard: int) -> bool:
    marker_path = shard_marker_path(group_dir, shard)
    if not marker_path.is_file():
        return False
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    row_start, row_end = shard_bounds(layout, shard)
    offsets = np.load(group_dir / "offsets.npy", allow_pickle=False, mmap_mode="r")
    token_start, token_end = int(offsets[row_start]), int(offsets[row_end])
    byte_start = token_start * int(layout["hidden_size"]) * 2
    byte_length = (token_end - token_start) * int(layout["hidden_size"]) * 2
    expected = {
        "shard_index": shard,
        "row_start": row_start,
        "row_end": row_end,
        "token_start": token_start,
        "token_end": token_end,
        "byte_start": byte_start,
        "byte_length": byte_length,
        "nonfinite_count": 0,
    }
    for key, value in expected.items():
        if marker.get(key) != value:
            raise RuntimeError(f"invalid shard marker {marker_path}: {key}")
    observed = sha256_region(group_dir / "hidden.f16.mmap", byte_start, byte_length)
    release_file_cache(group_dir / "hidden.f16.mmap")
    if observed != marker.get("region_sha256"):
        raise RuntimeError(f"shard region hash mismatch: {marker_path}")
    return True


def finish_shard(
    policy: WritePolicy,
    group_dir: Path,
    layout: Mapping[str, Any],
    shard: int,
    wall_seconds: float,
    peak_allocated: int,
    peak_reserved: int,
) -> None:
    row_start, row_end = shard_bounds(layout, shard)
    offsets = np.load(group_dir / "offsets.npy", allow_pickle=False, mmap_mode="r")
    token_start, token_end = int(offsets[row_start]), int(offsets[row_end])
    byte_start = token_start * int(layout["hidden_size"]) * 2
    byte_length = (token_end - token_start) * int(layout["hidden_size"]) * 2
    hidden_path = group_dir / "hidden.f16.mmap"
    marker = {
        "status": "PASS",
        "shard_index": shard,
        "row_start": row_start,
        "row_end": row_end,
        "token_start": token_start,
        "token_end": token_end,
        "byte_start": byte_start,
        "byte_length": byte_length,
        "region_sha256": sha256_region(hidden_path, byte_start, byte_length),
        "nonfinite_count": 0,
        "wall_seconds": wall_seconds,
        "peak_memory_allocated": peak_allocated,
        "peak_memory_reserved": peak_reserved,
        "completed_utc": now_utc(),
    }
    release_file_cache(hidden_path)
    atomic_write_json(policy, shard_marker_path(group_dir, shard), marker)
    write_progress(policy, group_dir, layout, verify_regions=False)


def write_progress(
    policy: WritePolicy,
    group_dir: Path,
    layout: Mapping[str, Any],
    *,
    verify_regions: bool = False,
) -> dict[str, Any]:
    completed = []
    candidates = 0
    for shard in range(int(layout["shard_count"])):
        marker_path = shard_marker_path(group_dir, shard)
        if not marker_path.is_file():
            continue
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        start, end = shard_bounds(layout, shard)
        structurally_valid = (
            marker.get("status") == "PASS"
            and marker.get("shard_index") == shard
            and marker.get("row_start") == start
            and marker.get("row_end") == end
            and marker.get("nonfinite_count") == 0
            and isinstance(marker.get("region_sha256"), str)
            and len(marker["region_sha256"]) == 64
        )
        if not structurally_valid:
            raise RuntimeError(f"invalid shard marker structure: {marker_path}")
        if verify_regions and not verify_shard_marker(group_dir, layout, shard):
            continue
        if structurally_valid:
            completed.append(shard)
            candidates += end - start
    payload = {
        "status": "COMPLETE" if len(completed) == int(layout["shard_count"]) else "RUNNING",
        "completed_shards": len(completed),
        "shard_count": int(layout["shard_count"]),
        "completed_candidates": candidates,
        "candidate_count": int(layout["candidate_count"]),
        "updated_utc": now_utc(),
    }
    atomic_write_json(policy, group_dir / "progress.json", payload)
    return payload


def save_reference(
    policy: WritePolicy,
    group_dir: Path,
    row: int,
    value: np.ndarray,
) -> None:
    path = group_dir / "validation" / f"row_{row:08d}.npy"
    if path.exists():
        existing = np.load(path, allow_pickle=False)
        if np.array_equal(existing, value):
            return
        # This function is called only while rewriting a shard without a
        # trusted done marker.  Its stale validation sample is equally
        # untrusted and is atomically replaced with the newly written region.
    atomic_save_npy(policy, path, np.asarray(value, dtype=CACHE_DTYPE))


def audit_hidden_file(path: Path, shape: tuple[int, int], chunk_rows: int = 1024) -> tuple[str, int]:
    cache = np.memmap(path, dtype=CACHE_DTYPE, mode="r", shape=shape)
    digest = hashlib.sha256()
    nonfinite = 0
    for start in range(0, shape[0], chunk_rows):
        value = np.asarray(cache[start : min(shape[0], start + chunk_rows)])
        nonfinite += int(np.count_nonzero(~np.isfinite(value)))
        digest.update(value.tobytes(order="C"))
    del cache
    release_file_cache(path)
    return digest.hexdigest(), nonfinite


def finalize_cache(policy: WritePolicy, group_dir: Path, layout: Mapping[str, Any]) -> dict[str, Any]:
    manifest_path = group_dir / "cache_manifest.json"
    hidden_path = group_dir / "hidden.f16.mmap"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "PASS":
            raise RuntimeError(f"existing cache manifest not PASS: {manifest_path}")
        for name, record in manifest.get("files", {}).items():
            path = group_dir / name
            if not path.is_file() or sha256_file(path) != record.get("sha256"):
                raise RuntimeError(f"existing cache hash mismatch: {path}")
            release_file_cache(path)
        return manifest
    # Region hashes are rechecked exactly once at terminal finalization.  The
    # per-shard progress update intentionally avoids O(n^2) rehashing.
    progress = write_progress(policy, group_dir, layout, verify_regions=True)
    if progress["status"] != "COMPLETE":
        raise RuntimeError(f"cannot finalize incomplete cache: {group_dir}")
    shape = (int(layout["total_response_tokens"]), int(layout["hidden_size"]))
    hidden_sha, nonfinite = audit_hidden_file(hidden_path, shape)
    if nonfinite:
        raise FloatingPointError(f"nonfinite hidden values={nonfinite}: {group_dir}")
    offsets = np.load(group_dir / "offsets.npy", allow_pickle=False, mmap_mode="r")
    cache = np.memmap(hidden_path, dtype=CACHE_DTYPE, mode="r", shape=shape)
    reread = []
    for row in layout["sample_rows"]:
        start, end = int(offsets[row]), int(offsets[row + 1])
        observed = np.asarray(cache[start:end])
        reference_path = group_dir / "validation" / f"row_{row:08d}.npy"
        if not reference_path.is_file():
            raise RuntimeError(f"missing reread reference: {reference_path}")
        reference = np.load(reference_path, allow_pickle=False)
        equal = bool(np.array_equal(observed, reference))
        maximum = float(np.max(np.abs(observed.astype(np.float32) - reference.astype(np.float32))))
        reread.append({"row": row, "bytewise_equal": equal, "max_abs_diff": maximum})
        if not equal or maximum != 0.0:
            raise RuntimeError(f"reread mismatch group={group_dir} row={row}")
    del cache
    release_file_cache(hidden_path)
    file_names = ("hidden.f16.mmap", "offsets.npy", "candidate_meta.jsonl", "cache_layout.json", "progress.json")
    files = {}
    for name in file_names:
        path = group_dir / name
        digest = hidden_sha if name == "hidden.f16.mmap" else sha256_file(path)
        files[name] = {"bytes": path.stat().st_size, "sha256": digest}
    marker_digest = hashlib.sha256()
    for shard in range(int(layout["shard_count"])):
        marker = shard_marker_path(group_dir, shard)
        marker_digest.update(marker.read_bytes())
    manifest = {
        **{key: value for key, value in layout.items() if key != "files"},
        "status": "PASS",
        "files": files,
        "shard_marker_count": int(layout["shard_count"]),
        "shard_markers_concat_sha256": marker_digest.hexdigest(),
        "nonfinite_count": nonfinite,
        "random_reread_checks": reread,
        "completed_utc": now_utc(),
    }
    atomic_write_json(policy, manifest_path, manifest)
    return manifest


def exact_dynamic_disk_gate(
    r1_root: Path,
    layouts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    remaining = 0
    largest = 0
    for layout in layouts:
        payload = int(layout["total_response_tokens"]) * int(layout["hidden_size"]) * 2
        group_dir = Path(layout["group_dir"])
        hidden = group_dir / "hidden.f16.mmap"
        existing = hidden.stat().st_size if hidden.is_file() else 0
        missing = max(0, payload - existing)
        remaining += missing
        if missing:
            largest = max(largest, payload)
    stat = os.statvfs(str(r1_root))
    free = stat.f_bavail * stat.f_frsize
    required = math.ceil((remaining + largest) * 1.2)
    result = {
        "remaining_payload_bytes": remaining,
        "largest_single_cache_bytes": largest,
        "multiplier": 1.2,
        "required_free_bytes": required,
        "actual_free_bytes": free,
        "margin_bytes": free - required,
        "status": "PASS" if free >= required else "FAIL",
    }
    if free < required:
        raise RuntimeError(f"EXACT_DYNAMIC_DISK_GATE_FAIL {result}")
    return result


def cache_group_dir(r1_root: Path, spec: ModelSpec, block: int, dataset: str, split: str) -> Path:
    base = r1_root / "caches" / spec.namespace
    if len(spec.readout_blocks) > 1:
        base = base / f"block_{block:02d}"
    return base / f"{dataset}_{split}"


def prepare_model_layouts(
    policy: WritePolicy,
    v2_root: Path,
    r1_root: Path,
    model_root: Path,
    spec: ModelSpec,
    shard_size: int,
) -> tuple[Any, dict[tuple[str, str], list[dict[str, Any]]], dict[tuple[str, str, int], dict[str, Any]], dict[str, Any]]:
    model_path = model_root / spec.model_dir_name
    _config, model_context = validate_model_config(model_path, spec)
    metadata = model_metadata(model_path)
    tokenizer = load_tokenizer(model_path)
    tokenizer_record = tokenizer_fingerprint(tokenizer, metadata)
    rows_by_group: dict[tuple[str, str], list[dict[str, Any]]] = {}
    layouts: dict[tuple[str, str, int], dict[str, Any]] = {}
    for dataset, split in spec.groups:
        source = canonical_path(v2_root, dataset, split)
        if not source.is_file():
            raise FileNotFoundError(source)
        rows = load_canonical_rows(source, dataset, split)
        rows_by_group[(dataset, split)] = rows
        v2_reference = validate_canonical_alignment(v2_root, spec.scale, dataset, split, rows)
        existing_layout = None
        for block in spec.readout_blocks:
            candidate = cache_group_dir(r1_root, spec, block, dataset, split) / "cache_layout.json"
            if candidate.is_file():
                existing_layout = json.loads(candidate.read_text(encoding="utf-8"))
                break
        if existing_layout is None:
            response_lengths, full_lengths, crossers = plan_token_lengths(
                tokenizer, rows, model_context
            )
        else:
            group = cache_group_dir(
                r1_root, spec, int(existing_layout["readout_block_one_based"]), dataset, split
            )
            offsets = np.load(group / "offsets.npy", allow_pickle=False)
            response_lengths = np.diff(offsets).astype(np.int64).tolist()
            full_lengths = [int(existing_layout["full_length_max"])] * len(rows)
            crossers = int(existing_layout["boundary_crossing_tokens_excluded"])
        for block in spec.readout_blocks:
            group_dir = cache_group_dir(r1_root, spec, block, dataset, split)
            layout = plan_layout(
                policy=policy,
                group_dir=group_dir,
                rows=rows,
                lengths=response_lengths,
                full_lengths=full_lengths,
                boundary_crossers=crossers,
                canonical_file=source,
                spec=spec,
                block=block,
                model_context=model_context,
                tokenizer_record=tokenizer_record,
                model_record=metadata,
                v2_reference=v2_reference,
                shard_size=shard_size,
            )
            layout["group_dir"] = str(group_dir)
            if spec.stage == "R3":
                comparison = layout["tokenization_comparison_to_v2"]
                if comparison["different_response_length_candidates"] != 0:
                    raise RuntimeError(
                        f"R3 tokenizer parity mismatch {spec.label}/{dataset}/{split}"
                    )
            layouts[(dataset, split, block)] = layout
        print(
            f"TOKEN_PLAN stage={spec.stage} model={spec.label} group={dataset}/{split} "
            f"candidates={len(rows)} response_tokens={sum(response_lengths)} "
            f"max_full={max(full_lengths)}",
            flush=True,
        )
    return tokenizer, rows_by_group, layouts, metadata


def extract_group_multiblock(
    policy: WritePolicy,
    model: Any,
    tokenizer: Any,
    rows: Sequence[dict[str, Any]],
    spec: ModelSpec,
    dataset: str,
    split: str,
    layouts: Mapping[int, Mapping[str, Any]],
) -> dict[int, dict[str, Any]]:
    import torch

    offsets_by_block: dict[int, np.ndarray] = {}
    caches: dict[int, np.memmap] = {}
    groups: dict[int, Path] = {}
    for block, layout in layouts.items():
        group = Path(layout["group_dir"])
        groups[block] = group
        if (group / "cache_manifest.json").is_file():
            continue
        hidden_path = ensure_hidden_file(policy, group, layout)
        offsets_by_block[block] = np.load(group / "offsets.npy", allow_pickle=False, mmap_mode="r")
        caches[block] = np.memmap(
            hidden_path,
            dtype=CACHE_DTYPE,
            mode="r+",
            shape=(int(layout["total_response_tokens"]), spec.hidden_size),
        )
    if caches:
        captured: dict[int, Any] = {}
        handles = []
        for block in sorted(caches):
            def hook(_module: Any, _inputs: Any, output: Any, selected_block: int = block) -> None:
                captured[selected_block] = (output[0] if isinstance(output, tuple) else output).detach()

            handles.append(model.model.layers[block - 1].register_forward_hook(hook))
        try:
            shard_count = int(next(iter(layouts.values()))["shard_count"])
            for shard in range(shard_count):
                pending = [
                    block
                    for block in caches
                    if not verify_shard_marker(groups[block], layouts[block], shard)
                ]
                if not pending:
                    continue
                row_start, row_end = shard_bounds(next(iter(layouts.values())), shard)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                started = time.monotonic()
                for batch_start in range(row_start, row_end, spec.batch_size):
                    batch_end = min(row_end, batch_start + spec.batch_size)
                    selected_rows = rows[batch_start:batch_end]
                    cpu_batch = tokenize_batch(
                        tokenizer,
                        [row["problem"] for row in selected_rows],
                        [row["solution_text"] for row in selected_rows],
                        int(next(iter(layouts.values()))["model_context"]),
                    )
                    for block in pending:
                        expected_lengths = np.diff(
                            offsets_by_block[block][batch_start : batch_end + 1]
                        ).astype(int).tolist()
                        if cpu_batch.response_lengths != expected_lengths:
                            raise RuntimeError(
                                f"token plan changed {spec.label}/{dataset}/{split} rows={batch_start}:{batch_end}"
                            )
                    batch = cpu_batch.to(torch.device("cuda:0"))
                    captured.clear()
                    with torch.inference_mode():
                        model.model(
                            input_ids=batch.input_ids,
                            attention_mask=batch.attention_mask,
                            use_cache=False,
                            output_hidden_states=False,
                            return_dict=True,
                        )
                    for block in pending:
                        hidden = captured.get(block)
                        if hidden is None:
                            raise RuntimeError(f"hook did not fire: {spec.label} block={block}")
                        flat = hidden[batch.response_mask].to(dtype=torch.float16, device="cpu").numpy()
                        if not np.isfinite(flat).all():
                            raise FloatingPointError(
                                f"NaN/Inf {spec.label}/{dataset}/{split}/block{block}"
                            )
                        offsets = offsets_by_block[block]
                        token_start, token_end = int(offsets[batch_start]), int(offsets[batch_end])
                        if flat.shape != (token_end - token_start, spec.hidden_size):
                            raise RuntimeError("flattened hidden shape mismatch")
                        caches[block][token_start:token_end] = np.asarray(flat, dtype=CACHE_DTYPE)
                        sample_rows = set(int(value) for value in layouts[block]["sample_rows"])
                        for local_index, global_row in enumerate(range(batch_start, batch_end)):
                            if global_row in sample_rows:
                                reference = hidden[local_index][batch.response_mask[local_index]]
                                save_reference(
                                    policy,
                                    groups[block],
                                    global_row,
                                    reference.to(dtype=torch.float16, device="cpu").numpy(),
                                )
                    captured.clear()
                    del batch, cpu_batch
                for block in pending:
                    caches[block].flush()
                    with (groups[block] / "hidden.f16.mmap").open("rb") as handle:
                        os.fsync(handle.fileno())
                torch.cuda.synchronize()
                wall = time.monotonic() - started
                peak_allocated = int(torch.cuda.max_memory_allocated())
                peak_reserved = int(torch.cuda.max_memory_reserved())
                for block in pending:
                    finish_shard(
                        policy,
                        groups[block],
                        layouts[block],
                        shard,
                        wall,
                        peak_allocated,
                        peak_reserved,
                    )
                print(
                    f"EXTRACT_PROGRESS stage={spec.stage} model={spec.label} group={dataset}/{split} "
                    f"shard={shard + 1}/{shard_count} blocks={','.join(map(str, pending))}",
                    flush=True,
                )
        finally:
            for handle in handles:
                handle.remove()
            captured.clear()
    for cache in caches.values():
        cache.flush()
    caches.clear()
    result = {}
    for block, layout in layouts.items():
        result[block] = finalize_cache(policy, groups[block], layout)
    return result


def stage_specs(stage: str) -> tuple[ModelSpec, ...]:
    if stage == "R1":
        return (
            ModelSpec(
                "Llama-3.2-3B", "llama32_3b", "Llama-3.2-3B", "1p5b", "llama",
                3072, 28, (21,), ALL_GROUPS, 4, stage, "second_model_family",
            ),
            ModelSpec(
                "Llama-3.1-8B", "llama31_8b", "Llama-3.1-8B", "7b", "llama",
                4096, 32, (24,), ALL_GROUPS, 2, stage, "second_model_family",
            ),
        )
    if stage == "R2":
        return (
            ModelSpec(
                "Qwen2-1.5B", "qwen2_generator_matched_1p5b", "Qwen2-1.5B", "1p5b", "qwen2",
                1536, 28, (21,),
                (("gsm8k", "train"), ("gsm8k", "val"), ("gsm8k", "test"), ("svamp", "test")),
                8, stage, "generator-matched replay",
            ),
            ModelSpec(
                "Qwen2-7B", "qwen2_generator_matched_7b", "Qwen2-7B", "7b", "qwen2",
                3584, 28, (21,),
                (("math", "train"), ("math", "val"), ("math", "test")),
                2, stage, "generator-matched replay",
            ),
        )
    if stage == "R3":
        return (
            ModelSpec(
                "Qwen2.5-Math-1.5B", "qwen25math_multidepth_1p5b", "Qwen2.5-Math-1.5B",
                "1p5b", "qwen2", 1536, 28, (7, 14, 28), TRAIN_VAL_GROUPS, 4, stage,
                "validation-only layer sensitivity cache",
            ),
            ModelSpec(
                "Qwen2.5-Math-7B", "qwen25math_multidepth_7b", "Qwen2.5-Math-7B",
                "7b", "qwen2", 3584, 28, (7, 14, 28), TRAIN_VAL_GROUPS, 2, stage,
                "validation-only layer sensitivity cache",
            ),
        )
    raise ValueError(f"unsupported stage={stage}")


def set_runtime_cache_environment(r1_root: Path) -> None:
    runtime = r1_root / "runtime"
    values = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HOME": str(runtime / "hf_home"),
        "TRANSFORMERS_CACHE": str(runtime / "hf_home" / "transformers"),
        "XDG_CACHE_HOME": str(runtime / "xdg_cache"),
        "CUDA_CACHE_PATH": str(runtime / "cuda_cache"),
        "TRITON_CACHE_DIR": str(runtime / "triton_cache"),
        "TMPDIR": str(runtime / "tmp"),
    }
    for key, value in values.items():
        os.environ[key] = value


def validate_fixed_inputs(v2_root: Path, model_root: Path) -> dict[str, Any]:
    protocol = v2_root / "configs" / "protocol_frozen.json"
    subsets = v2_root / "analysis" / "frozen_subsets.json"
    phaseb = model_root.parent / "backbones" / "PHASEB_MODEL_DOWNLOAD_MANIFEST.json"
    if model_root.name == "backbones":
        phaseb = model_root / "PHASEB_MODEL_DOWNLOAD_MANIFEST.json"
    observed = {
        "protocol": sha256_file(protocol),
        "frozen_subsets": sha256_file(subsets),
        "phaseb_manifest": sha256_file(phaseb),
    }
    expected = {
        "protocol": EXPECTED_PROTOCOL_SHA256,
        "frozen_subsets": EXPECTED_SUBSETS_SHA256,
        "phaseb_manifest": EXPECTED_PHASEB_MANIFEST_SHA256,
    }
    if observed != expected:
        raise RuntimeError(f"fixed input hash mismatch observed={observed} expected={expected}")
    return {key + "_sha256": value for key, value in observed.items()}


def update_status(
    policy: WritePolicy,
    r1_root: Path,
    stage: str,
    status: str,
    phase: str,
    detail: str,
) -> None:
    atomic_write_json(
        policy,
        r1_root / "status" / f"{stage.lower()}_status.json",
        {
            "stage": stage,
            "status": status,
            "phase": phase,
            "detail": detail,
            "updated_utc": now_utc(),
        },
    )


def code_records(r1_root: Path) -> list[dict[str, Any]]:
    names = [
        r1_root / "r1code" / "extraction_cde.py",
        r1_root / "scripts" / "r1_extract_llama.py",
        r1_root / "scripts" / "r2_extract_generator_matched_replay.py",
        r1_root / "scripts" / "r3_extract_multidepth_trainval.py",
        r1_root / "scripts" / "readonly_guard_cde.sh",
        r1_root / "scripts" / "disk_guard_cde.sh",
        r1_root / "start_r1_llama_extraction.sh",
        r1_root / "start_r2_generator_matched_replay.sh",
        r1_root / "start_r3_multidepth_trainval.sh",
    ]
    return [
        {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in names
    ]


def render_report(report: Mapping[str, Any]) -> str:
    lines = [
        f"# SG-LDSV revision · Stage {report['stage']} extraction report",
        "",
        f"> OVERALL_STATUS: **{report['gate']}**",
        f"> Generated UTC: `{report['completed_utc']}`",
        "",
        "## Scope",
        "",
        f"- Condition: `{report['condition']}`",
        f"- Backbone forward: **YES**",
        f"- Training/scoring/test-driven selection: **NO**",
        f"- V2 writes: **NO**",
        f"- Protocol SHA256: `{report['fixed_inputs']['protocol_sha256']}`",
        f"- Frozen subsets SHA256: `{report['fixed_inputs']['frozen_subsets_sha256']}`",
        f"- Phase-B manifest SHA256: `{report['fixed_inputs']['phaseb_manifest_sha256']}`",
        "",
        "## Caches",
        "",
        "| Model | Block | Groups | Input candidates | Stored response tokens | Payload GiB |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model in report["models"]:
        lines.append(
            f"| {model['label']} | {model['blocks']} | {model['cache_groups']} | "
            f"{model['input_candidates']} | {model['stored_response_tokens']} | "
            f"{model['payload_bytes'] / 2**30:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Quality gates",
            "",
            f"- Cache manifests: `{report['cache_manifest_count']}`",
            f"- NaN/Inf: `{report['nonfinite_count']}`",
            f"- Reread checks: `{report['reread_checks']}`; all bytewise equal: `{report['reread_all_equal']}`",
            f"- Truncation: `{report['truncation']}`",
            f"- Empty response masks: `{report['empty_response_mask_count']}`",
        ]
    )
    if report["stage"] == "R2":
        replay = report["generator_matched_replay"]
        lines.extend(
            [
                "",
                "## Generator-matched replay qualification",
                "",
                "- Matching is by generator backbone family and dataset route.",
                "- Canonical problem/solution text is re-encoded with the local base tokenizer under the frozen V2 verifier formatting and response-span mask.",
                "- Historical generation token IDs/configuration were not archived; numerical recovery of the historical generation state is not claimed.",
                f"- Original token IDs archived: `{replay['original_token_ids_archived']}`; original full generation prompt archived: `{replay['original_full_generation_prompt_archived']}`.",
                f"- Generator model revision archived: `{replay['generator_revision_archived']}`.",
                "- Historical sampling registry: seed 42, temperature 1.0, top-p 0.95; max-new-tokens 768 (GSM8K), 1024 (MATH/SVAMP).",
                "- Replay position IDs are recomputed from the verifier-formatted sequence; no historical KV cache or generation-time position state is restored.",
                "- Attention mask is right-padded full-sequence attention; cache selection uses the frozen character-offset response-span mask.",
            ]
        )
    if report["stage"] == "R3":
        lines.extend(
            [
                "",
                "## Corrected R-3 scope",
                "",
                "- Splits: train+val only (`50134` candidates per scale).",
                "- New blocks: 7, 14, 28.",
                "- Block 21: V2 read-only manifest references only; no copy and no test extraction.",
            ]
        )
    lines.extend(["", "## OPEN_QUESTIONS", "", "- None", "", f"FINAL: **{report['gate']}**", ""])
    return "\n".join(lines)


def run_stage(
    *,
    stage: str,
    v2_root: Path,
    r1_root: Path,
    model_root: Path,
    encoded_allowlist: str,
) -> dict[str, Any]:
    policy = WritePolicy(encoded_allowlist, r1_root)
    set_runtime_cache_environment(r1_root)
    fixed_inputs = validate_fixed_inputs(v2_root, model_root)
    specs = stage_specs(stage)
    update_status(policy, r1_root, stage, "RUNNING", "token_planning", "local tokenization; no truncation")
    prepared = []
    all_layouts: list[dict[str, Any]] = []
    shard_size = int(os.environ.get(f"SGLDSV_{stage}_SHARD_SIZE", SHARD_SIZE_DEFAULT))
    if shard_size <= 0:
        raise ValueError("shard size must be positive")
    for spec in specs:
        tokenizer, rows, layouts, metadata = prepare_model_layouts(
            policy, v2_root, r1_root, model_root, spec, shard_size
        )
        prepared.append((spec, tokenizer, rows, layouts, metadata))
        all_layouts.extend(layouts.values())
    dynamic_disk = exact_dynamic_disk_gate(r1_root, all_layouts)
    atomic_write_json(
        policy,
        r1_root / "status" / f"{stage.lower()}_exact_disk_gate.json",
        dynamic_disk,
    )
    update_status(policy, r1_root, stage, "RUNNING", "extraction", "bf16 backbone forward; fp16 cache")
    manifests: list[dict[str, Any]] = []
    model_reports = []
    for spec, tokenizer, rows_by_group, layouts, metadata in prepared:
        model = None
        try:
            incomplete = any(
                not (Path(layout["group_dir"]) / "cache_manifest.json").is_file()
                for layout in layouts.values()
            )
            if incomplete:
                model = load_model(model_root / spec.model_dir_name, spec)
            for dataset, split in spec.groups:
                selected_layouts = {
                    block: layouts[(dataset, split, block)] for block in spec.readout_blocks
                }
                if model is None:
                    values = {
                        block: finalize_cache(
                            policy, Path(layout["group_dir"]), layout
                        )
                        for block, layout in selected_layouts.items()
                    }
                else:
                    values = extract_group_multiblock(
                        policy,
                        model,
                        tokenizer,
                        rows_by_group[(dataset, split)],
                        spec,
                        dataset,
                        split,
                        selected_layouts,
                    )
                manifests.extend(values.values())
        finally:
            if model is not None:
                del model
            try:
                import gc
                import torch

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        model_manifests = [value for value in manifests if value["model_label"] == spec.label]
        model_reports.append(
            {
                "label": spec.label,
                "blocks": ",".join(map(str, spec.readout_blocks)),
                "cache_groups": len(model_manifests),
                "input_candidates": sum(EXPECTED_CANDIDATES[group] for group in spec.groups),
                "stored_response_tokens": sum(int(value["total_response_tokens"]) for value in model_manifests),
                "payload_bytes": sum(int(value["files"]["hidden.f16.mmap"]["bytes"]) for value in model_manifests),
                "model_metadata": metadata,
            }
        )
    expected_manifest_count = {"R1": 14, "R2": 7, "R3": 24}[stage]
    if len(manifests) != expected_manifest_count:
        raise RuntimeError(f"{stage}: cache manifests={len(manifests)} != {expected_manifest_count}")
    nonfinite = sum(int(value["nonfinite_count"]) for value in manifests)
    reread_checks = sum(len(value["random_reread_checks"]) for value in manifests)
    reread_all_equal = all(
        item["bytewise_equal"] and item["max_abs_diff"] == 0.0
        for value in manifests
        for item in value["random_reread_checks"]
    )
    empty = sum(int(value["empty_response_mask_count"]) for value in manifests)
    if nonfinite != 0 or not reread_all_equal or empty != 0:
        raise RuntimeError("terminal extraction quality gate failed")
    v2_block21_references = []
    if stage == "R3":
        for scale in ("1p5b", "7b"):
            for dataset, split in TRAIN_VAL_GROUPS:
                path = v2_cache_dir(v2_root, scale, dataset, split) / "cache_manifest.json"
                v2_block21_references.append(
                    {"scale": scale, "dataset": dataset, "split": split, "path": str(path), "sha256": sha256_file(path)}
                )
    gate = {
        "R1": "R1_LLAMA_EXTRACTION_PASS",
        "R2": "R2_GENERATOR_MATCHED_REPLAY_PASS",
        "R3": "R3_MULTIDEPTH_TRAINVAL_PASS",
    }[stage]
    condition = {
        "R1": "Llama second-model-family extraction",
        "R2": "generator-matched replay",
        "R3": "validation-only multi-depth extraction",
    }[stage]
    report = {
        "stage": stage,
        "status": "PASS",
        "gate": gate,
        "condition": condition,
        "completed_utc": now_utc(),
        "fixed_inputs": fixed_inputs,
        "dynamic_disk_gate": dynamic_disk,
        "models": model_reports,
        "cache_manifest_count": len(manifests),
        "cache_manifests": [
            {
                "path": str(Path(value["group_dir"]) / "cache_manifest.json"),
                "sha256": sha256_file(Path(value["group_dir"]) / "cache_manifest.json"),
                "candidate_count": value["candidate_count"],
                "total_response_tokens": value["total_response_tokens"],
                "shape": value["shape"],
                "dtype": value["dtype"],
            }
            for value in manifests
        ],
        "nonfinite_count": nonfinite,
        "reread_checks": reread_checks,
        "reread_all_equal": reread_all_equal,
        "truncation": False,
        "empty_response_mask_count": empty,
        "v2_block21_references": v2_block21_references,
        "generator_matched_replay": (
            {
                "terminology": "generator-matched replay",
                "original_token_ids_archived": False,
                "generator_revision_archived": False,
                "tokenizer_revision_evidence": "local tokenizer files and SHA256 stored per cache manifest",
                "chat_template_used": False,
                "original_full_generation_prompt_archived": False,
                "verifier_prompt_reconstructed_from_canonical_text": True,
                "verifier_format": FORMAT_TEMPLATE,
                "historical_sampling_registry": {
                    "seed": 42,
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "max_new_tokens": {"gsm8k": 768, "math": 1024, "svamp": 1024},
                },
                "position_ids": "recomputed from verifier-formatted input; historical generation state not restored",
                "attention_mask": "right-padded full-sequence attention",
                "response_mask": "frozen V2 character-offset response-span mask",
                "numerical_historical_generation_state_recovery_claimed": False,
            }
            if stage == "R2" else None
        ),
        "code": code_records(r1_root),
        "open_questions": [],
    }
    manifest_dir = r1_root / "manifests" / stage
    report_dir = r1_root / "reports" / stage
    atomic_write_json(policy, manifest_dir / "extraction_manifest.json", report)
    lines = []
    for record in report["code"] + report["cache_manifests"] + v2_block21_references:
        lines.append(f"{record['sha256']}  {record['path']}")
    atomic_write_text(policy, manifest_dir / "sha256.txt", "\n".join(lines) + "\n")
    atomic_write_text(policy, report_dir / f"STAGE_REPORT_{stage}.md", render_report(report))
    update_status(policy, r1_root, stage, "PASS", "complete", gate)
    return report


def synthetic_cache_roundtrip(root: Path) -> dict[str, Any]:
    """Small no-torch test of cache layout, resume markers, hash, and reread parity."""
    r1 = root / "r1"
    group = r1 / "caches" / "synthetic" / "gsm8k_train"
    allowed = ":".join(
        str(path)
        for path in (
            r1 / "caches" / "synthetic",
            r1 / "status",
            r1 / "manifests" / "RTEST",
            r1 / "reports" / "RTEST",
        )
    )
    policy = WritePolicy(allowed, r1)
    policy.mkdir(group)
    policy.mkdir(group / "shards")
    policy.mkdir(group / "validation")
    offsets = np.asarray([0, 2, 5], dtype=np.int64)
    atomic_save_npy(policy, group / "offsets.npy", offsets)
    atomic_write_text(
        policy,
        group / "candidate_meta.jsonl",
        '{"row":0,"dataset":"gsm8k","split":"train","problem_id":"a","candidate_index":0,"label":1,"response_tokens":2}\n'
        '{"row":1,"dataset":"gsm8k","split":"train","problem_id":"a","candidate_index":1,"label":0,"response_tokens":3}\n',
    )
    layout = {
        "schema_version": SCHEMA_VERSION,
        "stage": "RTEST",
        "condition": "synthetic",
        "kind": "response_hidden",
        "group_id": "synthetic",
        "group_dir": str(group),
        "model_label": "synthetic",
        "namespace": "synthetic",
        "dataset": "gsm8k",
        "split": "train",
        "candidate_count": 2,
        "total_response_tokens": 5,
        "hidden_size": 3,
        "shape": [5, 3],
        "dtype": "float16",
        "readout_block_one_based": 1,
        "hook_module_index_zero_based": 0,
        "shard_size_candidates": 2,
        "shard_count": 1,
        "sample_rows": [0, 1],
        "canonical_sha256": "synthetic",
        "model_config_sha256": "synthetic",
        "model_source_sha256": "synthetic",
        "tokenizer_fingerprint_sha256": "synthetic",
        "formatting_sha256": sha256_bytes(FORMAT_TEMPLATE.encode()),
        "model_context": 16,
        "truncation": False,
        "empty_response_mask_count": 0,
        "boundary_crossing_tokens_excluded": 0,
        "response_length": {"min": 2, "median": 2.5, "max": 3},
        "full_length_max": 8,
        "created_utc": now_utc(),
        "files": {
            "offsets.npy": {"bytes": (group / "offsets.npy").stat().st_size, "sha256": sha256_file(group / "offsets.npy")},
            "candidate_meta.jsonl": {"bytes": (group / "candidate_meta.jsonl").stat().st_size, "sha256": sha256_file(group / "candidate_meta.jsonl")},
        },
    }
    atomic_write_json(policy, group / "cache_layout.json", layout)
    path = ensure_hidden_file(policy, group, layout)
    values = np.arange(15, dtype=np.float16).reshape(5, 3)
    cache = np.memmap(path, dtype=CACHE_DTYPE, mode="r+", shape=(5, 3))
    cache[:] = values
    cache.flush()
    del cache
    save_reference(policy, group, 0, values[:2])
    save_reference(policy, group, 1, values[2:])
    finish_shard(policy, group, layout, 0, 0.01, 0, 0)
    if not verify_shard_marker(group, layout, 0):
        raise AssertionError("synthetic resume marker failed")
    manifest = finalize_cache(policy, group, layout)
    return manifest
