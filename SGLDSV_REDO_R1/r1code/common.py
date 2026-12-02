from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np


V2_ROOT = Path("/root/autodl-tmp/SGLDSV_REDO")
R1_ROOT = Path("/root/autodl-tmp/SGLDSV_REDO_R1")
MODEL_ROOT = Path("/root/autodl-tmp/SGLDSV_MODELS")
PROTOCOL_SHA256 = "29a1131a746c5f969469021bf970a8dfd02d651bc4435d0e4b4da6d6082c673b"
FROZEN_SUBSETS_SHA256 = "be1240890b16be0be7d7ef64d6bb7036e54d5fa5a22e0e34aaa030daf17a62b8"
SEEDS = (42, 123, 456)
FAMILIES = ("gsm8k", "math")
SCALES = {
    "1p5b": {"namespace": "qwen25math_1p5b", "hidden_size": 1536, "backbone": "Qwen2.5-Math-1.5B"},
    "7b": {"namespace": "qwen25math_7b", "hidden_size": 3584, "backbone": "Qwen2.5-Math-7B"},
}
EXPECTED_COUNTS = {
    ("gsm8k", "train"): 26967,
    ("gsm8k", "val"): 2988,
    ("gsm8k", "test"): 17925,
    ("math", "train"): 18133,
    ("math", "val"): 2046,
    ("math", "test"): 4174,
    ("svamp", "test"): 13941,
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def now_utc() -> str:
    import datetime

    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def atomic_text(path: str | Path, value: str) -> None:
    target = Path(path)
    ensure_r1_path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)


def atomic_json(path: str | Path, value: Any) -> None:
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n")


def atomic_csv(path: str | Path, rows: Sequence[dict[str, Any]], fields: Sequence[str] | None = None) -> None:
    target = Path(path)
    ensure_r1_path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    temporary = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)


def ensure_r1_path(path: Path) -> None:
    resolved_parent = path.parent.resolve()
    root = R1_ROOT.resolve()
    if resolved_parent != root and root not in resolved_parent.parents:
        raise RuntimeError(f"write outside SGLDSV_REDO_R1 is forbidden: {path}")


def require_v2() -> dict[str, str]:
    if not V2_ROOT.is_dir() or not R1_ROOT.is_dir():
        raise FileNotFoundError("V2 or R1 project root missing")
    protocol = V2_ROOT / "configs" / "protocol_frozen.json"
    subsets = V2_ROOT / "analysis" / "frozen_subsets.json"
    observed_protocol = sha256_file(protocol)
    observed_subsets = sha256_file(subsets)
    if observed_protocol != PROTOCOL_SHA256:
        raise RuntimeError(f"V2 protocol drift: {observed_protocol}")
    if observed_subsets != FROZEN_SUBSETS_SHA256:
        raise RuntimeError(f"V2 frozen subsets drift: {observed_subsets}")
    return {"protocol": observed_protocol, "frozen_subsets": observed_subsets}


def install_v2_import_path() -> None:
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    value = str(V2_ROOT)
    if value not in sys.path:
        sys.path.insert(0, value)


def cache_dir(scale: str, dataset: str, split: str) -> Path:
    return V2_ROOT / "caches" / SCALES[scale]["namespace"] / f"{dataset}_{split}"


def canonical_path(dataset: str, split: str) -> Path:
    return V2_ROOT / "data_canonical" / f"{dataset}_{split}.jsonl"


def checkpoint_path(scale: str, family: str, method: str, seed: int) -> Path:
    return V2_ROOT / "checkpoints" / SCALES[scale]["namespace"] / family / method / f"seed_{seed}" / "best.pt"


def score_path(scale: str, dataset: str, method: str, seed: int) -> Path:
    return V2_ROOT / "scores" / scale / dataset / f"{dataset}_test__{method}__seed_{seed}.jsonl"


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: JSONL row is not object")
            yield value


def problem_key(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class HiddenCache:
    def __init__(self, scale: str, dataset: str, split: str):
        self.scale = scale
        self.dataset = dataset
        self.split = split
        self.group_dir = cache_dir(scale, dataset, split)
        manifest_path = self.group_dir / "cache_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("status") != "PASS" or self.manifest.get("kind") != "layer21":
            raise RuntimeError(f"not an accepted layer21 cache: {self.group_dir}")
        if self.manifest.get("dtype") != "float16":
            raise RuntimeError(f"cache dtype drift: {self.group_dir}")
        self.hidden_size = int(SCALES[scale]["hidden_size"])
        self.offsets = np.load(self.group_dir / "offsets.npy", allow_pickle=False, mmap_mode="r")
        self.metadata = list(iter_jsonl(self.group_dir / "candidate_meta.jsonl"))
        expected = EXPECTED_COUNTS[(dataset, split)]
        if len(self.metadata) != expected or self.offsets.shape != (expected + 1,):
            raise RuntimeError(f"cache count mismatch {scale}/{dataset}/{split}")
        total = int(self.offsets[-1])
        manifest_total = int(self.manifest["total_response_tokens"])
        if total != manifest_total:
            raise RuntimeError("offset total differs from cache manifest")
        self.hidden = np.memmap(
            self.group_dir / "hidden.f16.mmap",
            dtype=np.dtype("<f2"),
            mode="r",
            shape=(total, self.hidden_size),
        )
        self.lengths = np.diff(self.offsets).astype(np.int64)
        if bool(np.any(self.lengths <= 0)):
            raise RuntimeError("empty response in accepted cache")

    def __len__(self) -> int:
        return len(self.metadata)

    def sequence(self, row: int) -> np.ndarray:
        start, end = int(self.offsets[row]), int(self.offsets[row + 1])
        return np.asarray(self.hidden[start:end])


def load_head(scale: str, family: str, method: str, seed: int, device: Any):
    import torch

    install_v2_import_path()
    from vfrm.heads import create_head

    path = checkpoint_path(scale, family, method, seed)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if (
        checkpoint.get("method") != method
        or checkpoint.get("family") != family
        or int(checkpoint.get("seed")) != seed
        or checkpoint.get("protocol_sha256") != PROTOCOL_SHA256
    ):
        raise RuntimeError(f"frozen checkpoint identity drift: {path}")
    head = create_head(method, d=int(SCALES[scale]["hidden_size"]))
    head.load_state_dict(checkpoint["head_state_dict"], strict=True)
    return head.to(device=device, dtype=torch.float32).eval(), checkpoint, path


def build_pairs(metadata: Sequence[dict[str, Any]], seed: int):
    install_v2_import_path()
    from vfrm.pair_dataset import build_problem_pairs

    return build_problem_pairs(metadata, seed=seed)


def seed_everything(seed: int) -> None:
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def chunks(values: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def collate(cache: HiddenCache, rows: Sequence[int], device: Any, transform=None):
    import torch

    lengths = [int(cache.lengths[row]) for row in rows]
    maximum = max(lengths)
    H = torch.zeros((len(rows), maximum, cache.hidden_size), dtype=torch.float32)
    mask = torch.zeros((len(rows), maximum), dtype=torch.bool)
    originals = torch.zeros((len(rows), cache.hidden_size), dtype=torch.float32)
    for batch_row, (row, length) in enumerate(zip(rows, lengths)):
        sequence = np.array(cache.sequence(row), dtype=np.float32, copy=True)
        originals[batch_row] = torch.from_numpy(sequence[-1].copy())
        if transform is not None:
            sequence = transform(cache, row, sequence)
        H[batch_row, :length] = torch.from_numpy(sequence)
        mask[batch_row, :length] = True
    H = H.to(device=device, non_blocking=True)
    mask = mask.to(device=device, non_blocking=True)
    originals = originals.to(device=device, non_blocking=True)
    return H, mask, originals


def score_rows(head, cache: HiddenCache, rows: Sequence[int], device: Any, *, transform=None, batch_size: int = 64):
    import torch

    output = np.empty(len(rows), dtype=np.float64)
    head.eval()
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            selected = rows[start : start + batch_size]
            H, mask, original_last = collate(cache, selected, device, transform)
            mask.original_endpoint_last = original_last
            values = head(H, mask)["score"].detach().cpu().double().numpy()
            if not np.isfinite(values).all():
                raise FloatingPointError("nonfinite head scores")
            output[start : start + len(selected)] = values
    return output


def pair_metrics(scores: np.ndarray, pairs: Sequence[Any]) -> tuple[float, float, dict[str, float]]:
    by_problem: dict[str, list[float]] = defaultdict(list)
    for pair in pairs:
        difference = float(scores[pair.positive_row] - scores[pair.negative_row])
        by_problem[pair.problem_key].append(1.0 if difference > 0 else 0.5 if difference == 0 else 0.0)
    macro_map = {key: float(np.mean(values)) for key, values in by_problem.items()}
    macro = float(np.mean(list(macro_map.values())))
    micro = float(np.mean([item for values in by_problem.values() for item in values]))
    if not math.isfinite(macro) or not math.isfinite(micro):
        raise FloatingPointError("nonfinite pair metric")
    return macro, micro, macro_map


def load_score_vector(scale: str, dataset: str, method: str, seed: int, metadata: Sequence[dict[str, Any]]) -> np.ndarray:
    path = score_path(scale, dataset, method, seed)
    values = np.empty(len(metadata), dtype=np.float64)
    with path.open("r", encoding="utf-8") as handle:
        header = json.loads(handle.readline())
        if not isinstance(header.get("__metadata__"), dict):
            raise RuntimeError(f"score header missing: {path}")
        count = 0
        for index, line in enumerate(handle):
            row = json.loads(line)
            expected = metadata[index]
            if (
                row.get("dataset") != dataset
                or row.get("split") != "test"
                or problem_key(row.get("problem_id")) != problem_key(expected.get("problem_id"))
                or int(row.get("candidate_index")) != int(expected.get("candidate_index"))
                or row.get("method") != method
                or int(row.get("seed")) != seed
            ):
                raise RuntimeError(f"score alignment drift {path}:{index + 2}")
            values[index] = float(row["score"])
            count += 1
        if count != len(metadata):
            raise RuntimeError(f"score row count drift: {path}")
    if not np.isfinite(values).all():
        raise FloatingPointError(f"nonfinite frozen score: {path}")
    return values


def compute_v2_metrics(scale: str, cache: HiddenCache, scores: np.ndarray) -> dict[str, Any]:
    install_v2_import_path()
    subsets = json.loads((V2_ROOT / "analysis" / "frozen_subsets.json").read_text(encoding="utf-8"))
    if scale == "1p5b":
        from vfrm.evaluate import compute_metrics
    else:
        from vfrm.evaluate_7b import compute_metrics
    return compute_metrics(metadata=cache.metadata, scores=scores, frozen_dataset=subsets["datasets"][cache.dataset])


def group_rows(metadata: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    raw: dict[str, Any] = {}
    for index, row in enumerate(metadata):
        key = problem_key(row["problem_id"])
        grouped[key].append(index)
        raw[key] = row["problem_id"]
    return [{"key": key, "problem_id": raw[key], "rows": grouped[key]} for key in sorted(grouped)]


def distribution(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {key: float("nan") for key in ("n", "mean", "std", "p05", "p25", "p50", "p75", "p95", "min", "max")}
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std(ddof=0)),
        "p05": float(np.percentile(array, 5)),
        "p25": float(np.percentile(array, 25)),
        "p50": float(np.percentile(array, 50)),
        "p75": float(np.percentile(array, 75)),
        "p95": float(np.percentile(array, 95)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def sample_sd(values: Sequence[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def source_record(path: Path) -> dict[str, Any]:
    return {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}


def stage_status(stage: str, status: str, **extra: Any) -> None:
    atomic_json(R1_ROOT / "status" / f"{stage}.json", {"stage": stage, "status": status, "updated_utc": now_utc(), **extra})


def disk_gate_record(stage: str) -> dict[str, Any]:
    path = R1_ROOT / "status" / f"{stage.lower()}_disk_gate_before.json"
    if not path.is_file():
        raise FileNotFoundError(f"CR-39 disk gate record missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("stage") != stage or value.get("when") != "before" or value.get("status") != "PASS":
        raise RuntimeError(f"CR-39 disk gate record invalid: {path}")
    return value


def module_sha(module_file: str) -> str:
    return sha256_file(Path(module_file))


def release_file_pages(roots: Sequence[Path]) -> dict[str, int]:
    advised = 0
    logical_bytes = 0
    errors = 0
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return {"files": 0, "logical_bytes": 0, "errors": 0}
    for root in roots:
        paths = [root] if root.is_file() else sorted(path for path in root.rglob("*") if path.is_file()) if root.is_dir() else []
        for path in paths:
            try:
                size = path.stat().st_size
                if size < 8 * 1024 * 1024:
                    continue
                descriptor = os.open(path, os.O_RDONLY)
                try:
                    os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(descriptor)
                advised += 1
                logical_bytes += size
            except OSError:
                errors += 1
    return {"files": advised, "logical_bytes": logical_bytes, "errors": errors}
