from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .cache_io_7b import atomic_write_json, atomic_write_text, sha256_file
from .wo06_config import PROJECT_ROOT, RELEASE_ID


def problem_key(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def score_sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".manifest.json")


def atomic_write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[dict[str, Any]]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def code_commit() -> str:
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


def code_bundle_sha256() -> str:
    paths = [
        PROJECT_ROOT / "vfrm" / "wo06_config.py",
        PROJECT_ROOT / "vfrm" / "wo06_io.py",
        PROJECT_ROOT / "vfrm" / "sc_fusion_7b.py",
        PROJECT_ROOT / "vfrm" / "statistics_7b.py",
        PROJECT_ROOT / "vfrm" / "wo06_stage.py",
        PROJECT_ROOT / "scripts" / "19_sc_fusion_7b.py",
        PROJECT_ROOT / "scripts" / "20_statistics_7b.py",
        PROJECT_ROOT / "scripts" / "12_wo06_prepare.py",
        PROJECT_ROOT / "scripts" / "21_finalize_wo06.py",
    ]
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(PROJECT_ROOT)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


__all__ = [
    "atomic_save_npz",
    "atomic_write_csv",
    "atomic_write_json",
    "atomic_write_text",
    "code_bundle_sha256",
    "code_commit",
    "problem_key",
    "score_sidecar",
    "sha256_file",
]
