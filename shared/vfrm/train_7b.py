from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .cache_io_7b import atomic_write_json, sha256_file
from .heads import (
    HSTV_METHODS,
    attach_transition_support,
    create_head,
    has_trainable_lambda,
    trainable_parameter_count,
)
from .pair_dataset_7b import (
    HiddenCacheDataset,
    MarkerSupportStore,
    PairRecord,
    build_problem_pairs,
    collate_candidates,
)


BACKBONE_NAME = "Qwen2.5-Math-7B"
HIDDEN_SIZE_7B = 3584
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
PAIR_BATCH_SIZE = 32
MAX_EPOCHS = 5
PATIENCE = 2
GRADIENT_CLIP = 1.0


@dataclass(frozen=True)
class TrainingFamily:
    name: str
    train_cache: Path
    val_cache: Path
    train_support: Path | None = None
    val_support: Path | None = None


def _seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def _atomic_torch_save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _atomic_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _chunks(values: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _prepare_batch(
    cache: HiddenCacheDataset,
    pairs: Sequence[PairRecord],
    device: torch.device,
    support: MarkerSupportStore | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = [pair.positive_row for pair in pairs] + [pair.negative_row for pair in pairs]
    H, mask, transition_support = collate_candidates(cache, rows, support)
    H = H.to(device=device, dtype=torch.float32, non_blocking=True)
    mask = mask.to(device=device, non_blocking=True)
    if transition_support is not None:
        transition_support = transition_support.to(device=device, non_blocking=True)
        mask = attach_transition_support(mask, transition_support)
    return H, mask


def _scores_for_rows(
    *,
    head: torch.nn.Module,
    cache: HiddenCacheDataset,
    rows: Sequence[int],
    device: torch.device,
    support: MarkerSupportStore | None,
    candidate_batch_size: int = 64,
    diagnostics: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    scores = np.empty(len(rows), dtype=np.float64)
    gate_values: list[np.ndarray] = []
    endpoint_values: list[np.ndarray] = []
    local_values: list[np.ndarray] = []
    head.eval()
    with torch.inference_mode():
        for start in range(0, len(rows), candidate_batch_size):
            batch_rows = rows[start : start + candidate_batch_size]
            H, mask, transition_support = collate_candidates(cache, batch_rows, support)
            H = H.to(device=device, dtype=torch.float32, non_blocking=True)
            mask = mask.to(device=device, non_blocking=True)
            if transition_support is not None:
                mask = attach_transition_support(
                    mask,
                    transition_support.to(device=device, non_blocking=True),
                )
            output = head(H, mask)
            batch_score = output["score"].detach().cpu().to(torch.float64).numpy()
            if not np.isfinite(batch_score).all():
                raise FloatingPointError("non-finite validation score")
            scores[start : start + len(batch_rows)] = batch_score
            if diagnostics and "gate_values" in output:
                valid = output["transition_mask"].bool()
                gate_values.append(output["gate_values"][valid].detach().cpu().float().numpy())
                endpoint_values.append(output["endpoint_score"].detach().cpu().float().numpy())
                local_values.append(output["local_score"].detach().cpu().float().numpy())
    summary: dict[str, float] = {}
    if diagnostics:
        gates = np.concatenate(gate_values) if gate_values else np.empty(0, dtype=np.float32)
        endpoints = np.concatenate(endpoint_values) if endpoint_values else np.empty(0, dtype=np.float32)
        locals_ = np.concatenate(local_values) if local_values else np.empty(0, dtype=np.float32)
        if gates.size:
            summary.update(
                {
                    "mean_gate": float(gates.mean()),
                    "gate_std": float(gates.std(ddof=0)),
                    "gate_p05": float(np.percentile(gates, 5)),
                    "gate_p25": float(np.percentile(gates, 25)),
                    "gate_p50": float(np.percentile(gates, 50)),
                    "gate_p75": float(np.percentile(gates, 75)),
                    "gate_p95": float(np.percentile(gates, 95)),
                    "endpoint_score_std": float(endpoints.std(ddof=0)),
                    "local_score_std": float(locals_.std(ddof=0)),
                }
            )
    return scores, summary


def pair_metrics(
    scores: np.ndarray,
    pairs: Sequence[PairRecord],
) -> tuple[float, float, dict[str, float]]:
    correct_by_problem: dict[str, list[float]] = defaultdict(list)
    for pair in pairs:
        correct_by_problem[pair.problem_key].append(
            float(scores[pair.positive_row] > scores[pair.negative_row])
        )
    per_problem = {
        problem: float(np.mean(correct)) for problem, correct in correct_by_problem.items()
    }
    macro = float(np.mean(list(per_problem.values())))
    all_correct = [item for values in correct_by_problem.values() for item in values]
    micro = float(np.mean(all_correct))
    if not math.isfinite(macro) or not math.isfinite(micro):
        raise FloatingPointError("non-finite Pair-Macro/Micro")
    return macro, micro, per_problem


def _checkpoint_payload(
    *,
    head: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    method: str,
    family: str,
    seed: int,
    epoch: int,
    history: list[dict[str, Any]],
    best_epoch: int,
    best_macro: float,
    best_micro: float,
    stale_epochs: int,
    protocol_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": "SGLDSV_CONTROLLED_TRAIN_CHECKPOINT_V1",
        "method": method,
        "family": family,
        "backbone": BACKBONE_NAME,
        "hidden_size": HIDDEN_SIZE_7B,
        "seed": seed,
        "epoch": epoch,
        "head_state_dict": head.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history,
        "best_epoch": best_epoch,
        "best_val_pair_macro": best_macro,
        "best_val_pair_micro": best_micro,
        "stale_epochs": stale_epochs,
        "protocol_sha256": protocol_sha256,
    }


def run_controlled_training(
    *,
    project_root: Path,
    family: TrainingFamily,
    method: str,
    seed: int,
    protocol_path: Path,
) -> dict[str, Any]:
    started = time.monotonic()
    run_dir = project_root / "checkpoints" / "qwen25math_7b" / family.name / method / f"seed_{seed}"
    result_path = run_dir / "run_result.json"
    best_path = run_dir / "best.pt"
    last_path = run_dir / "last.pt"
    log_path = project_root / "logs" / "train_7b" / f"{family.name}_{method}_seed_{seed}.jsonl"
    protocol_sha = sha256_file(protocol_path)
    if result_path.is_file():
        existing = json.loads(result_path.read_text(encoding="utf-8"))
        if (
            existing.get("status") == "PASS"
            and existing.get("protocol_sha256") == protocol_sha
            and best_path.is_file()
            and last_path.is_file()
            and log_path.is_file()
        ):
            if existing.get("best_checkpoint_sha256") != sha256_file(best_path):
                raise RuntimeError(f"completed run best checkpoint hash mismatch: {result_path}")
            if existing.get("last_checkpoint_sha256") != sha256_file(last_path):
                raise RuntimeError(f"completed run last checkpoint hash mismatch: {result_path}")
            if existing.get("log_sha256") != sha256_file(log_path):
                raise RuntimeError(f"completed run log hash mismatch: {result_path}")
            print(f"SKIP completed {family.name}/{method}/seed={seed}", flush=True)
            return existing
        raise RuntimeError(
            f"existing completed-run record is inconsistent; refusing silent overwrite: {result_path}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("WO-06/TRAIN requires CUDA for controlled training")
    device = torch.device("cuda")
    _seed_everything(seed)
    train_cache = HiddenCacheDataset(family.train_cache)
    val_cache = HiddenCacheDataset(family.val_cache)
    train_support = (
        MarkerSupportStore(family.train_support, train_cache)
        if method in HSTV_METHODS and family.train_support is not None
        else None
    )
    val_support = (
        MarkerSupportStore(family.val_support, val_cache)
        if method in HSTV_METHODS and family.val_support is not None
        else None
    )
    if method in HSTV_METHODS and (train_support is None or val_support is None):
        raise RuntimeError(f"{method} requires train and validation HSTV support caches")
    train_pairs, train_pair_stats = build_problem_pairs(train_cache.metadata, seed=seed)
    val_pairs, val_pair_stats = build_problem_pairs(val_cache.metadata, seed=seed)
    val_rows = list(range(len(val_cache)))
    head = create_head(method, d=HIDDEN_SIZE_7B).to(device=device, dtype=torch.float32)
    if any(parameter.dtype != torch.float32 for parameter in head.parameters()):
        raise RuntimeError("head parameters are not all float32")
    parameter_count = trainable_parameter_count(head)
    print(
        f"RUN {family.name}/{method}/seed={seed} trainable_parameters={parameter_count}",
        flush=True,
    )
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    history: list[dict[str, Any]] = []
    start_epoch = 1
    best_epoch = 0
    best_macro = -math.inf
    best_micro = -math.inf
    stale_epochs = 0
    if last_path.is_file() and not result_path.is_file():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
        expected = (method, family.name, seed, protocol_sha)
        observed = (
            checkpoint.get("method"), checkpoint.get("family"), checkpoint.get("seed"), checkpoint.get("protocol_sha256")
        )
        if observed != expected:
            raise RuntimeError(f"incompatible resume checkpoint: {last_path}")
        head.load_state_dict(checkpoint["head_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        history = list(checkpoint["history"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_epoch = int(checkpoint["best_epoch"])
        best_macro = float(checkpoint["best_val_pair_macro"])
        best_micro = float(checkpoint["best_val_pair_micro"])
        stale_epochs = int(checkpoint["stale_epochs"])
        print(f"RESUME {family.name}/{method}/seed={seed} epoch={start_epoch}", flush=True)
        if stale_epochs >= PATIENCE:
            start_epoch = MAX_EPOCHS + 1

    for epoch in range(start_epoch, MAX_EPOCHS + 1):
        epoch_start = time.monotonic()
        head.train()
        shuffled = list(train_pairs)
        random.Random(seed + epoch * 1_000_003).shuffle(shuffled)
        loss_sum = 0.0
        pair_count = 0
        for batch_pairs in _chunks(shuffled, PAIR_BATCH_SIZE):
            H, mask = _prepare_batch(train_cache, batch_pairs, device, train_support)
            optimizer.zero_grad(set_to_none=True)
            output = head(H, mask)
            scores = output["score"]
            count = len(batch_pairs)
            loss = F.softplus(-(scores[:count] - scores[count:])).mean()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(
                    f"non-finite training loss {family.name}/{method}/seed={seed}/epoch={epoch}"
                )
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(head.parameters(), GRADIENT_CLIP)
            if not bool(torch.isfinite(grad_norm)):
                raise FloatingPointError("non-finite gradient norm")
            optimizer.step()
            loss_sum += float(loss.detach().cpu()) * count
            pair_count += count
        train_loss = loss_sum / pair_count
        val_scores, diagnostics = _scores_for_rows(
            head=head,
            cache=val_cache,
            rows=val_rows,
            device=device,
            support=val_support,
            diagnostics=(method == "sg_ldsv"),
        )
        val_macro, val_micro, _ = pair_metrics(val_scores, val_pairs)
        lambda_value = (
            float(head.lambda_local.detach().cpu()) if has_trainable_lambda(head) else None
        )
        record: dict[str, Any] = {
            "method": method,
            "backbone": BACKBONE_NAME,
            "dataset_family": family.name,
            "seed": seed,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_pair_macro": val_macro,
            "val_pair_micro": val_micro,
            "lambda": lambda_value,
            "lr": LEARNING_RATE,
            "learning_rate": LEARNING_RATE,
            "epoch_wall_seconds": time.monotonic() - epoch_start,
        }
        record.update(diagnostics)
        if not all(
            value is None or not isinstance(value, float) or math.isfinite(value)
            for value in record.values()
        ):
            raise FloatingPointError("non-finite training log value")
        history.append(record)
        improved = val_macro > best_macro
        if improved:
            best_epoch = epoch
            best_macro = val_macro
            best_micro = val_micro
            stale_epochs = 0
        else:
            stale_epochs += 1
        payload = _checkpoint_payload(
            head=head,
            optimizer=optimizer,
            method=method,
            family=family.name,
            seed=seed,
            epoch=epoch,
            history=history,
            best_epoch=best_epoch,
            best_macro=best_macro,
            best_micro=best_micro,
            stale_epochs=stale_epochs,
            protocol_sha256=protocol_sha,
        )
        _atomic_torch_save(last_path, payload)
        if improved:
            _atomic_torch_save(best_path, payload)
        _atomic_jsonl(log_path, history)
        print(
            f"EPOCH {family.name}/{method}/seed={seed} {epoch}/{MAX_EPOCHS} "
            f"loss={train_loss:.8f} val_macro={val_macro:.8f} val_micro={val_micro:.8f}",
            flush=True,
        )
        if stale_epochs >= PATIENCE:
            print(f"EARLY_STOP stale_epochs={stale_epochs}", flush=True)
            break

    if not history or best_epoch <= 0 or not best_path.is_file() or not last_path.is_file():
        raise RuntimeError("run failed checkpoint/validation completeness checks")
    if not all(math.isfinite(float(row["train_loss"])) for row in history):
        raise FloatingPointError("run history has non-finite loss")
    best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    best_record = next(row for row in history if int(row["epoch"]) == best_epoch)
    result = {
        "status": "PASS",
        "schema_version": "SGLDSV_CONTROLLED_TRAIN_RESULT_V1",
        "method": method,
        "dataset_family": family.name,
        "seed": seed,
        "backbone": BACKBONE_NAME,
        "trainable_parameters": parameter_count,
        "train_pairs": train_pair_stats,
        "validation_pairs": val_pair_stats,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_val_pair_macro": best_macro,
        "best_val_pair_micro": best_micro,
        "final_lambda": history[-1]["lambda"],
        "best_epoch_diagnostics": {
            key: best_record[key]
            for key in (
                "mean_gate", "gate_std", "gate_p05", "gate_p25", "gate_p50", "gate_p75", "gate_p95",
                "endpoint_score_std", "local_score_std",
            )
            if key in best_record
        },
        "wall_seconds": float(sum(float(row["epoch_wall_seconds"]) for row in history)),
        "early_stopped": len(history) < MAX_EPOCHS,
        "protocol_sha256": protocol_sha,
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "log_path": str(log_path),
        "best_checkpoint_sha256": sha256_file(best_path),
        "last_checkpoint_sha256": sha256_file(last_path),
        "log_sha256": sha256_file(log_path),
        "best_checkpoint_epoch_verified": int(best_checkpoint["epoch"]),
        "nan_count": 0,
    }
    if result["best_checkpoint_epoch_verified"] != best_epoch:
        raise RuntimeError("best checkpoint epoch mismatch")
    atomic_write_json(result_path, result)
    return result
