from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .cache_io_7b import (
    CACHE_DTYPE,
    HIDDEN_SIZE,
    finalize_cache,
    layer21_memmap,
    progress_from_done,
    save_reference,
    shard_bounds,
    start_shard,
    finish_shard,
    verify_done_marker,
)
from .formatting import TokenizedVerifierBatch, tokenize_verifier_batch


MODEL_CONTEXT = 4096


def load_local_tokenizer(model_path: str | Path) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        use_fast=True,
        trust_remote_code=False,
    )
    if not bool(getattr(tokenizer, "is_fast", False)):
        raise RuntimeError("Qwen 7B tokenizer is not fast; offset mapping unavailable")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise RuntimeError("tokenizer has neither pad_token_id nor eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_7b_model(model_path: str | Path) -> Any:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; extraction requires GPU")
    config = AutoConfig.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=False)
    hidden_size = int(getattr(config, "hidden_size", -1))
    layers = int(getattr(config, "num_hidden_layers", -1))
    context = int(getattr(config, "max_position_embeddings", -1))
    if (hidden_size, layers) != (3584, 28):
        raise RuntimeError(
            f"qwen_math_7b config mismatch: hidden_size={hidden_size}, layers={layers}"
        )
    if context < MODEL_CONTEXT:
        raise RuntimeError(f"model context={context} < frozen context check={MODEL_CONTEXT}")
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=False,
    )
    model.eval().cuda()
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if len(model.model.layers) != 28:
        raise RuntimeError(f"loaded model block count={len(model.model.layers)} != 28")
    floating_dtypes = {parameter.dtype for parameter in model.parameters() if parameter.is_floating_point()}
    if floating_dtypes != {torch.bfloat16}:
        raise RuntimeError(f"backbone floating parameter dtypes are not all bf16: {floating_dtypes}")
    return model


def forward_layer21_batch(model: Any, batch: TokenizedVerifierBatch) -> np.ndarray:
    import torch

    captured: dict[str, Any] = {}

    def hook_fn(_module: Any, _inputs: Any, output: Any) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        captured["h21"] = hidden.detach()

    handle = model.model.layers[20].register_forward_hook(hook_fn)
    try:
        with torch.inference_mode():
            _ = model.model(
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
                use_cache=False,
                output_hidden_states=False,
                return_dict=True,
            )
        hidden = captured.get("h21")
        if hidden is None:
            raise RuntimeError("layer21 hook did not fire")
        selected = hidden[batch.response_mask]
        if selected.ndim != 2 or selected.shape[1] != HIDDEN_SIZE:
            raise RuntimeError(f"unexpected layer21 response shape: {tuple(selected.shape)}")
        return selected.to(dtype=torch.float16, device="cpu").numpy()
    finally:
        handle.remove()


def extract_layer21_group(
    *,
    model: Any,
    tokenizer: Any,
    rows: Sequence[dict[str, Any]],
    group_dir: Path,
    layout: dict[str, Any],
    batch_size: int,
) -> dict[str, Any]:
    import torch

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    manifest_path = group_dir / "cache_manifest.json"
    if manifest_path.is_file():
        return finalize_cache(group_dir, layout)
    offsets = np.load(group_dir / "offsets.npy", allow_pickle=False, mmap_mode="r")
    cache = layer21_memmap(group_dir, layout, mode="r+")
    sample_rows = set(int(value) for value in layout["sample_rows"])
    captured: dict[str, Any] = {}

    def hook_fn(_module: Any, _inputs: Any, output: Any) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        captured["h21"] = hidden.detach()

    handle = model.model.layers[20].register_forward_hook(hook_fn)
    try:
        for shard_index in range(int(layout["shard_count"])):
            if verify_done_marker(group_dir, layout, shard_index):
                continue
            row_start, row_end = start_shard(group_dir, layout, shard_index)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.monotonic()
            for batch_start in range(row_start, row_end, batch_size):
                batch_end = min(row_end, batch_start + batch_size)
                selected_rows = rows[batch_start:batch_end]
                cpu_batch = tokenize_verifier_batch(
                    tokenizer,
                    [row["problem"] for row in selected_rows],
                    [row["solution_text"] for row in selected_rows],
                    model_context=MODEL_CONTEXT,
                )
                expected_lengths = np.diff(offsets[batch_start : batch_end + 1]).astype(int).tolist()
                if cpu_batch.response_lengths != expected_lengths:
                    raise RuntimeError(
                        f"{layout['group_id']} rows {batch_start}:{batch_end}: token plan changed"
                    )
                batch = cpu_batch.to(torch.device("cuda:0"))
                captured.clear()
                with torch.inference_mode():
                    _ = model.model(
                        input_ids=batch.input_ids,
                        attention_mask=batch.attention_mask,
                        use_cache=False,
                        output_hidden_states=False,
                        return_dict=True,
                    )
                hidden = captured.get("h21")
                if hidden is None:
                    raise RuntimeError("layer21 hook did not fire")
                flat = hidden[batch.response_mask].to(dtype=torch.float16, device="cpu").numpy()
                if not np.isfinite(flat).all():
                    raise FloatingPointError(
                        f"{layout['group_id']} rows {batch_start}:{batch_end}: NaN/Inf in layer21 output"
                    )
                token_start = int(offsets[batch_start])
                token_end = int(offsets[batch_end])
                if flat.shape != (token_end - token_start, HIDDEN_SIZE):
                    raise RuntimeError(
                        f"{layout['group_id']}: flat shape {flat.shape} != {(token_end-token_start, HIDDEN_SIZE)}"
                    )
                cache[token_start:token_end] = np.asarray(flat, dtype=CACHE_DTYPE)
                for local_index, global_row in enumerate(range(batch_start, batch_end)):
                    if global_row in sample_rows:
                        reference = hidden[local_index][batch.response_mask[local_index]]
                        save_reference(
                            group_dir,
                            global_row,
                            reference.to(dtype=torch.float16, device="cpu").numpy(),
                        )
                captured.clear()
                del flat, hidden, batch, cpu_batch
            cache.flush()
            with (group_dir / "hidden.f16.mmap").open("rb") as handle_file:
                os.fsync(handle_file.fileno())
            torch.cuda.synchronize()
            finish_shard(
                group_dir,
                layout,
                shard_index,
                wall_seconds=time.monotonic() - started,
                peak_memory_allocated=int(torch.cuda.max_memory_allocated()),
                peak_memory_reserved=int(torch.cuda.max_memory_reserved()),
            )
            progress = progress_from_done(group_dir, layout)
            print(
                f"layer21 {layout['group_id']}: shard {shard_index + 1}/{layout['shard_count']} "
                f"candidates {progress['done_candidates']}/{layout['candidate_count']}",
                flush=True,
            )
        del cache
        return finalize_cache(group_dir, layout)
    finally:
        handle.remove()
