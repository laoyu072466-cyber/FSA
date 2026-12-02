from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .cache_io_7b import (
    CACHE_DTYPE,
    HIDDEN_SIZE,
    NUM_BLOCKS,
    clue_memmap,
    finalize_cache,
    finish_shard,
    progress_from_done,
    save_reference,
    start_shard,
    verify_done_marker,
)
from .extract_layer21_7b import MODEL_CONTEXT
from .formatting import tokenize_verifier_batch


def extract_clue_group(
    *,
    model: Any,
    tokenizer: Any,
    rows: Sequence[dict[str, Any]],
    group_dir: Path,
    layer21_group_dir: Path,
    layout: dict[str, Any],
    batch_size: int,
) -> dict[str, Any]:
    import torch

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if (group_dir / "cache_manifest.json").is_file():
        return finalize_cache(group_dir, layout)
    layer_offsets = np.load(layer21_group_dir / "offsets.npy", allow_pickle=False, mmap_mode="r")
    cache = clue_memmap(group_dir, layout, mode="r+")
    sample_rows = set(int(value) for value in layout["sample_rows"])
    runtime: dict[str, Any] = {}
    handles = []

    def make_hook(layer_index: int):
        def hook_fn(_module: Any, _inputs: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            row_index = runtime["row_index"]
            first = runtime["first"]
            last = runtime["last"]
            delta = hidden[row_index, last] - hidden[row_index, first]
            runtime["features"][:, layer_index, :].copy_(delta.to(dtype=torch.float16))
            runtime["seen"][layer_index] = True

        return hook_fn

    for index, layer in enumerate(model.model.layers):
        handles.append(layer.register_forward_hook(make_hook(index)))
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
                expected_lengths = np.diff(layer_offsets[batch_start : batch_end + 1]).astype(int).tolist()
                if cpu_batch.response_lengths != expected_lengths:
                    raise RuntimeError(
                        f"{layout['group_id']} rows {batch_start}:{batch_end}: token plan changed"
                    )
                batch = cpu_batch.to(torch.device("cuda:0"))
                mask = batch.response_mask
                first = mask.to(torch.int64).argmax(dim=1)
                last = mask.shape[1] - 1 - torch.flip(mask, dims=[1]).to(torch.int64).argmax(dim=1)
                features = torch.empty(
                    (batch_end - batch_start, NUM_BLOCKS, HIDDEN_SIZE),
                    dtype=torch.float16,
                    device="cuda:0",
                )
                runtime.clear()
                runtime.update(
                    {
                        "row_index": torch.arange(batch_end - batch_start, device="cuda:0"),
                        "first": first,
                        "last": last,
                        "features": features,
                        "seen": [False] * NUM_BLOCKS,
                    }
                )
                with torch.inference_mode():
                    _ = model.model(
                        input_ids=batch.input_ids,
                        attention_mask=batch.attention_mask,
                        use_cache=False,
                        output_hidden_states=False,
                        return_dict=True,
                    )
                if not all(runtime["seen"]):
                    raise RuntimeError(f"CLUE hooks missing layers: {runtime['seen']}")
                cpu_features = features.to(device="cpu").numpy()
                if not np.isfinite(cpu_features).all():
                    raise FloatingPointError(
                        f"{layout['group_id']} rows {batch_start}:{batch_end}: NaN/Inf in CLUE output"
                    )
                if cpu_features.shape != (batch_end - batch_start, NUM_BLOCKS, HIDDEN_SIZE):
                    raise RuntimeError(f"unexpected CLUE shape: {cpu_features.shape}")
                cache[batch_start:batch_end] = np.asarray(cpu_features, dtype=CACHE_DTYPE)
                for local_index, global_row in enumerate(range(batch_start, batch_end)):
                    if global_row in sample_rows:
                        save_reference(group_dir, global_row, cpu_features[local_index])
                del cpu_features, features, batch, cpu_batch
                runtime.clear()
            cache.flush()
            with (group_dir / "features.f16.mmap").open("rb") as handle_file:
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
                f"CLUE {layout['group_id']}: shard {shard_index + 1}/{layout['shard_count']} "
                f"candidates {progress['done_candidates']}/{layout['candidate_count']}",
                flush=True,
            )
        del cache
        return finalize_cache(group_dir, layout)
    finally:
        for handle in handles:
            handle.remove()
