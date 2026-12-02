import hashlib
import importlib.util
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import common as archived

HERE = Path(__file__).resolve().parent
ROOT = archived.ROOT
T20 = HERE.parent / "AIJ-Task20-MeanStd-Decomposition-Pilot"
T23 = HERE.parent / "AIJ-Task23-Pooling-Multiseed-MATH"
DEVICE = archived.DEVICE
check, read, sha = archived.check, archived.read, archived.sha
SCOPE = {"gsm8k": {"train": 26967, "val": 2988}, "math": {"train": 18133, "val": 2046}}


def task20():
    spec = importlib.util.spec_from_file_location("task20_archive_for_task24", T20 / "pilot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def io_probe():
    repeats = 2
    chunk_bytes = 4 << 20
    file_bytes = 256 << 20
    block = os.urandom(chunk_bytes)
    expected = hashlib.sha256()
    for _ in range(file_bytes // chunk_bytes):
        expected.update(block)
    trials = []
    # A single 256 MiB temporary file under the destination filesystem, removed after verification.
    with tempfile.TemporaryDirectory(prefix="io_probe_", dir=HERE) as directory:
        f = Path(directory) / "probe.bin"
        for _ in range(repeats):
            start = time.perf_counter()
            with f.open("wb", buffering=0) as handle:
                for _ in range(file_bytes // chunk_bytes):
                    check(handle.write(block) == chunk_bytes, "short sequential write")
                os.fsync(handle.fileno())
            write = time.perf_counter() - start
            check(f.stat().st_size == file_bytes, "probe file has wrong size")
            start = time.perf_counter()
            with f.open("rb", buffering=0) as handle:
                if hasattr(os, "posix_fadvise"):
                    os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                digest = hashlib.file_digest(handle, "sha256")
            elapsed = time.perf_counter() - start
            check(digest.digest() == expected.digest(), "sequential readback hash differs")
            trials.append({"write_mib_s_with_fsync": file_bytes / 2**20 / write,
                           "read_and_sha256_mib_s": file_bytes / 2**20 / elapsed})
    return {"file_bytes": file_bytes, "trials": trials, "temporary_removed": True}


@torch.inference_mode()
def historical_replay(source):
    manifest_path = archived.T08 / "summary_manifest.json"
    manifest = read(manifest_path)
    t20_cfg = read(T20 / "frozen_configuration.json")
    t20_result = read(T20 / "result_manifest.json")
    t23_result = read(T23 / "result_manifest.json")
    check(sha(T20 / "pilot.py") == t20_cfg["pilot_sha256"]
          and sha(T20 / "frozen_configuration.json") == t20_result["configuration_sha256"]
          and manifest["status"] == "PASS" and sha(manifest_path) == t20_cfg["summary_manifest_sha256"]
          and (t23_result["status"], t23_result["new_training_runs"], t23_result["test_accessed"]) == ("PASS", 20, False),
          "historical evidence differs")
    sample_paths = {"gsm8k": archived.HERE / "replay.json", "math": T23 / "phase_b/token_samples.json"}
    for dataset, original_manifest in (("gsm8k", archived.HERE / "feature_manifest.json"),
                                       ("math", T23 / "phase_b/token_manifest.json")):
        parent = read(original_manifest)
        field = "replay_sha256" if dataset == "gsm8k" else "samples_sha256"
        check(parent["status"] == "PASS" and sha(sample_paths[dataset]) == parent[field], "sample manifest hash differs")
    proof = {}
    assets = archived.assets
    model_plan = read(archived.T08 / "extraction_plan.json")
    model_path = assets.MODEL_DIR
    meta = assets.cde.model_metadata(model_path)
    weights = {k: [(model_path / k).stat().st_size, (model_path / k).stat().st_mtime_ns]
               for k in sorted(set(read(model_path / "model.safetensors.index.json")["weight_map"].values()))}
    check(weights == model_plan["weight_files"] and meta["config_sha256"] == model_plan["model"]["config_sha256"]
          and meta["tokenizer_files"] == model_plan["model"]["tokenizer_files"], "local backbone files changed")
    tokenizer = assets.cde.load_tokenizer(model_path)
    for dataset, groups in SCOPE.items():
        _, single = source.historical_head(dataset, manifest)
        ckpt = Path(single["path"])
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        head = source.original.StateSetHead(3584).eval().requires_grad_(False)
        head.load_state_dict(state["head_state_dict"], strict=True)
        head.to(DEVICE)
        records = {}
        history = read(sample_paths[dataset])
        check(history["status"] == "PASS", f"{dataset} old sample replay status differs")
        for split, count in groups.items():
            folder = ROOT / "caches/qwen25math_multidepth_7b/block_28" / f"{dataset}_{split}"
            cache_file = folder / "cache_manifest.json"
            h, layout = read(cache_file), read(folder / "cache_layout.json")
            canonical = t20_cfg["sources"][dataset]["canonical_sha256"][split]
            check((h["status"], h["kind"], h["dataset"], h["split"], h["candidate_count"], h["dtype"],
                   h["readout_block_one_based"], h["hook_module_index_zero_based"], h["canonical_sha256"],
                   h["hidden_size"], layout["model_context"], layout["truncation"]) ==
                  ("PASS", "response_hidden", dataset, split, count, "float16", 28, 27, canonical, 3584, 4096, False),
                  "historical raw hidden layout changed")
            check(all(sha(folder / name) == h["files"][name]["sha256"]
                      for name in ("offsets.npy", "candidate_meta.jsonl", "cache_layout.json")),
                  "historical mask metadata changed")
            off = np.load(folder / "offsets.npy", allow_pickle=False)
            lengths = np.diff(off)
            check(len(off) == count + 1 and off.dtype == np.int64 and off[0] == 0 and np.all(lengths > 0)
                  and h["shape"] == [int(off[-1]), 3584], "historical offsets inconsistent")
            expected_bytes = int(off[-1]) * 3584 * np.dtype("<f2").itemsize
            check(expected_bytes == h["files"]["hidden.f16.mmap"]["bytes"], "raw byte count differs")
            raw = folder / "hidden.f16.mmap"
            raw_present = raw.is_file()
            raw_byte_count = raw.stat().st_size if raw_present else 0
            summary, rows = archived.prior.load_split(archived.T08, manifest, dataset, split)
            keys = [assets.key(row) for row in rows]
            with (folder / "candidate_meta.jsonl").open() as f:
                for i, (line, k, n) in enumerate(zip(f, keys, lengths, strict=True)):
                    row = json.loads(line)
                    check((row["row"], assets.key(row), row["response_tokens"]) == (i, k, n),
                          "historical candidate, label or response length differs")
            ref_hashes = {int(x["row"]): x["sha256"] for r in history["groups"][split].values() for x in r["references"]}
            check(set(ref_hashes) == set(h["sample_rows"]) and len(ref_hashes) == 3, "expected archive samples differ")
            evidence = []
            for i in sorted(ref_hashes):
                path = folder / "validation" / f"row_{i:08d}.npy"
                checksum = sha(path)
                check(checksum == ref_hashes[i], f"{dataset}/{split} archived sample hash differs")
                raw_h = np.load(path, allow_pickle=False)
                check(raw_h.shape == (int(lengths[i]), 3584) and raw_h.dtype == np.float16
                      and np.isfinite(raw_h).all(), "invalid archived block28 sample")

                a = i - i % 2
                b = min(a + 2, count)
                n = lengths[a:b].tolist()
                candidates = rows[a:b]
                tok = assets.cde.tokenize_batch(tokenizer, [r["problem"] for r in candidates],
                                                 [r["solution_text"] for r in candidates], 4096)
                check(tok.response_lengths == n and tok.response_mask.sum(dim=1).tolist() == n,
                      "archived mask length differs from current historical tokenizer")
                sample = i - a
                # Preserve the historical padded GEMM shape and the sample's position within it.
                # The unavailable companion hidden row is zero-filled and excluded from comparisons.
                mask = torch.arange(max(n), device=DEVICE)[None, :] < torch.tensor(n, device=DEVICE)[:, None]
                full = torch.zeros((len(n), max(n), 3584), device=DEVICE)
                full[sample, :n[sample]] = torch.from_numpy(raw_h.astype(np.float32)).to(DEVICE)
                token = head.phi(head.proj_ln(head.proj(full)))
                g = archived.moments(token, mask)
                pred = head.rho(g).squeeze(-1)
                expected_g, expected_s = summary["gS"][i].numpy(), summary["s0"][i].numpy()
                g_i, s_i = g[sample].cpu().numpy(), pred[sample].cpu().numpy()
                err_g, err_s = float(np.abs(g_i - expected_g).max()), float(np.abs(s_i - expected_s).max())
                check(np.allclose(g_i, expected_g, rtol=archived.RTOL, atol=archived.ATOL)
                      and np.allclose(s_i, expected_s, rtol=archived.RTOL, atol=archived.ATOL),
                      f"{dataset}/{split} archived sample differs at {i}: gS={err_g}, s0={err_s}")
                evidence.append({"row": i, "raw_sha256": checksum, "response_tokens": int(lengths[i]),
                                 "gS_error": err_g, "s0_error": err_s})
            records[split] = {"candidates": count, "shape": h["shape"], "expected_raw_bytes": expected_bytes,
                              "present": raw_present, "present_bytes": raw_byte_count, "path": str(raw),
                              "historical_cache_manifest_sha256": sha(cache_file),
                              "candidate_meta_sha256": sha(folder / "candidate_meta.jsonl"),
                              "offsets_sha256": sha(folder / "offsets.npy"), "samples": evidence}
            print("TASK24_PREFLIGHT_REPLAY_PASS", dataset, split, "samples", len(evidence),
                  "gS_max_abs", max(x["gS_error"] for x in evidence),
                  "s0_max_abs", max(x["s0_error"] for x in evidence),
                  "raw_present", raw_present, flush=True)
        proof[dataset] = {"head": single, "groups": records}
    return proof, {
        "task08_summary_manifest_sha256": sha(manifest_path), "task23_result_sha256": sha(T23 / "result_manifest.json"),
        "task20_config_sha256": sha(T20 / "frozen_configuration.json"),
        "historical_extraction_plan_sha256": sha(archived.T08 / "extraction_plan.json"),
        "model_config_sha256": meta["config_sha256"], "script_sha256": sha(__file__),
        "historical_extraction_seconds": {
            "gsm8k": read(archived.HERE / "feature_manifest.json")["extraction_seconds"],
            "math": read(T23 / "phase_b/token_manifest.json")["extraction_seconds"],
        },
    }


def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    check(torch.cuda.is_available(), "CUDA unavailable")
    available, total = torch.cuda.mem_get_info(DEVICE)
    free = shutil.disk_usage(HERE).free
    proof, sources = historical_replay(task20())
    io = io_probe()
    rows = [g for d in proof.values() for g in d["groups"].values()]
    missing = [r for r in rows if not r["present"]]
    available_at_expected_size = sum(r["present"] and r["present_bytes"] == r["expected_raw_bytes"] for r in rows)
    result = {"status": "RAW_CACHE_MISSING" if missing else "RAW_CACHE_PRESENT_AWAITING_FULL_CHECK",
              "train_val_only": True, "test_accessed": False, "new_backbone_forwards": 0, "training_runs": 0,
              "samples_verified": sum(len(r["samples"]) for r in rows), "rtol": archived.RTOL, "atol": archived.ATOL,
              "free_disk_bytes_after_probe": shutil.disk_usage(HERE).free, "free_disk_before_probe_bytes": free,
              "gpu": torch.cuda.get_device_name(DEVICE), "gpu_total_bytes": total, "gpu_free_bytes_initial": available,
              "full_cache_files_at_expected_size": available_at_expected_size, "expected_raw_bytes": sum(r["expected_raw_bytes"] for r in rows),
              "missing_raw_bytes": sum(r["expected_raw_bytes"] for r in missing), "io": io,
              "sources": sources, "groups": proof, "torch": str(torch.__version__)}
    archived.atomic_json(HERE / "preflight_manifest.json", result)
    print("TASK24_PREFLIGHT_COMPLETE", result["status"], "bytes", result["missing_raw_bytes"], "io", io["trials"], flush=True)


if __name__ == "__main__":
    main()
