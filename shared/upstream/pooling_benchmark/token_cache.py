import time
from pathlib import Path

import numpy as np
import torch

import common as prior

HERE = Path(__file__).resolve().parent
T18 = prior.HERE
EXPERIMENTS = HERE.parent
DEVICE = prior.DEVICE
check, read, sha, atomic_json = prior.check, prior.read, prior.sha, prior.atomic_json


class Tokens:
    def __init__(self, lengths, offsets, arrays):
        self.lengths = torch.from_numpy(lengths).to(DEVICE)
        self.offsets = torch.from_numpy(offsets[:-1]).to(DEVICE)
        self.values = torch.from_numpy(np.concatenate(arrays)).to(DEVICE)
        self.peak_batch_bytes = 0

    def batch(self, rows):
        ix = torch.as_tensor(rows, device=DEVICE, dtype=torch.long)
        lengths = self.lengths[ix]
        t = torch.arange(int(lengths.max()), device=DEVICE)
        valid = t[None, :] < lengths[:, None]
        position = (self.offsets[ix, None] + t).clamp_max(len(self.values) - 1)
        values = self.values[position]
        values.masked_fill_(~valid[..., None], 0.)
        self.peak_batch_bytes = max(self.peak_batch_bytes, values.numel() * values.element_size() + valid.numel())
        return values, valid


@torch.inference_mode()
def load():
    started = time.perf_counter()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    check(torch.cuda.is_available(), "CUDA unavailable")
    t21_path = EXPERIMENTS / "AIJ-Task21-MeanStd-Seed-Replication/result_manifest.json"
    t21 = read(t21_path)
    check((t21["status"], t21["new_training_runs"], t21["archived_training_runs"], t21["test_accessed"]) ==
          ("PASS", 12, 6, False), "Task21 has not finished")
    groups, orders, val_pairs, spec, input_proof = prior.load_inputs()
    single, proof = prior.single_head(DEVICE)
    feature_path = T18 / "feature_manifest.json"
    config_path = T18 / "frozen_configuration.json"
    result_path = T18 / "result_manifest.json"
    replay_path = T18 / "replay.json"
    feature, cfg, result = [read(p) for p in (feature_path, config_path, result_path)]
    check(feature["status"] == result["status"] == "PASS" and
          sha(config_path) == feature["configuration_sha256"] == result["configuration_sha256"] and
          sha(feature_path) == result["feature_manifest_sha256"] and
          sha(replay_path) == feature["replay_sha256"] and feature["signature"] == prior.assets.canonical_hash(cfg) and
          cfg["inputs"] == input_proof and result["frozen_single_identity"] == proof and
          (cfg["dataset"], cfg["front_end_seed"], cfg["only_readout_block"], cfg["response_mask"],
           cfg["cache"], cfg["precision"], cfg["batch"], cfg["test_accessed"]) ==
          ("gsm8k", 42, 28, "historical_character_offset_cde",
           "token_phi_fp32_ragged_offsets", ["bfloat16", "float16_hidden", "float32_phi"], 2, False),
          "Task18 token feature configuration or provenance differs")
    check(all(sha(T18 / name) == checksum for name, checksum in cfg["scripts"].items()), "Task18 source changed")
    tokens, ms, detail = {}, {}, {}
    for split, group in groups.items():
        arrays = []
        cursor = 0
        disk_bytes = 0
        batches = []
        for shard in feature["groups"][split]:
            a, b = shard["start"], shard["stop"]
            path = T18 / shard["path"]
            check(a == cursor and sha(path) == shard["sha256"], f"{split} token shard differs")
            disk_bytes += path.stat().st_size
            with np.load(path, allow_pickle=False) as z:
                check((z["signature"].item(), z["dataset"].item(), z["split"].item(), z["seed"].item()) ==
                      (feature["signature"], "gsm8k", split, 42)
                      and np.array_equal(z["row"], np.arange(a, b))
                      and list(zip(z["problem_id"], z["candidate_index"], z["label"], strict=True)) ==
                      [k[2:] for k in group["keys"][a:b]] and np.array_equal(z["s0"], group["s0"][a:b]),
                      f"{split} row or label differs")
                offs, block = z["offsets"], z["tokens"]
                check(offs.dtype == np.int64 and offs[0] == 0 and np.all(np.diff(offs) > 0)
                      and np.array_equal(np.diff(offs), group["lengths"][a:b])
                      and block.shape == (int(offs[-1]), 32) and block.dtype == np.float32
                      and block.nbytes == shard["token_feature_bytes"] and np.isfinite(block).all()
                      and block.min() >= 0, f"{split} corrupt post-ReLU token features")
                arrays.append(block)
            batches.extend((i, min(i + 2, b)) for i in range(a, b, 2))
            cursor = b
        check(cursor == prior.COUNTS[split], f"{split} token coverage differs")
        tokens[split] = Tokens(group["lengths"], group["offsets"], arrays)
        packed = tokens[split]
        check(len(packed.values) == group["offsets"][-1], "flat token size differs")
        # Match Task18's extraction-time two-candidate padded reduction exactly.
        reconstructed = torch.cat([prior.moments(*packed.batch(range(a, b))) for a, b in batches])
        s0 = torch.cat([single.rho(reconstructed[a:b]).squeeze(-1) for a, b in batches]).cpu().numpy()
        gS = reconstructed.cpu().numpy()
        max_g = float(np.abs(gS - group["gS"]).max())
        max_s = float(np.abs(s0 - group["s0"]).max())
        print("TASK22_CACHE_REPLAY", split, cursor, "gS_max_abs", max_g, "s0_max_abs", max_s, flush=True)
        check(np.allclose(gS, group["gS"], rtol=prior.RTOL, atol=prior.ATOL)
              and np.allclose(s0, group["s0"], rtol=prior.RTOL, atol=prior.ATOL),
              f"{split} Task18 tokens do not reproduce historical gS/s0")
        # Clone outside inference mode in the training entry point before autograd use.
        ms[split] = reconstructed
        detail[split] = {"rows": cursor, "shards": len(feature["groups"][split]), "disk_bytes": disk_bytes,
                         "feature_bytes": packed.values.numel() * packed.values.element_size(),
                         "offset_and_length_device_bytes": 16 * cursor, "gS_max_abs": max_g, "s0_max_abs": max_s}
    record = {"status": "PASS", "scope": ["gsm8k", "train", "val", 42], "backbone_forwards": 0,
              "task21_result_sha256": sha(t21_path), "feature_manifest_sha256": sha(feature_path),
              "feature_configuration_sha256": sha(config_path), "task18_result_sha256": sha(result_path),
              "task18_replay_sha256": sha(replay_path), "head": proof, "sources": input_proof,
              "rtol": prior.RTOL, "atol": prior.ATOL, "groups": detail,
              "old_backbone_feature_seconds": feature["extraction_seconds"],
              "old_backbone_feature_peak_bytes": feature["peak_gpu_bytes"]}
    print("TASK22_CACHE_PASS", round(time.perf_counter() - started, 1), flush=True)
    return tokens, ms, groups, orders, val_pairs, spec, single, record


if __name__ == "__main__":
    *_, proof = load()
    atomic_json(HERE / "cache_replay.json", proof)
