import argparse
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import transformers

from r1code import cl_ldsv_p1_val as val
from r1code import extraction_cde as cde
from r1code import r4_llama as base
from r1code import residual_only as residual
from r1code import single_layer_state_set as single
from vfrm.formatting import tokenize_verifier_batch

ROOT = single.R1_ROOT
V2 = single.V2_ROOT
GROUPS = {"gsm8k": {"train": 26967, "val": 2988}, "math": {"train": 18133, "val": 2046}}
DEPTHS = (14, 21, 28)
MODEL_DIR = Path("/root/autodl-tmp/SGLDSV_MODELS/backbones/Qwen2.5-Math-7B")
SPEC = next(s for s in cde.stage_specs("R3") if s.scale == "7b")
SHARD_SIZE = 256
CONTEXT = 4096
DEVICE = torch.device("cuda:0")


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return cde.sha256_file(path)


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def atomic_npz(path, fields):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp.open("wb") as f:
        np.savez(f, **fields)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def key(row):
    return row["dataset"], row["split"], base.problem_key(row["problem_id"]), int(row["candidate_index"]), int(row["label"])


def get_heads(dataset, seed, device):
    heads, evidence = [], []
    for module, cls in ((single, single.StateSetHead), (residual, residual.ResidualOnlyHead)):
        method = module.__name__.split(".")[-1]
        p = ROOT / "manifests" / method.upper() / "selection_frozen.json"
        manifest = read(p)
        check((manifest["status"], manifest["method"], manifest["test_accessed"], manifest["selection_metric"],
               manifest["tie_break"], manifest["protocol_sha256"]) ==
              ("FROZEN", method, False, "val_pair_macro", "earliest_epoch", sha(module.PROTOCOL)), f"selection differs {p}")
        record, = [r for r in manifest["runs"] if (r["scale"], r["dataset"], r["seed"]) == ("7b", dataset, seed)]
        path = Path(record["best_checkpoint"])
        digest = sha(path)
        result = read(path.parent / "run_result.json")
        check(result["status"] == "PASS" and digest == record["best_checkpoint_sha256"] == result["best_checkpoint_sha256"]
              and result["best_checkpoint"] == str(path), f"checkpoint evidence differs {path}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        depths = tuple(payload.get("depths", [payload.get("depth")]))
        check((payload["method"], payload["dataset"], payload["scale"], payload["seed"], payload["epoch"],
               payload["hidden_size"], payload["backbone"], payload["evaluation_split"], payload["test_accessed"],
               payload["protocol_sha256"], depths) ==
              (method, dataset, "7b", seed, record["best_epoch"], SPEC.hidden_size, SPEC.label, "val", False,
               manifest["protocol_sha256"], (28,) if module is single else DEPTHS), f"payload differs {path}")
        head = cls(SPEC.hidden_size)
        head.load_state_dict(payload["head_state_dict"], strict=True)
        head.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
        heads.append(head)
        evidence.append({"method": method, "path": str(path), "sha256": digest, "epoch": payload["epoch"],
                         "selection": str(p), "selection_sha256": sha(p), "code_sha256": sha(Path(module.__file__))})
    return heads, evidence


def inspect_group(dataset, split, expected, canonical_manifest):
    source = V2 / "data_canonical" / f"{dataset}_{split}.jsonl"
    record, = [r for r in canonical_manifest["canonical_outputs"] if r["path"] == str(source)]
    csha = sha(source)
    check(csha == record["sha256"], f"canonical checksum differs {source}")
    rows = cde.load_canonical_rows(source, dataset, split)
    keys = [key(r) for r in rows]
    check(len(rows) == expected and len({x[:4] for x in keys}) == expected, f"canonical candidate count/identity differs {source}")
    lengths, refs, old = None, defaultdict(dict), {}
    for block in DEPTHS:
        folder = val.cache_dir("7b", dataset, split, block)
        mp = folder / "cache_manifest.json"
        hist = read(mp)
        layout = read(folder / "cache_layout.json")
        files = hist["files"]
        check(hist["status"] == "PASS" and hist["canonical_sha256"] == csha and hist["candidate_count"] == expected and
              (hist["dataset"], hist["split"], hist["dtype"]) == (dataset, split, "float16")
              and (hist["kind"], hist.get("readout_block_one_based", 21)) ==
              (("layer21", 21) if block == 21 else ("response_hidden", block))
              and (layout["model_context"], layout["truncation"], layout["canonical_path"], layout["shard_size_candidates"]) ==
              (CONTEXT, False, str(source), SHARD_SIZE), f"cache provenance differs {folder}")
        if block != 21:
            check(hist["hook_module_index_zero_based"] == block - 1, f"hook index differs {folder}")
        hashes = {n: sha(folder / n) for n in ("candidate_meta.jsonl", "offsets.npy")}
        check(all(hashes[n] == files[n]["sha256"] for n in hashes), f"cache metadata version differs {folder}")
        offset = np.load(folder / "offsets.npy", allow_pickle=False)
        seq_lengths = np.diff(offset)
        check(offset.shape == (expected + 1,) and offset[0] == 0 and (seq_lengths > 0).all()
              and hist["shape"] == [int(offset[-1]), SPEC.hidden_size], f"offsets differ {folder}")
        with (folder / "candidate_meta.jsonl").open(encoding="utf-8") as f:
            for i, (line, k, n) in enumerate(zip(f, keys, seq_lengths, strict=True)):
                row = json.loads(line)
                check((row["row"], key(row), row["response_tokens"]) == (i, k, n), f"row identity differs {folder}:{i}")
        if lengths is not None:
            check(np.array_equal(lengths, seq_lengths), f"cross-layer response lengths differ {folder}")
        lengths = seq_lengths
        sample_paths = {int(re.match(r"row_(\d+)", p.name)[1]): p for p in (folder / "validation").glob("row_*.npy")}
        eligible = {r["row"] for r in hist["random_reread_checks"] if r["bytewise_equal"] and r["max_abs_diff"] == 0}
        check(len(sample_paths) == 3 and set(sample_paths) == eligible, f"historic sample set differs {folder}")
        for i, p in sample_paths.items():
            refs[i][block] = p
        old[str(block)] = {"manifest": str(mp), "sha256": sha(mp), "metadata": hashes,
                           "historic_tensor": files["hidden.f16.mmap"]}
    return {"rows": rows, "keys": keys, "lengths": lengths, "refs": refs,
            "evidence": {"canonical": str(source), "sha256": csha, "candidates": expected,
                         "response_tokens": int(lengths.sum()), "historic_caches": old}}


class Extractor:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.captured = {}

        def hook(block):
            def capture(_module, _inputs, output):
                self.captured[block] = (output[0] if isinstance(output, tuple) else output).detach()
            return capture

        self.handles = [model.model.layers[d - 1].register_forward_hook(hook(d)) for d in DEPTHS]

    def close(self):
        for h in self.handles:
            h.remove()

    def batch(self, group, start, stop, verify_legacy=False):
        rows = group["rows"][start:stop]
        problems = [r["problem"] for r in rows]
        solutions = [r["solution_text"] for r in rows]
        tokens = cde.tokenize_batch(self.tokenizer, problems, solutions, CONTEXT)
        check(tokens.response_lengths == group["lengths"][start:stop].tolist(), f"historic token counts differ rows {start}:{stop}")
        if verify_legacy:
            prev = tokenize_verifier_batch(self.tokenizer, problems, solutions, model_context=CONTEXT)
            for name in ("input_ids", "attention_mask", "response_mask"):
                check(torch.equal(getattr(prev, name), getattr(tokens, name)), f"V2 token identity or mask differs: {name}")
        t = tokens.to(DEVICE)
        self.captured.clear()
        self.model.model(input_ids=t.input_ids, attention_mask=t.attention_mask, use_cache=False,
                         output_hidden_states=False, return_dict=True)
        check(set(self.captured) == set(DEPTHS), "a layer hook failed")
        # Simulate the historical FP16 write and FP32 reload before masked pooling.
        size = len(rows)
        flat = {d: x[t.response_mask].to(torch.float16) for d, x in self.captured.items()}
        self.captured.clear()
        expected_shape = (sum(tokens.response_lengths), SPEC.hidden_size)
        check(all(x.shape == expected_shape and torch.isfinite(x).all() for x in flat.values()), "invalid captured tensor")
        maxlen = max(tokens.response_lengths)
        pos = torch.arange(maxlen, device=DEVICE)
        lens = torch.tensor(tokens.response_lengths, device=DEVICE)
        mask = pos < lens[:, None]
        buffers = {d: torch.zeros((size, maxlen, SPEC.hidden_size), device=DEVICE, dtype=torch.float32) for d in DEPTHS}
        for d in DEPTHS:
            buffers[d][mask] = flat[d].to(torch.float32)
        return buffers, mask, tokens


def summaries(heads, hs, mask, replay=False):
    single_head, residual_head = heads
    captured = {}

    def hook(name):
        def save(_module, inputs):
            captured[name] = inputs[0]
        return save

    handles = [single_head.rho.register_forward_pre_hook(hook("gS")), residual_head.mlp.register_forward_pre_hook(hook("gR"))]
    try:
        s0 = single_head(hs[28], mask)["score"]
        r0 = residual_head(hs, mask)["score"]
    finally:
        for h in handles:
            h.remove()
    gS, gR = captured["gS"], captured["gR"]
    check(gS.shape == (len(mask), 64) and gR.shape == (len(mask), 128), "summary shape drift")
    check(all(x.dtype == torch.float32 and torch.isfinite(x).all() for x in (gS, gR, s0, r0)), "nonfinite or non-FP32 summary")
    if replay:
        # Independently reconstruct the summaries, then re-run the unmodified scoring tails.
        u = single_head.phi(single_head.proj_ln(single_head.proj(hs[28])))
        w = mask.float()
        denom = w.sum(1, keepdim=True).clamp_min(1)
        mean = (w.unsqueeze(-1) * u).sum(1) / denom
        var = (w.unsqueeze(-1) * (u - mean.unsqueeze(1)).square()).sum(1) / denom
        s = torch.cat((mean, torch.sqrt(var + 1e-6)), dim=-1)
        z = {d: residual_head.projected(hs[d]) for d in DEPTHS}
        r = torch.cat([residual_head.moments(residual_head.phi(z[b] - z[a]), mask)
                       for a, b in ((14, 21), (21, 28))], dim=-1)
        check(torch.allclose(gS, s, rtol=1e-5, atol=1e-6) and torch.allclose(gR, r, rtol=1e-5, atol=1e-6),
              "reconstructed summary disagrees with original head")
        errors = {}
        for name, original, rerun in (("single", s0, single_head.rho(s).squeeze(-1)),
                                      ("residual", r0, residual_head.mlp(r).squeeze(-1))):
            errors[name] = float((original - rerun).abs().max())
            check(torch.allclose(original, rerun, rtol=1e-5, atol=1e-6), f"{name} tail differs from original forward")
        return s0, r0, errors
    return gS, gR, s0


def replay(extractor, heads, groups, directory):
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.monotonic()
    diagnostics, totals = [], []
    for dataset, split_map in groups.items():
        for split, group in split_map.items():
            refs = group["refs"]
            rows = group["rows"]
            starts = sorted({i - i % SPEC.batch_size for i in refs})
            count = tokens = 0
            max_length = 0
            split_start = time.monotonic()
            for start in starts:
                stop = min(start + SPEC.batch_size, len(rows))
                hs, mask, t = extractor.batch(group, start, stop, verify_legacy=True)
                baseline_s, baseline_r, tails = summaries(heads[dataset][42], hs, mask, replay=True)
                count += stop - start
                tokens += sum(t.full_lengths)
                max_length = max(max_length, max(t.full_lengths))
                for i in range(start, stop):
                    for block, reference in refs.get(i, {}).items():
                        j = i - start
                        x = hs[block][j, mask[j]]
                        y = torch.from_numpy(np.load(reference, allow_pickle=False)).to(device=DEVICE, dtype=torch.float32)
                        check(x.shape == y.shape and torch.isfinite(y).all(), f"historic sample shape/value mismatch {reference}")
                        delta = (x - y).flatten()
                        norm = float(torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(y.flatten()).clamp_min(1e-12))
                        cosine = float(torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0))
                        max_abs = float(delta.abs().max())
                        # Compare the consequence of replacing this layer by its archival sample.
                        patched = {**hs, block: hs[block].clone()}
                        patched[block][j, mask[j]] = y
                        hs_single, hs_residual = heads[dataset][42]
                        old_s = hs_single(patched[28], mask)["score"]
                        old_r = hs_residual(patched, mask)["score"]
                        item = {"dataset": dataset, "split": split, "row": i, "problem_id": group["keys"][i][2],
                                "candidate_index": group["keys"][i][3], "label": group["keys"][i][4],
                                "block": block, "shape": list(x.shape), "full_tokens": t.full_lengths[j],
                                "response_tokens": t.response_lengths[j], "reference": str(reference),
                                "reference_sha256": sha(reference), "max_abs": max_abs, "rel_l2": norm, "cosine": cosine,
                                "exact_fraction": float((x == y).float().mean()),
                                "single_score_shift": float((baseline_s[j] - old_s[j]).abs()),
                                "residual_score_shift": float((baseline_r[j] - old_r[j]).abs()),
                                "tail_max_abs": tails}
                        diagnostics.append(item)
            totals.append({"dataset": dataset, "split": split, "unique_references": len(refs), "forward_rows": count,
                           "full_input_tokens": tokens, "max_full_input_length": max_length,
                           "wall_seconds": time.monotonic() - split_start})
    torch.cuda.synchronize()
    # Different GPU/runtime BF16 kernels need not be bitwise identical. Relative error and cosine also catch
    # row, layer or token-position mismatches without using a raw absolute tolerance on large activations.
    failed = [d for d in diagnostics if d["rel_l2"] > 0.02 or d["cosine"] < 0.9998]
    data = {"status": "BLOCKED" if failed else "PASS", "comparisons": diagnostics, "groups": totals,
            "rel_l2_limit": 0.02, "cosine_floor": 0.9998, "wall_seconds": time.monotonic() - started,
            "peak_gpu_allocated": torch.cuda.max_memory_allocated(), "peak_gpu_reserved": torch.cuda.max_memory_reserved(),
            "failed": len(failed)}
    atomic_json(directory / "replay.json", data)
    print("REPLAY", data["status"], "comparisons", len(diagnostics), "failed", len(failed),
          "max_rel_l2", max(d["rel_l2"] for d in diagnostics),
          "max_abs", max(d["max_abs"] for d in diagnostics),
          "min_cosine", min(d["cosine"] for d in diagnostics), "secs", round(data["wall_seconds"], 2), flush=True)
    check(not failed, "archived numeric replay outside tolerance; inspect replay.json before full extraction")
    return data


def make_fields(group, start, stop, seeds, records, signature):
    ids = group["keys"][start:stop]
    return {
        "row": np.arange(start, stop, dtype=np.int64),
        "dataset": np.asarray(ids[0][0]), "split": np.asarray(ids[0][1]),
        "problem_id": np.asarray([x[2] for x in ids]),
        "candidate_index": np.asarray([x[3] for x in ids], dtype=np.int64),
        "label": np.asarray([x[4] for x in ids], dtype=np.int8),
        "seed": np.asarray(seeds, dtype=np.int64),
        "single_sha256": np.asarray([records[s][0]["sha256"] for s in seeds]),
        "residual_sha256": np.asarray([records[s][1]["sha256"] for s in seeds]),
        "signature": np.asarray(signature),
    }


def validate_shard(path, expected):
    with np.load(path, allow_pickle=False) as f:
        check(set(f.files) == set(expected) | {"gS", "gR", "s0", "full_length"}, f"unexpected shard fields {path}")
        for k, v in expected.items():
            check(np.array_equal(f[k], v), f"shard identity changed {path}:{k}")
        s, n = len(expected["seed"]), len(expected["row"])
        for name, shape in (("gS", (s, n, 64)), ("gR", (s, n, 128)), ("s0", (s, n))):
            x = f[name]
            check(x.shape == shape and x.dtype == np.float32 and np.isfinite(x).all(), f"shard integrity fails {path}:{name}")
        lengths = f["full_length"]
        check(lengths.shape == (n,) and lengths.dtype == np.int32 and np.all((lengths > 0) & (lengths <= CONTEXT)),
              f"input lengths invalid {path}")
        return int(lengths.sum()), int(lengths.max())


def extract(extractor, heads, groups, seeds, manifest, out):
    timings, shard_records = {}, {}
    torch.cuda.reset_peak_memory_stats()
    for dataset, splits in groups.items():
        for split, group in splits.items():
            group_name = f"{dataset}_{split}"
            dest = out / "summaries" / group_name
            dest.mkdir(parents=True, exist_ok=True)
            n = len(group["rows"])
            t0 = time.monotonic()
            created = skipped = total_tokens = max_length = 0
            entries = []
            print("SUMMARY_GROUP_START", group_name, n, "seeds", seeds, flush=True)
            for i, start in enumerate(range(0, n, SHARD_SIZE)):
                stop = min(start + SHARD_SIZE, n)
                p = dest / f"shard_{i:05d}.npz"
                fields = make_fields(group, start, stop, seeds, manifest["heads"][dataset], manifest["signature"])
                if p.exists():
                    skipped += stop - start
                else:
                    buffers = {name: np.empty((len(seeds), stop - start, *dims), dtype=np.float32)
                               for name, dims in (("gS", (64,)), ("gR", (128,)), ("s0", ()))}
                    full = []
                    for begin in range(start, stop, SPEC.batch_size):
                        end = min(begin + SPEC.batch_size, stop)
                        hs, mask, tokenized = extractor.batch(group, begin, end)
                        for j, seed in enumerate(seeds):
                            for name, tensor in zip(("gS", "gR", "s0"), summaries(heads[dataset][seed], hs, mask), strict=True):
                                buffers[name][j, begin - start : end - start] = tensor.cpu().numpy()
                        full.extend(tokenized.full_lengths)
                    atomic_npz(p, {**fields, **buffers, "full_length": np.asarray(full, dtype=np.int32)})
                    created += stop - start
                t, m = validate_shard(p, fields)
                total_tokens += t
                max_length = max(max_length, m)
                entries.append({"path": str(p.relative_to(out)), "start": start, "stop": stop, "sha256": sha(p)})
                print("SUMMARY_SHARD_PASS", group_name, f"{stop}/{n}", "candidates",
                      "elapsed_s", round(time.monotonic() - t0, 2), flush=True)
            check(len(list(dest.glob("shard_*.npz"))) == len(entries) and created + skipped == n, f"shard count differs for {group_name}")
            timings[group_name] = {"wall_seconds": time.monotonic() - t0, "created": created, "resumed": skipped,
                                   "full_input_tokens": total_tokens, "max_full_input_length": max_length}
            shard_records[group_name] = entries
    manifest.update(status="PASS", summaries=shard_records, extraction=timings,
                    peak_gpu_allocated=torch.cuda.max_memory_allocated(), peak_gpu_reserved=torch.cuda.max_memory_reserved())
    atomic_json(out / "summary_manifest.json", manifest)
    print("SUMMARY_ALL_PASS", 50134, "seeds", seeds, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-only", action="store_true")
    args = parser.parse_args()
    out = Path(__file__).resolve().parent
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    check(SPEC.batch_size == 2, "R3 expected batch size 2")
    torch.manual_seed(42)
    metadata = read(V2 / "manifests/canonical_data_manifest.json")
    groups = {dataset: {split: inspect_group(dataset, split, n, metadata) for split, n in splits.items()}
              for dataset, splits in GROUPS.items()}
    print("INPUTS_PASS", {d: {s: len(g["rows"]) for s, g in z.items()} for d, z in groups.items()}, flush=True)
    check(torch.cuda.is_available(), "CUDA unavailable")
    heads, head_manifest = {}, {}
    seeds = (42, 123, 456)
    for dataset in GROUPS:
        heads[dataset], head_manifest[dataset] = {}, {}
        for seed in seeds:
            heads[dataset][seed], head_manifest[dataset][seed] = get_heads(dataset, seed, DEVICE)
    print("HEADS_PASS", seeds, flush=True)
    cfg, ctx = cde.validate_model_config(MODEL_DIR, SPEC)
    check(ctx == CONTEXT, "model context differs")
    tokenizer = cde.load_tokenizer(MODEL_DIR)
    model_record = cde.model_metadata(MODEL_DIR)
    old = read(Path(groups["gsm8k"]["val"]["evidence"]["historic_caches"]["28"]["manifest"]))
    check(model_record["config_sha256"] == old["model_config_sha256"] and
          {Path(x["path"]).name: x["sha256"] for x in model_record["tokenizer_files"]} ==
          {Path(x["path"]).name: x["sha256"] for x in old["model"]["tokenizer_files"]}, "model config/tokenizer archival hashes differ")
    model_load = time.monotonic()
    print("BACKBONE_LOAD_START", str(MODEL_DIR), torch.cuda.get_device_name(), flush=True)
    model = cde.load_model(MODEL_DIR, SPEC)
    print("BACKBONE_LOAD_PASS", "secs", round(time.monotonic() - model_load, 2), flush=True)
    weights = sorted(set(read(MODEL_DIR / "model.safetensors.index.json")["weight_map"].values()))
    manifest = {"version": 1, "seeds": list(seeds), "heads": head_manifest, "layers": list(DEPTHS),
                "model": model_record, "weight_files": {name: [(MODEL_DIR / name).stat().st_size, (MODEL_DIR / name).stat().st_mtime_ns] for name in weights},
                "model_context": CONTEXT, "batch_size": SPEC.batch_size, "shard_size": SHARD_SIZE,
                "attention": model.config._attn_implementation, "forward_dtype": "bfloat16", "quantized_cache_dtype": "float16",
                "head_dtype": "float32", "torch": torch.__version__, "transformers": transformers.__version__,
                "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(), "extractor_sha256": sha(Path(__file__)),
                "cde_sha256": sha(Path(cde.__file__)), "groups": {d: {s: g["evidence"] for s, g in z.items()} for d, z in groups.items()}}
    manifest["signature"] = canonical_hash(manifest)
    plan = out / "extraction_plan.json"
    if plan.exists():
        check(canonical_hash(read(plan)) == canonical_hash(manifest), "saved extraction plan differs; do not mix feature versions")
    else:
        atomic_json(plan, manifest)
    extractor = Extractor(model, tokenizer)
    try:
        replay(extractor, heads, groups, out)
        if not args.replay_only:
            manifest["replay_sha256"] = sha(out / "replay.json")
            extract(extractor, heads, groups, seeds, manifest, out)
    finally:
        extractor.close()


if __name__ == "__main__":
    main()
