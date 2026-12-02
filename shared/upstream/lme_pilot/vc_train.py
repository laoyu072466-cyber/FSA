"""Freeze, verify, and fit only the twelve authorized GSM8K train/dev readout heads."""
from __future__ import annotations

import argparse
import math
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from vc_inputs import (COUNTS, ROOT, SEEDS, VIEWS, WIDTH, arrays, array_sha, check,
                       now, read_json, save_arrays, sha, verify_local_inputs, write_json)
from vc_metrics import Development, auroc, gap_stats, training_pairs


LOCK = ROOT / "PROTOCOL_LOCK.json"
INPUTS = ROOT / "inputs"
RUNS = ROOT / "runs"
BATCH_PAIRS = 32
MAX_EPOCHS = 5
PATIENCE = 2
LR = .001
WEIGHT_DECAY = .0001
CLIP_NORM = 1.
ADAPTER_STD = .02
NEAR_ZERO = 1e-6
HARD_GPU_SECONDS = 6 * 3600.
WARN_GPU_SECONDS = 4 * 3600.
ARMS = {
    "C0": {"rank": 0, "lambda": 0., "params": 469461},
    "C1": {"rank": 0, "lambda": .1, "params": 469461},
    "C2": {"rank": 8, "lambda": 0., "params": 470229},
    "C3": {"rank": 8, "lambda": .1, "params": 470229},
}


def seal_json(path, data):
    with tempfile.TemporaryDirectory(prefix=".seal-", dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        write_json(staged, data)
        os.link(staged, path)


def freeze():
    verify_local_inputs()
    code = ("vc_inputs.py", "vc_metrics.py", "vc_train.py", "run.sh")
    protocol = {
        "id": "VC-LME-PILOT-01",
        "frozen_taipei": now(),
        "data_scope": ["gsm8k_train", "gsm8k_val"],
        "frozen_backbone_forward_count": 0,
        "inputs_sha256": sha(INPUTS / "receipt.json"),
        "code_sha256": {name: sha(ROOT / name) for name in code},
        "views": list(VIEWS), "seeds": list(SEEDS), "arms": ARMS,
        "architecture": {"proj": [3584, 128, "no_bias"], "layer_norm": 128, "phi": [128, 32, "ReLU"],
                         "rho": [32, 186, "ReLU", 1], "lme_temperature": 1.,
                         "adapter": "z + U(B_v z); U shared, B_v specific; initial B_v = 0",
                         "adapter_U_std": ADAPTER_STD, "adapter_U_rng": "CPU torch.Generator(seed)",
                         "shared_trunk_init": "exact historical Full-LME epoch 00 tensors for each seed"},
        "training": {"optimizer": "AdamW", "lr": LR, "weight_decay": WEIGHT_DECAY,
                     "batch_pairs": BATCH_PAIRS, "clip_norm": CLIP_NORM, "max_epochs": MAX_EPOCHS,
                     "patience": PATIENCE, "head_dtype": "float32", "matmul_precision": "highest",
                     "rank_loss": "half the sum of the two mean pair-softplus losses",
                     "consistency_loss": "mean Huber(delta_H - delta_T), delta = 1",
                     "selection": "highest mean of strict per-view dev Pair-Macro, epochs 1..5, earliest tie"},
        "evaluation": {"development_batch_candidates": 48, "bootstrap_draws": 10000, "bootstrap_seed": 2025,
                       "bootstrap_unit": "original question, paired draws shared across heads, views and seeds",
                       "bootstrap_ci": "pointwise empirical percentile 95%",
                       "seed_aggregation": "equal arithmetic mean after per-seed metrics",
                       "pair_macro": "strict positive margin, equal original question weights",
                       "best8": "uniform credit over ties per group; equal question weights, 50 groups per question",
                       "auroc": "pooled candidate AUROC, half credit for ties",
                       "sign_rate": "all frozen same-question dev pairs, pooled across pairs before averaging seeds",
                       "ties": "sign(0) = 0; tie vs non-tie disagrees, double tie agrees",
                       "near_zero_margin": NEAR_ZERO,
                       "collapse_screen": "both C3 views have median absolute dev pair gap > near_zero_margin in every seed; report full range, near-zero and tie rates vs C0"},
        "gates": {"native_max_drop_pp": 2., "shared_max_drop_pp": 1.,
                  "relative_disagreement_reduction_min": .1,
                  "directional_vote": "strict decline of disagreement C3 vs C0 at the same seed",
                  "min_directional_seeds": 2},
        "resources": {"gpu_operating_warn_seconds": WARN_GPU_SECONDS, "gpu_operating_max_seconds": HARD_GPU_SECONDS,
                      "output_checkpoints": "immutable per-epoch; includes optimizer, RNG and dev scores"},
    }
    seal_json(LOCK, protocol)
    print("PROTOCOL_FROZEN", sha(LOCK), flush=True)


def load_protocol():
    protocol = read_json(LOCK)
    check(protocol["id"] == "VC-LME-PILOT-01" and protocol["arms"] == ARMS, "Pilot protocol identity")
    check(sha(INPUTS / "receipt.json") == protocol["inputs_sha256"], "Input receipt changed after protocol freeze")
    for name, digest in protocol["code_sha256"].items():
        check(sha(ROOT / name) == digest, f"Frozen code changed: {name}")
    return protocol


def git_commit():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


class LME(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(WIDTH, 128, bias=False)
        self.proj_ln = nn.LayerNorm(128)
        self.phi = nn.Sequential(nn.Linear(128, 32), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(32, 186), nn.ReLU(), nn.Linear(186, 1))

    def pooled(self, h, valid):
        values = self.phi(self.proj_ln(self.proj(h)))
        padded = values.new_zeros((*valid.shape, 32))
        padded[valid] = values
        return torch.logsumexp(padded.masked_fill(~valid[..., None], -torch.inf), dim=1) - valid.sum(dim=1).float().log()[:, None]

    def forward(self, h, valid):
        return self.rho(self.pooled(h, valid)).squeeze(-1)


class JointLME(LME):
    def __init__(self, initial, rank, seed):
        super().__init__()
        self.load_state_dict(initial, strict=True)
        self.rank = rank
        if rank:
            self.U = nn.Linear(rank, 32, bias=False)
            self.B = nn.ModuleList([nn.Linear(32, rank, bias=False) for _ in VIEWS])
            rng = torch.Generator(device="cpu").manual_seed(seed)
            with torch.no_grad():
                self.U.weight.normal_(0., ADAPTER_STD, generator=rng)
                for adapter in self.B:
                    adapter.weight.zero_()

    def adapt(self, pooled, view):
        return pooled + self.U(self.B[view](pooled)) if self.rank else pooled

    def forward(self, h, valid, view):
        return self.rho(self.adapt(self.pooled(h, valid), view)).squeeze(-1)


class GpuBudget:
    """Count GPU occupancy from process startup, including preflight and cache staging."""
    def __init__(self):
        folder = ROOT / "gpu_sessions"
        folder.mkdir(exist_ok=True)
        self.previous = 0.
        for file in folder.glob("session-*.json"):
            old = read_json(file)
            elapsed = old["seconds"]
            if old["status"] == "running":
                # A terminated process is charged through one additional heartbeat at most.
                elapsed = min(elapsed + 10., max(elapsed, time.time() - old["start_unix"]))
            self.previous += elapsed
        self.path = folder / f"session-{time.time_ns()}-{os.getpid()}.json"
        self.start = time.monotonic()
        self.start_unix = time.time()
        self.next_tick = 0.
        self.warned = False
        self.update("running")
        self.check()

    def check(self):
        elapsed = time.monotonic() - self.start
        charged = self.previous + elapsed
        if charged >= HARD_GPU_SECONDS:
            raise RuntimeError("GPU wall-hour budget exhausted")
        if charged >= WARN_GPU_SECONDS and not self.warned:
            self.warned = True
            print("GPU_BUDGET_WARNING", round(charged / 3600., 3), flush=True)
        if elapsed >= self.next_tick:
            self.update("running")
            self.next_tick = elapsed + 10.

    def update(self, status):
        record = {"pid": os.getpid(), "start_unix": self.start_unix,
                  "seconds": time.monotonic() - self.start, "status": status, "updated": now()}
        with tempfile.NamedTemporaryFile(prefix=".session-", dir=self.path.parent, delete=False) as handle:
            temp = Path(handle.name)
        write_json(temp, record, mode="w")
        os.replace(temp, self.path)


class ResidentViews:
    """Repack only the two authorized sets of FP16 rows into GPU memory."""
    def __init__(self, split, info, budget):
        cache = info["mmap"]
        path = Path(cache["path"])
        stat = path.stat()
        check((stat.st_size, stat.st_mtime_ns) == (cache["bytes"], cache["mtime_ns"]),
              f"Raw mmap changed since preflight: {split}")
        check(sha(cache["offsets"]) == cache["offsets_sha256"], f"Mmap offsets changed: {split}")
        raw = np.memmap(path, dtype="<f2", mode="r", shape=tuple(cache["shape"]))
        absolute = np.load(cache["offsets"], allow_pickle=False)
        positions = arrays(INPUTS / f"positions_{split}.npz")
        self.offset = positions["offsets"]
        self.size = len(self.offset) - 1
        self.values = []
        counts = np.diff(self.offset)
        for view in VIEWS:
            target = torch.empty((int(self.offset[-1]), WIDTH), dtype=torch.float16, device="cuda")
            for start in range(0, self.size, 256):
                budget.check()
                stop = min(start + 256, self.size)
                rows = slice(self.offset[start], self.offset[stop])
                index = np.repeat(absolute[start:stop], counts[start:stop]) + positions[view][rows]
                target[rows].copy_(torch.from_numpy(raw[index]))
            ids = np.array([0, self.size // 2, self.size - 1])
            for i in ids:
                part = slice(self.offset[i], self.offset[i + 1])
                check(np.array_equal(target[part].cpu().numpy(), raw[absolute[i] + positions[view][part]]),
                      f"FP16 resident packing differs: {split} {view} row {i}")
            self.values.append(target)
        torch.cuda.synchronize()

    def batch(self, rows, views=(0, 1)):
        rows = np.asarray(rows, dtype=np.int64)
        lengths = self.offset[rows + 1] - self.offset[rows]
        column = np.arange(int(lengths.max()), dtype=np.int64)
        valid = column[None, :] < lengths[:, None]
        positions = (self.offset[rows, None] + column)[valid]
        index = torch.from_numpy(positions).cuda()
        mask = torch.from_numpy(valid).cuda()
        hidden = [self.values[view].index_select(0, index).float() for view in views]
        return hidden, mask


def tensor_hashes(model_state):
    return {key: array_sha(value.detach().cpu().numpy()) for key, value in model_state.items()}


def count_tensors(model):
    return {name: p.numel() for name, p in model.named_parameters() if p.requires_grad}


def load_checkpoint(path, expected):
    check(sha(path) == expected, f"Checkpoint SHA-256 changed: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


@torch.inference_mode()
def predict(model, states, budget, view=None):
    model.eval()
    outputs = []
    for start in range(0, states.size, 48):
        budget.check()
        ids = np.arange(start, min(start + 48, states.size))
        if view is None:
            (head, tail), mask = states.batch(ids)
            result = torch.stack((model(head, mask, 0), model(tail, mask, 1)))
        else:
            (one,), mask = states.batch(ids, (view,))
            result = model(one, mask)
        outputs.append(result)
    scores = torch.cat(outputs, dim=-1).cpu().numpy()
    check(scores.shape[-1] == states.size and np.isfinite(scores).all(), "Nonfinite or missing predictions")
    return scores


def mask_smoke(initial):
    model = LME().eval()
    model.load_state_dict(initial, strict=True)
    with torch.inference_mode():
        one = torch.arange(WIDTH, dtype=torch.float32).sin()[None, :]
        other = torch.arange(3 * WIDTH, dtype=torch.float32).cos().reshape(3, WIDTH)
        explicit = model.phi(model.proj_ln(model.proj(one)))
        torch.testing.assert_close(model.pooled(one, torch.ones((1, 1), dtype=torch.bool)), explicit)
        packed = torch.cat((one, other))
        mask = torch.tensor([[True, False, False, False, False], [True, True, True, False, False]])
        pooled = model.pooled(packed, mask)
        torch.testing.assert_close(pooled[0], explicit[0], rtol=1e-5, atol=1e-6)
        unpadded = model.pooled(other, torch.ones((1, 3), dtype=torch.bool))
        torch.testing.assert_close(pooled[1], unpadded[0], rtol=1e-5, atol=1e-6)


def verify_models(receipt, development, states, budget):
    expected = arrays(INPUTS / "native_scores.npz")
    inits = {}
    checks = {}
    sample_ids = np.array([0, states.size // 2, states.size - 1])
    for seed in SEEDS:
        ref = receipt["native"][str(seed)]
        initial = load_checkpoint(ref["initial"], ref["initial_sha256"])["head"]
        check(tensor_hashes(initial) == ref["initial_tensors"] and
              all(t.dtype == torch.float32 for t in initial.values()), f"Historical initial tensors: {seed}")
        inits[seed] = initial
        mask_smoke(initial)
        launch_models = {arm: JointLME(initial, spec["rank"], seed).cuda() for arm, spec in ARMS.items()}
        (h, t), mask = states.batch(sample_ids)
        verification = {}
        with torch.inference_mode():
            identity = [launch_models["C0"](h, mask, 0), launch_models["C0"](t, mask, 1)]
            for arm, model in launch_models.items():
                spec = ARMS[arm]
                components = count_tensors(model)
                check(sum(components.values()) == spec["params"] and
                      all(p.dtype == torch.float32 for p in model.parameters()), f"Trainable tensor counts: {arm}")
                check({key: digest for key, digest in tensor_hashes(model.state_dict()).items() if key in initial} ==
                      ref["initial_tensors"], f"Pilot epoch 0 trunk mismatch: {arm} / {seed}")
                for view, hidden in enumerate((h, t)):
                    pooled = model.pooled(hidden, mask)
                    check(torch.equal(model.adapt(pooled, view), pooled) and
                          torch.equal(model(hidden, mask, view), identity[view]), f"Epoch 0 identity: {arm}, {view}")
                if spec["rank"]:
                    check(model.U.weight.norm().item() > 0 and all(b.weight.count_nonzero() == 0 for b in model.B),
                          "Invalid U/B initialization")
                verification[arm] = {"params": sum(components.values()), "tensors": components,
                                     "shared_initialization": True, "initial_identity": True}
        check(all(torch.equal(launch_models["C2"].state_dict()[k], launch_models["C3"].state_dict()[k])
                  for k in launch_models["C2"].state_dict()), "Initial adapter tensors differ across C2/C3")
        del launch_models, h, t, mask
        native = {}
        for view, name in enumerate(VIEWS):
            item = ref["views"][name]
            epoch_zero = item["epoch_zero"]
            initial_sha = receipt["historical_files"][epoch_zero]["sha256"]
            old_init = load_checkpoint(epoch_zero, initial_sha)["head"]
            check(all(torch.equal(t, old_init[k]) for k, t in initial.items()), f"Native trunk epoch 0: {name}")
            model = LME().cuda()
            checkpoint = load_checkpoint(item["checkpoint"], item["checkpoint_sha256"])
            check(checkpoint["epoch"] == item["epoch"], f"Native selected epoch: {seed} {name}")
            model.load_state_dict(checkpoint["head"], strict=True)
            score = predict(model, states, budget, view=view)
            wanted = expected[f"{seed}_{name}"]
            error = float(np.max(np.abs(score - wanted)))
            check(np.array_equal(score, wanted), f"Native GPU dev replay varies: {seed} {name} max abs {error}")
            point, _ = development.point(score)
            check(all(abs(point[k] - v) < 1e-12 for k, v in item["archived_metrics"].items()),
                  f"Native dev metrics vary: {seed} {name}")
            native[name] = {"epoch": item["epoch"], "exact_scores": True, "max_abs": error, "dev": point}
            del model
        checks[str(seed)] = {"arms": verification, "native": native}
        print("GPU_NATIVE_REPLAY_EXACT", seed, flush=True)
    return inits, checks


def selected_epoch(trace):
    return max(trace[1:], key=lambda row: row["selection"])["epoch"] if len(trace) > 1 else 0


def done(trace):
    epoch = trace[-1]["epoch"]
    return epoch == MAX_EPOCHS or (epoch > 0 and epoch - selected_epoch(trace) >= PATIENCE)


def read_epoch(path, identity):
    row = read_json(path / "record.json")
    check(row["identity"] == identity and path.name == f"epoch_{row['epoch']:02d}", f"Epoch identity: {path}")
    for name, digest in row["files"].items():
        check(sha(path / name) == digest, f"Sealed epoch artifact changed: {path / name}")
    return row


def seal_epoch(folder, identity, epoch, model, optimizer, scores, dev, training, gradients, seconds):
    before = folder / f"epoch_{epoch:02d}"
    check(not before.exists(), f"Existing immutable epoch: {before}")
    with tempfile.TemporaryDirectory(prefix=".epoch-", dir=folder) as temp:
        staging = Path(temp)
        torch.save({"identity": identity, "epoch": epoch, "head": model.state_dict(),
                    "optimizer": optimizer.state_dict() if epoch else None,
                    "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()},
                   staging / "checkpoint.pt")
        save_arrays(staging / "dev_scores.npz", **dict(zip(VIEWS, scores, strict=True)))
        point = {view: dev.point(score)[0] for view, score in zip(VIEWS, scores, strict=True)}
        gaps, _ = gap_stats(*scores, dev.pairs, NEAR_ZERO)
        record = {"identity": identity, "epoch": epoch, "dev": point, "dev_pair_gaps": gaps,
                  "selection": sum(item["pair_macro"] for item in point.values()) / len(VIEWS),
                  "training": training, "gradients": gradients, "train_wall_s": seconds,
                  "files": {p.name: sha(p) for p in staging.iterdir()}}
        write_json(staging / "record.json", record)
        os.rename(staging, before)
        return record


def loss_terms(model, hidden, valid, n, weight):
    pred = [model(h, valid, view) for view, h in enumerate(hidden)]
    margins = [score[:n] - score[n:] for score in pred]
    rank_head, rank_tail = (F.softplus(-gap).mean() for gap in margins)
    ranking = .5 * (rank_head + rank_tail)
    with torch.set_grad_enabled(bool(weight)):
        consistency = F.huber_loss(margins[0], margins[1], delta=1.)
    total = ranking + weight * consistency
    return total, (rank_head, rank_tail, consistency, total)


def individual_gradient(model, epoch_step):
    gradients = {name: float(value.grad.norm()) for name, value in model.named_parameters() if value.grad is not None}
    check(all(math.isfinite(v) for v in gradients.values()) and gradients.get("proj.weight", 0.) > 0.,
          "Invalid early projection gradient")
    if model.rank:
        check(all(gradients.get(f"B.{v}.weight", 0.) > 0. for v in range(len(VIEWS))),
              "View adapter gradient absent")
        u = gradients.get("U.weight")
        check((u == 0. if epoch_step == 1 else u is not None and u > 0.), "Unexpected adapter U gradient")
    return gradients


def train_epoch(model, optimizer, train, order, spec, budget, epoch):
    time0 = time.monotonic()
    sums = torch.zeros(4, device="cuda", dtype=torch.float64)
    active = torch.zeros((), device="cuda", dtype=torch.int64)
    evidence = {}
    model.train()
    for index, start in enumerate(range(0, len(order), BATCH_PAIRS), 1):
        budget.check()
        p, n = order[start:start + BATCH_PAIRS].T
        h, valid = train.batch(np.concatenate((p, n)))
        optimizer.zero_grad(set_to_none=True)
        loss, terms = loss_terms(model, h, valid, len(p), spec["lambda"])
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM, error_if_nonfinite=True)
        active += norm > 0.
        if epoch == 1 and index <= 2:
            evidence[f"update_{index}"] = individual_gradient(model, index)
        optimizer.step()
        sums += torch.stack([term.detach() for term in terms]).double() * len(p)
    torch.cuda.synchronize()
    metrics = (sums / len(order)).cpu().tolist()
    check(all(math.isfinite(v) for v in metrics), "Nonfinite training loss")
    updates = (len(order) + BATCH_PAIRS - 1) // BATCH_PAIRS
    evidence.update(updates=updates, nonzero_updates=int(active))
    check(evidence["nonzero_updates"] == updates, "One or more training updates had no gradient")
    seconds = time.monotonic() - time0
    return dict(zip(("rank_head", "rank_tail", "huber", "total"), metrics, strict=True)), evidence, seconds


def adapter_summary(model):
    if not model.rank:
        return {}
    u = model.U.weight.detach().cpu().numpy().astype(np.float64)
    result = {}
    for view, module in zip(VIEWS, model.B, strict=True):
        b = module.weight.detach().cpu().numpy().astype(np.float64)
        product = u @ b
        singular = np.linalg.svd(product, compute_uv=False)
        rank = int(np.linalg.matrix_rank(product))
        prob = singular[:rank] / singular[:rank].sum()
        effective_rank = float(np.exp(-np.sum(prob * np.log(prob)))) if rank else 0.
        result[view] = {"u_norm": float(np.linalg.norm(u)), "b_norm": float(np.linalg.norm(b)),
                        "delta_norm": float(np.linalg.norm(product)), "rank": rank,
                        "effective_rank": effective_rank, "top_singular_values": singular[:8].tolist()}
    return result


def fit_one(arm, seed, initial, binding, development, residents, budget, lock_digest):
    spec = ARMS[arm]
    folder = RUNS / arm / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    identity = {"arm": arm, "seed": seed, "protocol_sha256": lock_digest,
                "initial_tensors": tensor_hashes(initial)}
    trace = [read_epoch(p, identity) for p in sorted(folder.glob("epoch_*"))]
    check([row["epoch"] for row in trace] == list(range(len(trace))), f"Nonconsecutive checkpoint trace: {folder}")
    seal = folder / "sealed_run.json"
    if seal.is_file():
        result = read_json(seal)
        check(result["identity"] == identity and done(trace) and
              result["epoch_record_sha256"] == [sha(folder / f"epoch_{i:02d}" / "record.json")
                                               for i in range(len(trace))] and
              sha(folder / "train_selected_scores.npz") == result["train_scores_sha256"], f"Frozen run: {folder}")
        print("CELL_REUSED", arm, seed, flush=True)
        return
    torch.manual_seed(seed)
    model = JointLME(initial, spec["rank"], seed).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    before = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    print("CELL_START", arm, seed, "sealed_epochs", len(trace), flush=True)
    if trace:
        epoch = trace[-1]["epoch"]
        checkpoint = load_checkpoint(folder / f"epoch_{epoch:02d}" / "checkpoint.pt", trace[-1]["files"]["checkpoint.pt"])
        check(checkpoint["identity"] == identity and checkpoint["epoch"] == epoch, "Resume checkpoint identity")
        model.load_state_dict(checkpoint["head"], strict=True)
        if checkpoint["optimizer"] is not None:
            optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["rng_cpu"])
        torch.cuda.set_rng_state(checkpoint["rng_cuda"])
        del checkpoint
    else:
        score = predict(model, residents["val"], budget)
        trace.append(seal_epoch(folder, identity, 0, model, optimizer, score, development, None, None, 0.))
    while not done(trace):
        epoch = trace[-1]["epoch"] + 1
        training, gradients, seconds = train_epoch(model, optimizer, residents["train"],
                                                    binding[f"order_{epoch}"], spec, budget, epoch)
        dev_scores = predict(model, residents["val"], budget)
        row = seal_epoch(folder, identity, epoch, model, optimizer, dev_scores, development, training, gradients, seconds)
        trace.append(row)
        print("EPOCH_SEALED", arm, seed, epoch, f"seconds={seconds:.2f}",
              f"dev_pair_macro_mean={row['selection']:.9f}", flush=True)

    selected = selected_epoch(trace)
    best = trace[selected]
    checkpoint = load_checkpoint(folder / f"epoch_{selected:02d}" / "checkpoint.pt", best["files"]["checkpoint.pt"])
    model.load_state_dict(checkpoint["head"], strict=True)
    check(all(torch.isfinite(p).all() for p in model.parameters()), "Selected head is nonfinite")
    changed = {}
    end = model.state_dict()
    for component in ("proj", "proj_ln", "phi", "rho"):
        changed[component] = math.sqrt(sum(float((end[k].cpu() - init).square().sum())
                                           for k, init in initial.items() if k.startswith(component + ".")))
    check(all(v > 0. and math.isfinite(v) for v in changed.values()), "A trunk component did not train")
    adapters = adapter_summary(model)
    check(all(details["rank"] > 0 and details["delta_norm"] > 0. for details in adapters.values()),
          "Selected adapter did not train")

    train_s = predict(model, residents["train"], budget)
    score_file = folder / "train_selected_scores.npz"
    if score_file.exists():
        frozen = arrays(score_file)
        check(all(np.array_equal(frozen[v], s) for v, s in zip(VIEWS, train_s, strict=True)), "Restarted train scoring differs")
    else:
        with tempfile.TemporaryDirectory(prefix=".scores-", dir=folder) as temp:
            staged = Path(temp) / score_file.name
            save_arrays(staged, **dict(zip(VIEWS, train_s, strict=True)))
            os.rename(staged, score_file)
    train_y = binding["train_label"]
    pairs = training_pairs(binding)
    train_point = {
        view: {"pair_macro": pairs.pair_macro(s), "auroc": auroc(s, train_y),
               "pair_softplus": float(np.logaddexp(0., -pairs.margins(s)).mean())}
        for view, s in zip(VIEWS, train_s, strict=True)
    }
    train_gaps, _ = gap_stats(*train_s, pairs, NEAR_ZERO)
    result = {"identity": identity, "selected_epoch": selected, "epochs_trained": len(trace) - 1,
              "params": sum(count_tensors(model).values()), "adapter": adapters, "trunk_change_l2": changed,
              "training_point": train_point, "training_gaps": train_gaps, "train_scores_sha256": sha(score_file),
              "epoch_record_sha256": [sha(folder / f"epoch_{i:02d}" / "record.json") for i in range(len(trace))],
              "total_training_wall_s": sum(row["train_wall_s"] for row in trace),
              "this_process_fit_wall_s": time.monotonic() - before,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "sealed_taipei": now()}
    seal_json(seal, result)
    print("CELL_SEALED", arm, seed, "best_epoch", selected, "epochs", len(trace) - 1, flush=True)


def gpu():
    protocol = load_protocol()
    commit = git_commit()
    check(subprocess.check_output(["git", "show", "HEAD:PROTOCOL_LOCK.json"], cwd=ROOT) == LOCK.read_bytes(),
          "Protocol lock has not been committed")
    receipt = verify_local_inputs()
    binding = arrays(INPUTS / "binding.npz")
    development = Development(binding)
    if (ROOT / "GPU_COMPLETE.json").is_file():
        print("GPU_COMPLETE_ALREADY_SEALED", flush=True)
        return
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    check(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expected one available CUDA device")
    free, total = torch.cuda.mem_get_info()
    packed_bytes = 2 * len(VIEWS) * WIDTH * sum(x["states_per_view"] for x in receipt["splits"].values())
    check(free >= packed_bytes + 4 * 2**30, "Insufficient CUDA memory for read-only packed training and development")
    budget = GpuBudget()
    try:
        start = time.monotonic()
        val = ResidentViews("val", receipt["splits"]["val"], budget)
        inits, model_checks = verify_models(receipt, development, val, budget)
        preflight = {
            "status": "GPU_PREFLIGHT_VERIFIED", "commit": commit, "protocol_sha256": sha(LOCK),
            "torch": str(torch.__version__), "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
            "total_vram_bytes": total, "packed_bytes": packed_bytes, "seeds": model_checks,
            "padding_and_single_candidate_checks": True,
        }
        saved = ROOT / "GPU_PREFLIGHT.json"
        if saved.exists():
            check(read_json(saved) == preflight, "Existing GPU preflight provenance")
        else:
            seal_json(saved, preflight)
        print("GPU_PREFLIGHT_VERIFIED", round(time.monotonic() - start, 2), flush=True)
        train = ResidentViews("train", receipt["splits"]["train"], budget)
        print("PACKED_STATES_READY", packed_bytes, flush=True)
        for arm in ARMS:
            for seed in SEEDS:
                fit_one(arm, seed, inits[seed], binding, development, {"train": train, "val": val}, budget, sha(LOCK))
        seal_json(ROOT / "GPU_COMPLETE.json",
                   {"status": "12_CELLS_SEALED", "protocol_sha256": sha(LOCK), "commit": commit,
                    "sealed_taipei": now(), "cells": [f"{arm}/{seed}" for arm in ARMS for seed in SEEDS]})
    except BaseException:
        budget.update("failed")
        raise
    budget.update("complete")
    print("GPU_COMPLETE", len(ARMS) * len(SEEDS), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "gpu"))
    action = parser.parse_args().action
    if action == "freeze":
        freeze()
    else:
        def handle_term(signum, frame):
            raise InterruptedError(f"Interrupted with signal {signum}")
        signal.signal(signal.SIGTERM, handle_term)
        gpu()


if __name__ == "__main__":
    main()
