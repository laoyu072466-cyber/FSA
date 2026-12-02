import csv
import hashlib
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from extract_summaries import (
    GROUPS, ROOT, atomic_json, atomic_npz, base, check, get_heads, key, read, sha
)
from r1code.cl_ldsv_p1_test_eval import tie_value

SEED = 42
RULES = ("Single", "Residual", "A", "B")
CONFIGS = {"A": ("gS", 64, 64), "B": ("gR", 128, 32)}
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH = 32
EPOCHS = 5
PATIENCE = 2
GRAD_CLIP = 1.0


def write_csv(path, records):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)


def save_checkpoint(path, payload):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temp)
    temp.replace(path)


def load_split(out, manifest, dataset, split):
    group = manifest["groups"][dataset][split]
    source = Path(group["canonical"])
    check(sha(source) == group["sha256"] and (dataset, split) in {(d, s) for d, z in GROUPS.items() for s in z},
          f"canonical version differs for {dataset}/{split}")
    with source.open(encoding="utf-8") as f:
        canonical = [json.loads(line) for line in f]
    keys = [key(r) for r in canonical]
    fields = ("gS", "gR", "s0")
    data = {name: [] for name in fields}
    end = 0
    checkpoint = manifest["heads"][dataset][str(SEED)]
    for row in manifest["summaries"][f"{dataset}_{split}"]:
        p = out / row["path"]
        check(sha(p) == row["sha256"] and row["start"] == end, f"shard order or integrity differs {p}")
        with np.load(p, allow_pickle=False) as f:
            start, end = row["start"], row["stop"]
            check(np.array_equal(f["row"], np.arange(start, end)) and 0 <= start < end <= len(canonical)
                  and (f["dataset"].item(), f["split"].item(), f["signature"].item()) ==
                  (dataset, split, manifest["signature"]), f"shard provenance differs {p}")
            got = list(zip(f["problem_id"].tolist(), f["candidate_index"].tolist(), f["label"].tolist(), strict=True))
            check(got == [k[2:] for k in keys[start:end]], f"candidate order or label differs {p}")
            seeds = f["seed"].tolist()
            check(seeds == manifest["seeds"], f"seed axis differs {p}")
            j = seeds.index(SEED)
            check(f["single_sha256"][j] == checkpoint[0]["sha256"] and
                  f["residual_sha256"][j] == checkpoint[1]["sha256"], f"head binding differs {p}")
            for k in fields:
                x = f[k][j]
                shape = (end - start, *{"gS": (64,), "gR": (128,), "s0": ()}[k])
                check(x.shape == shape and x.dtype == np.float32 and np.isfinite(x).all(), f"bad feature {p}/{k}")
                data[k].append(x)
    check(end == len(canonical) == GROUPS[dataset][split] and len({k[:4] for k in keys}) == end,
          f"candidate coverage differs {dataset}/{split}")
    return {k: torch.from_numpy(np.concatenate(v)) for k, v in data.items()}, canonical


def original_pair_order(rows):
    pairs, meta = base.build_pairs(rows, SEED)
    orders = []
    for epoch in range(1, EPOCHS + 1):
        shuffled = list(pairs)
        random.Random(SEED + epoch * 1_000_003).shuffle(shuffled)
        orders.append(torch.tensor([(p, n) for p, n, _ in shuffled], dtype=torch.long))
    return orders, meta


def score_all(arm, x, s0):
    with torch.inference_mode():
        return s0 + arm(x).squeeze(-1)


def training_signature(dataset, mode, manifest, r9_sha):
    return {"dataset": dataset, "seed": SEED, "arm": mode, "feature_signature": manifest["signature"],
            "summary_manifest_sha256": manifest["file_sha256"], "r9_sha256": r9_sha,
            "program_sha256": sha(Path(__file__)), "torch": str(torch.__version__),
            "in_width": CONFIGS[mode][1], "hidden": CONFIGS[mode][2], "lr": LR,
            "weight_decay": WEIGHT_DECAY, "pair_batch": BATCH, "max_epochs": EPOCHS,
            "patience": PATIENCE, "clip_norm": GRAD_CLIP, "selection": "val_pair_macro_strict_epoch_0_included"}


def train_arm(dataset, mode, train, valid, orders, val_pairs, out, signature):
    name, width, hidden = CONFIGS[mode]
    torch.manual_seed(SEED)
    arm = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    check(sum(p.numel() for p in arm.parameters()) == {"A": 4225, "B": 4161}[mode], "correction parameter count differs")
    nn.init.zeros_(arm[-1].weight)
    nn.init.zeros_(arm[-1].bias)
    for data in (train, valid):
        check(torch.equal(score_all(arm, data[name], data["s0"]), data["s0"]), f"{dataset}/{mode} zero initial scores differ")
    destination = out / "training" / dataset / mode
    destination.mkdir(parents=True, exist_ok=True)
    donefile, scorefile, modelpath = (destination / f for f in ("run.json", "val_scores.npy", "selected.pt"))
    if donefile.exists():
        record = read(donefile)
        check(record["identity"] == signature and record["score_sha256"] == sha(scorefile)
              and record["checkpoint_sha256"] == sha(modelpath), f"completed run provenance differs {destination}")
        return np.load(scorefile, allow_pickle=False), record

    print("TRAIN_START", dataset, mode, "seed", SEED, flush=True)
    t0 = time.monotonic()
    opt = torch.optim.AdamW(arm.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    base_score = score_all(arm, valid[name], valid["s0"]).numpy()
    baseline = base.pair_metrics_selection(base_score, val_pairs)
    best_epoch, best_macro, stale = 0, baseline[0], 0
    trace = [{"epoch": 0, "train_loss": None, "val_pair_macro": baseline[0], "val_pair_micro": baseline[1]}]

    def save(epoch):
        save_checkpoint(modelpath, {"identity": signature, "epoch": epoch, "state_dict": arm.state_dict()})

    save(0)
    print("TRAIN_EPOCH", dataset, mode, 0, "pair_macro", best_macro, flush=True)
    for epoch, order in enumerate(orders, 1):
        arm.train()
        loss_sum = 0.0
        for block in order.split(BATCH):
            p, n = block.unbind(1)
            ix = torch.cat((p, n))
            opt.zero_grad(set_to_none=True)
            s = train["s0"][ix] + arm(train[name][ix]).squeeze(-1)
            loss = F.softplus(-(s[:len(p)] - s[len(p):])).mean()
            check(torch.isfinite(loss).item(), f"nonfinite loss {dataset}/{mode}")
            loss.backward()
            norm = nn.utils.clip_grad_norm_(arm.parameters(), GRAD_CLIP)
            check(torch.isfinite(norm).item(), f"nonfinite gradient {dataset}/{mode}")
            opt.step()
            loss_sum += float(loss.detach()) * len(p)
        arm.eval()
        scores = score_all(arm, valid[name], valid["s0"]).numpy()
        check(np.isfinite(scores).all(), f"nonfinite val scores {dataset}/{mode}")
        macro, micro = base.pair_metrics_selection(scores, val_pairs)
        trace.append({"epoch": epoch, "train_loss": loss_sum / len(order), "val_pair_macro": macro, "val_pair_micro": micro})
        if macro > best_macro:
            best_epoch, best_macro, stale = epoch, macro, 0
            save(epoch)
        else:
            stale += 1
        print("TRAIN_EPOCH", dataset, mode, epoch, "pair_macro", macro, "best", best_epoch, flush=True)
        if stale >= PATIENCE:
            break
    selected = torch.load(modelpath, map_location="cpu", weights_only=True)
    check(selected["epoch"] == best_epoch and best_epoch == max(trace, key=lambda r: r["val_pair_macro"])["epoch"],
          f"checkpoint ranking differs {dataset}/{mode}")
    arm.load_state_dict(selected["state_dict"], strict=True)
    arm.eval()
    scores = score_all(arm, valid[name], valid["s0"]).numpy()
    check(base.pair_metrics_selection(scores, val_pairs)[0] == best_macro, f"selected reference differs {dataset}/{mode}")
    temp = scorefile.with_name(f".{scorefile.name}.{os.getpid()}.tmp")
    with temp.open("wb") as f:
        np.save(f, scores, allow_pickle=False)
    temp.replace(scorefile)
    record = {"status": "PASS", "identity": signature, "selected_epoch": best_epoch,
              "epochs_run": trace[-1]["epoch"], "trace": trace, "selected_pair_macro": best_macro,
              "parameters": sum(p.numel() for p in arm.parameters()), "checkpoint_sha256": sha(modelpath),
              "score_sha256": sha(scorefile), "wall_seconds": time.monotonic() - t0}
    atomic_json(donefile, record)
    print("TRAIN_PASS", dataset, mode, "selected", best_epoch, "epochs", record["epochs_run"], flush=True)
    return scores, record


def credits_by_problem(rows, plan, scores):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[base.problem_key(r["problem_id"])].append(i)
    check(len(plan) == len(groups) and {p["problem_key"] for p in plan} == set(groups), "R9 question coverage drift")
    result = {}
    labels = np.asarray([int(r["label"]) for r in rows])
    for p in plan:
        ident = p["problem_key"]
        ix = sorted(groups[ident], key=lambda i: rows[i]["candidate_index"])
        n = len(ix)
        check(n == p["candidate_count"] and [rows[i]["candidate_index"] for i in ix] == list(range(n)),
              "R9 candidate identity drift")
        s = p["subsets_8"]
        check(len(s) == 50 and all(len(a) == len(set(a)) == min(8, n) and min(a) >= 0 and max(a) < n for a in s),
              "R9 subset structure drift")
        member = np.asarray(ix)[np.asarray(s)]
        result[ident] = {name: float(np.mean([tie_value(labels[g], scores[name][g]) for g in member])) for name in RULES}
    return result


def build_report(manifest, replay, metrics, deltas, runs, elapsed):
    stat = replay["comparisons"]
    rel = max(x["rel_l2"] for x in stat)
    max_abs = max(x["max_abs"] for x in stat)
    cos = min(x["cosine"] for x in stat)
    score_error = max(v for x in stat for v in x["tail_max_abs"].values())
    patch_s = max(x["single_score_shift"] for x in stat)
    patch_r = max(x["residual_score_shift"] for x in stat)
    examples = sum(g["unique_references"] for g in replay["groups"])
    forwarded = sum(g["forward_rows"] for g in replay["groups"])
    small_tokens = sum(g["full_input_tokens"] for g in replay["groups"])
    peak_small = replay["peak_gpu_allocated"] / 2**30
    peak_full = manifest["peak_gpu_allocated"] / 2**30
    extract_tokens = sum(z["full_input_tokens"] for z in manifest["extraction"].values())
    ext_s = sum(z["wall_seconds"] for z in manifest["extraction"].values())
    resume = sum(z["resumed"] for z in manifest["extraction"].values())
    timed_runs = [z for z in runs if z["wall_seconds"] is not None]
    train_time = f"四次小头训练累计 {sum(z['wall_seconds'] for z in timed_runs):.1f} 秒。"
    if len(timed_runs) != len(runs):
        train_time = (f"其余三次小头训练累计 {sum(z['wall_seconds'] for z in timed_runs):.1f} 秒。"
                      "GSM8K A 已完成两轮，回读检查点时因版本字段的对象类型报错。恢复了已选 epoch 0 与日志中的逐轮 Pair-Macro，原训练耗时未单独落盘。")
    seed_text = "、".join(map(str, manifest["seeds"]))
    support = [x["dataset"].upper() for x in deltas if x["B_minus_A_pp"] > 0 and x["B_minus_Single_pp"] > 0]
    signal = "、".join(support) + " 的 B 同时超过 A 和 Single，构成待复核的探索信号。" if support else "两项任务均未出现 B 同时超过 A 和 Single 的信号。"
    lines = [
        "# AIJ 第八轮 · 冻结摘要与首批四次修正头试跑", "",
        f"**真实回放通过。** 复核 {examples} 个归档候选／{len(stat)} 份逐层张量，按历史批次连带前向 {forwarded} 条。"
        f"候选身份、R3/W06 输入 token 与 response mask、三个块的形状和有效 token 数一致。"
        f"BF16 主干 → FP16 缓存量化 → FP32 头部。历史张量的最大绝对误差 {max_abs:.6g}、"
        f"最大相对 L2 {rel:.6g}、最低余弦 {cos:.8f}。用归档单层替换回放输入后，Single／Residual 分数最大变化为 {patch_s:.6g}／{patch_r:.6g}。"
        f"同一候选真实三层的 gS、gR 接回原评分尾部，最大分数误差 {score_error:.6g}。", "",
        f"**摘要齐备。** 两任务共 50,134 条 train/val 候选，seed {seed_text} 同趟前向各自产出 FP32 摘要。"
        f"小批含提示词输入 {small_tokens:,} token、最长 {max(g['max_full_input_length'] for g in replay['groups']):,} token，"
        f"吞吐 {forwarded / replay['wall_seconds']:.2f} 候选/秒，峰值显存 {peak_small:.2f} GiB。"
        f"全量含提示词 {extract_tokens:,} token，提取 {ext_s / 60:.2f} 分钟（{resume:,} 条复用），"
        f"峰值 {peak_full:.2f} GiB。{train_time}"
        f"首次启动至报告共 {elapsed / 60:.2f} 分钟。", "",
        "| 任务 | 方法 | 验证 Pair-Macro | Best@8 | 所选 epoch | 实跑轮数 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for m in metrics:
        lines.append(f"| {m['dataset'].upper()} | {m['rule']} | {m['val_pair_macro']:.3%} | {m['val_best_at_8']:.3%} | "
                     f"{m['selected_epoch']} | {m['epochs_run'] if m['epochs_run'] is not None else '—'} |")
    lines.extend(["", "| Best@8 差（百分点） | B−A | B−Single | B−Residual |", "| --- | ---: | ---: | ---: |"])
    for x in deltas:
        lines.append(f"| {x['dataset'].upper()} | {x['B_minus_A_pp']:+.3f} | {x['B_minus_Single_pp']:+.3f} | {x['B_minus_Residual_pp']:+.3f} |")
    epoch0 = [m["dataset"].upper() + "/" + m["rule"] for m in metrics if m["rule"] in CONFIGS and m["selected_epoch"] == 0]
    if epoch0:
        lines.extend(["", "选中 epoch 0 的组为 " + "、".join(epoch0) + "，修正未改善选模指标。"])
    lines.extend(["", signal + " 本轮结果仅作单 seed 验证的探索性分析。",
                  "", "两组使用同一冻结 Single 分数，零初始化时逐候选等于 s0。"
                  "训练沿用题内配对、相同逐轮顺序和严格验证 Pair-Macro 选模。Best@8 使用原 R9 子集、题等权和并列期望正确率。"])
    if max_abs > 0:
        lines.extend(["", "回放比较沿用历史精度路径。绝对误差集中于大尺度激活时，以相对 L2、余弦及替换层后的分数变化共同核对。"])
    return "\n".join(lines) + "\n"


def main():
    out = Path(__file__).resolve().parent
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    check((base.PAIR_CAP, base.LEARNING_RATE, base.WEIGHT_DECAY, base.PAIR_BATCH_SIZE, base.MAX_EPOCHS, base.PATIENCE, base.GRADIENT_CLIP)
          == (256, LR, WEIGHT_DECAY, BATCH, EPOCHS, PATIENCE, GRAD_CLIP), "frozen training recipe differs")
    summary = out / "summary_manifest.json"
    manifest = read(summary)
    check(manifest["status"] == "PASS" and SEED in manifest["seeds"], "summary extraction did not pass")
    manifest["file_sha256"] = sha(summary)
    replay = read(out / "replay.json")
    check(replay["status"] == "PASS" and manifest["replay_sha256"] == sha(out / "replay.json"),
          "replay evidence does not match feature build")
    r9_file = ROOT / "manifests/r9_e8_validation_subsets_seed2024.json"
    r9 = read(r9_file)
    r9_sha = sha(r9_file)
    check(r9_sha == "a925ff9311e28cf10407ccfb35a8c0bfd982a082a8a124330910707047b33946"
          and (r9["status"], r9["seed"], r9["n"], r9["repeats"], r9["test_accessed"]) ==
          ("FROZEN", 2024, 8, 50, False), "validation plan differs")
    metrics, deltas, differences, all_runs = [], [], [], []
    for dataset in GROUPS:
        train, train_rows = load_split(out, manifest, dataset, "train")
        valid, val_rows = load_split(out, manifest, dataset, "val")
        orders, train_pairs = original_pair_order(train_rows)
        val_pairs, val_stats = base.build_pairs(val_rows, SEED)
        meta = r9["datasets"][dataset]["source_candidate_meta"]["7b"]
        check(sha(Path(meta["path"])) == meta["sha256"] ==
              manifest["groups"][dataset]["val"]["historic_caches"]["21"]["metadata"]["candidate_meta.jsonl"],
              f"R9 source differs from feature rows {dataset}")
        pair_manifest = {"train": train_pairs, "validation": val_stats, "validation_identities": val_pairs,
                         "epoch_order_sha256": [hashlib.sha256(t.numpy().tobytes()).hexdigest() for t in orders]}
        atomic_json(out / f"{dataset}_pairs.json", pair_manifest)
        heads, evidence = get_heads(dataset, SEED, torch.device("cpu"))
        check(evidence == manifest["heads"][dataset][str(SEED)], "loaded frozen heads differ from feature metadata")
        scores = {"Single": valid["s0"].numpy()}
        with torch.inference_mode():
            scores["Residual"] = heads[1].mlp(valid["gR"]).squeeze(-1).numpy()
        runs = {"Single": {"selected_epoch": evidence[0]["epoch"], "epochs_run": None},
                "Residual": {"selected_epoch": evidence[1]["epoch"], "epochs_run": None}}
        for arm in CONFIGS:
            signature = training_signature(dataset, arm, manifest, r9_sha)
            scores[arm], runs[arm] = train_arm(dataset, arm, train, valid, orders, val_pairs, out, signature)
            all_runs.append(runs[arm])
        check(all(np.isfinite(s).all() for s in scores.values()), f"nonfinite final values {dataset}")
        per_q = credits_by_problem(val_rows, r9["datasets"][dataset]["problems"], scores)
        agg = {name: float(np.mean([v[name] for v in per_q.values()])) for name in RULES}
        for name in RULES:
            metrics.append({"dataset": dataset, "rule": name, "seed": SEED,
                            "val_pair_macro": base.pair_metrics_selection(scores[name], val_pairs)[0],
                            "val_best_at_8": agg[name], "selected_epoch": runs[name]["selected_epoch"],
                            "epochs_run": runs[name]["epochs_run"]})
        d = lambda s: {f"B_minus_{k}_pp": 100 * (s["B"] - s[k]) for k in ("A", "Single", "Residual")}
        deltas.append({"dataset": dataset, **d(agg)})
        differences.extend({"dataset": dataset, "problem_id": q,
                            **{f"{r}_best_at_8": rates[r] for r in RULES}, **d(rates)} for q, rates in per_q.items())
        ids = [key(r) for r in val_rows]
        atomic_npz(out / f"{dataset}_val_candidate_scores.npz",
                   {"dataset": np.asarray(dataset), "split": np.asarray("val"), "seed": np.asarray(SEED),
                    "problem_id": np.asarray([x[2] for x in ids]),
                    "candidate_index": np.asarray([x[3] for x in ids]),
                    "label": np.asarray([x[4] for x in ids]), **scores})
    check(len(all_runs) == 4 and len(metrics) == 8, "pilot scope crossing")
    for row in metrics:
        row.update({k: v for k, v in next(x for x in deltas if x["dataset"] == row["dataset"]).items() if k.endswith("_pp")}
                   if row["rule"] == "B" else {k: "" for k in ("B_minus_A_pp", "B_minus_Single_pp", "B_minus_Residual_pp")})
    write_csv(out / "metrics.csv", metrics)
    write_csv(out / "val_per_problem_deltas.csv", differences)
    elapsed = time.time() - float(os.environ["AIJ_TASK08_START"]) if "AIJ_TASK08_START" in os.environ else time.monotonic() - start
    report = build_report(manifest, replay, metrics, deltas, all_runs, elapsed)
    temp = out / f".REPORT.md.{os.getpid()}.tmp"
    temp.write_text(report, encoding="utf-8")
    temp.replace(out / "REPORT.md")
    atomic_json(out / "pilot_manifest.json", {"status": "PASS", "feature_manifest_sha256": manifest["file_sha256"],
                "r9_sha256": r9_sha, "training_runs": 4, "test_accessed": False, "elapsed_seconds": elapsed,
                "outputs": {n: sha(out/n) for n in ("metrics.csv", "REPORT.md", "val_per_problem_deltas.csv",
                                                     "gsm8k_val_candidate_scores.npz", "math_val_candidate_scores.npz")}})
    print("AIJ_TASK08_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
