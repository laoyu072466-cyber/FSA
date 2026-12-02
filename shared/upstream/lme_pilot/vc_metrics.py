"""GSM8K metrics on sealed per-candidate scores and question-cluster resamples."""
from __future__ import annotations

import numpy as np

from vc_inputs import check


class Pairs:
    def __init__(self, table, questions):
        self.positive, self.negative, self.question = table.T
        self.counts = np.bincount(self.question, minlength=questions)
        check(np.all(self.counts > 0), "Every paired question must have a positive-negative pair")

    def margins(self, scores):
        return scores[self.positive].astype(np.float64) - scores[self.negative]

    def sum_by_question(self, values):
        return np.bincount(self.question, weights=values, minlength=len(self.counts))

    def pair_macro(self, scores):
        correct = self.margins(scores) > 0
        return float((self.sum_by_question(correct) / self.counts).mean())


def training_pairs(binding):
    _, inverse = np.unique(binding["train_problem_id"], return_inverse=True)
    order = binding["order_1"]
    return Pairs(np.column_stack((order, inverse[order[:, 0]])), int(inverse.max()) + 1)


def auroc(scores, labels):
    # Mann-Whitney with half credit at a tie, equivalent to pooled candidate AUROC.
    _, index, sizes = np.unique(scores, return_inverse=True, return_counts=True)
    pos = np.bincount(index[labels == 1], minlength=len(sizes))
    neg = sizes - pos
    return float(np.dot(pos, np.cumsum(neg) - .5 * neg) / (pos.sum() * neg.sum()))


def gap_stats(head, tail, pairs, near_zero):
    a, b = (pairs.margins(scores) for scores in (head, tail))
    disagreement = np.sign(a) != np.sign(b)
    delta = np.abs(a - b)
    huber = np.where(delta <= 1., .5 * delta**2, delta - .5)
    either_zero = (a == 0) | (b == 0)
    both_zero = (a == 0) & (b == 0)
    both_nonzero = ~either_zero
    by_view = {}
    for view, score, gap in zip(("BinHead25", "BinTail25"), (head, tail), (a, b), strict=True):
        by_view[view] = {
            "score_sd": float(np.std(score, dtype=np.float64)),
            "mean_abs_margin": float(np.mean(np.abs(gap))),
            "median_abs_margin": float(np.median(np.abs(gap))),
            "p95_abs_margin": float(np.quantile(np.abs(gap), .95)),
            "zero_rate": float(np.mean(gap == 0)),
            "near_zero_rate": float(np.mean(np.abs(gap) <= near_zero)),
        }
    metrics = {
        "disagreement": float(disagreement.mean()),
        "huber": float(huber.mean()),
        "either_zero_rate": float(either_zero.mean()),
        "both_zero_rate": float(both_zero.mean()),
        "disagreement_excluding_zero": float(disagreement[both_nonzero].mean()) if both_nonzero.any() else None,
        "margins": by_view,
    }
    totals = np.column_stack((pairs.sum_by_question(disagreement), pairs.sum_by_question(huber)))
    return metrics, totals


class Development:
    def __init__(self, binding):
        self.questions = binding["questions"]
        index = {question: i for i, question in enumerate(self.questions)}
        self.qid = np.asarray([index[q] for q in binding["problem_id"]])
        self.y = binding["labels"]
        self.plan = binding["plan"]
        self.group_labels = self.y[self.plan]
        self.pairs = Pairs(binding["val_pairs"], len(self.questions))
        self.pos = np.flatnonzero(self.y == 1)
        self.neg = np.flatnonzero(self.y == 0)

    def point(self, score):
        check(score.shape == self.y.shape and np.isfinite(score).all(), "Invalid GSM8K dev scores")
        margins = self.pairs.margins(score)
        pm = self.pairs.sum_by_question(margins > 0) / self.pairs.counts
        group_scores = score[self.plan]
        winners = group_scores == group_scores.max(axis=-1, keepdims=True)
        credit = (winners * self.group_labels).sum(axis=-1) / winners.sum(axis=-1)
        best = credit.mean(axis=1)
        return {"pair_macro": float(pm.mean()), "pair_micro": float((margins > 0).mean()),
                "best8": float(best.mean()), "auroc": auroc(score, self.y)}, np.column_stack((pm, best))

    def bootstrap_weights(self, draws, seed):
        n = len(self.questions)
        sampled = np.random.default_rng(seed).integers(n, size=(draws, n))
        multiplicity = np.zeros((draws, n), dtype=np.float64)
        np.add.at(multiplicity, (np.arange(draws)[:, None], sampled), 1)
        return multiplicity

    def bootstrap(self, scores, counts, per_question):
        n = len(self.questions)
        wins = np.zeros((n, n), dtype=np.float64)
        # Like Task45, reweight both ends of globally pooled AUROC by question multiplicity.
        for first in range(0, len(self.pos), 128):
            p = self.pos[first:first + 128]
            margin = scores[p, None].astype(np.float64) - scores[self.neg][None, :]
            groups = self.qid[p, None] * n + self.qid[self.neg][None, :]
            wins += np.bincount(groups.ravel(), weights=((margin > 0) + .5 * (margin == 0)).ravel(),
                                minlength=n * n).reshape(n, n)
        denom = ((counts @ np.bincount(self.qid[self.pos], minlength=n)) *
                 (counts @ np.bincount(self.qid[self.neg], minlength=n)))
        pooled_auc = np.empty(len(counts), dtype=np.float64)
        for start in range(0, len(counts), 512):
            block = counts[start:start + 512]
            pooled_auc[start:start + len(block)] = ((block @ wins) * block).sum(axis=1)
        return np.column_stack((counts @ per_question / n, pooled_auc / denom))

def exploratory_gates(points, native, protocol, verified):
    """Apply the frozen practical thresholds to seed-averaged paired development data."""
    seeds = tuple(str(seed) for seed in protocol["seeds"])
    views = protocol["views"]
    thresholds = protocol["gates"]

    def drop(reference, view):
        return 100. * float(np.mean([reference[s][view]["pair_macro"] -
                                     points["C3"][s]["dev"][view]["pair_macro"] for s in seeds]))

    c0 = {s: points["C0"][s]["dev"] for s in seeds}
    native_losses = {v: drop(native, v) for v in views}
    c0_losses = {v: drop(c0, v) for v in views}
    d0, d3 = (float(np.mean([points[arm][s]["gaps"]["disagreement"] for s in seeds])) for arm in ("C0", "C3"))
    reduction = (d0 - d3) / d0 if d0 > 0. else None
    support = {s: points["C3"][s]["gaps"]["disagreement"] < points["C0"][s]["gaps"]["disagreement"] for s in seeds}
    near_zero = protocol["evaluation"]["near_zero_margin"]
    collapsed = [(s, v) for s in seeds for v in views
                 if points["C3"][s]["gaps"]["margins"][v]["median_abs_margin"] <= near_zero]
    passes = [
        all(v <= thresholds["native_max_drop_pp"] for v in native_losses.values()),
        reduction is not None and reduction >= thresholds["relative_disagreement_reduction_min"] and
        all(v <= thresholds["shared_max_drop_pp"] for v in c0_losses.values()) and not collapsed,
        sum(support.values()) >= thresholds["min_directional_seeds"] and verified,
    ]
    return {
        "status": "PILOT_PASSED_EXPLORATORY" if all(passes) else "PILOT_NOT_PASSED",
        "passes": passes, "native_drop_pp": native_losses, "C0_drop_pp": c0_losses,
        "C0_disagreement": d0, "C3_disagreement": d3, "relative_reduction": reduction,
        "direction_support": support, "collapsed_seed_views": collapsed, "engineering_verified": verified,
    }
