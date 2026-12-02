"""Exact target metrics for a fixed candidate binding and ordered R9 plan."""
import json
from pathlib import Path

import numpy as np
from preflight import check, read, sha

METRICS = ("best_pct", "strict_pair_macro_pct", "auroc_pct")
NAMES = {"gsm8k": "GSM8K_FIXED", "svamp": "SVAMP_OOD", "math": "MATH_FIXED"}


class Pool:
    def __init__(self, spec):
        check(sha(spec["binding"]) == spec["binding_sha"], "candidate binding SHA")
        with np.load(spec["binding"], allow_pickle=False) as b:
            self.ids = list(zip(b["problem_id"].astype(str).tolist(),
                                b["candidate_id" if "candidate_id" in b else "candidate_index"].astype(int).tolist(), strict=True))
            self.y = b["labels"].astype(np.int8)
            qs = b["questions"].astype(str).tolist()
            plan = b["plan"].astype(int)
        self.index = {k: i for i, k in enumerate(self.ids)}
        check(len(self.ids) == len(self.index) == len(self.y) and set(np.unique(self.y)) == {0, 1}, "binding keys")
        self.valid = plan >= 0
        self.ix = np.maximum(plan, 0)
        self.nq = len(qs)
        self.groups = int(np.prod(plan.shape[:2]))
        members = {q: [] for q in qs}
        for j, (q, _) in enumerate(self.ids):
            members[q].append(j)
        self.native_groups = [{"rows": members[q]} for q in qs]
        left, right, owner = [], [], []
        for i, q in enumerate(qs):
            pos = [j for j in members[q] if self.y[j] == 1]
            neg = [j for j in members[q] if self.y[j] == 0]
            left.extend(np.repeat(pos, len(neg)))
            right.extend(np.tile(neg, len(pos)))
            owner.extend([i] * (len(pos) * len(neg)))
        self.left, self.right, self.owner = [np.asarray(v, dtype=np.int64) for v in (left, right, owner)]
        self.counts = np.bincount(self.owner, minlength=self.nq)
        self.mixed = self.counts > 0

    def macro(self, wins):
        n = np.bincount(self.owner, weights=wins, minlength=self.nq)
        return float(np.mean(n[self.mixed] / self.counts[self.mixed]))

    def measure(self, values, native=False):
        x = np.asarray(values, dtype=np.float64)
        check(x.shape == self.y.shape and np.isfinite(x).all(), "finite score per bound candidate")
        z = np.where(self.valid, x[self.ix], -np.inf)
        top = (z == z.max(axis=-1, keepdims=True)) & self.valid
        best = float(np.mean((self.y[self.ix] * top).sum(-1) / top.sum(-1)))
        a, b = x[self.left], x[self.right]
        strict, ties = self.macro(a > b), self.macro(a == b)
        _, group, counts = np.unique(x, return_inverse=True, return_counts=True)
        pos = np.bincount(group[self.y == 1], minlength=len(counts))
        neg = counts - pos
        auc = float(pos @ (np.cumsum(neg) - neg * 0.5) / (pos.sum() * neg.sum()))
        if native:
            _, oldpair = native._pair_metrics(self.y, x, self.native_groups)
            oldauc = native._auroc(self.y, x)
            group_best = [native._tie_expected(self.y, x, ix[valid].tolist()) for ix, valid in
                          zip(self.ix.reshape(-1, 8), self.valid.reshape(-1, 8), strict=True)]
            check(np.allclose([np.mean(group_best), oldpair, oldauc], [best, strict + ties / 2, auc],
                              rtol=0, atol=1e-12), "independent historic score reduction")
        return dict(zip(METRICS, (100 * best, 100 * strict, 100 * auc), strict=True),
                    opposite_label_tied_pairs=int((a == b).sum()), macro_tie_pct=100 * ties,
                    tied_top_r9_groups=int((top.sum(-1) > 1).sum()), mixed_questions=int(self.mixed.sum()),
                    questions=self.nq, candidate_rows=len(x), r9_groups=self.groups)

    def raw(self, path, method, seed, ds):
        path = Path(path)
        side = read(str(path) + ".manifest.json")
        check(side["status"] == "PASS" and side["score_file_sha256"] == sha(path) and
              (side["method"], side["seed"], side["dataset"], side["split"], side["candidate_rows"]) ==
              (method, seed, ds, "test", len(self.ids)), "raw score receipt " + str(path))
        x = np.empty(len(self.ids), dtype=np.float64)
        with path.open() as f:
            header = json.loads(next(f))["__metadata__"]
            for i, (line, key) in enumerate(zip(f, self.ids, strict=True)):
                row = json.loads(line)
                check(key == (str(row["problem_id"]), int(row["candidate_index"])) and
                      (row["dataset"], row["split"], row["method"], row["seed"]) == (ds, "test", method, seed),
                      "ordered candidate/seed/route " + str(path))
                x[i] = row["score"]
        check(np.isfinite(x).all(), "finite aligned scores")
        return x, side, header
