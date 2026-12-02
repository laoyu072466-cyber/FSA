"""Check archived source collation against the issued 1.5B scores in fixed rows."""
import json

import numpy as np
import torch

from preflight import MODELS, POOLS, ROOT, SEEDS, check, offset, read, save
from vfrm import heads, pair_dataset


class SampleCache:
    def __init__(self, spec):
        self.rows = np.memmap(spec["raw"]["path"], dtype="<f2", mode="r", shape=tuple(spec["shape"]))
        self.offsets = offset(spec["offsets"]["path"])
        self.lengths = np.diff(self.offsets)

    def sequence(self, row):
        return np.asarray(self.rows[self.offsets[row]:self.offsets[row + 1]])


def verify(gate):
    rows_to_check = 96
    results = []
    pair_dataset.HIDDEN_SIZE = MODELS["QM1.5"]
    for ds in POOLS:
        spec = gate["specs"]["QM1.5/" + ds + "_test"]
        cache = SampleCache(spec)
        for seed in SEEDS:
            domain = "math" if ds == "math" else "gsm8k"
            selected = torch.load(ROOT / "checkpoints/QM1.5" / domain / f"seed_{seed}.pt", map_location="cpu", weights_only=False)
            head = heads.create_head("swift_l21", d=1536).cuda().eval()
            head.load_state_dict(selected["head_state_dict"], strict=True)
            path = ROOT / "scores/QM1.5" / ds / f"seed_{seed}.jsonl"
            with path.open() as f:
                next(f)
                formal = np.array([json.loads(next(f))["score"] for _ in range(rows_to_check)])
            changes = {}
            with torch.inference_mode():
                for batch in [32, 64]:
                    chunks = []
                    for start in range(0, rows_to_check, batch):
                        rows = list(range(start, min(start + batch, rows_to_check)))
                        h, mask, _ = pair_dataset.collate_candidates(cache, rows, None)
                        chunks.append(head(h.cuda(), mask.cuda())["score"].cpu().numpy())
                    delta = np.abs(np.concatenate(chunks).astype(np.float64) - formal)
                    changes[str(batch)] = {"bitwise_match":bool(np.array_equal(delta, np.zeros_like(delta))),
                                           "max_abs":float(delta.max()), "changed_values":int(np.count_nonzero(delta))}
            check(changes["32"]["bitwise_match"], "native packing reproduction for QM1.5")
            results.append(dict(pool=ds, seed=seed, rows=rows_to_check, checks=changes))
    save(ROOT / "SCORE_BATCH_AUDIT.json", {"scope":"unselected ordered rows 0 through 95, candidate logits only",
                                          "status":"PASS", "records":results})
