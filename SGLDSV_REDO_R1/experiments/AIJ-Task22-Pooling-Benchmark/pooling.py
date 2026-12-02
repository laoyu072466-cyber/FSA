import torch
from torch import nn

from r1code import single_layer_state_set as original
from token_cache import DEVICE, check, prior

EPS = 1e-6
DIMS = {"MS": 64, "Max": 32, "LME": 32, "Attention": 64, "Top-k": 64,
        "Segment": 192, "Quantile": 96, "Moments": 128, "Covariance": 560}
ADAPTIVE = ("Attention", "Top-k")
HEAD_BUDGET = 6337


def width(arm):
    scorer = 32 if arm in ADAPTIVE else 0
    return max(1, round((HEAD_BUDGET - scorer - 1) / (DIMS[arm] + 2)))


def deterministic(arm, u, valid):
    if arm == "MS":
        return prior.moments(u, valid)
    if arm == "Max":
        return u.masked_fill(~valid[..., None], -torch.inf).amax(dim=1)

    n = valid.sum(dim=1)
    if arm == "LME":
        return torch.logsumexp(u.masked_fill(~valid[..., None], -torch.inf), dim=1) - n.float().log()[:, None]
    if arm == "Segment":
        base, remainder = n.div(3, rounding_mode="floor"), n.remainder(3)
        position = torch.arange(u.shape[1], device=u.device)
        start = torch.zeros_like(n)
        result = []
        for i in range(3):
            length = base + (remainder > i)
            end = start + length
            mask = (position[None, :] >= start[:, None]) & (position[None, :] < end[:, None]) & valid
            result.append(prior.moments(u, mask).masked_fill(length[:, None] == 0, 0.))
            start = end
        return torch.cat(result, dim=-1)
    if arm == "Quantile":
        sorted_u = u.masked_fill(~valid[..., None], torch.inf).sort(dim=1).values
        rates = u.new_tensor([0.1, 0.5, 0.9])
        index = (n[:, None] - 1) * rates
        left, right = index.floor().long(), index.ceil().long()
        lo = sorted_u.gather(1, left[..., None].expand(-1, -1, 32))
        hi = sorted_u.gather(1, right[..., None].expand(-1, -1, 32))
        return (lo + (index - left)[..., None] * (hi - lo)).flatten(1)

    ms = prior.moments(u, valid)
    mean, std = ms.chunk(2, dim=1)
    centered = (u - mean[:, None, :]).masked_fill(~valid[..., None], 0.)
    if arm == "Moments":
        denom = n[:, None]
        small = centered.square().sum(dim=1) / denom <= EPS
        z = centered / std[:, None, :]
        z2 = z.square()
        skew = ((z * z2).sum(dim=1) / denom).masked_fill(small, 0.)
        kurt = (z2.square().sum(dim=1) / denom - 3.).masked_fill(small, 0.)
        return torch.cat((ms, skew, kurt), dim=1)

    check(arm == "Covariance", f"unexpected static arm {arm}")
    cov = centered.transpose(1, 2).bmm(centered) / n[:, None, None]
    i, j = torch.triu_indices(32, 32, offset=1, device=u.device)
    return torch.cat((ms, cov[:, i, j]), dim=1)


class Head(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        original.base.seed_everything(42)
        if DIMS[arm] == 64:
            self.rho = original.StateSetHead(3584).rho
        else:
            hidden = width(arm)
            self.rho = nn.Sequential(nn.Linear(DIMS[arm], hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.scorer = nn.Linear(32, 1, bias=False) if arm in ADAPTIVE else None
        self.to(DEVICE)

    def pool(self, u, valid, diagnostics=False):
        if self.scorer is None:
            return deterministic(self.arm, u, valid)
        logits = self.scorer(u).squeeze(-1)
        support = valid
        if self.arm == "Top-k":
            # Hard indices select support; the continuous logits on it drive the weighting gradient.
            order = torch.argsort(logits.masked_fill(~valid, -torch.inf), dim=1, descending=True, stable=True)
            k = (valid.sum(dim=1) + 4) // 5
            keep = torch.arange(u.shape[1], device=u.device) < k[:, None]
            support = torch.zeros_like(valid).scatter(1, order, keep) & valid
        weights = torch.softmax(logits.masked_fill(~support, -torch.inf), dim=1)
        mean = (weights[..., None] * u).sum(dim=1)
        var = (weights[..., None] * (u - mean[:, None, :]).square()).sum(dim=1)
        pooled = torch.cat((mean, torch.sqrt(var + EPS)), dim=1)
        if diagnostics:
            return pooled, support, weights, logits
        return pooled

    def forward(self, features):
        return self.rho(features).squeeze(-1)
