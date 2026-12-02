from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn


HIDDEN_SIZE_1P5B = 1536
METHODS = (
    "orm",
    "delta_mlp",
    "ldsv",
    "delta_gated_ldsv",
    "sg_ldsv",
    "swift_l21",
    "pre_pool_mlp",
    "max_pool",
    "logmeanexp",
    "hstv",
    "hstv_no_position",
)
HSTV_METHODS = {
    "pre_pool_mlp",
    "max_pool",
    "logmeanexp",
    "hstv",
    "hstv_no_position",
}


def first_last_indices(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if mask.ndim != 2 or mask.dtype != torch.bool:
        raise ValueError("mask must be bool [B,T]")
    first = mask.float().argmax(dim=1)
    reverse = torch.flip(mask, dims=[1])
    last_from_end = reverse.float().argmax(dim=1)
    last = mask.shape[1] - 1 - last_from_end
    valid = mask.any(dim=1)
    return first, last, valid


def gather_first_last(H: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    first, last, valid = first_last_indices(mask)
    if not bool(valid.all()):
        raise RuntimeError("empty response sequence reached verifier head")
    rows = torch.arange(H.shape[0], device=H.device)
    return H[rows, first], H[rows, last]


def attach_transition_support(mask: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    """Keep the frozen forward(H, mask) interface while attaching HSTV-only support."""
    if mask.dtype != torch.bool or support.dtype != torch.bool:
        raise ValueError("response/support masks must be bool")
    if support.shape != (mask.shape[0], max(mask.shape[1] - 1, 0)):
        raise ValueError(f"transition support shape mismatch: {support.shape} vs {mask.shape}")
    mask.transition_support = support
    return mask


class VerifierHead(nn.Module):
    method: str

    def forward(self, H: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        raise NotImplementedError


class EndpointMLP(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.net(value)


class CapacityMatchedMLP(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 385),
            nn.LayerNorm(385),
            nn.ReLU(),
            nn.Linear(385, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.net(value)


class ORMHead(VerifierHead):
    method = "orm"

    def __init__(self, d: int):
        super().__init__()
        self.orm = CapacityMatchedMLP(d)

    def forward(self, H: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        _, last = gather_first_last(H, mask)
        return {"score": self.orm(last).squeeze(-1)}


class DeltaMLPHead(VerifierHead):
    method = "delta_mlp"

    def __init__(self, d: int):
        super().__init__()
        self.delta = CapacityMatchedMLP(d)

    def forward(self, H: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        first, last = gather_first_last(H, mask)
        return {"score": self.delta(last - first).squeeze(-1)}


class _ProjectedLocalBase(VerifierHead):
    def __init__(self, d: int):
        super().__init__()
        self.proj = nn.Linear(d, 128, bias=False)
        self.proj_ln = nn.LayerNorm(128)
        self.endpoint = EndpointMLP(d)
        self.lambda_local = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    def projected(self, H: torch.Tensor) -> torch.Tensor:
        return self.proj_ln(self.proj(H))

    def endpoint_score(self, H: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        _, last = gather_first_last(H, mask)
        return self.endpoint(last).squeeze(-1)

    def combine(
        self,
        endpoint_score: torch.Tensor,
        local_score: torch.Tensor,
        has_transition: torch.Tensor,
        extra: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        local_score = torch.where(has_transition, local_score, torch.zeros_like(local_score))
        result = {
            "score": endpoint_score + self.lambda_local * local_score,
            "endpoint_score": endpoint_score,
            "local_score": local_score,
            "lambda": self.lambda_local.expand_as(endpoint_score),
        }
        if extra:
            result.update(extra)
        return result


class SGLDSVHead(_ProjectedLocalBase):
    method = "sg_ldsv"

    def __init__(self, d: int):
        super().__init__(d)
        self.phi = nn.Sequential(nn.Linear(128, 32), nn.ReLU())
        self.gate = nn.Linear(128, 1)
        self.rho = nn.Sequential(nn.Linear(64, 96), nn.ReLU(), nn.Linear(96, 1))

    def forward(self, H: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.projected(H)
        delta = z[:, 1:] - z[:, :-1]
        trans_mask = mask[:, 1:] & mask[:, :-1]
        content = self.phi(delta)
        gate = torch.sigmoid(self.gate(z[:, :-1])).squeeze(-1)
        weights = gate * trans_mask.float()
        denominator = weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        mean = (weights.unsqueeze(-1) * content).sum(dim=1) / denominator
        centered = content - mean.unsqueeze(1)
        variance = (weights.unsqueeze(-1) * centered.square()).sum(dim=1) / denominator
        std = torch.sqrt(variance + 1e-6)
        local = self.rho(torch.cat([mean, std], dim=-1)).squeeze(-1)
        endpoint = self.endpoint_score(H, mask)
        return self.combine(
            endpoint,
            local,
            trans_mask.any(dim=1),
            {"gate_values": gate, "transition_mask": trans_mask},
        )


class LDSVHead(_ProjectedLocalBase):
    method = "ldsv"

    def __init__(self, d: int):
        super().__init__(d)
        self.phi = nn.Sequential(nn.Linear(128, 32), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(64, 96), nn.ReLU(), nn.Linear(96, 1))

    def forward(self, H: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.projected(H)
        delta = z[:, 1:] - z[:, :-1]
        trans_mask = mask[:, 1:] & mask[:, :-1]
        content = self.phi(delta)
        weights = trans_mask.float()
        denominator = weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean = (weights.unsqueeze(-1) * content).sum(dim=1) / denominator
        variance = (
            weights.unsqueeze(-1) * (content - mean.unsqueeze(1)).square()
        ).sum(dim=1) / denominator
        std = torch.sqrt(variance + 1e-6)
        local = self.rho(torch.cat([mean, std], dim=-1)).squeeze(-1)
        return self.combine(
            self.endpoint_score(H, mask), local, trans_mask.any(dim=1)
        )


class DeltaGatedLDSVHead(_ProjectedLocalBase):
    method = "delta_gated_ldsv"

    def __init__(self, d: int):
        super().__init__(d)
        self.phi = nn.Sequential(nn.Linear(128, 32), nn.ReLU())
        self.delta_gate = nn.Linear(128, 1)
        self.rho = nn.Sequential(nn.Linear(64, 96), nn.ReLU(), nn.Linear(96, 1))

    def forward(self, H: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.projected(H)
        delta = z[:, 1:] - z[:, :-1]
        trans_mask = mask[:, 1:] & mask[:, :-1]
        content = self.phi(delta)
        gate = torch.sigmoid(self.delta_gate(delta)).squeeze(-1)
        weights = gate * trans_mask.float()
        denominator = weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        mean = (weights.unsqueeze(-1) * content).sum(dim=1) / denominator
        variance = (
            weights.unsqueeze(-1) * (content - mean.unsqueeze(1)).square()
        ).sum(dim=1) / denominator
        std = torch.sqrt(variance + 1e-6)
        local = self.rho(torch.cat([mean, std], dim=-1)).squeeze(-1)
        return self.combine(
            self.endpoint_score(H, mask), local, trans_mask.any(dim=1)
        )


class SWIFTL21Head(VerifierHead):
    method = "swift_l21"

    def __init__(self, d: int):
        super().__init__()
        self.reward_linear = nn.Linear(d, 1)
        self.gate_linear = nn.Linear(d, 1)

    def forward(self, H: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        reward = self.reward_linear(H).squeeze(-1)
        gate = torch.sigmoid(self.gate_linear(H)).squeeze(-1)
        weights = gate * mask.float()
        score = (weights * reward).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-6)
        return {"score": score}


class HSTVFamilyHead(_ProjectedLocalBase):
    def __init__(self, d: int, *, aggregation: str, use_position: bool = True):
        super().__init__(d)
        self.aggregation = aggregation
        self.use_position = use_position
        self.local_scorer = nn.Sequential(
            nn.Linear(160, 64), nn.ReLU(), nn.Linear(64, 1)
        )
        frequencies = (2.0 ** torch.arange(16, dtype=torch.float32)) * math.pi
        self.register_buffer("position_frequencies", frequencies, persistent=False)

    def _position32(self, trans_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        batch, transitions = trans_mask.shape
        index = torch.arange(transitions, device=trans_mask.device, dtype=torch.float32)
        counts = trans_mask.sum(dim=1).to(torch.float32)
        denominator = (counts - 1.0).clamp_min(1.0)
        normalized = index.unsqueeze(0) / denominator.unsqueeze(1)
        normalized = torch.where(
            (counts > 1).unsqueeze(1), normalized, torch.zeros_like(normalized)
        )
        angles = normalized.unsqueeze(-1) * self.position_frequencies.view(1, 1, 16)
        position = torch.stack([torch.sin(angles), torch.cos(angles)], dim=-1).flatten(-2)
        if not self.use_position:
            position = torch.zeros_like(position)
        return position.to(dtype=dtype)

    def _support(self, mask: torch.Tensor, trans_mask: torch.Tensor) -> torch.Tensor:
        support = getattr(mask, "transition_support", None)
        if support is None:
            raise RuntimeError(f"{self.method} requires transition_support attached to mask")
        support = support.bool() & trans_mask
        has_trans = trans_mask.any(dim=1)
        empty_support = ~support.any(dim=1) & has_trans
        support = torch.where(empty_support.unsqueeze(1), trans_mask, support)
        return support

    def forward(self, H: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.projected(H)
        delta = z[:, 1:] - z[:, :-1]
        trans_mask = mask[:, 1:] & mask[:, :-1]
        if delta.shape[1] == 0:
            endpoint = self.endpoint_score(H, mask)
            return self.combine(
                endpoint,
                torch.zeros_like(endpoint),
                torch.zeros_like(endpoint, dtype=torch.bool),
            )
        support = self._support(mask, trans_mask)
        position = self._position32(trans_mask, delta.dtype)
        raw = torch.cat([delta, position], dim=-1)
        support_float = support.float()
        count = support_float.sum(dim=1).clamp_min(1.0)
        if self.aggregation == "pre_pool":
            pooled = (support_float.unsqueeze(-1) * raw).sum(dim=1) / count.unsqueeze(-1)
            local = self.local_scorer(pooled).squeeze(-1)
        else:
            item_score = self.local_scorer(raw).squeeze(-1)
            if self.aggregation == "mean":
                local = (support_float * item_score).sum(dim=1) / count
            elif self.aggregation == "max":
                masked = item_score.masked_fill(~support, torch.finfo(item_score.dtype).min)
                local = masked.max(dim=1).values
            elif self.aggregation == "logmeanexp":
                masked = item_score.masked_fill(~support, torch.finfo(item_score.dtype).min)
                local = torch.logsumexp(masked, dim=1) - torch.log(count)
            else:
                raise RuntimeError(f"unknown HSTV aggregation: {self.aggregation}")
        return self.combine(
            self.endpoint_score(H, mask), local, trans_mask.any(dim=1)
        )


def create_head(method: str, d: int = HIDDEN_SIZE_1P5B) -> VerifierHead:
    if method == "orm":
        return ORMHead(d)
    if method == "delta_mlp":
        return DeltaMLPHead(d)
    if method == "ldsv":
        return LDSVHead(d)
    if method == "delta_gated_ldsv":
        return DeltaGatedLDSVHead(d)
    if method == "sg_ldsv":
        return SGLDSVHead(d)
    if method == "swift_l21":
        return SWIFTL21Head(d)
    if method == "pre_pool_mlp":
        head = HSTVFamilyHead(d, aggregation="pre_pool", use_position=True)
    elif method == "max_pool":
        head = HSTVFamilyHead(d, aggregation="max", use_position=True)
    elif method == "logmeanexp":
        head = HSTVFamilyHead(d, aggregation="logmeanexp", use_position=True)
    elif method == "hstv":
        head = HSTVFamilyHead(d, aggregation="mean", use_position=True)
    elif method == "hstv_no_position":
        head = HSTVFamilyHead(d, aggregation="mean", use_position=False)
    else:
        raise ValueError(f"unknown method: {method}")
    head.method = method
    return head


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def has_trainable_lambda(model: nn.Module) -> bool:
    return hasattr(model, "lambda_local")
