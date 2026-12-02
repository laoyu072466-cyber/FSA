from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence


def build_verifier_text(problem: object, solution_text: object) -> tuple[str, int]:
    problem_s = "" if problem is None else str(problem)
    solution_s = "" if solution_text is None else str(solution_text)
    prefix = f"Problem:\n{problem_s}\n\nSolution:\n"
    return prefix + solution_s, len(prefix)


def response_mask_from_offsets(
    offsets: Iterable[tuple[int, int] | list[int]], response_char_start: int
) -> list[bool]:
    mask: list[bool] = []
    for pair in offsets:
        if len(pair) != 2:
            raise ValueError(f"非法 offset: {pair!r}")
        start, end = int(pair[0]), int(pair[1])
        mask.append(end > start and start >= response_char_start)
    return mask


def count_boundary_crossers(
    offsets: Iterable[tuple[int, int] | list[int]], response_char_start: int
) -> int:
    return sum(1 for pair in offsets if int(pair[0]) < response_char_start < int(pair[1]))


@dataclass
class TokenizedVerifierBatch:
    input_ids: Any
    attention_mask: Any
    response_mask: Any
    full_lengths: list[int]
    response_lengths: list[int]
    boundary_crossers: int
    texts: list[str]
    response_char_starts: list[int]

    def to(self, device: Any) -> "TokenizedVerifierBatch":
        return TokenizedVerifierBatch(
            input_ids=self.input_ids.to(device),
            attention_mask=self.attention_mask.to(device),
            response_mask=self.response_mask.to(device),
            full_lengths=self.full_lengths,
            response_lengths=self.response_lengths,
            boundary_crossers=self.boundary_crossers,
            texts=self.texts,
            response_char_starts=self.response_char_starts,
        )


def tokenize_verifier_batch(
    tokenizer: Any,
    problems: Sequence[object],
    solutions: Sequence[object],
    *,
    model_context: int,
) -> TokenizedVerifierBatch:
    import torch

    if len(problems) != len(solutions) or not problems:
        raise ValueError("problems/solutions 必须是等长非空序列")
    if not bool(getattr(tokenizer, "is_fast", False)):
        raise RuntimeError("V2 字符 offset response mask 要求 fast tokenizer")
    built = [build_verifier_text(p, s) for p, s in zip(problems, solutions)]
    texts = [item[0] for item in built]
    starts = [item[1] for item in built]
    encoded = tokenizer(
        texts,
        add_special_tokens=True,
        return_offsets_mapping=True,
        truncation=False,
        padding=True,
        return_tensors="pt",
    )
    offsets = encoded.pop("offset_mapping")
    if not isinstance(offsets, torch.Tensor) or offsets.ndim != 3 or offsets.shape[-1] != 2:
        offsets = torch.as_tensor(offsets, dtype=torch.long)
    attention = encoded["attention_mask"].bool()
    starts_t = torch.tensor(starts, dtype=offsets.dtype).view(-1, 1)
    response = (
        (offsets[..., 1] > offsets[..., 0])
        & (offsets[..., 0] >= starts_t)
        & attention
    )
    crossers = (
        (offsets[..., 0] < starts_t)
        & (starts_t < offsets[..., 1])
        & attention
    )
    full_lengths = attention.sum(dim=1).tolist()
    response_lengths = response.sum(dim=1).tolist()
    if any(int(length) > int(model_context) for length in full_lengths):
        raise RuntimeError(
            f"发现 full token length > context={model_context}；禁止截断"
        )
    if any(int(length) <= 0 for length in response_lengths):
        bad = [index for index, length in enumerate(response_lengths) if int(length) <= 0]
        raise RuntimeError(f"发现 empty response mask，batch rows={bad}")
    return TokenizedVerifierBatch(
        input_ids=encoded["input_ids"],
        attention_mask=encoded["attention_mask"],
        response_mask=response,
        full_lengths=[int(value) for value in full_lengths],
        response_lengths=[int(value) for value in response_lengths],
        boundary_crossers=int(crossers.sum().item()),
        texts=texts,
        response_char_starts=starts,
    )
