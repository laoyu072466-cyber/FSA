from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable


UNPARSED_PREFIX = "__UNPARSED__"
PARSED_PREFIX = "__ANSWER__"


def answer_group_key(record: dict[str, Any]) -> str:
    answer_key = record.get("answer_key")
    if answer_key is not None and str(answer_key).strip():
        return f"{PARSED_PREFIX}:{answer_key}"
    return (
        f"{UNPARSED_PREFIX}:{record['problem_id']}:{record['candidate_index']}"
    )


def audit_conflicting_answer_groups(
    records: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    groups: dict[tuple[str, str], set[int]] = defaultdict(set)
    unparsed_group_count = 0
    for record in records:
        group = answer_group_key(record)
        if group.startswith(f"{UNPARSED_PREFIX}:"):
            unparsed_group_count += 1
        groups[(str(record["problem_id"]), group)].add(int(record["label"]))
    conflicting = [key for key, labels in groups.items() if labels == {0, 1}]
    return {
        "answer_group_count": len(groups),
        "conflicting_answer_group_count": len(conflicting),
        "conflicting_answer_group_rate": len(conflicting) / len(groups) if groups else None,
        "unparsed_unique_group_count": unparsed_group_count,
        "unparsed_group_policy": "__UNPARSED__:{problem_id}:{candidate_index}",
        "parsed_group_policy": "__ANSWER__:{answer_key}",
        "conflicting_group_examples": [
            {"problem_id": problem_id, "answer_group": answer_group}
            for problem_id, answer_group in conflicting[:20]
        ],
    }
