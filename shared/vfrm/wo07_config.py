from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path("/root/autodl-tmp/SGLDSV_REDO")
RELEASE_ID = "SGLDSV_WO07_EXTERNAL_BASELINES_R1_20260816"
PROTOCOL_SHA256 = "29a1131a746c5f969469021bf970a8dfd02d651bc4435d0e4b4da6d6082c673b"
FROZEN_SUBSETS_SHA256 = "be1240890b16be0be7d7ef64d6bb7036e54d5fa5a22e0e34aaa030daf17a62b8"
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 2025
SUBSET_REPEATS = 50
BEST_NS = (2, 4, 8)
INTERNAL_SEEDS = (42, 123, 456)
EXPECTED = {"gsm8k": 17925, "math": 4174, "svamp": 13941}
EXPECTED_PROBLEMS = {"gsm8k": 1142, "math": 340, "svamp": 883}
EXPECTED_SCORE_FILES = 12
EXPECTED_SCORE_ROWS = 144_160
SCORE_FIELDS = ("dataset", "split", "problem_id", "candidate_index", "method", "seed", "score")


@dataclass(frozen=True)
class ExternalModel:
    path_key: str
    tag: str
    interface: str
    min_weight_bytes: int
    expected_basename: str
    matched_scale: str
    card_url: str


MODELS = (
    ExternalModel(
        "external_orm_7b", "eurus_rm_7b", "eurus_scalar", 5_000_000_000,
        "Eurus-RM-7b", "7b", "https://huggingface.co/openbmb/Eurus-RM-7b",
    ),
    ExternalModel(
        "external_orm_small", "internlm2_1_8b_reward", "internlm_get_score", 1_000_000_000,
        "internlm2-1_8b-reward", "1p5b", "https://huggingface.co/internlm/internlm2-1_8b-reward",
    ),
    ExternalModel(
        "prm_small", "reasonflux_prm_1p5b", "reasonflux_scalar", 1_000_000_000,
        "ReasonFlux-PRM-1.5B", "1p5b", "https://huggingface.co/Gen-Verse/ReasonFlux-PRM-1.5B",
    ),
    ExternalModel(
        "prm_7b", "reasonflux_prm_7b", "reasonflux_steps_mean", 5_000_000_000,
        "ReasonFlux-PRM-7B", "7b", "https://huggingface.co/Gen-Verse/ReasonFlux-PRM-7B",
    ),
)


def canonical(dataset: str) -> Path:
    return PROJECT_ROOT / "data_canonical" / f"{dataset}_test.jsonl"


def output_score(model_tag: str, dataset: str) -> Path:
    return PROJECT_ROOT / "scores_jsonl_external" / model_tag / f"{dataset}_test__{model_tag}__seed_null.jsonl"


def report_root() -> Path:
    return PROJECT_ROOT / "reports" / "external_baselines_07"


def existing_score(scale: str, dataset: str, method: str, seed: int) -> Path:
    return PROJECT_ROOT / "scores" / scale / dataset / f"{dataset}_test__{method}__seed_{seed}.jsonl"


def qwen_cache(dataset: str) -> Path:
    return PROJECT_ROOT / "caches" / "qwen25math_1p5b" / f"{dataset}_test"
