from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path("/root/autodl-tmp/SGLDSV_REDO")
RELEASE_ID = "SGLDSV_WO04A_PBRS_INSERT_R1_20260815"
BACKBONE = "Qwen2.5-Math-1.5B"
SEEDS = (42, 123, 456)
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
SEEDLESS_METHODS = ("clue", "lda_pbrs")
PBRS_METHODS = ("lda_pbrs", "pbrs_head")
ALL_EVAL_METHODS = METHODS + ("clue",) + PBRS_METHODS
EXPECTED_TEST_COUNTS = {"gsm8k": 17925, "math": 4174, "svamp": 13941}
EXPECTED_TEST_PROBLEMS = {"gsm8k": 1142, "math": 340, "svamp": 883}
EXPECTED_TRAIN_PROBLEMS = {"gsm8k": 1701, "math": 1418}
EXPECTED_VAL_PROBLEMS = {"gsm8k": 189, "math": 158}
EXPECTED_NEW_SCORE_FILES = 12
EXPECTED_NEW_SCORE_ROWS = 144160
EXPECTED_OLD_SCORE_FILES = 102
EXPECTED_OLD_SCORE_ROWS = 1225360
EXPECTED_FROZEN_SUBSETS_SHA256 = "be1240890b16be0be7d7ef64d6bb7036e54d5fa5a22e0e34aaa030daf17a62b8"
EXPECTED_PROTOCOL_SHA256 = "29a1131a746c5f969469021bf970a8dfd02d651bc4435d0e4b4da6d6082c673b"
BESTN_REPEATS = 50
SUBSET_SEED = 2024
BESTN_VALUES = (2, 4, 8)
LENGTH_MATCHED_RATIO = 0.10
SCORE_FIELDS = (
    "dataset",
    "split",
    "problem_id",
    "candidate_index",
    "method",
    "seed",
    "score",
)


@dataclass(frozen=True)
class EvalRoute:
    dataset: str
    family: str
    zero_shot: bool


ROUTES = (
    EvalRoute("gsm8k", "gsm8k", False),
    EvalRoute("svamp", "gsm8k", True),
    EvalRoute("math", "math", False),
)


def layer_cache(dataset: str) -> Path:
    return PROJECT_ROOT / "caches" / "qwen25math_1p5b" / f"{dataset}_test"


def clue_cache(dataset: str) -> Path:
    return PROJECT_ROOT / "caches" / "qwen25math_1p5b" / "clue" / f"{dataset}_test"


def support_cache(dataset: str) -> Path:
    return PROJECT_ROOT / "caches" / "qwen25math_1p5b" / "hstv_support" / f"{dataset}_test"


def canonical(dataset: str) -> Path:
    return PROJECT_ROOT / "data_canonical" / f"{dataset}_test.jsonl"


def run_dir(family: str, method: str, seed: int) -> Path:
    return PROJECT_ROOT / "checkpoints" / "qwen25math_1p5b" / family / method / f"seed_{seed}"


def score_path(dataset: str, method: str, seed: int | None) -> Path:
    seed_text = "seed_null" if seed is None else f"seed_{seed}"
    return PROJECT_ROOT / "scores" / "1p5b" / dataset / f"{dataset}_test__{method}__{seed_text}.jsonl"


def score_specs(dataset: str, family: str):
    for method in METHODS:
        for seed in SEEDS:
            yield method, seed, run_dir(family, method, seed) / "best.pt"
    yield "clue", None, PROJECT_ROOT / "checkpoints" / f"clue_centroids_1p5b_{family}.pt"


def evaluation_specs():
    for method in METHODS:
        for seed in SEEDS:
            yield method, seed
    yield "clue", None
    yield "lda_pbrs", None
    for seed in SEEDS:
        yield "pbrs_head", seed
