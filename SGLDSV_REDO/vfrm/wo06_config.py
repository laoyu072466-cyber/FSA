from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path("/root/autodl-tmp/SGLDSV_REDO")
RELEASE_ID = "SGLDSV_WO06_7B_FULL_CHAIN_R2_20260815"
BACKBONE = "Qwen2.5-Math-7B"
BACKBONE_KEY = "qwen_math_7b"
CACHE_NAMESPACE = "qwen25math_7b"
HIDDEN_SIZE = 3584
NUM_BLOCKS = 28
SEEDS = (42, 123, 456)
METHODS = (
    "orm",
    "delta_mlp",
    "ldsv",
    "delta_gated_ldsv",
    "sg_ldsv",
    "swift_l21",
)
SEEDLESS_METHODS = ("clue", "lda_pbrs")
PBRS_METHODS = ("lda_pbrs", "pbrs_head")
ALL_EVAL_METHODS = METHODS + ("clue",) + PBRS_METHODS
BASE_METHODS = ALL_EVAL_METHODS
DATASETS = ("gsm8k", "math", "svamp")
EXPECTED_TEST_COUNTS = {"gsm8k": 17925, "math": 4174, "svamp": 13941}
EXPECTED_CANDIDATES = EXPECTED_TEST_COUNTS
EXPECTED_TEST_PROBLEMS = {"gsm8k": 1142, "math": 340, "svamp": 883}
EXPECTED_PROBLEMS = EXPECTED_TEST_PROBLEMS
EXPECTED_TRAIN_PROBLEMS = {"gsm8k": 1701, "math": 1418}
EXPECTED_VAL_PROBLEMS = {"gsm8k": 189, "math": 158}
EXPECTED_SCORE_FILES = 69
EXPECTED_SCORE_ROWS = 828_920
EXPECTED_FUSION_SUMMARY_ROWS = 57
EXPECTED_FROZEN_SUBSETS_SHA256 = "be1240890b16be0be7d7ef64d6bb7036e54d5fa5a22e0e34aaa030daf17a62b8"
EXPECTED_PROTOCOL_SHA256 = "29a1131a746c5f969469021bf970a8dfd02d651bc4435d0e4b4da6d6082c673b"
BESTN_REPEATS = 50
SUBSET_SEED = 2024
BESTN_VALUES = (2, 4, 8)
LENGTH_MATCHED_RATIO = 0.10
FUSION_ALPHA = 0.5
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 2025
METRICS = ("best_at_2", "best_at_4", "best_at_8", "best_at_full")
SCORE_FIELDS = (
    "dataset", "split", "problem_id", "candidate_index", "method", "seed", "score",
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


def layer_cache(dataset: str, split: str = "test") -> Path:
    return PROJECT_ROOT / "caches" / CACHE_NAMESPACE / f"{dataset}_{split}"


def clue_cache(dataset: str, split: str = "test") -> Path:
    return PROJECT_ROOT / "caches" / CACHE_NAMESPACE / "clue" / f"{dataset}_{split}"


def support_cache(dataset: str, split: str = "test") -> Path:
    # 7B formal workflow never calls this; retained only for the shared scorer API.
    return PROJECT_ROOT / "caches" / CACHE_NAMESPACE / "hstv_support_forbidden" / f"{dataset}_{split}"


def canonical(dataset: str, split: str = "test") -> Path:
    return PROJECT_ROOT / "data_canonical" / f"{dataset}_{split}.jsonl"


def canonical_path(dataset: str) -> Path:
    return canonical(dataset, "test")


def run_dir(family: str, method: str, seed: int) -> Path:
    return PROJECT_ROOT / "checkpoints" / CACHE_NAMESPACE / family / method / f"seed_{seed}"


def score_path(dataset: str, method: str, seed: int | None) -> Path:
    seed_text = "seed_null" if seed is None else f"seed_{seed}"
    return PROJECT_ROOT / "scores" / "7b" / dataset / f"{dataset}_test__{method}__{seed_text}.jsonl"


def score_specs(dataset: str, family: str):
    for method in METHODS:
        for seed in SEEDS:
            yield method, seed, run_dir(family, method, seed) / "best.pt"
    yield "clue", None, PROJECT_ROOT / "checkpoints" / f"clue_centroids_7b_{family}.pt"


def evaluation_specs():
    for method in METHODS:
        for seed in SEEDS:
            yield method, seed
    yield "clue", None
    yield "lda_pbrs", None
    for seed in SEEDS:
        yield "pbrs_head", seed


def run_specs():
    yield from evaluation_specs()


def output_methods():
    yield from BASE_METHODS
    for method in BASE_METHODS:
        yield f"{method}+sc"
    yield "sc"
