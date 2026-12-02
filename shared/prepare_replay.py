"""Copy the published sources to the directory names used by the frozen experiments."""
import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = Path("SGLDSV_REDO_R1/experiments")
# Public source directories and their original experiment paths.
ARCHIVE_PATHS = {
    "fsa/gsm8k_svamp": EXPERIMENTS / "P4-FSA-01",
    "fsa/math": EXPERIMENTS / "P4-FSA-02",
    "experiments/objective_ablation": EXPERIMENTS / "P4-ABL-01",
    "experiments/readout_capacity": EXPERIMENTS / "P4-CAP-01",
    "experiments/score_bridge": EXPERIMENTS / "P4-BRIDGE-01",
    "experiments/external_baselines": EXPERIMENTS / "P4-EXT-01",
    "experiments/score_fusion": EXPERIMENTS / "P4-EXT-02",
    "experiments/scale_1p5b": EXPERIMENTS / "P4-SCALE-01",
    "baselines/swift_l28": EXPERIMENTS / "TAI-SWIFT-L28-FULL-01",
    "shared/upstream/frozen_correction": EXPERIMENTS / "AIJ-Task08-Frozen-Correction-Pilot",
    "shared/upstream/single_topk": EXPERIMENTS / "AIJ-Task18-Single-TopK-Pilot",
    "shared/upstream/pooling_benchmark": EXPERIMENTS / "AIJ-Task22-Pooling-Benchmark",
    "shared/upstream/independent_pooling": EXPERIMENTS / "AIJ-Task24-Independent-Pooling-Pilot",
    "shared/upstream/independent_pooling_three_seed": EXPERIMENTS / "AIJ-Task25-Independent-Pooling-Three-Seed",
    "shared/upstream/independent_pooling_1p5b": EXPERIMENTS / "AIJ-Task27-1p5B-Independent-Pooling",
    "shared/upstream/four_baseline_comparison": EXPERIMENTS / "AIJ-Task52-Combined-Four-Baselines",
    "shared/upstream/four_backbone_comparison": EXPERIMENTS / "AIJ-Task55-Four-Backbone-Baselines",
    "shared/upstream/frozen_ood_evaluation": EXPERIMENTS / "AIJ-Task57-Frozen-Test-OOD",
    "shared/upstream/fdr_readout": EXPERIMENTS / "P4-FDR-01",
    "shared/upstream/question_bootstrap": EXPERIMENTS / "P4-MECH-01",
    "shared/upstream/frozen_readout_features": EXPERIMENTS / "P4-MECH-08",
    "shared/upstream/two_point_features": EXPERIMENTS / "P4-MECH-08-C",
    "shared/upstream/fixed_margin_diagnostics": EXPERIMENTS / "P4-MECH-08-R",
    "shared/upstream/candidate_groups": EXPERIMENTS / "P4-SCCR-01",
    "shared/upstream/evidence_closure": EXPERIMENTS / "TPAMI3-C1-EVIDENCE-CLOSURE-01",
    "shared/upstream/cross_backbone_restore": EXPERIMENTS / "TPAMI3-CROSSBACKBONE-RESTORE-C1-18H-01",
    "shared/upstream/small_scale_reward_models": EXPERIMENTS / "TPAMI3-SMALL-SCALE-AND-RM-01",
    "shared/upstream/sparse_to_full": EXPERIMENTS / "TPAMI3-SPARSE-TO-FULL-24H-01",
    "shared/upstream/lme_frozen_evaluation": EXPERIMENTS / "VC-LME-FROZEN-EVAL-01",
    "shared/upstream/lme_pilot": EXPERIMENTS / "VC-LME-PILOT-01",
    "shared/r1code": Path("SGLDSV_REDO_R1/r1code"),
    "shared/vfrm": Path("SGLDSV_REDO/vfrm"),
    "baselines/sg_ldsv": Path("SG_LDSV_GITHUB_CLEAN/sg_ldsv"),
    "baselines/sg_ldsv/LICENSE": Path("SG_LDSV_GITHUB_CLEAN/LICENSE"),
}


def archive_path(public_path):
    for prefix in (public_path, *public_path.parents):
        archived = ARCHIVE_PATHS.get(prefix.as_posix())
        if archived is not None:
            return archived / public_path.relative_to(prefix)
    return None


def prepare(destination):
    destination = destination.absolute()
    if os.path.lexists(destination):
        raise FileExistsError(f"Choose a new destination: {destination}")

    listed = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z"])
    sources = [Path(os.fsdecode(name)) for name in listed.split(b"\0") if name]
    if Path("fsa/math/criteria.py") not in sources:
        raise RuntimeError("Run this command from a Git checkout of the FSA repository.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        tree = Path(temporary) / "source"
        for source in sources:
            relative = archive_path(source)
            if relative is None:
                continue
            target = tree / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / source, target)
            count += 1
        tree.rename(destination)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="new directory for the replay sources")
    args = parser.parse_args()
    files = prepare(args.destination)
    print(f"Prepared {files} source files in {args.destination.absolute()}")
