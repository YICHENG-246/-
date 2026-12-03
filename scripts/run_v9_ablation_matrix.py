"""Train-only V9 ablation runs using the locked nested-CV protocol.

This script fills the two gaps in the archived V9 ablation matrix:
  1. V9_Local / V9_LocalFiLM on Protein, Peptide and Combined;
  2. a complete matched one-hidden-layer Anchor head matrix on Combined
     (the archived run stopped after two folds, so all five are regenerated).

Every outer fold is written to its own run directory so a failed fold can be
retried without touching completed folds. The independent test split is never
loaded here. Existing experiment directories are never overwritten.
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import PROJECT_ROOT as ROOT, timestamp, write_json
from src.v9_engine import run_v9_experiment
from src.v9_protocol import load_v9_config

DATASETS = ("Protein", "Peptide", "Combined")
LOCAL_VARIANTS = ("V9_Local", "V9_LocalFiLM")
DEVICE = "cuda"


def planned_runs():
    runs = []
    for dataset in DATASETS:
        for variant in LOCAL_VARIANTS:
            for fold in range(1, 6):
                slug = "local" if variant == "V9_Local" else "localfilm"
                name = f"v9_ablation_{slug}_{dataset}_20261201_fold{fold}"
                runs.append({"dataset": dataset, "variant": variant, "fold": fold,
                             "run_dir": name, "kind": "local_branch"})
    for fold in (1, 2, 3, 4, 5):
        runs.append({"dataset": "Combined", "variant": "Anchor_1Hidden_matched_to_Std_head",
                     "fold": fold,
                     "run_dir": f"v9_ablation_anchor1h_Combined_20261201_fold{fold}",
                     "kind": "head_matched"})
    return runs


def config_for(spec):
    if spec["kind"] == "local_branch":
        cfg = load_v9_config(spec["variant"])
        cfg["ablation_id"] = f"full_nestedcv_{spec['variant']}"
        cfg["research_note"] = (
            "Training-only controlled ablation under the V9 nested-CV protocol. "
            "The Anchor mean path is unchanged; the gated local residual and its "
            "global-statistic FiLM conditioning are the only structural changes."
        )
    else:
        cfg = load_v9_config("V9_Anchor")
        cfg["ablation_id"] = "Anchor_1Hidden_matched_to_Std_head"
        cfg["model_params"].update(anchor_hidden_dims=[128], dropout=.4)
        cfg["training"]["anchor_weight_decay"] = .001
        cfg["research_note"] = (
            "Controlled head ablation: 640-d mean input with the same 128-hidden-unit, "
            "dropout=.4, weight_decay=.001 classifier as V9_Std. Complete folds 4-5."
        )
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print the run plan only")
    parser.add_argument("--only", choices=["local", "head"], help="Run only one part of the matrix")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--variants", nargs="+", choices=LOCAL_VARIANTS, default=list(LOCAL_VARIANTS))
    args = parser.parse_args()

    runs = planned_runs()
    if args.only == "local":
        runs = [r for r in runs if r["kind"] == "local_branch"]
    if args.only == "head":
        runs = [r for r in runs if r["kind"] == "head_matched"]
    runs = [r for r in runs if r["dataset"] in args.datasets and
            (r["kind"] != "local_branch" or r["variant"] in args.variants)]

    tag = "_".join(args.datasets)
    manifest = ROOT / "artifacts" / f"v9_ablation_run_manifest_{tag}.json"
    write_json(manifest, {"created": timestamp(), "independent_test_loaded": False,
                          "protocol": "nested 5-fold outer CV, 5 inner members per outer fold, seed 42",
                          "runs": runs})
    if args.dry_run:
        for spec in runs:
            print(spec["variant"], spec["dataset"], spec["fold"], spec["run_dir"])
        return

    for index, spec in enumerate(runs, 1):
        run_dir = ROOT / "runs" / spec["run_dir"]
        if run_dir.exists() and not (run_dir / "summary.json").is_file():
            print(f"{timestamp()} REMOVE incomplete {spec['run_dir']}", flush=True)
            shutil.rmtree(run_dir)
        if run_dir.exists() and any(run_dir.iterdir()):
            print(f"{timestamp()} SKIP complete {spec['run_dir']}", flush=True)
            continue
        started = time.monotonic()
        print(f"{timestamp()} START {index}/{len(runs)} {spec['variant']} {spec['dataset']} fold={spec['fold']}", flush=True)
        run_v9_experiment(spec["dataset"], config_for(spec), run_dir, DEVICE,
                          folds_to_run=(spec["fold"],))
        print(f"{timestamp()} DONE {spec['run_dir']} seconds={time.monotonic() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
