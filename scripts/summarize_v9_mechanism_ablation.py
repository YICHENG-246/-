"""Summarize V9 mechanism ablations (w/o mask, w/o fold scaler) against V9_Anchor.

Training-only: pairs each variant with the V9_Anchor nested-CV run of the same
dataset on identical outer folds and reports per-fold and mean deltas.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import PROJECT_ROOT as ROOT, read_json, timestamp, write_json

DATASETS = ("Protein", "Peptide", "Combined")
SUFFIX = "20261201v2"
OUT = ROOT / "artifacts" / "v9_mechanism_ablation_20261201"
RUNS = ROOT / "runs"
METRICS = ("accuracy", "sensitivity", "specificity", "mcc", "auc")

BASELINE = {dataset: RUNS / f"v9_nestedcv_V9_Anchor_{dataset}_20261201_retry1"
            for dataset in DATASETS}


def variant_dir(variant, dataset):
    return RUNS / f"v9_nestedcv_{variant}_{dataset}_{SUFFIX}"


def require_complete(run):
    summary = run / "summary.json"
    if not summary.is_file():
        raise FileNotFoundError(f"Missing summary for {run}")
    data = read_json(summary)
    if data.get("folds") != [1, 2, 3, 4, 5]:
        raise ValueError(f"Incomplete run {run}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", default=["V9_NoMask", "V9_NoScaler"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    rows, fold_frames = [], {}
    for dataset in DATASETS:
        base_dir = BASELINE[dataset]
        base = require_complete(base_dir)
        fold_frames[("V9_Anchor", dataset)] = pd.read_csv(base_dir / "fold_metrics.csv")
        rows.append({"dataset": dataset, "variant": "V9_Anchor", "role": "baseline",
                     "run_dir": str(base_dir),
                     **{f"oof_{k}": float(base["fixed_threshold_metrics"][k]) for k in METRICS},
                     "trainable_parameters": int(base["trainable_parameters"])})
        for variant in args.variants:
            run = variant_dir(variant, dataset)
            if not (run / "summary.json").is_file():
                print(f"SKIP missing {variant} {dataset}")
                continue
            summary = require_complete(run)
            fold_frames[(variant, dataset)] = pd.read_csv(run / "fold_metrics.csv")
            rows.append({"dataset": dataset, "variant": variant, "role": "mechanism_ablation",
                         "run_dir": str(run),
                         **{f"oof_{k}": float(summary["fixed_threshold_metrics"][k]) for k in METRICS},
                         "trainable_parameters": int(summary["trainable_parameters"])})

    summary_frame = pd.DataFrame(rows)
    summary_frame.to_csv(OUT / "mechanism_ablation_summary.csv", index=False, float_format="%.8f")

    paired_rows, detail_rows = [], []
    for dataset in DATASETS:
        base_folds = fold_frames[("V9_Anchor", dataset)].set_index("fold")
        for variant in args.variants:
            if (variant, dataset) not in fold_frames:
                continue
            folds = fold_frames[(variant, dataset)].set_index("fold")
            for metric in ("auc", "mcc"):
                deltas = [float(folds.loc[f, metric] - base_folds.loc[f, metric]) for f in range(1, 6)]
                paired_rows.append({"dataset": dataset, "variant": variant, "metric": metric,
                                    "mean_delta": float(np.mean(deltas)),
                                    "min_delta": float(np.min(deltas)),
                                    "max_delta": float(np.max(deltas)),
                                    "negative_folds": int(sum(x < 0 for x in deltas)),
                                    "positive_folds": int(sum(x > 0 for x in deltas))})
            for fold in range(1, 6):
                detail_rows.append({"dataset": dataset, "variant": variant, "fold": fold,
                                    "delta_auc": float(folds.loc[fold, "auc"] - base_folds.loc[fold, "auc"]),
                                    "delta_mcc": float(folds.loc[fold, "mcc"] - base_folds.loc[fold, "mcc"]),
                                    "variant_auc": float(folds.loc[fold, "auc"]),
                                    "baseline_auc": float(base_folds.loc[fold, "auc"]),
                                    "variant_mcc": float(folds.loc[fold, "mcc"]),
                                    "baseline_mcc": float(base_folds.loc[fold, "mcc"])})

    paired = pd.DataFrame(paired_rows)
    paired.to_csv(OUT / "mechanism_ablation_paired.csv", index=False, float_format="%.8f")
    pd.DataFrame(detail_rows).to_csv(OUT / "mechanism_ablation_paired_folds.csv",
                                     index=False, float_format="%.8f")
    write_json(OUT / "mechanism_ablation_results.json",
               {"created": timestamp(), "independent_test_loaded": False,
                "baseline": "V9_Anchor same-fold nested CV",
                "summary": summary_frame.to_dict(orient="records"),
                "paired": paired.to_dict(orient="records")})
    print(summary_frame.to_string(index=False))
    print()
    print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
