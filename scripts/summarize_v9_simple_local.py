"""Summarize staged V9 simple/gated local residual experiments (training-only)."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.engine import compute_binary_metrics
from src.utils import PROJECT_ROOT as ROOT, read_json, timestamp, write_json

DATASETS = ("Protein", "Peptide", "Combined")
SUFFIX = "20261201v2"
OUT = ROOT / "artifacts" / f"v9_simple_local_{SUFFIX}"
RUNS = ROOT / "runs"
METRICS = ("accuracy", "sensitivity", "specificity", "mcc", "auc")

BASELINE = {
    "Protein": ("V9_Anchor", RUNS / "v9_nestedcv_V9_Anchor_Protein_20261201_retry1"),
    "Peptide": ("V9_Std", RUNS / "v9_nestedcv_V9_Std_Peptide_20261201"),
    "Combined": ("V9_Anchor", RUNS / "v9_nestedcv_V9_Anchor_Combined_20261201_retry1"),
}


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
    parser.add_argument("--variants", nargs="+", default=["V9_LocalSimple", "V9_GatedLocal"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    rows, fold_frames = [], {}
    for dataset in DATASETS:
        base_name, base_dir = BASELINE[dataset]
        base = require_complete(base_dir)
        fold_frames[(base_name, dataset)] = pd.read_csv(base_dir / "fold_metrics.csv")
        rows.append({"dataset": dataset, "variant": base_name, "role": "baseline_locked",
                     "run_dir": str(base_dir), **{f"oof_{k}": float(base["fixed_threshold_metrics"][k]) for k in METRICS},
                     "trainable_parameters": int(base["trainable_parameters"])})
        for variant in args.variants:
            run = variant_dir(variant, dataset)
            if not (run / "summary.json").is_file():
                print(f"SKIP missing {variant} {dataset}")
                continue
            summary = require_complete(run)
            folds = pd.read_csv(run / "fold_metrics.csv")
            fold_frames[(variant, dataset)] = folds
            rows.append({"dataset": dataset, "variant": variant, "role": "candidate",
                         "run_dir": str(run), **{f"oof_{k}": float(summary["fixed_threshold_metrics"][k]) for k in METRICS},
                         "trainable_parameters": int(summary["trainable_parameters"])})
    summary_frame = pd.DataFrame(rows)
    summary_frame.to_csv(OUT / "variant_summary.csv", index=False, float_format="%.8f")

    paired_rows, detail_rows = [], []
    for dataset in DATASETS:
        base_name, _ = BASELINE[dataset]
        base_folds = fold_frames[(base_name, dataset)].set_index("fold")
        for variant in args.variants:
            if (variant, dataset) not in fold_frames:
                continue
            folds = fold_frames[(variant, dataset)].set_index("fold")
            deltas_auc = [float(folds.loc[f, "auc"] - base_folds.loc[f, "auc"]) for f in range(1, 6)]
            deltas_mcc = [float(folds.loc[f, "mcc"] - base_folds.loc[f, "mcc"]) for f in range(1, 6)]
            paired_rows.append({"dataset": dataset, "variant": variant, "baseline": base_name,
                                "mean_delta_auc": float(np.mean(deltas_auc)),
                                "min_delta_auc": float(np.min(deltas_auc)),
                                "max_delta_auc": float(np.max(deltas_auc)),
                                "auc_positive_folds": int(sum(x > 0 for x in deltas_auc)),
                                "mean_delta_mcc": float(np.mean(deltas_mcc)),
                                "min_delta_mcc": float(np.min(deltas_mcc)),
                                "max_delta_mcc": float(np.max(deltas_mcc)),
                                "mcc_nonnegative_folds": int(sum(x >= 0 for x in deltas_mcc))})
            for fold in range(1, 6):
                detail_rows.append({"dataset": dataset, "variant": variant, "fold": fold,
                                    "delta_auc": deltas_auc[fold - 1], "delta_mcc": deltas_mcc[fold - 1],
                                    "variant_auc": float(folds.loc[fold, "auc"]),
                                    "baseline_auc": float(base_folds.loc[fold, "auc"]),
                                    "variant_mcc": float(folds.loc[fold, "mcc"]),
                                    "baseline_mcc": float(base_folds.loc[fold, "mcc"])})
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(OUT / "paired_vs_baseline.csv", index=False, float_format="%.8f")
    pd.DataFrame(detail_rows).to_csv(OUT / "paired_vs_baseline_folds.csv", index=False, float_format="%.8f")

    # Predeclared adoption rule: require a nonnegative paired mean AUC, a paired mean MCC
    # no worse than -0.002, and at least one metric improving by a meaningful margin.
    adoption = {}
    for dataset in DATASETS:
        best = BASELINE[dataset][0]
        best_key = None
        for variant in args.variants:
            subset = paired[(paired.dataset == dataset) & (paired.variant == variant)]
            if subset.empty:
                continue
            stats = subset.iloc[0]
            adopt = (stats.mean_delta_auc >= 0 and stats.mean_delta_mcc >= -0.002 and
                     (stats.mean_delta_auc >= 0.003 or stats.mean_delta_mcc >= 0.010))
            adoption[(variant, dataset)] = bool(adopt)
            if adopt:
                best = variant
                best_key = stats
        adoption[(dataset, "selected")] = best
    selection_rows = []
    for dataset in DATASETS:
        runs_map = {BASELINE[dataset][0]: str(BASELINE[dataset][1])}
        for variant in args.variants:
            if (variant, dataset) in fold_frames:
                runs_map[variant] = str(variant_dir(variant, dataset))
        selected = adoption[(dataset, "selected")]
        selection_rows.append({"dataset": dataset, "selected": selected, "runs": runs_map})
        write_json(OUT / f"selection_{dataset}.json",
                   {"selected": selected, "reason": "staged_simple_local_residual_cv",
                    "adoption_rule": "mean_delta_auc>=0 and mean_delta_mcc>=-0.002 and (mean_delta_auc>=0.003 or mean_delta_mcc>=0.010)",
                    "created": timestamp(), "independent_test_loaded": False, "runs": runs_map})
    write_json(OUT / "staged_results.json",
               {"created": timestamp(), "independent_test_loaded": False,
                "summary": summary_frame.to_dict(orient="records"),
                "paired": paired.to_dict(orient="records"),
                "adoption": {f"{k[0]}_{k[1]}": v for k, v in adoption.items()},
                "selections": selection_rows})
    print(summary_frame.to_string(index=False))
    print()
    print(paired.to_string(index=False))
    print()
    for row in selection_rows:
        print("SELECTED", row["dataset"], row["selected"])


if __name__ == "__main__":
    main()
