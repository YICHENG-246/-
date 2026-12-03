"""Summarize the training-only V9 ablation matrix.

Inputs are archived/ newly trained nested-CV runs. The independent test split is
never read. Outputs are written to artifacts/v9_ablation_20261201/.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.engine import compute_binary_metrics
from src.models import count_parameters
from src.utils import PROJECT_ROOT as ROOT, timestamp, write_json
from src.v9_protocol import build_v9_model, load_v9_config

DATASETS = ("Protein", "Peptide", "Combined")
METRICS = ("accuracy", "sensitivity", "specificity", "mcc", "auc")
N_TRAIN = {"Protein": 1240, "Peptide": 1403, "Combined": 2643}
FINAL = {"Protein": "V9_Anchor", "Peptide": "V9_Std", "Combined": "V9_Anchor"}

OUT = ROOT / "artifacts" / "v9_ablation_20261201"
RUNS = ROOT / "runs"


def run_dirs(*names):
    return [RUNS / name for name in names]


def full_dirs():
    return {
        "V9_Anchor": {d: run_dirs(f"v9_nestedcv_V9_Anchor_{d}_20261201_retry1") for d in DATASETS},
        "V9_AnchorLen": {d: run_dirs(f"v9_nestedcv_V9_AnchorLen_{d}_20261201_retry1") for d in DATASETS},
        "V9_Std": {d: run_dirs(f"v9_nestedcv_V9_Std_{d}_20261201") for d in DATASETS},
    }


def head_dirs():
    return {
        "Protein": run_dirs("v9_ablation_anchor1h_Protein_20261201"),
        "Peptide": run_dirs("v9_ablation_anchor1h_Peptide_20261201"),
        "Combined": [RUNS / f"v9_ablation_anchor1h_Combined_20261201_fold{f}" for f in range(1, 6)],
    }


def local_dirs():
    result = {}
    for variant, slug in (("V9_Local", "local"), ("V9_LocalFiLM", "localfilm")):
        result[variant] = {d: [RUNS / f"v9_ablation_{slug}_{d}_20261201_fold{f}" for f in range(1, 6)]
                           for d in DATASETS}
    return result


def read_fold_metrics(dirs):
    frames = []
    for path in dirs:
        csv = path / "fold_metrics.csv"
        if csv.is_file():
            frames.append(pd.read_csv(csv))
    if not frames:
        raise FileNotFoundError(f"No fold_metrics.csv in {dirs}")
    frame = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["fold"]).sort_values("fold")
    return frame


def read_predictions(dirs):
    frames = []
    for path in dirs:
        for name in ("oof_predictions.csv", "validation_predictions.csv"):
            csv = path / name
            if csv.is_file():
                frames.append(pd.read_csv(csv))
    if not frames:
        raise FileNotFoundError(f"No prediction rows in {dirs}")
    frame = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["row_index"]).sort_values("row_index")
    return frame


def metrics_from(frame, probability="probability", threshold=.5):
    scores = compute_binary_metrics(frame.label.to_numpy(), frame[probability].to_numpy(), threshold)
    return {key: float(scores[key]) for key in METRICS}


def param_count(variant):
    if variant == "Anchor_1Hidden":
        cfg = load_v9_config("V9_Anchor")
        cfg["model_params"].update(anchor_hidden_dims=[128], dropout=.4)
        return int(count_parameters(build_v9_model(cfg))[1])
    return int(count_parameters(build_v9_model(load_v9_config(variant)))[1])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    full, head, local = full_dirs(), head_dirs(), local_dirs()
    all_runs = {}
    for variant, datasets in full.items():
        for dataset, dirs in datasets.items():
            all_runs[(variant, dataset)] = {"dirs": dirs, "kind": "archived_nested_cv"}
    for dataset, dirs in head.items():
        all_runs[("Anchor_1Hidden", dataset)] = {"dirs": dirs, "kind": "matched_head_ablation"}
    for variant, datasets in local.items():
        for dataset, dirs in datasets.items():
            all_runs[(variant, dataset)] = {"dirs": dirs, "kind": "local_branch_ablation"}

    rows = []
    fold_frames = {}
    for (variant, dataset), info in all_runs.items():
        folds = read_fold_metrics(info["dirs"])
        predictions = read_predictions(info["dirs"])
        if len(predictions) != N_TRAIN[dataset]:
            raise ValueError(f"Incomplete outer predictions for {variant}/{dataset}: "
                             f"{len(predictions)} != {N_TRAIN[dataset]}")
        fold_frames[(variant, dataset)] = folds
        scores = metrics_from(predictions)
        rows.append({"dataset": dataset, "variant": variant,
                     "final_selection": variant == FINAL[dataset],
                     "kind": info["kind"], "outer_folds": len(folds),
                     "n_predictions": len(predictions),
                     "trainable_parameters": param_count(variant),
                     **{f"oof_{k}": v for k, v in scores.items()},
                     "fold_mean_auc": float(folds.auc.mean()),
                     "fold_sd_auc": float(folds.auc.std(ddof=1)) if len(folds) > 1 else np.nan,
                     "fold_mean_mcc": float(folds.mcc.mean()),
                     "source_dirs": ";".join(p.relative_to(ROOT).as_posix() for p in info["dirs"])})
    summary = pd.DataFrame(rows).sort_values(["dataset", "variant"]).reset_index(drop=True)
    summary.to_csv(OUT / "ablation_summary.csv", index=False, float_format="%.8f")

    comparisons = [
        ("feature_std_matched_head", "V9_Std", "Anchor_1Hidden"),
        ("head_depth_on_anchor", "Anchor_1Hidden", "V9_Anchor"),
        ("length_feature", "V9_AnchorLen", "V9_Anchor"),
        ("local_residual", "V9_Local", "V9_Anchor"),
        ("film_conditioning", "V9_LocalFiLM", "V9_Local"),
    ]
    paired_rows, detail_rows = [], []
    for name, variant, reference in comparisons:
        for dataset in DATASETS:
            variant_folds = fold_frames[(variant, dataset)].set_index("fold")
            reference_folds = fold_frames[(reference, dataset)].set_index("fold")
            shared = sorted(set(variant_folds.index) & set(reference_folds.index))
            deltas_auc = [float(variant_folds.loc[f, "auc"] - reference_folds.loc[f, "auc"]) for f in shared]
            deltas_mcc = [float(variant_folds.loc[f, "mcc"] - reference_folds.loc[f, "mcc"]) for f in shared]
            paired_rows.append({"comparison": name, "dataset": dataset,
                                "variant": variant, "reference": reference,
                                "n_paired_folds": len(shared),
                                "mean_delta_auc": float(np.mean(deltas_auc)),
                                "min_delta_auc": float(np.min(deltas_auc)),
                                "max_delta_auc": float(np.max(deltas_auc)),
                                "mean_delta_mcc": float(np.mean(deltas_mcc)),
                                "min_delta_mcc": float(np.min(deltas_mcc)),
                                "max_delta_mcc": float(np.max(deltas_mcc)),
                                "auc_positive_folds": int(sum(x > 0 for x in deltas_auc))})
            for fold in shared:
                detail_rows.append({"comparison": name, "dataset": dataset, "fold": int(fold),
                                    "variant_auc": float(variant_folds.loc[fold, "auc"]),
                                    "reference_auc": float(reference_folds.loc[fold, "auc"]),
                                    "delta_auc": float(variant_folds.loc[fold, "auc"] - reference_folds.loc[fold, "auc"]),
                                    "variant_mcc": float(variant_folds.loc[fold, "mcc"]),
                                    "reference_mcc": float(reference_folds.loc[fold, "mcc"]),
                                    "delta_mcc": float(variant_folds.loc[fold, "mcc"] - reference_folds.loc[fold, "mcc"])})
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(OUT / "paired_ablation.csv", index=False, float_format="%.8f")
    pd.DataFrame(detail_rows).to_csv(OUT / "paired_ablation_folds.csv", index=False, float_format="%.8f")

    calibration_rows = []
    for dataset, variant in FINAL.items():
        predictions = read_predictions(all_runs[(variant, dataset)]["dirs"])
        candidates = {
            "mean_logit_then_sigmoid": expit(predictions.logit.to_numpy()),
            "member_probability_mean": predictions.raw_probability.to_numpy(),
            "temperature_calibrated_mean": predictions.probability.to_numpy(),
        }
        for label, probability in candidates.items():
            scores = compute_binary_metrics(predictions.label.to_numpy(), probability, .5)
            calibration_rows.append({"dataset": dataset, "variant": variant, "aggregation": label,
                                     **{k: float(scores[k]) for k in METRICS}})
    calibration = pd.DataFrame(calibration_rows)
    calibration.to_csv(OUT / "calibration_ablation.csv", index=False, float_format="%.8f")

    write_json(OUT / "ablation_results.json", {
        "created": timestamp(), "independent_test_loaded": False,
        "protocol": "training-only nested five-fold outer CV with five inner members per outer fold",
        "summary": summary.to_dict(orient="records"),
        "paired_comparisons": paired.to_dict(orient="records"),
        "calibration": calibration.to_dict(orient="records"),
    })
    print(summary.to_string(index=False))
    print()
    print(paired.to_string(index=False))
    print()
    print(calibration.to_string(index=False))


if __name__ == "__main__":
    main()
