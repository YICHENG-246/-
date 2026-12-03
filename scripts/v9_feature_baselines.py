"""Training-only fivefold linear probes for the V9 mean/std/length controls."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import StandardScaler
from src.data import load_folds
from src.v8_data import V8Dataset


def run(dataset):
    view = V8Dataset(dataset, layers=1, split="train")
    fold_ids = load_folds(dataset, view.frame).fold.to_numpy()
    y = view.frame.Label.to_numpy()
    means = np.stack([x.mean(axis=0, dtype=np.float64) for x in view.arrays])
    std = np.stack([x.astype(np.float64).std(axis=0, ddof=1) for x in view.arrays])
    log_length = np.log(view.frame.Sequence.str.len().to_numpy()[:, None])
    candidates = {"Anchor_mean": means, "Anchor_plus_log_length": np.concatenate([means, log_length], axis=1),
                  "Std_mean_plus_unbiased_std": np.concatenate([means, std], axis=1)}
    results = {}
    for name, features in candidates.items():
        pred = np.empty(len(y), dtype=float)
        auc, mcc = [], []
        for fold in range(1, 6):
            train, valid = fold_ids != fold, fold_ids == fold
            scaler = StandardScaler().fit(features[train])
            model = LogisticRegression(C=.1, max_iter=2000, class_weight=None)
            model.fit(scaler.transform(features[train]), y[train])
            pred[valid] = model.predict_proba(scaler.transform(features[valid]))[:, 1]
            auc.append(float(roc_auc_score(y[valid], pred[valid])))
            mcc.append(float(matthews_corrcoef(y[valid], pred[valid] >= .5)))
        results[name] = {"dimension": int(features.shape[1]), "fold_mean_auc": float(np.mean(auc)),
                         "fold_sd_auc": float(np.std(auc, ddof=1)), "pooled_oof_auc": float(roc_auc_score(y, pred)),
                         "fold_mean_mcc": float(np.mean(mcc))}
    return {"dataset": dataset, "scope": "training-only fixed fivefold OOF",
            "standard_deviation": "unbiased ddof=1", "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("Protein", "Peptide", "Combined", "ALL"), default="ALL")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/v9_feature_baselines"))
    args = parser.parse_args()
    datasets = ("Protein", "Peptide", "Combined") if args.dataset == "ALL" else (args.dataset,)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        report = run(dataset)
        target = args.output_dir / f"{dataset}.json"
        target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
