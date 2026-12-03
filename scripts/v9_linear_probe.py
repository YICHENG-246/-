"""Training-only, fold-internal linear probes for V9 feature decisions."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import load_folds
from src.v8_data import V8Dataset


def evaluate(x, y, folds, c=0.1):
    probabilities = np.empty(len(y), dtype=np.float64)
    aucs, mccs = [], []
    for fold in range(1, 6):
        train, valid = folds != fold, folds == fold
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))
        model.fit(x[train], y[train])
        probabilities[valid] = model.predict_proba(x[valid])[:, 1]
        aucs.append(float(roc_auc_score(y[valid], probabilities[valid])))
        mccs.append(float(matthews_corrcoef(y[valid], probabilities[valid] >= 0.5)))
    return {"dimension": int(x.shape[1]), "fold_mean_auc": float(np.mean(aucs)),
            "fold_sd_auc": float(np.std(aucs, ddof=1)), "pooled_oof_auc": float(roc_auc_score(y, probabilities)),
            "fold_mean_mcc": float(np.mean(mccs))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["Protein", "Peptide", "Combined"], default="Protein")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    view = V8Dataset(args.dataset, layers=6)
    folds = load_folds(args.dataset, view.frame).fold.to_numpy()
    labels = view.frame.Label.to_numpy()
    layer_means, layer_std = [], []
    for path in view.paths:
        values = np.load(path, mmap_mode="r", allow_pickle=False).astype(np.float32)
        layer_means.append(values.mean(axis=1))
        layer_std.append(values[-1].std(axis=0))
    means = np.stack(layer_means).astype(np.float32)  # [N, 6, 640]
    std = np.stack(layer_std).astype(np.float32)
    descriptors = view.descriptors.astype(np.float32)
    inputs = {
        "L30_mean_fp16": means[:, -1],
        "L30_mean_std_fp16": np.concatenate([means[:, -1], std], axis=1),
        "descriptors_432": descriptors,
        "L30_mean_desc11": np.concatenate([means[:, -1], descriptors[:, 421:432]], axis=1),
        "L30_mean_desc432": np.concatenate([means[:, -1], descriptors], axis=1),
        "six_layer_means": means.reshape(len(means), -1),
        "six_layer_means_desc432": np.concatenate([means.reshape(len(means), -1), descriptors], axis=1),
    }
    for layer, values in zip((6, 12, 18, 24, 27, 30), means.transpose(1, 0, 2)):
        inputs[f"L{layer}_mean"] = values
    results = {name: evaluate(values, labels, folds, c=0.05 if name.startswith("six_layer") else 0.1)
               for name, values in inputs.items()}
    output = {"dataset": args.dataset, "scope": "training-only five-fold OOF; scaler fit separately inside each fold",
              "feature_storage": "six-layer float16 cache", "results": results}
    print(json.dumps(output, indent=2, ensure_ascii=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
