"""Summarize the completed train-only V6 controlled experiments."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEV = ROOT / "runs" / "v6_controlled_20261118"
FORMAL = ROOT / "runs" / "v6_confirmed_c5_20261118"
METRICS = ("accuracy", "sensitivity", "specificity", "mcc", "auc")


def summary(path):
    return json.loads((path / "summary.json").read_text(encoding="utf-8"))["oof_metrics"]


def main():
    comparison, transitions, fold_comparison, probability_diagnostics, auc_decomposition = [], [], [], [], []
    for dataset in ("Protein", "Peptide", "Combined"):
        paths = {
            "B0_internal": ROOT / "runs" / f"{dataset}_B0_residue_mean_mlp_seed42",
            "V6_original": ROOT / "runs" / f"{dataset}_V6_routed_seed42",
            "V6_c5": FORMAL / dataset,
        }
        predictions = {}
        for name, path in paths.items():
            if not (path / "verification_report.json").exists():
                raise FileNotFoundError(f"Missing reload verification: {path}")
            metrics = summary(path)
            comparison.append({"dataset": dataset, "model": name, **{k: metrics[k] for k in METRICS}})
            predictions[name] = pd.read_csv(path / "oof_predictions.csv")
            frame = predictions[name]
            for fold in range(1, 6):
                sub = frame.loc[frame.fold == fold]
                p = np.clip(sub.probability.to_numpy(), 1e-12, 1 - 1e-12)
                y_sub = sub.label.to_numpy()
                bce = -np.mean(y_sub * np.log(p) + (1 - y_sub) * np.log1p(-p))
                probability_diagnostics.append({"dataset": dataset, "model": name, "fold": fold,
                                                "validation_bce": bce,
                                                "positive_mean_probability": float(np.mean(p[y_sub == 1])),
                                                "negative_mean_probability": float(np.mean(p[y_sub == 0])),
                                                "positive_probability_sd": float(np.std(p[y_sub == 1])),
                                                "negative_probability_sd": float(np.std(p[y_sub == 0]))})
            if name in {"V6_original", "V6_c5"}:
                within_numerator = cross_numerator = 0.0
                within_count = cross_count = 0
                for positive_fold in range(1, 6):
                    pos = frame.loc[(frame.fold == positive_fold) & (frame.label == 1), "probability"].to_numpy()
                    for negative_fold in range(1, 6):
                        neg = frame.loc[(frame.fold == negative_fold) & (frame.label == 0), "probability"].to_numpy()
                        score = float(np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :]))
                        count = len(pos) * len(neg)
                        if positive_fold == negative_fold:
                            within_numerator += score; within_count += count
                        else:
                            cross_numerator += score; cross_count += count
                auc_decomposition.append({"dataset": dataset, "model": name,
                                          "within_fold_pair_auc": within_numerator / within_count,
                                          "cross_fold_pair_auc": cross_numerator / cross_count,
                                          "within_fold_pairs": within_count, "cross_fold_pairs": cross_count,
                                          "pooled_auc": (within_numerator + cross_numerator) / (within_count + cross_count)})
        a, b = predictions["V6_original"], predictions["V6_c5"]
        for key in ("row_index", "label", "fold", "seq_sha256"):
            if not a[key].equals(b[key]):
                raise ValueError(f"OOF mapping differs: {dataset}/{key}")
        # Strict threshold matches the project protocol.
        y = a.label.to_numpy()
        old_correct = (a.probability.to_numpy() > 0.5) == y
        new_correct = (b.probability.to_numpy() > 0.5) == y
        transitions.append({"dataset": dataset, "old_correct_new_wrong": int(np.sum(old_correct & ~new_correct)),
                            "old_wrong_new_correct": int(np.sum(~old_correct & new_correct)),
                            "both_wrong": int(np.sum(~old_correct & ~new_correct))})
        original = pd.read_csv(paths["V6_original"] / "fold_metrics.csv")
        candidate = pd.read_csv(paths["V6_c5"] / "fold_metrics.csv")
        for fold in range(1, 6):
            o = original.loc[original.fold == fold].iloc[0]
            c = candidate.loc[candidate.fold == fold].iloc[0]
            fold_comparison.append({"dataset": dataset, "fold": fold,
                                    "old_best_epoch": int(o.best_epoch), "new_best_epoch": int(c.best_epoch),
                                    "old_auc": o.auc, "new_auc": c.auc, "auc_delta": c.auc - o.auc,
                                    "old_mcc": o.mcc, "new_mcc": c.mcc, "mcc_delta": c.mcc - o.mcc})
    pd.DataFrame(comparison).to_csv(FORMAL / "formal_comparison.csv", index=False)
    pd.DataFrame(transitions).to_csv(FORMAL / "formal_error_transitions.csv", index=False)
    pd.DataFrame(fold_comparison).to_csv(FORMAL / "formal_fold_deltas.csv", index=False)
    pd.DataFrame(probability_diagnostics).to_csv(FORMAL / "formal_probability_diagnostics.csv", index=False)
    pd.DataFrame(auc_decomposition).to_csv(FORMAL / "formal_auc_decomposition.csv", index=False)
    print(pd.DataFrame(comparison).to_string(index=False), flush=True)
    print(pd.DataFrame(transitions).to_string(index=False), flush=True)
    print(pd.DataFrame(auc_decomposition).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
