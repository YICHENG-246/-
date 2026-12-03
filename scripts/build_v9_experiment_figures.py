"""Build report-ready V9 performance and ablation figures from frozen artifacts."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/final/V9_nestedcv_20261201/figures"
DATASETS = ("Protein", "Peptide", "Combined")
PAPER = {
    "Protein": {"accuracy": .923, "sensitivity": .897, "specificity": .948, "mcc": .846, "auc": .982},
    "Peptide": {"accuracy": .960, "sensitivity": .949, "specificity": .971, "mcc": .921, "auc": .994},
    "Combined": {"accuracy": .927, "sensitivity": .946, "specificity": .909, "mcc": .855, "auc": .975},
}
SELECTED_RUNS = {
    "Protein": "runs/v9_nestedcv_V9_Anchor_Protein_20261201_retry1",
    "Peptide": "runs/v9_nestedcv_V9_Std_Peptide_20261201",
    "Combined": "runs/v9_nestedcv_V9_Anchor_Combined_20261201_retry1",
}
ABLATIONS = {
    "Anchor": {"Protein": "runs/v9_nestedcv_V9_Anchor_Protein_20261201_retry1",
               "Peptide": "runs/v9_nestedcv_V9_Anchor_Peptide_20261201_retry1",
               "Combined": "runs/v9_nestedcv_V9_Anchor_Combined_20261201_retry1"},
    "Anchor + log(len)": {d: f"runs/v9_nestedcv_V9_AnchorLen_{d}_20261201_retry1" for d in DATASETS},
    "Std": {d: f"runs/v9_nestedcv_V9_Std_{d}_20261201" for d in DATASETS},
    "Anchor 1H matched": {d: f"runs/v9_ablation_anchor1h_{d}_20261201" for d in DATASETS},
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def build_performance_figure():
    metrics = ("accuracy", "sensitivity", "specificity", "mcc", "auc")
    labels = ("Accuracy", "Sensitivity", "Specificity", "MCC", "AUC")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        result = read_json(ROOT / "runs/final/V9_nestedcv_20261201" / dataset / "test_result.json")
        v9 = result["metrics"]
        x = np.arange(len(metrics))
        width = .36
        ax.bar(x - width/2, [PAPER[dataset][m] for m in metrics], width, label="BiToxNet Table 1", color="#9CA3AF")
        ax.bar(x + width/2, [v9[m] for m in metrics], width, label=f"V9 ({result['model_id']})", color="#2563EB")
        ax.set_title(dataset, fontweight="bold")
        ax.set_xticks(x, labels, rotation=28, ha="right")
        ax.set_ylim(0, 1.04)
        ax.grid(axis="y", alpha=.22)
        for xpos, vals in ((x-width/2, [PAPER[dataset][m] for m in metrics]), (x+width/2, [v9[m] for m in metrics])):
            for px, value in zip(xpos, vals):
                ax.text(px, value+.012, f"{value:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
    axes[0].set_ylabel("Score")
    axes[-1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Independent test performance: selected V9 vs BiToxNet Table 1", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "01_performance_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_ablation_figure():
    names = list(ABLATIONS)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey="row")
    colors = ["#2563EB", "#F59E0B", "#10B981", "#8B5CF6"]
    for col, dataset in enumerate(DATASETS):
        summaries = [read_json(ROOT / ABLATIONS[name][dataset] / "summary.json") for name in names]
        aucs = [s["fixed_threshold_metrics"]["auc"] for s in summaries]
        mccs = [s["fixed_threshold_metrics"]["mcc"] for s in summaries]
        for row, values, metric in ((0, aucs, "OOF AUC"), (1, mccs, "OOF MCC")):
            ax = axes[row, col]
            bars = ax.bar(np.arange(len(names)), values, color=colors)
            ax.set_title(f"{dataset} · {metric}" if row == 0 else metric)
            ax.set_ylim(0, 1)
            ax.set_xticks(np.arange(len(names)), names, rotation=24, ha="right")
            ax.grid(axis="y", alpha=.2)
            if col == 0:
                ax.set_ylabel("Pooled outer OOF")
            for bar, value in zip(bars, values):
                ax.text(bar.get_x()+bar.get_width()/2, value+.015, f"{value:.3f}", ha="center", fontsize=8)
    fig.suptitle("Feature and classifier-head ablations (same nested-CV protocol)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "02_ablation_oof.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_roc_figure():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, dataset in zip(axes, DATASETS):
        pred = pd.read_csv(ROOT / "runs/final/V9_nestedcv_20261201" / dataset / "test_predictions.csv")
        fpr, tpr, _ = roc_curve(pred.label, pred.probability)
        ax.plot(fpr, tpr, lw=2.3, color="#2563EB", label=f"V9 AUC={auc(fpr,tpr):.3f}")
        ax.plot([0, 1], [0, 1], "--", color="#9CA3AF", lw=1)
        ax.set_title(f"{dataset} (n={len(pred)})", fontweight="bold")
        ax.set_xlabel("False positive rate")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.grid(alpha=.2); ax.legend(loc="lower right")
    axes[0].set_ylabel("True positive rate")
    fig.suptitle("ROC curves on the original independent test sets", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "03_test_roc.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_confusion_figure():
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5))
    for ax, dataset in zip(axes, DATASETS):
        result = read_json(ROOT / "runs/final/V9_nestedcv_20261201" / dataset / "test_result.json")
        m = result["metrics"]
        matrix = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(matrix, cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, str(value), ha="center", va="center", fontsize=13,
                    color="white" if value > matrix.max()*.55 else "black")
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], ["True 0", "True 1"])
        ax.set_title(f"{dataset} · threshold={result['threshold']:.3f}")
    fig.suptitle("Confusion matrices on original independent test sets", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "04_test_confusion_matrices.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    build_performance_figure()
    build_ablation_figure()
    build_roc_figure()
    build_confusion_figure()
    print(f"Figures saved to {OUT}")


if __name__ == "__main__":
    main()
