"""Zero-training diagnosis of existing training OOF predictions only."""

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.special import logit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data import load_split, load_folds
from src.lean_protocol import calibration_metrics
from src.engine import compute_binary_metrics
from src.utils import PROJECT_ROOT, write_json, sha256_file


def diagnose(run_dir, dataset, output):
    run_dir, output = Path(run_dir).resolve(), Path(output).resolve()
    source = run_dir / "oof_predictions.csv"
    table = pd.read_csv(source)
    frame = load_split(dataset)
    folds = load_folds(dataset, frame)
    if table.row_index.tolist() != list(range(len(frame))):
        raise ValueError("Diagnosis requires complete ordered training OOF rows")
    hash_column = "seq_sha256" if "seq_sha256" in table else "sequence_sha256"
    for left, right in ((hash_column, "sequence_sha256"), ("label", "label"), ("fold", "fold")):
        if table[left].tolist() != folds[right].tolist():
            raise ValueError(f"OOF row metadata mismatch: {left}")
    table["length"] = folds.length
    table["sequence_type"] = folds.sequence_type
    p, y = table.probability.to_numpy(), table.label.to_numpy()
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid OOF probabilities")
    # V6 stored probabilities rather than logits. Saturated probabilities lose
    # information; these are explicitly approximate and not calibration inputs.
    approximate_logits = logit(np.clip(p, 1e-7, 1 - 1e-7))
    table["approximate_logit"] = approximate_logits
    output.mkdir(parents=True, exist_ok=True)
    records = []
    fig, ax = plt.subplots(figsize=(8, 4))
    boxes = []
    for fold in range(1, 6):
        select = table.fold == fold
        z = approximate_logits[select]
        boxes.append(z)
        record = {"fold": fold, **compute_binary_metrics(y[select], p[select], 0.5),
            **calibration_metrics(y[select], p[select]), "logit_mean": float(z.mean()),
            "logit_sd": float(z.std()), "logit_q05": float(np.quantile(z, .05)),
            "logit_q50": float(np.quantile(z, .50)), "logit_q95": float(np.quantile(z, .95))}
        records.append(record)
    ax.boxplot(boxes, tick_labels=[str(i) for i in range(1, 6)], showfliers=False)
    ax.set(xlabel="Validation fold", ylabel="Approximate logit", title=f"{dataset} / {run_dir.name}")
    fig.tight_layout()
    fig.savefig(output / "fold_logit_distributions.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(records).to_csv(output / "fold_calibration.csv", index=False)
    buckets = []
    for name, selected in (
        ("L<=20", table.length <= 20), ("20<L<=50", (table.length > 20) & (table.length <= 50)),
        ("50<L<=128", (table.length > 50) & (table.length <= 128)), ("L>128", table.length > 128),
        ("Peptide", table.sequence_type == "Peptide"), ("Protein", table.sequence_type == "Protein")):
        if not selected.any():
            continue
        yy, pp = y[selected], p[selected]
        if len(np.unique(yy)) < 2:
            buckets.append({"bucket": name, "n": len(yy), "reason": "single class; AUC undefined"})
            continue
        m = compute_binary_metrics(yy, pp, .5)
        buckets.append({"bucket": name, **m, "fpr": 1 - m["specificity"], "fnr": 1 - m["sensitivity"],
            "error_rate": 1 - m["accuracy"], "mean_probability": float(pp.mean())})
    pd.DataFrame(buckets).to_csv(output / "length_type_buckets.csv", index=False)
    pooled = compute_binary_metrics(y, p, .5)
    mean_auc = float(np.mean([r["auc"] for r in records]))
    result = {"dataset": dataset, "run": str(run_dir), "source_sha256": sha256_file(source),
        "fold_mean_auc": mean_auc, "pooled_auc": pooled["auc"], "mean_minus_pooled_auc": mean_auc - pooled["auc"],
        "fold_auc_sd": float(np.std([r["auc"] for r in records], ddof=1)),
        "logit_warning": "reconstructed from clipped probabilities; saturation is irreversible",
        "calibration_fitted": False, "independent_test_loaded": False, "optimizer_steps": 0}
    write_json(output / "diagnosis.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--dataset", choices=["Protein", "Peptide", "Combined"], required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(diagnose(args.run_dir, args.dataset, args.output))


if __name__ == "__main__":
    main()
