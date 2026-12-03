"""Binary metrics, with explicit label, score and threshold conventions."""

import numpy as np
from sklearn.metrics import confusion_matrix, matthews_corrcoef, roc_auc_score


def binary_metrics(labels, probabilities, threshold=0.5):
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if labels.ndim != 1 or probabilities.ndim != 1 or labels.size == 0:
        raise ValueError("Labels and probabilities must be nonempty 1D arrays")
    if labels.shape != probabilities.shape:
        raise ValueError("Labels and probabilities must have identical shapes")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must contain only 0 and 1")
    if len(np.unique(labels)) != 2:
        raise ValueError("AUC requires both classes; single-class evaluation is undefined")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probabilities must be finite numbers in [0,1]")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be a finite number in [0,1]")
    predicted = (probabilities > threshold).astype(np.int64)
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(labels, predicted, labels=[0, 1]).ravel())
    return {
        "n": int(labels.size),
        "threshold": float(threshold),
        "accuracy": float((tp + tn) / labels.size),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "mcc": float(matthews_corrcoef(labels, predicted)),
        "auc": float(roc_auc_score(labels, probabilities)),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
