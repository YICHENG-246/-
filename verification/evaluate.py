"""Verify archived binary classification metrics from aggregate counts."""

import argparse
import csv
import math
from pathlib import Path


def calculate_metrics(tn: int, fp: int, fn: int, tp: int) -> dict[str, float]:
    if min(tn, fp, fn, tp) < 0 or tp + fn == 0 or tn + fp == 0:
        raise ValueError("Expected nonnegative counts and both true classes.")

    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "accuracy": (tp + tn) / (tn + fp + fn + tp),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "mcc": (tp * tn - fp * fn) / denominator if denominator else 0.0,
    }


def verify_row(row: dict[str, str]) -> tuple[dict[str, float], float]:
    counts = [int(row[name]) for name in ("tn", "fp", "fn", "tp")]
    if sum(counts) != int(row["test_n"]):
        raise ValueError("Confusion matrix total differs from test_n.")

    metrics = calculate_metrics(*counts)
    for name, value in metrics.items():
        if not math.isclose(value, float(row[name]), rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"{name} differs from the archived result.")

    auc = float(row["auc"])
    if not 0 <= auc <= 1:
        raise ValueError("Archived AUC must be between 0 and 1.")
    return metrics, auc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "neurohiera_v9.csv",
    )
    path = parser.parse_args().csv_path
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError("The CSV contains no results.")
        for row in rows:
            metrics, auc = verify_row(row)
            values = "  ".join(f"{name}={value:.4f}" for name, value in metrics.items())
            print(f'{row["dataset"]}  n={row["test_n"]}  {values}  archived_auc={auc:.4f}')
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"{path}: {error}\n")


if __name__ == "__main__":
    main()
