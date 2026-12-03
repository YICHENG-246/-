"""Rebuild the presentation evidence from archived aggregate metrics."""

import csv
import hashlib
import json
import math
from itertools import groupby
from pathlib import Path
from statistics import mean


OUT = Path(__file__).resolve().parent
PROJECT = OUT.parent.parent
RUNS = PROJECT / "runs"
FINAL = RUNS / "final" / "V9_nestedcv_20261201"
DATASETS = ("Protein", "Peptide", "Combined")
METRICS = ("accuracy", "sensitivity", "specificity", "mcc", "auc")
SOURCE_URL = "https://pmc.ncbi.nlm.nih.gov/articles/PMC13040786/#Tab1"
sources = set()


def read_json(path):
    sources.add(path)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_rows(path, delimiter=","):
    sources.add(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def write_rows(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def review_test_metrics(dataset, expected_n):
    result = read_json(FINAL / dataset / "test_result.json")
    values = result["metrics"]
    tn, fp, fn, tp = (values[key] for key in ("tn", "fp", "fn", "tp"))
    n = tn + fp + fn + tp
    assert n == expected_n == values["n_samples"]
    recomputed = {
        "accuracy": (tp + tn) / n,
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "mcc": (tp * tn - fp * fn) / math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)),
    }
    archive = read_rows(FINAL / dataset / "test_predictions.csv")
    scores = sorted((float(row["probability"]), int(row["label"])) for row in archive)
    n_pos = sum(label for _, label in scores)
    assert len(scores) == n and n_pos == tp + fn
    positives_below = negatives_below = 0
    concordant_pairs = 0.0
    for _, tied in groupby(scores, key=lambda sample: sample[0]):
        labels = [label for _, label in tied]
        positives = sum(labels)
        negatives = len(labels) - positives
        concordant_pairs += positives * (negatives_below + 0.5 * negatives)
        positives_below += positives
        negatives_below += negatives
    recomputed["auc"] = concordant_pairs / (positives_below * negatives_below)
    assert all(math.isclose(score, values[name], abs_tol=1e-12) for name, score in recomputed.items())
    assert result["historical_test_feedback_disclosed"]
    assert result["test_used_for_model_selection_or_calibration"] is False
    return result


def comparison_rows(paper, results):
    rows = []
    for dataset, result in results.items():
        n = result["metrics"]["n_samples"]
        rows.append({
            "dataset": dataset, "method": result["model_id"], "n_test": n,
            "source": "local_independent_test", "threshold": result["threshold"],
            **{metric: result["metrics"][metric] for metric in METRICS},
        })
        for baseline in (row for row in paper if row["dataset"] == dataset):
            rows.append({
                "dataset": dataset, "method": baseline["method"], "n_test": n,
                "source": "Wang_et_al_2026_Table_1", "threshold": "",
                **{metric: float(baseline[metric] if metric == "mcc" else baseline[f"{metric}_pct"]) /
                   (1 if metric == "mcc" else 100) for metric in METRICS},
            })
    return rows


def paired_ablation(dataset):
    reference = RUNS / f"v9_nestedcv_V9_Anchor_{dataset}_20261201_retry1"
    variant = RUNS / f"v9_ablation_anchor1h_{dataset}_20261201"
    original = {int(row["fold"]): row for row in read_rows(reference / "fold_metrics.csv")}
    observed = read_rows(variant / "fold_metrics.csv")
    comparison = []
    for row in observed:
        fold = int(row["fold"])
        assert fold in original
        base_split = read_json(reference / f"fold_{fold}" / "partitions.json")
        alt_split = read_json(variant / f"fold_{fold}" / "partitions.json")
        assert base_split["outer_validation"] == alt_split["outer_validation"]
        assert float(row["threshold"]) == float(original[fold]["threshold"]) == 0.5
        comparison.append({
            "dataset": dataset, "fold": fold, "outer_validation_matches": True,
            **{f"{method}_{metric}": float(data[metric])
               for method, data in (("anchor", original[fold]), ("anchor1h", row))
               for metric in ("auc", "mcc")},
        })
    complete = len(comparison) == len(original) == 5
    if complete:
        assert (variant / "summary.json").is_file()
        summary = read_json(variant / "summary.json")
        assert summary["independent_test_evaluated"] is False
    note = {"folds_available": len(comparison), "folds_expected": 5, "complete": complete}
    if complete:
        note.update({f"mean_delta_{key}": mean(row[f"anchor1h_{key}"] - row[f"anchor_{key}"]
                                                for row in comparison) for key in ("auc", "mcc")})
    return comparison, note


def main():
    sources.clear()
    paper = read_rows(OUT / "bitoxnet_table1.tsv", delimiter="\t")
    assert all(sum(row["dataset"] == dataset for row in paper) == 7 for dataset in DATASETS)
    verification = read_json(FINAL / "verification.json")
    lock = FINAL / "evaluation_lock.json"
    sources.add(lock)
    assert digest(lock) == verification["evaluation_lock_sha256"]
    assert verification["all_training_artifact_hashes_match_lock"]
    results = {dataset: review_test_metrics(dataset, verification["test_rows"][dataset])
               for dataset in DATASETS}
    comparisons = comparison_rows(paper, results)
    write_rows("independent_test_comparison.csv", comparisons)

    ablation, ablation_summary = [], {}
    for dataset in DATASETS:
        rows, summary = paired_ablation(dataset)
        ablation.extend(rows)
        ablation_summary[dataset] = summary
    write_rows("paired_ablation_folds.csv", ablation)

    homology = read_json(FINAL / "homology_audit_v2" / "summary.json")
    audit_rows = []
    for dataset, entry in homology.items():
        for threshold, count in entry["matched_test_counts"].items():
            fraction = count / entry["n_test"]
            assert math.isclose(fraction, entry["test_fraction_with_train_match"][threshold])
            assert entry["n_test"] == verification["test_rows"][dataset]
            audit_rows.append({"dataset": dataset, "threshold": threshold, "matches": count,
                               "test_n": entry["n_test"], "fraction": fraction})
    write_rows("split_similarity_audit.csv", audit_rows)

    receipt = {
        "paper_table_1": SOURCE_URL,
        "comparison_rows": len(comparisons),
        "verified_confusion_metrics": ["accuracy", "sensitivity", "specificity", "mcc"],
        "verified_auc": "recomputed from archived scores and labels with half credit for tied pairs",
        "ablation": ablation_summary,
        "source_sha256": {path.relative_to(PROJECT).as_posix(): digest(path) for path in sorted(sources)},
    }
    (OUT / "evidence_verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"comparison_rows": len(comparisons), "ablation": ablation_summary}, indent=2))


if __name__ == "__main__":
    main()
