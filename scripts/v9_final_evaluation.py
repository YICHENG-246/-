"""Evaluate frozen, training-only V9 selections once on the original test split."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from src.engine import collect_environment_snapshot, set_global_seed, compute_binary_metrics
from src.local_engine import move_inputs
from src.utils import PROJECT_ROOT as ROOT, read_json, sha256_file, sequence_hash, timestamp, write_json
from src.v8_data import V8Dataset, v8_loader
from src.v9_engine import load_v9_ensemble

DATASETS = ("Protein", "Peptide", "Combined")


def digest_manifest(run):
    files = [run / "ensemble.json", run / "summary.json", run / "provenance.json", run / "config.json"]
    files += sorted(run.glob("fold_*/calibration.json"))
    files += sorted(run.glob("fold_*/inner_*/model.pt"))
    return {p.relative_to(run).as_posix(): sha256_file(p) for p in files}


def make_lock(selections, output):
    manifest = read_json(ROOT / "artifacts/data_manifest.json")["datasets"]
    plan = {"created_at": timestamp(), "purpose": "one-time original independent test evaluation",
            "independent_test_loaded_at_lock_time": False, "threshold_rule": "training OOF MCC maximized subject to |sensitivity-specificity| <= 0.05",
            "aggregation": "mean calibrated probability across 25 nested-CV models",
            "datasets": {}}
    for dataset in DATASETS:
        selection_path = selections[dataset]
        selection = read_json(selection_path)
        run = Path(selection["runs"][selection["selected"]]).resolve()
        ensemble = read_json(run / "ensemble.json")
        if ensemble.get("source") != "training_only_calibrated_oof" or ensemble.get("folds") != [1, 2, 3, 4, 5]:
            raise ValueError(f"Incomplete or unlocked ensemble for {dataset}")
        constraint = ensemble["threshold_constraint"]
        if ensemble["threshold"] != constraint["threshold"]:
            raise ValueError(f"Threshold mismatch for {dataset}")
        plan["datasets"][dataset] = {"model_id": selection["selected"], "run_dir": str(run),
            "selection_sha256": sha256_file(selection_path), "run_files_sha256": digest_manifest(run),
            "threshold": ensemble["threshold"], "threshold_selection": constraint,
            "oof_metrics": read_json(run / "summary.json")["fixed_threshold_metrics"],
            "test_rows_expected": manifest[dataset]["test"]["rows"],
            "test_csv_sha256_expected": manifest[dataset]["test"]["sha256"]}
    plan_path = output / "evaluation_lock.json"
    write_json(plan_path, plan)
    plan["lock_sha256"] = sha256_file(plan_path)
    return plan


@torch.inference_mode()
def predict(members, batches, device):
    if len(members) != 25:
        raise ValueError(f"Expected 25 nested-CV members, got {len(members)}")
    records = []
    for batch in batches:
        inputs = move_inputs(batch, device)
        raw, calibrated = [], []
        for model, columns, temperature in members:
            model.eval()
            view = dict(inputs)
            view["global_descriptors"] = inputs["global_descriptors"][:, columns]
            logits = model(view)
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite V9 test logits")
            raw.append(torch.sigmoid(logits))
            calibrated.append(torch.sigmoid(logits / temperature))
        p = torch.stack(calibrated, dim=1).cpu().numpy()
        raw_p = torch.stack(raw, dim=1).cpu().numpy()
        for i, row in enumerate(batch["row_indices"].tolist()):
            record = {"row_index": int(row), "label": int(batch["labels"][i]),
                      "probability": float(p[i].mean()), "raw_ensemble_probability": float(raw_p[i].mean())}
            record.update({f"outer_{outer}_probability": float(p[i, (outer - 1) * 5:outer * 5].mean())
                           for outer in range(1, 6)})
            records.append(record)
    return pd.DataFrame(records).sort_values("row_index").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for dataset in DATASETS:
        parser.add_argument(f"--{dataset.lower()}", type=Path, required=True, help=f"training-only selection JSON for {dataset}")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lock-only", action="store_true", help="write the frozen evaluation lock, without opening test data")
    parser.add_argument("--use-existing-lock", action="store_true", help="evaluate using a previously written lock")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.use_existing_lock:
        raise FileExistsError("Preserve prior test outputs; choose a new empty directory")
    output.mkdir(parents=True, exist_ok=True)
    selections = {d: getattr(args, d.lower()).resolve() for d in DATASETS}
    if args.use_existing_lock:
        lock_path = output / "evaluation_lock.json"
        lock = read_json(lock_path)
        for dataset in DATASETS:
            if sha256_file(selections[dataset]) != lock["datasets"][dataset]["selection_sha256"]:
                raise ValueError(f"Selection changed after lock for {dataset}")
            run = Path(lock["datasets"][dataset]["run_dir"])
            if digest_manifest(run) != lock["datasets"][dataset]["run_files_sha256"]:
                raise ValueError(f"Training artifacts changed after lock for {dataset}")
        lock["lock_sha256"] = sha256_file(lock_path)
    else:
        lock = make_lock(selections, output)
        lock["lock_sha256"] = sha256_file(output / "evaluation_lock.json")
        if args.lock_only:
            print(f"Locked V9 evaluation plan: {output / 'evaluation_lock.json'} ({lock['lock_sha256']})")
            return
    device = torch.device(args.device)
    set_global_seed(42, deterministic=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    write_json(output / "environment.json", collect_environment_snapshot(device))
    results = {}
    for dataset in DATASETS:
        frozen = lock["datasets"][dataset]
        run = Path(frozen["run_dir"])
        if digest_manifest(run) != frozen["run_files_sha256"]:
            raise ValueError(f"Frozen training artifacts changed after lock for {dataset}")
        members, threshold = load_v9_ensemble(run, device)
        if threshold != frozen["threshold"]:
            raise ValueError("Frozen threshold changed")
        # This is the first test split access in this program; selection and lock are already saved.
        view = V8Dataset(dataset, layers=1, split="test")
        if len(view) != frozen["test_rows_expected"]:
            raise ValueError(f"Unexpected independent test size for {dataset}")
        if view.provenance["csv_sha256"] != frozen["test_csv_sha256_expected"]:
            raise ValueError(f"Independent test snapshot changed for {dataset}")
        batches = v8_loader(view, np.arange(len(view)), 16)
        predictions = predict(members, batches, device)
        if predictions.row_index.tolist() != list(range(len(view))) or predictions.label.tolist() != view.frame.Label.tolist():
            raise ValueError("Test row/label alignment mismatch")
        predictions["sequence_sha256"] = [sequence_hash(s) for s in view.frame.Sequence]
        predictions["predicted_label"] = (predictions.probability > threshold).astype(int)
        target = output / dataset
        target.mkdir()
        predictions.to_csv(target / "test_predictions.csv", index=False)
        y, p = predictions.label.to_numpy(), predictions.probability.to_numpy()
        metrics = compute_binary_metrics(y, p, threshold)
        result = {"created_at": timestamp(), "dataset": dataset, "model_id": frozen["model_id"],
                  "evaluation": "original_independent_test", "threshold": threshold, "metrics": metrics,
                  "fixed_05_metrics": compute_binary_metrics(y, p, .5), "oof_metrics": frozen["oof_metrics"],
                  "test_provenance": view.provenance, "models_loaded": len(members),
                  "test_used_for_model_selection_or_calibration": False, "historical_test_feedback_disclosed": True,
                  "evaluation_lock_sha256": lock["lock_sha256"]}
        write_json(target / "test_result.json", result)
        results[dataset] = result
        print(f"{timestamp()} COMPLETED {dataset}: {metrics}", flush=True)
        del members, view, batches
        if device.type == "cuda":
            torch.cuda.empty_cache()
    lines = ["# V9 nested-CV final evaluation", "", f"Completed: {timestamp()}", "",
             "All configurations, temperatures, thresholds, and model checkpoints were frozen from training-only CV before the original test split was opened.", "",
             "| Dataset | Model | Threshold | Accuracy | Sensitivity | Specificity | MCC | AUC |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for dataset in DATASETS:
        r = results[dataset]
        m = r["metrics"]
        lines.append(f"| {dataset} | {r['model_id']} | {r['threshold']:.3f} | {m['accuracy']:.4f} | {m['sensitivity']:.4f} | {m['specificity']:.4f} | {m['mcc']:.4f} | {m['auc']:.4f} |")
    lines += ["", "Thresholds are derived from training OOF predictions under the predeclared sensitivity/specificity-gap constraint. The test split was used once for the final evaluation and was not used to choose models or fit temperatures.", ""]
    (output / "V9_FINAL_TEST_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(output / "verification.json", {"status": "completed", "created_at": timestamp(),
        "models_verified": 75, "test_rows": {d: results[d]["metrics"]["n_samples"] for d in DATASETS},
        "all_training_artifact_hashes_match_lock": True, "test_used_for_selection_or_calibration": False,
        "evaluation_lock_sha256": lock["lock_sha256"]})


if __name__ == "__main__":
    main()
