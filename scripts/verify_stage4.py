"""Stage-4 acceptance: local CNN checks, all five-fold replays and comparison."""

import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import pandas as pd

from src.local_engine import verify_local_run, implementation_hashes, METRIC_KEYS
from src.utils import PROJECT_ROOT, read_json, write_json, timestamp, sha256_file, write_frozen, json_bytes


def main():
    log = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(PROJECT_ROOT / "tests"))
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    print(log.getvalue(), end="", flush=True)
    (PROJECT_ROOT / "artifacts" / "stage4_tests.txt").write_text(log.getvalue(), encoding="utf-8")
    if not result.wasSuccessful():
        raise ValueError("Stage-4 acceptance tests failed")
    previous = read_json(PROJECT_ROOT / "artifacts" / "stage3_verification.json")
    report = {"created_at": timestamp(), "status": "passed", "tests_run": result.testsRun, "datasets": {},
              "source_hashes": implementation_hashes(), "independent_test_evaluated": False}
    comparison = []
    for dataset in ("Protein", "Peptide", "Combined"):
        baseline = PROJECT_ROOT / "runs" / f"{dataset}_B0_residue_mean_mlp_seed42"
        if sha256_file(baseline / "summary.json") != previous["datasets"][dataset]["baseline_runs"]["B0_residue_mean_mlp"]["summary_sha256"]:
            raise ValueError("Frozen baseline result changed")
        folder = PROJECT_ROOT / "runs" / f"{dataset}_V1_local_seed42"
        verification = verify_local_run(folder)
        summary = read_json(folder / "summary.json")
        if verification["is_smoke_run"] or verification["folds_verified"] != [1, 2, 3, 4, 5]:
            raise ValueError("All five formal folds are required")
        baseline_summary = read_json(baseline / "summary.json")
        delta = {k: summary["oof_metrics"][k] - baseline_summary["oof_metrics"][k] for k in METRIC_KEYS}
        for model_id, s in (("B0_residue_mean_mlp", baseline_summary), ("V1_local", summary)):
            comparison.append({"dataset": dataset, "model_id": model_id, "evaluation": "training_OOF_not_independent_test", **{k: s["oof_metrics"][k] for k in METRIC_KEYS}})
        fold_metrics = pd.read_csv(folder / "fold_metrics.csv")
        report["datasets"][dataset] = {"run_dir": str(folder), "summary_sha256": sha256_file(folder / "summary.json"),
            "verification": verification, "delta_vs_residue_mean_baseline": delta,
            "peak_cuda_memory_bytes": int(fold_metrics.peak_cuda_memory_bytes.max()), "trainable_params": summary["trainable_params"]}
    pd.DataFrame(comparison).to_csv(PROJECT_ROOT / "artifacts" / "stage4_cv_comparison.csv", index=False)
    # Preserve the actual implementation before later stages evolve shared files.
    archive = PROJECT_ROOT / "artifacts" / "stage4_source"
    for relative, expected in report["source_hashes"].items():
        if sha256_file(PROJECT_ROOT / relative) != expected:
            raise ValueError("Implementation changed during acceptance")
        write_frozen(archive / relative, (PROJECT_ROOT / relative).read_bytes())
    write_frozen(archive / "manifest.json", json_bytes(report["source_hashes"]))
    report["source_archive"] = str(archive)
    write_json(PROJECT_ROOT / "artifacts" / "stage4_verification.json", report)
    print("Stage 4 acceptance PASSED. Five-fold OOF results only; independent test not evaluated.", flush=True)


if __name__ == "__main__":
    main()
