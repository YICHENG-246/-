"""Check real complete residue caches, frozen baselines, and stage-3 tests."""

import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import numpy as np

from src.data import load_split, ResidueDataset, collate_residues
from src.features import load_residue_means, cache_root, read_cached_residues, EMBEDDING_CONFIG
from src.utils import PROJECT_ROOT, read_json, sha256_file, timestamp, write_json, sequence_hash
from scripts.verify_run import verify_run_directory


def main():
    suite = unittest.defaultTestLoader.discover(str(PROJECT_ROOT / "tests"))
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    (PROJECT_ROOT / "artifacts" / "stage3_tests.txt").write_text(log.getvalue(), encoding="utf-8")
    print(log.getvalue(), end="", flush=True)
    if not result.wasSuccessful():
        raise RuntimeError("Stage-3 unit checks failed")
    report = {"created_at": timestamp(), "status": "passed", "tests_run": result.testsRun, "datasets": {}, "independent_test_loaded": False, "embedding_config_sha256": sha256_file(EMBEDDING_CONFIG)}
    means_by_sequence = {}
    comparison = []
    for dataset in ("Peptide", "Protein", "Combined"):
        frame = load_split(dataset)
        means, provenance = load_residue_means(dataset)
        for sequence, mean in zip(frame.Sequence, means):
            key = sequence_hash(sequence)
            if key in means_by_sequence:
                np.testing.assert_array_equal(mean, means_by_sequence[key])
            else:
                means_by_sequence[key] = mean
        longest = frame.Sequence.iloc[int(frame.Sequence.str.len().idxmax())]
        values, meta = read_cached_residues(longest)
        batch = collate_residues([ResidueDataset(dataset, [0])[0], {"sequence": longest, "residue_embeddings": values, "label": 0, "row_index": -1}])
        if batch["mask"].sum(1).tolist() != batch["lengths"].tolist():
            raise ValueError("Real padded batch mask mismatch")
        run_reports = {}
        for model in ("B0_cached_mean_mlp", "B0_residue_mean_mlp"):
            run_dir = PROJECT_ROOT / "runs" / f"{dataset}_{model}_seed42"
            verification = verify_run_directory(run_dir)
            if verification["is_smoke_run"] or verification["n_verified_samples"] != len(frame):
                raise ValueError("Formal complete five-fold baseline required")
            run_reports[model] = {"run_dir": str(run_dir), "summary_sha256": sha256_file(run_dir / "summary.json"), "max_probability_abs_diff": verification["global_max_probability_abs_diff"]}
            summary = read_json(run_dir / "summary.json")
            comparison.append({"dataset": dataset, "model_id": model, "evaluation": "training_OOF_not_independent_test", **{k: summary["oof_metrics"][k] for k in ("accuracy", "sensitivity", "specificity", "mcc", "auc")}})
        report["datasets"][dataset] = {"rows": len(frame), "residues": int(frame.Sequence.str.len().sum()), "mean_feature_shape": list(means.shape), "longest_length": len(longest), "longest_windows": meta["windows"], "cache_provenance": provenance, "baseline_runs": run_reports}
        print(f"{dataset}: verified all residue rows, mean features and both baseline runs", flush=True)
    if len(means_by_sequence) != 2643:
        raise ValueError("Unexpected number of unique training sequences")
    import pandas as pd
    pd.DataFrame(comparison).to_csv(PROJECT_ROOT / "artifacts" / "stage3_cv_comparison.csv", index=False)
    report["unique_sequences"] = len(means_by_sequence)
    report["combined_reuses_identical_source_embeddings"] = True
    report["source_hashes"] = {p.relative_to(PROJECT_ROOT).as_posix(): sha256_file(p) for folder in ("src", "scripts", "tests", "configs") for p in sorted((PROJECT_ROOT / folder).glob("*")) if p.is_file()}
    write_json(PROJECT_ROOT / "artifacts" / "stage3_verification.json", report)
    print("Stage 3 acceptance PASSED. All results are training OOF, not independent-test performance.", flush=True)


if __name__ == "__main__":
    main()
