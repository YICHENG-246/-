"""Verify the three registered V6 engineering runs and preserve their sources."""

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.full_engine import verify_full_run
from src.utils import read_json, write_json, sha256_file, timestamp


def main():
    records, verification, provenance = [], [], None
    for dataset in ("Protein", "Peptide", "Combined"):
        folder = ROOT / "runs" / "development" / f"{dataset}_V6_routed_seed42"
        cfg, summary = read_json(folder / "config.json"), read_json(folder / "summary.json")
        if cfg["runtime"] != {"mode": "single_fold_development", "folds": [1], "max_epochs": 3}:
            raise ValueError("This report is only for the registered fold-1, three-epoch check")
        verification.append(verify_full_run(folder, device_str="cuda"))
        provenance = read_json(folder / "provenance.json")
        records.append({"dataset": dataset, "model_id": "V6_routed", "fold": 1,
                        "max_epochs": 3, "best_epoch": summary["median_best_epoch"],
                        "trainable_params": summary["trainable_params"],
                        **summary["validation_metrics"]})
    pd.DataFrame(records).to_csv(ROOT / "artifacts" / "routed_revision_development.csv", index=False)
    snapshot = ROOT / "artifacts" / "routed_revision_source"
    paths = list(provenance["source_hashes"])
    paths += ["scripts/verify_run.py", "scripts/verify_routed_revision.py",
              "tests/test_routed_model.py", "docs/ROUTED_FUSION_REVISION.md"]
    for relative in paths:
        source, target = ROOT / relative, snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha256_file(target) != sha256_file(source):
            raise FileExistsError(f"Do not overwrite a historical source snapshot: {target}")
        if not target.exists():
            shutil.copy2(source, target)
    report = {"created_at": timestamp(), "status": "PASSED", "model_id": "V6_routed",
              "evaluation": "three_datasets_single_fold_three_epoch_engineering_check",
              "fold_models_verified": 3, "formal_fivefold_completed": False,
              "independent_test_evaluated": False, "performance_improvement_established": False,
              "verifications": verification,
              "source_snapshot": str(snapshot),
              "snapshot_hashes": {relative: sha256_file(snapshot / relative) for relative in paths}}
    write_json(ROOT / "artifacts" / "routed_revision_verification.json", report)
    print(json.dumps(records, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
