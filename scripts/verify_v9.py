"""Verify selected V9 training-only fivefold artifacts and their source hashes."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from src.data import load_split, load_folds
from src.utils import read_json, sha256_file
from src.v9_engine import load_v9_ensemble


def verify(folder, dataset):
    folder = folder.resolve()
    summary, provenance = read_json(folder / "summary.json"), read_json(folder / "provenance.json")
    if summary["dataset"] != dataset or summary["folds"] != [1, 2, 3, 4, 5]:
        raise ValueError(f"Incomplete {dataset} V9 run")
    if summary["independent_test_evaluated"] or provenance["independent_test_loaded"]:
        raise ValueError("Independent test was used")
    drift = [name for name, digest in provenance["sources"].items()
             if sha256_file(Path(__file__).resolve().parents[1] / name) != digest]
    if drift:
        raise ValueError(f"Source hash drift: {drift}")
    frame = load_split(dataset, "train")
    assignments = load_folds(dataset, frame).fold.to_numpy()
    oof = pd.read_csv(folder / "oof_predictions.csv")
    if len(oof) != len(frame) or not np.array_equal(oof.row_index.to_numpy(), np.arange(len(frame))):
        raise ValueError("Missing or reordered OOF rows")
    if not np.array_equal(oof.fold.to_numpy(), assignments) or not np.array_equal(oof.label.to_numpy(), frame.Label):
        raise ValueError("OOF fold/label mismatch")
    members, threshold = load_v9_ensemble(folder, torch.device("cpu"))
    if len(members) != 25 or not 0 < threshold < 1:
        raise ValueError("Incomplete V9 ensemble")
    for fold in range(1, 6):
        partitions = read_json(folder / f"fold_{fold}/partitions.json")
        validation = np.asarray(partitions["outer_validation"], dtype=int)
        if not np.array_equal(np.sort(validation), np.flatnonzero(assignments == fold)):
            raise ValueError(f"Wrong fold-{fold} validation rows")
        outer_training = np.flatnonzero(assignments != fold)
        seen_oof = []
        if len(partitions["inner_folds"]) != 5:
            raise ValueError(f"Missing inner folds in outer fold {fold}")
        for inner, split in enumerate(partitions["inner_folds"], start=1):
            fitting = np.asarray(split["fitting"], dtype=int)
            stopping = np.asarray(split["validation_and_early_stopping"], dtype=int)
            if np.intersect1d(fitting, stopping).size or not np.array_equal(np.sort(np.concatenate([fitting, stopping])), outer_training):
                raise ValueError(f"Invalid nested partition outer={fold}, inner={inner}")
            seen_oof.extend(stopping.tolist())
            model, _, temperature = members[(fold - 1) * 5 + inner - 1]
            if not model.mean_normalizer.fitted.item() or not 0 < temperature < 100:
                raise ValueError(f"Unfitted scaler or bad temperature outer={fold}, inner={inner}")
            if sum(p.numel() for p in model.parameters() if p.requires_grad) > 200000:
                raise ValueError("V9 model exceeds parameter budget")
        if not np.array_equal(np.sort(seen_oof), outer_training):
            raise ValueError(f"Inner OOF folds do not partition outer training rows for fold {fold}")
        audit = read_json(folder / f"fold_{fold}/preflight.json")
        if audit["initial_residual_max_abs"] > 1e-6 or audit["aux_main_gradient_ratio"] > .15:
            raise ValueError("Preflight gate failed")
    return {"dataset": dataset, "model_id": summary["model_id"], "rows": len(oof),
            "oof_auc": summary["fixed_threshold_metrics"]["auc"],
            "oof_mcc": summary["fixed_threshold_metrics"]["mcc"],
            "trainable_parameters": summary["trainable_parameters"], "source_hashes_verified": True,
            "nested_ensemble_members": len(members), "test_access": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protein", type=Path, required=True)
    parser.add_argument("--peptide", type=Path, required=True)
    parser.add_argument("--combined", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {dataset: verify(folder, dataset) for dataset, folder in
              (("Protein", args.protein), ("Peptide", args.peptide), ("Combined", args.combined))}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
