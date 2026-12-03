"""Audit integrity only, freeze five train folds, and lock protocol inputs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data import frame_summary, load_split, make_folds
from src.utils import PROJECT_ROOT, PROTOCOL_PATH, json_bytes, load_protocol, read_json, sha256_file, timestamp, write_frozen, write_json


def main():
    protocol = load_protocol()
    manifest_path = PROJECT_ROOT / "artifacts" / "data_manifest.json"
    manifest = read_json(manifest_path)
    lock_path = PROJECT_ROOT / "artifacts" / "protocol_lock.json"
    if lock_path.exists():
        for relative, expected in read_json(lock_path)["file_hashes"].items():
            if sha256_file(PROJECT_ROOT / relative) != expected:
                raise ValueError(f"Previously locked artifact changed: {relative}")

    frames = {}
    report = {"created_at": timestamp(), "purpose": "integrity_audit_only_not_model_evaluation", "status": "passed", "datasets": {}, "checks": {}, "test_metrics_computed": False}
    # Validate original sources and all six byte-identical snapshots.
    for dataset in protocol["datasets"]:
        frames[dataset] = {}
        report["datasets"][dataset] = {}
        for split in ("train", "test"):
            record = manifest["datasets"][dataset][split]
            if sha256_file(PROJECT_ROOT / record["source_path"]) != record["sha256"]:
                raise ValueError(f"Original source changed: {dataset}/{split}")
            frame = load_split(dataset, split)
            frames[dataset][split] = frame
            report["datasets"][dataset][split] = {**frame_summary(frame), "file_sha256": record["sha256"], "duplicate_sequences": 0}
        overlap = set(frames[dataset]["train"].Sequence) & set(frames[dataset]["test"].Sequence)
        if overlap:
            raise ValueError(f"Exact train/test sequence overlap in {dataset}: {len(overlap)}; do not silently remove")
        report["datasets"][dataset]["exact_train_test_overlap"] = len(overlap)

    # All three train collections must be disjoint from all test collections.
    all_train = set().union(*(set(v["train"].Sequence) for v in frames.values()))
    all_test = set().union(*(set(v["test"].Sequence) for v in frames.values()))
    if all_train & all_test:
        raise ValueError("Cross-dataset train/test overlap detected")
    report["checks"]["all_train_vs_all_test_exact_overlap"] = 0
    report["checks"]["homology_search_performed"] = False
    report["checks"]["overlap_scope"] = "exact sequence identity; not a homology guarantee"
    for split in ("train", "test"):
        merged = pd.concat([frames[d][split] for d in ("Protein", "Peptide")], ignore_index=True)
        combined = frames["Combined"][split]
        if not merged.value_counts().sort_index().equals(combined.value_counts().sort_index()):
            raise ValueError(f"Combined/{split} differs from Protein+Peptide sequence/label multiset")
        report["checks"][f"combined_{split}_equals_union"] = True
        report["checks"][f"combined_{split}_has_same_row_order_as_concatenation"] = merged.equals(combined)

    # Training feature references are ready for stage 2. Test features are not opened.
    for resource, record in manifest["resources"].items():
        if sha256_file(PROJECT_ROOT / record["path"]) != record["sha256"]:
            raise ValueError(f"Training feature resource changed: {resource}")
    for dataset in protocol["datasets"]:
        metadata = read_json(PROJECT_ROOT / manifest["resources"][f"{dataset}/esm_train.json"]["path"])
        raw = manifest["datasets"][dataset]["train"]
        if metadata["input_sha256"] != raw["sha256"] or metadata["sequence_order_sha256"] != raw["sequence_order_sha256"]:
            raise ValueError(f"Training feature provenance mismatch: {dataset}")
        feature_path = PROJECT_ROOT / manifest["resources"][f"{dataset}/esm_train.csv"]["path"]
        feature = pd.read_csv(feature_path)
        if feature.shape != (raw["rows"], 640) or not np.isfinite(feature.to_numpy(dtype=float)).all():
            raise ValueError(f"Bad ESM training features: {dataset}")
        report["datasets"][dataset]["cached_train_features"] = {"shape": list(feature.shape), "finite": True, "order_metadata_verified": True}

    # Only training frames participate in folds; immutable CSV bytes enforce reuse.
    locked_files = [PROTOCOL_PATH, manifest_path]
    for dataset in protocol["datasets"]:
        frame = frames[dataset]["train"]
        folds = make_folds(frame, dataset, protocol)
        path = PROJECT_ROOT / "artifacts" / "splits" / f"{dataset}_folds.csv"
        write_frozen(path, folds.to_csv(index=False, lineterminator="\n").encode("utf-8"))
        locked_files.append(path)
        fold_report = []
        for fold in range(1, protocol["n_folds"] + 1):
            validation = folds.loc[folds.fold == fold]
            training = folds.loc[folds.fold != fold]
            if set(validation.sequence_sha256) & set(training.sequence_sha256):
                raise ValueError(f"Sequence overlap within fold {dataset}/{fold}")
            fold_report.append({"fold": fold, "train_rows": len(training), "validation_rows": len(validation), "validation_positive": int(validation.label.sum()), "validation_negative": int((validation.label == 0).sum()), "validation_strata": {str(k): int(v) for k, v in validation.stratum.value_counts().sort_index().items()}})
        report["datasets"][dataset]["folds"] = fold_report
        print(f"{dataset}: train={len(frame)}, test={len(frames[dataset]['test'])}, validation folds={[x['validation_rows'] for x in fold_report]}, overlap=0", flush=True)

    lock = {"protocol_version": protocol["protocol_version"], "split_seed": protocol["seed"], "file_hashes": {p.relative_to(PROJECT_ROOT).as_posix(): sha256_file(p) for p in locked_files}}
    write_frozen(lock_path, json_bytes(lock))
    report["protocol_lock_sha256"] = sha256_file(lock_path)
    write_json(PROJECT_ROOT / "artifacts" / "data_audit.json", report)
    print("Stage 1 data audit PASSED. Protocol and train folds are frozen; no test performance was computed.", flush=True)


if __name__ == "__main__":
    main()
