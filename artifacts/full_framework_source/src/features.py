"""Frozen ESM residue cache and strict training-feature provenance."""

from pathlib import Path
import numpy as np
import pandas as pd

from src.data import load_split, load_folds
from src.utils import PROJECT_ROOT, read_json, sha256_file, sequence_hash, sequence_order_hash

EMBEDDING_CONFIG = PROJECT_ROOT / "configs" / "embedding.json"


def embedding_config():
    cfg = read_json(EMBEDDING_CONFIG)
    if not 0 < cfg["stride"] < cfg["window_size"] <= 1000:
        raise ValueError("Require 0 < stride < window <=1000")
    if cfg["forward_dtype"] != "float32" or cfg["storage_dtype"] != "float32":
        raise ValueError("This cache version implements float32 only")
    if cfg["overlap_merge"] != "arithmetic_mean_per_original_residue" or cfg["hidden_size"] != 640:
        raise ValueError("Unsupported embedding configuration")
    return cfg


def cache_root():
    return PROJECT_ROOT / "cache" / embedding_config()["cache_version"]


def window_spans(length, window=1000, stride=750):
    if length < 1 or not 0 < stride < window:
        raise ValueError("Invalid length/window/stride")
    spans = []
    for start in range(0, length, stride):
        end = min(start + window, length)
        spans.append((start, end))
        if end == length:
            break
    return spans


def merge_windows(length, spans, arrays, dim=640):
    summed = np.zeros((length, dim), dtype=np.float32)
    counts = np.zeros(length, dtype=np.int32)
    if len(spans) != len(arrays):
        raise ValueError("Window/value count mismatch")
    for (start, end), values in zip(spans, arrays):
        if not 0 <= start < end <= length or values.shape != (end - start, dim) or not np.isfinite(values).all():
            raise ValueError("Invalid window values or coordinates")
        summed[start:end] += values
        counts[start:end] += 1
    if (counts == 0).any():
        raise ValueError("Uncovered residues")
    return summed / counts[:, None].astype(np.float32)


def read_cached_residues(sequence, cfg=None):
    cfg = cfg or embedding_config()
    key = sequence_hash(sequence)
    folder = cache_root() / "residues"
    array_path, meta_path = folder / f"{key}.npy", folder / f"{key}.json"
    meta = read_json(meta_path)
    if meta["embedding_config_sha256"] != sha256_file(EMBEDDING_CONFIG) or meta["weights_sha256"] != cfg["weights_sha256"]:
        raise ValueError(f"Cache settings mismatch: {key}")
    if meta["sequence_sha256"] != key or meta["length"] != len(sequence):
        raise ValueError(f"Cache sequence mismatch: {key}")
    if meta["windows"] != [list(x) for x in window_spans(len(sequence), cfg["window_size"], cfg["stride"])]:
        raise ValueError("Cache window coordinates mismatch")
    if sha256_file(array_path) != meta["array_sha256"]:
        raise ValueError(f"Corrupt residue cache: {key}")
    values = np.load(array_path, allow_pickle=False)
    if values.shape != (len(sequence), cfg["hidden_size"]) or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError(f"Invalid residue array: {key}")
    return values, meta


def load_residue_means(dataset):
    frame = load_split(dataset)
    load_folds(dataset, frame)
    index_path = cache_root() / "indices" / f"{dataset}_train.json"
    index = read_json(index_path)
    if not index["complete"] or index["dataset"] != dataset or index["split"] != "train":
        raise ValueError("A complete training index is required; smoke indices cannot train a baseline")
    if index["embedding_config_sha256"] != sha256_file(EMBEDDING_CONFIG):
        raise ValueError("Embedding configuration changed")
    if index["sequence_order_sha256"] != sequence_order_hash(frame.Sequence.tolist()) or len(index["rows"]) != len(frame):
        raise ValueError("Residue index order mismatch")
    raw_hash = sha256_file(PROJECT_ROOT / "data" / "raw" / dataset / "train.csv")
    if index["raw_train_sha256"] != raw_hash:
        raise ValueError("Residue index raw input mismatch")
    means = []
    cfg = embedding_config()
    for row, sequence in enumerate(frame.Sequence):
        entry = index["rows"][row]
        if entry["row_index"] != row or entry["sequence_sha256"] != sequence_hash(sequence):
            raise ValueError("Residue row mapping mismatch")
        values, meta = read_cached_residues(sequence, cfg)
        if entry["array_sha256"] != meta["array_sha256"]:
            raise ValueError("Index/cache content mismatch")
        means.append(values.mean(axis=0, dtype=np.float64).astype(np.float32))
    return np.stack(means), {"path": str(index_path), "sha256_bytes": sha256_file(index_path), "format": "per_residue_npy_index", "embedding_config_sha256": sha256_file(EMBEDDING_CONFIG), "rows": len(frame), "feature_dim": 640}


def load_training_features(dataset, model_id):
    """Use the immutable stage-1 inputs, never a test split or permissive fallback."""
    frame = load_split(dataset)
    load_folds(dataset, frame)
    manifest = read_json(PROJECT_ROOT / "artifacts" / "data_manifest.json")
    raw_path = PROJECT_ROOT / manifest["datasets"][dataset]["train"]["snapshot_path"]
    if model_id == "B0_residue_mean_mlp":
        values, feature_record = load_residue_means(dataset)
    elif model_id == "B0_cached_mean_mlp":
        for name in ("esm_train.csv", "esm_train.json"):
            record = manifest["resources"][f"{dataset}/{name}"]
            if sha256_file(PROJECT_ROOT / record["path"]) != record["sha256"]:
                raise ValueError(f"Frozen training feature resource changed: {dataset}/{name}")
        csv_path = PROJECT_ROOT / manifest["resources"][f"{dataset}/esm_train.csv"]["path"]
        meta_path = PROJECT_ROOT / manifest["resources"][f"{dataset}/esm_train.json"]["path"]
        meta = read_json(meta_path)
        if meta["input_sha256"] != sha256_file(raw_path) or meta["sequence_order_sha256"] != sequence_order_hash(frame.Sequence.tolist()):
            raise ValueError("Legacy mean feature alignment mismatch")
        feature = pd.read_csv(csv_path)
        if feature.shape != (len(frame), 640):
            raise ValueError("Expected N x 640 cached features")
        values = feature.to_numpy(dtype=np.float32)
        feature_record = {"path": str(csv_path), "sha256_bytes": sha256_file(csv_path), "format": "legacy_mean_csv", "rows": len(frame), "feature_dim": 640}
    else:
        raise ValueError(f"Unsupported baseline model: {model_id}")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite features")
    clean = pd.DataFrame({"row_index": np.arange(len(frame)), "seq_id": [f"{dataset}_train_{i:04d}" for i in range(len(frame))], "seq_sha256": [sequence_hash(s) for s in frame.Sequence], "seq_length": frame.Sequence.str.len(), "is_peptide": (frame.Sequence.str.len() <= 50).astype(int), "Sequence": frame.Sequence, "Label": frame.Label})
    provenance = {"dataset": dataset, "independent_test_loaded": False, "raw_train_csv": {"path": str(raw_path), "sha256_bytes": sha256_file(raw_path), "num_rows": len(frame)}, "features": feature_record, "protocol_lock_sha256": sha256_file(PROJECT_ROOT / "artifacts" / "protocol_lock.json")}
    return clean, values, provenance
