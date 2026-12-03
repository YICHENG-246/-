"""Strict CSV loading and frozen training folds. Default split is train."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.utils import PROJECT_ROOT, load_protocol, read_json, sequence_hash, sequence_order_hash, sha256_file


def validate_frame(frame, dataset, protocol=None):
    protocol = protocol or load_protocol()
    if dataset not in protocol["datasets"]:
        raise ValueError(f"Unknown dataset: {dataset}")
    if frame.columns.tolist() != ["Sequence", "Label"] or frame.empty:
        raise ValueError("Expected nonempty CSV with exactly Sequence,Label columns")
    sequences = frame["Sequence"]
    allowed = set(protocol["canonical_amino_acids"])
    if any(not isinstance(s, str) or not s or not set(s) <= allowed for s in sequences):
        raise ValueError("Empty, noncanonical, lowercase or whitespace-containing sequence")
    if not frame["Label"].isin([0, 1]).all():
        raise ValueError("Invalid binary labels")
    if sequences.duplicated().any():
        raise ValueError("Duplicate sequences detected; do not silently deduplicate")
    lengths = sequences.str.len()
    boundary = protocol["peptide_max_length"]
    if dataset == "Peptide" and (lengths > boundary).any():
        raise ValueError("Peptide contains a sequence longer than 50")
    if dataset == "Protein" and (lengths <= boundary).any():
        raise ValueError("Protein contains a sequence of length <=50")


def read_dataset_csv(path, dataset, protocol=None):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if frame.columns.tolist() != ["Sequence", "Label"]:
        raise ValueError(f"Unexpected columns: {path}")
    if not frame["Label"].isin(["0", "1"]).all():
        raise ValueError(f"Labels must be literal 0/1: {path}")
    frame["Label"] = frame["Label"].astype(np.int64)
    validate_frame(frame, dataset, protocol)
    return frame


def frame_summary(frame):
    return {
        "rows": len(frame),
        "positive": int((frame.Label == 1).sum()),
        "negative": int((frame.Label == 0).sum()),
        "min_length": int(frame.Sequence.str.len().min()),
        "max_length": int(frame.Sequence.str.len().max()),
        "sequence_order_sha256": sequence_order_hash(frame.Sequence.tolist()),
    }


def load_split(dataset, split="train"):
    """Only opens the explicitly requested split, never implicitly opens test."""
    protocol = load_protocol()
    if dataset not in protocol["datasets"] or split not in ("train", "test"):
        raise ValueError("Unknown dataset or split")
    manifest = read_json(PROJECT_ROOT / "artifacts" / "data_manifest.json")
    record = manifest["datasets"][dataset][split]
    path = PROJECT_ROOT / record["snapshot_path"]
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"Dataset snapshot hash mismatch: {path}")
    frame = read_dataset_csv(path, dataset, protocol)
    summary = frame_summary(frame)
    for key, expected in protocol["datasets"][dataset][split].items():
        if summary[key] != expected:
            raise ValueError(f"Unexpected {dataset}/{split} {key}: {summary[key]} != {expected}")
    if summary["sequence_order_sha256"] != record["sequence_order_sha256"]:
        raise ValueError("Sequence order does not match data manifest")
    return frame


def make_folds(frame, dataset, protocol=None):
    protocol = protocol or load_protocol()
    validate_frame(frame, dataset, protocol)
    length = frame.Sequence.str.len().to_numpy()
    sequence_type = np.where(length <= protocol["peptide_max_length"], "Peptide", "Protein")
    labels = frame.Label.to_numpy()
    strata = np.array([f"{label}_{kind}" for label, kind in zip(labels, sequence_type)]) if dataset == "Combined" else labels.astype(str)
    if pd.Series(strata).value_counts().min() < protocol["n_folds"]:
        raise ValueError("Insufficient samples per stratum")
    assignments = np.full(len(frame), -1, dtype=np.int64)
    splitter = StratifiedKFold(n_splits=protocol["n_folds"], shuffle=True, random_state=protocol["seed"])
    for fold, (train_idx, validation_idx) in enumerate(splitter.split(np.zeros(len(frame)), strata), start=1):
        if np.intersect1d(train_idx, validation_idx).size or (assignments[validation_idx] != -1).any():
            raise ValueError("Overlapping train/validation indices or repeated validation rows")
        assignments[validation_idx] = fold
    if (assignments < 1).any():
        raise ValueError("Some rows were never assigned to a validation fold")
    return pd.DataFrame({
        "row_index": np.arange(len(frame)),
        "sequence_sha256": [sequence_hash(s) for s in frame.Sequence],
        "label": labels,
        "length": length,
        "sequence_type": sequence_type,
        "stratum": strata,
        "fold": assignments,
    })


def load_folds(dataset, frame=None):
    """Validate the lock and alignment before supplying folds to a trainer."""
    protocol = load_protocol()
    lock = read_json(PROJECT_ROOT / "artifacts" / "protocol_lock.json")
    for relative, expected in lock["file_hashes"].items():
        # Check only the protocol, manifest and saved training folds here;
        # this helper never reads an independent-test CSV.
        path = PROJECT_ROOT / relative
        if sha256_file(path) != expected:
            raise ValueError(f"Locked protocol artifact changed: {path}")
    frame = load_split(dataset) if frame is None else frame
    path = PROJECT_ROOT / "artifacts" / "splits" / f"{dataset}_folds.csv"
    actual = pd.read_csv(path, dtype={"stratum": str})
    expected = make_folds(frame, dataset, protocol)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
    return actual


def fold_indices(dataset, fold, frame=None):
    if fold not in range(1, load_protocol()["n_folds"] + 1):
        raise ValueError("Fold must be 1..5")
    assignments = load_folds(dataset, frame)["fold"].to_numpy()
    return np.flatnonzero(assignments != fold), np.flatnonzero(assignments == fold)


class ResidueDataset:
    """Training-only variable-length input for subsequent residue models.

    Verify the complete immutable cache once at initialization. Per-item reads
    preserve original row indices, never pad or include special tokens.
    """

    def __init__(self, dataset, row_indices=None):
        from src.features import load_residue_means, cache_root
        self.frame = load_split(dataset)
        _, self.provenance = load_residue_means(dataset)
        self.root = cache_root()
        self.indices = np.arange(len(self.frame)) if row_indices is None else np.asarray(row_indices)
        if self.indices.ndim != 1 or not np.issubdtype(self.indices.dtype, np.integer) or (self.indices < 0).any() or (self.indices >= len(self.frame)).any():
            raise ValueError("Invalid training row indices")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        row = int(self.indices[item])
        record = self.frame.iloc[row]
        sequence = record.Sequence
        values = np.load(self.root / "residues" / f"{sequence_hash(sequence)}.npy", allow_pickle=False)
        return {"residue_embeddings": values, "label": int(record.Label), "row_index": row, "sequence": sequence}


def collate_residues(items):
    """Zero padding is explicitly masked; labels and row identity stay aligned."""
    import torch
    if not items:
        raise ValueError("Cannot collate an empty batch")
    lengths = [len(x["sequence"]) for x in items]
    padded = torch.zeros((len(items), max(lengths), 640), dtype=torch.float32)
    mask = torch.zeros((len(items), max(lengths)), dtype=torch.bool)
    for i, (item, length) in enumerate(zip(items, lengths)):
        values = item["residue_embeddings"]
        if values.shape != (length, 640) or not np.isfinite(values).all():
            raise ValueError("Residue batch shape/length mismatch")
        padded[i, :length] = torch.from_numpy(values.copy())
        mask[i, :length] = True
    return {"residue_embeddings": padded, "mask": mask, "lengths": torch.tensor(lengths), "labels": torch.tensor([x["label"] for x in items], dtype=torch.float32), "row_indices": torch.tensor([x["row_index"] for x in items]), "sequences": [x["sequence"] for x in items]}
