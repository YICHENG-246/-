"""Deterministic sequence-only descriptors; no label or fitted statistic input."""

from functools import lru_cache
import numpy as np

from src.utils import PROJECT_ROOT, read_json, sha256_file, sequence_order_hash

SCHEMA_PATH = PROJECT_ROOT / "configs" / "descriptors.json"


@lru_cache(maxsize=1)
def descriptor_schema():
    cfg = read_json(SCHEMA_PATH)
    if len(cfg["amino_acid_order"]) != 20 or len(cfg["statistics"]) != 12 or cfg["dimension"] != 432:
        raise ValueError("Unexpected descriptor schema")
    return cfg


def descriptor_names():
    cfg = descriptor_schema()
    order = cfg["amino_acid_order"]
    return [f"AAC_{a}" for a in order] + [f"DPC_{a}{b}" for a in order for b in order] + cfg["statistics"]


def sequence_descriptors(sequence):
    cfg = descriptor_schema()
    order = cfg["amino_acid_order"]
    if not sequence or not set(sequence) <= set(order):
        raise ValueError("Descriptors require a nonempty canonical sequence")
    length = len(sequence)
    codes = np.array([order.index(a) for a in sequence], dtype=np.int64)
    aac = np.bincount(codes, minlength=20).astype(np.float64) / length
    pairs = np.zeros(400, dtype=np.float64)
    if length > 1:
        pairs = np.bincount(20 * codes[:-1] + codes[1:], minlength=400).astype(np.float64) / (length - 1)
    fraction = lambda group: sum(a in group for a in sequence) / length
    cysteines = np.flatnonzero(np.array(list(sequence)) == "C")
    gaps = np.diff(cysteines) / max(length - 1, 1)
    width = cfg["terminal_window"]
    terminal = sorted(set(range(min(length, width))) | set(range(max(0, length - width), length)))
    statistics = [np.log1p(length), fraction("C"), fraction(cfg["positive_group"]), fraction(cfg["negative_group"]),
                  fraction(cfg["charge_balance_positive_group"]) - fraction(cfg["negative_group"]),
                  fraction(cfg["hydrophobic_group"]), fraction(cfg["aromatic_group"]), fraction(cfg["polar_group"]),
                  fraction(cfg["flexible_group"]), float(gaps.mean()) if len(gaps) else 0.,
                  float(gaps.std()) if len(gaps) else 0., sum(sequence[i] == "C" for i in terminal) / len(terminal)]
    return np.concatenate([aac, pairs, statistics]).astype(np.float32)


def descriptor_folder():
    return PROJECT_ROOT / "cache" / descriptor_schema()["cache_version"]


def load_descriptors(dataset, frame):
    folder = descriptor_folder()
    meta_path = folder / f"{dataset}_train.json"
    path = folder / f"{dataset}_train.npy"
    meta = read_json(meta_path)
    if meta["schema_sha256"] != sha256_file(SCHEMA_PATH) or meta["implementation_sha256"] != sha256_file(__file__):
        raise ValueError("Descriptor definition changed; use an explicit new cache version")
    if meta["array_sha256"] != sha256_file(path) or meta["sequence_order_sha256"] != sequence_order_hash(frame.Sequence.tolist()):
        raise ValueError("Descriptor content/order mismatch")
    if meta["raw_train_sha256"] != sha256_file(PROJECT_ROOT / "data" / "raw" / dataset / "train.csv"):
        raise ValueError("Descriptor raw data mismatch")
    values = np.load(path, allow_pickle=False)
    if values.shape != (len(frame), 432) or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError("Invalid descriptor array")
    if meta["feature_names"] != descriptor_names():
        raise ValueError("Descriptor column order mismatch")
    return values, {"metadata_path": str(meta_path), "metadata_sha256": sha256_file(meta_path), "array_sha256": meta["array_sha256"], "schema_sha256": meta["schema_sha256"]}
