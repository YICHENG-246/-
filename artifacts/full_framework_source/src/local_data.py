"""Fixed residue attributes and an in-memory, verified training dataset."""

from functools import lru_cache
import numpy as np
import torch

from src.data import ResidueDataset, collate_residues
from src.features import read_cached_residues
from src.utils import PROJECT_ROOT, read_json

PROPERTIES_PATH = PROJECT_ROOT / "configs" / "residue_properties.json"


@lru_cache(maxsize=1)
def property_table():
    cfg = read_json(PROPERTIES_PATH)
    order = cfg["amino_acid_order"]
    if len(order) != 20 or set(order) != set(cfg["zscale"]) or any(len(v) != 5 for v in cfg["zscale"].values()):
        raise ValueError("Invalid fixed Z-scale table")
    return cfg


def residue_attributes(sequence):
    cfg = property_table()
    lookup = {aa: i + 1 for i, aa in enumerate(cfg["amino_acid_order"])}
    if not sequence or not set(sequence) <= set(lookup):
        raise ValueError("Expected nonempty canonical amino acid sequence")
    ids = np.array([lookup[aa] for aa in sequence], dtype=np.int64)
    attributes = np.zeros((len(sequence), 8), dtype=np.float32)
    attributes[:, :5] = np.asarray([cfg["zscale"][aa] for aa in sequence], dtype=np.float32)
    attributes[:, 5] = [aa == "C" for aa in sequence]
    denominator = max(len(sequence) - 1, 1)
    attributes[:, 6] = np.arange(len(sequence)) / denominator
    attributes[:, 7] = np.arange(len(sequence) - 1, -1, -1) / denominator
    return ids, attributes


def collate_local(items):
    batch = collate_residues(items)
    size, length = batch["mask"].shape
    batch["aa_ids"] = torch.zeros(size, length, dtype=torch.long)
    batch["residue_attributes"] = torch.zeros(size, length, 8, dtype=torch.float32)
    for i, item in enumerate(items):
        ids, attributes = residue_attributes(item["sequence"])
        batch["aa_ids"][i, :len(ids)] = torch.from_numpy(ids)
        batch["residue_attributes"][i, :len(ids)] = torch.from_numpy(attributes)
    return batch


class LocalTrainingDataset(ResidueDataset):
    """Load verified frozen arrays once per dataset, shared by all five folds."""
    def __init__(self, dataset):
        super().__init__(dataset)
        self.arrays = []
        # Validation includes file hashes and every row's frozen index mapping.
        for sequence in self.frame.Sequence:
            values, _ = read_cached_residues(sequence)
            self.arrays.append(values)

    def __getitem__(self, item):
        row = int(self.indices[item])
        record = self.frame.iloc[row]
        return {"residue_embeddings": self.arrays[row], "label": int(record.Label), "row_index": row, "sequence": record.Sequence}
