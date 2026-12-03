"""Read-only single-/six-layer cache views, with shared masked collation."""

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from src.data import load_split, load_folds
from src.descriptors import load_descriptors, sequence_descriptors
from src.features import cache_root, read_cached_residues, EMBEDDING_CONFIG
from src.local_data import collate_local, residue_attributes
from src.lean_protocol import JointStratifiedSampler
from src.utils import PROJECT_ROOT as ROOT, read_json, sha256_file, sequence_hash, sequence_order_hash

V8_EMBEDDING_CONFIG = ROOT / "configs/v8_embedding.json"


def multilayer_root():
    return ROOT / "cache" / read_json(V8_EMBEDDING_CONFIG)["cache_version"]


class V8Dataset:
    def __init__(self, dataset, layers=1, split="train"):
        if layers not in (1, 6) or split not in ("train", "test"):
            raise ValueError("V8 supports one or six layers and explicit train/test splits")
        self.frame, self.layers, self.dataset, self.split = load_split(dataset, split), layers, dataset, split
        if split == "train":
            load_folds(dataset, self.frame)
            self.descriptors, descriptor_provenance = load_descriptors(dataset, self.frame)
        else:
            self.descriptors = np.stack([sequence_descriptors(s) for s in self.frame.Sequence])
            descriptor_provenance = {"definition": "raw sequence-only 432 descriptors, no test fitting"}
        self.root = cache_root() if layers == 1 else multilayer_root()
        index_path = self.root / "indices" / f"{dataset}_{split}.json"
        index = read_json(index_path)
        if index["dataset"] != dataset or index["split"] != split or not index["complete"]:
            raise ValueError("Incomplete/mismatched V8 input index")
        raw_path = ROOT / "data/raw" / dataset / f"{split}.csv"
        key = f"raw_{split}_sha256" if layers == 1 else "raw_csv_sha256"
        if index[key] != sha256_file(raw_path):
            raise ValueError("V8 input CSV changed")
        config = EMBEDDING_CONFIG if layers == 1 else V8_EMBEDDING_CONFIG
        key = "embedding_config_sha256" if layers == 1 else "config_sha256"
        if index[key] != sha256_file(config):
            raise ValueError("V8 input feature configuration changed")
        if index["sequence_order_sha256"] != sequence_order_hash(self.frame.Sequence.tolist()) or len(index["rows"]) != len(self.frame):
            raise ValueError("V8 input sequence order mismatch")
        self.paths, self.arrays = [], []
        self.device_cache = None
        for row, sequence in enumerate(self.frame.Sequence):
            digest = sequence_hash(sequence)
            path = self.root / "residues" / f"{digest}.npy"
            entry = index["rows"][row]
            if entry["row_index"] != row or entry["sequence_sha256"] != digest or entry["array_sha256"] != sha256_file(path):
                raise ValueError("V8 cache row/hash mismatch")
            if layers == 1:
                values, _ = read_cached_residues(sequence)
                self.arrays.append(values)
            else:
                meta = read_json(path.with_suffix(".json"))
                if meta["config_sha256"] != sha256_file(config) or meta["layers"] != [6, 12, 18, 24, 27, 30]:
                    raise ValueError("Wrong multilayer cache schema")
                values = np.load(path, mmap_mode="r", allow_pickle=False)
                if values.shape != (6, len(sequence), 640) or values.dtype != np.float16 or not np.isfinite(values).all():
                    raise ValueError("Invalid multilayer cache array")
            self.paths.append(path)
        self.provenance = {"dataset": dataset, "split": split, "layers": layers,
            "index_sha256": sha256_file(index_path), "csv_sha256": sha256_file(raw_path),
            "embedding_config_sha256": sha256_file(config), "descriptors": descriptor_provenance}

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        record = self.frame.iloc[index]
        values = (self.device_cache[index][0] if self.device_cache is not None else
                  self.arrays[index] if self.layers == 1 else np.load(self.paths[index], mmap_mode="r", allow_pickle=False))
        item = {"sequence": record.Sequence, "label": int(record.Label), "row_index": index,
                "residue_embeddings": values, "global_descriptors": self.descriptors[index]}
        if self.device_cache is not None:
            item["aa_ids"], item["residue_attributes"] = self.device_cache[index][1:]
        return item

    def prepare_device_cache(self, device):
        """Move immutable arrays to CUDA if sufficient inference/training room remains.

        Values, order, dtype conversion, padding and arithmetic are unchanged.
        """
        if device.type != "cuda":
            return False
        lengths = self.frame.Sequence.str.len()
        needed = int(lengths.sum()) * 640 * (4 if self.layers == 1 else 12)
        padded = 16 * self.layers * int(lengths.max()) * 640 * 4
        free, _ = torch.cuda.mem_get_info(device)
        if needed > .6 * free or free - needed < 2 * padded + 1024**3:
            return False
        cache = []
        try:
            for index, sequence in enumerate(self.frame.Sequence):
                values = self.arrays[index] if self.layers == 1 else np.load(self.paths[index], allow_pickle=False)
                ids, attributes = residue_attributes(sequence)
                cache.append((torch.from_numpy(np.array(values, copy=True)).to(device),
                              torch.from_numpy(ids).to(device), torch.from_numpy(attributes).to(device)))
        except torch.cuda.OutOfMemoryError:
            cache.clear()
            torch.cuda.empty_cache()
            return False
        self.device_cache = cache
        self.arrays = []
        return True


def collate_v8(items):
    if isinstance(items[0]["residue_embeddings"], torch.Tensor):
        return collate_v8_device(items)
    multi = items[0]["residue_embeddings"].ndim == 3
    if any((item["residue_embeddings"].ndim == 3) != multi for item in items):
        raise ValueError("Cannot mix single- and multilayer inputs")
    proxies = [dict(item, residue_embeddings=np.asarray(item["residue_embeddings"][-1] if multi else item["residue_embeddings"], dtype=np.float32)) for item in items]
    batch = collate_local(proxies)
    if multi:
        b, length = batch["mask"].shape
        layers = items[0]["residue_embeddings"].shape[0]
        output = torch.zeros(b, layers, length, 640, dtype=torch.float32)
        for i, item in enumerate(items):
            values = item["residue_embeddings"]
            if values.shape != (layers, len(item["sequence"]), 640):
                raise ValueError("Multilayer item length/shape mismatch")
            output[i, :, :len(item["sequence"])] = torch.from_numpy(np.array(values, dtype=np.float32, copy=True))
        batch["residue_embeddings"] = output
    batch["global_descriptors"] = torch.from_numpy(np.stack([item["global_descriptors"] for item in items]).astype(np.float32))
    return batch


def collate_v8_device(items):
    device = items[0]["residue_embeddings"].device
    lengths = [len(item["sequence"]) for item in items]
    multi = items[0]["residue_embeddings"].ndim == 3
    size, length = len(items), max(lengths)
    layers = items[0]["residue_embeddings"].shape[0] if multi else 1
    embeddings = torch.zeros((size, layers, length, 640) if multi else (size, length, 640), device=device)
    mask = torch.zeros(size, length, dtype=torch.bool, device=device)
    ids = torch.zeros(size, length, dtype=torch.long, device=device)
    attributes = torch.zeros(size, length, 8, device=device)
    for i, item in enumerate(items):
        if multi:
            embeddings[i, :, :lengths[i]] = item["residue_embeddings"]
        else:
            embeddings[i, :lengths[i]] = item["residue_embeddings"]
        mask[i, :lengths[i]] = True
        ids[i, :lengths[i]] = item["aa_ids"]
        attributes[i, :lengths[i]] = item["residue_attributes"]
    return {"residue_embeddings": embeddings, "mask": mask, "aa_ids": ids,
        "residue_attributes": attributes, "lengths": torch.tensor(lengths),
        "labels": torch.tensor([item["label"] for item in items], dtype=torch.float32),
        "row_indices": torch.tensor([item["row_index"] for item in items]),
        "sequences": [item["sequence"] for item in items],
        "global_descriptors": torch.from_numpy(np.stack([item["global_descriptors"] for item in items]).astype(np.float32)).to(device)}


def v8_loader(dataset, indices, batch_size, training=False, seed=42):
    indices = [int(i) for i in indices]
    subset = Subset(dataset, indices)
    sampler = None
    if training:
        frame = dataset.frame.iloc[indices]
        sampler = JointStratifiedSampler([f"{y}_{int(len(s) <= 50)}" for y, s in zip(frame.Label, frame.Sequence)], seed)
    return DataLoader(subset, batch_size=batch_size, sampler=sampler, shuffle=False, num_workers=0, collate_fn=collate_v8)
