"""Build only training descriptors, reusing Combined sequences by exact keys."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from src.data import load_split, load_folds
from src.descriptors import sequence_descriptors, descriptor_folder, descriptor_names, SCHEMA_PATH
import src.descriptors as implementation
from src.utils import PROJECT_ROOT, write_frozen, json_bytes, sha256_file, sequence_order_hash


def main():
    memo = {}
    folder = descriptor_folder()
    folder.mkdir(parents=True, exist_ok=True)
    for dataset in ("Peptide", "Protein", "Combined"):
        frame = load_split(dataset)
        load_folds(dataset, frame)
        reused, values = 0, []
        for sequence in frame.Sequence:
            if sequence in memo:
                reused += 1
            else:
                memo[sequence] = sequence_descriptors(sequence)
            values.append(memo[sequence])
        matrix = np.stack(values)
        path = folder / f"{dataset}_train.npy"
        import io
        stream = io.BytesIO()
        np.save(stream, matrix, allow_pickle=False)
        write_frozen(path, stream.getvalue())
        meta = {"dataset": dataset, "split": "train", "feature_names": descriptor_names(), "shape": list(matrix.shape),
                "array_sha256": sha256_file(path), "schema_sha256": sha256_file(SCHEMA_PATH),
                "implementation_sha256": sha256_file(implementation.__file__), "sequence_order_sha256": sequence_order_hash(frame.Sequence.tolist()),
                "raw_train_sha256": sha256_file(PROJECT_ROOT / "data" / "raw" / dataset / "train.csv"),
                "reused_by_sequence": reused, "labels_used_in_computation": False}
        write_frozen(folder / f"{dataset}_train.json", json_bytes(meta))
        print(f"{dataset}: {matrix.shape}, reused={reused}, finite={np.isfinite(matrix).all()}; train only", flush=True)


if __name__ == "__main__":
    main()
