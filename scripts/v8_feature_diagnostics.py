"""Training-only hidden-layer amplitude audit; no model modification or fitting."""

import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.data import load_split
from src.utils import sequence_hash, write_json
from src.v8_data import multilayer_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame = load_split("Combined")
    records = []
    for index in np.linspace(0, len(frame) - 1, 32, dtype=int):
        sequence = frame.iloc[index].Sequence
        values = np.load(multilayer_root() / "residues" / f"{sequence_hash(sequence)}.npy", mmap_mode="r", allow_pickle=False)
        for i, layer in enumerate((6, 12, 18, 24, 27, 30)):
            v = values[i].astype(np.float64)
            records.append({"row_index": int(index), "length": len(sequence), "layer": layer,
                            "rms": float(np.sqrt(np.mean(v * v))), "std": float(v.std())})
    table = pd.DataFrame(records)
    table.to_csv(args.output / "training_layer_amplitudes.csv", index=False)
    summary = table.groupby("layer").rms.agg(["mean", "std", "min", "max"])
    summary.to_csv(args.output / "training_layer_amplitude_summary.csv")
    write_json(args.output / "training_layer_amplitude_audit.json", {"scope": "32 training sequences only",
        "fitting_performed": False, "summary": summary.reset_index().to_dict("records"),
        "interpretation": "Amplitude differences are descriptive; causality of CV differences requires a separate controlled normalization ablation."})
    print(summary.to_string())


if __name__ == "__main__":
    main()
