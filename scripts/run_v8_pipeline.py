"""Authorized V8 ablations -> six-layer Full CV -> locked original-test evaluation."""

import argparse
import os
import subprocess
import sys
import traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
from src.utils import read_json, write_json, sha256_file, timestamp


def phase0(output):
    import numpy as np
    import pandas as pd
    from src.data import load_split
    from src.features import read_cached_residues
    from src.v8_data import multilayer_root
    from src.utils import sequence_hash
    rows = []
    for dataset in ("Protein", "Peptide", "Combined"):
        for fold in range(1, 6):
            path = ROOT / "runs/v7_full_20261119_125830" / dataset / f"fold_{fold}/result.json"
            result = read_json(path)
            anchor = result["anchor_logit_std"]
            rows.append({"dataset": dataset, "fold": fold, "anchor_std": anchor,
                "descriptor_std": result["desc_delta_std"], "local_std": result["local_delta_std"],
                "descriptor_anchor_std_ratio": result["desc_delta_std"] / max(anchor, 1e-12),
                "local_anchor_std_ratio": result["local_delta_std"] / max(anchor, 1e-12)})
    pd.DataFrame(rows).to_csv(output / "v7_branch_amplitude_audit.csv", index=False)
    frame = load_split("Combined")
    examples = []
    for index in np.linspace(0, len(frame) - 1, 32, dtype=int):
        sequence = frame.iloc[index].Sequence
        old, _ = read_cached_residues(sequence)
        new = np.load(multilayer_root() / "residues" / f"{sequence_hash(sequence)}.npy", mmap_mode="r", allow_pickle=False)[-1].astype(np.float32)
        difference = new - old
        examples.append({"row_index": int(index), "max_abs_difference": float(np.max(np.abs(difference))),
                         "rmse": float(np.sqrt(np.mean(difference.astype(np.float64) ** 2)))})
    write_json(output / "cache_precision_audit.json", {"scope": "32 training sequences only",
        "comparison": "V8 layer30 fp16 storage converted to fp32 versus V7 layer30 fp32 cache", "examples": examples})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "status.json").exists():
        raise FileExistsError("Preserve prior pipeline state; do not launch a duplicate worker")
    jobs = [(variant, dataset) for variant in ("V8_A0", "V8_A1", "V8_A2", "V8_Full")
            for dataset in ("Protein", "Peptide", "Combined")]
    state = {"status": "starting", "started_at": timestamp(), "jobs": [list(job) for job in jobs],
             "completed": [], "formal_test_variant": "V8_Full", "historical_test_feedback_disclosed": True}
    write_json(output / "status.json", state)
    def command(arguments):
        print(f"{timestamp()} EXEC {' '.join(arguments)}", flush=True)
        subprocess.run([sys.executable, "-u", *arguments], cwd=ROOT, check=True)
    try:
        from src.v8_protocol import load_v8_config
        from src.v8_data import multilayer_root
        if not (multilayer_root() / "indices/Combined_train.json").is_file():
            raise RuntimeError("Finish the separate training-only six-layer cache extraction first")
        write_json(output / "plan.json", {"created_at": timestamp(),
            "configs": {variant: load_v8_config(variant) for variant in ("V8_A0", "V8_A1", "V8_A2", "V8_Full")},
            "fixed_test_variant": "V8_Full", "test_dataset_selection": "all three original tests",
            "model_selection_from_test": False, "calibration_scope": "disjoint inner holdout", "source_sha256": sha256_file(__file__)})
        phase0(output)
        for variant, dataset in jobs:
            state.update(status="training", current_model=variant, current_dataset=dataset, updated_at=timestamp())
            write_json(output / "status.json", state)
            folder = output / variant / dataset
            command(["scripts/v8.py", "--train", "--model", variant, "--dataset", dataset,
                     "--device", "cuda", "--run-dir", str(folder)])
            if read_json(folder / "summary.json")["folds"] != [1, 2, 3, 4, 5]:
                raise RuntimeError("Incomplete V8 CV run")
            state["completed"].append([variant, dataset])
            write_json(output / "status.json", state)
        evaluation = output / "original_test"
        state.update(status="freezing_before_test", updated_at=timestamp())
        write_json(output / "status.json", state)
        command(["scripts/v8_final_evaluation.py", "--phase", "lock", "--training-root", str(output), "--output", str(evaluation)])
        state.update(status="extracting_test_features", updated_at=timestamp())
        write_json(output / "status.json", state)
        command(["scripts/extract_v8_embeddings.py", "--split", "test", "--test-lock", str(evaluation / "evaluation_lock.json"), "--device", "cuda"])
        state.update(status="evaluating_original_tests", updated_at=timestamp())
        write_json(output / "status.json", state)
        command(["scripts/v8_final_evaluation.py", "--phase", "evaluate", "--training-root", str(output), "--output", str(evaluation), "--device", "cuda"])
        state.update(status="completed", completed_at=timestamp(), current_model=None, current_dataset=None)
        write_json(output / "status.json", state)
        print(f"{timestamp()} V8 PIPELINE TRAINING AND TEST COMPLETE", flush=True)
    except BaseException as error:
        state.update(status="failed", failed_at=timestamp(), error=str(error))
        write_json(output / "status.json", state)
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
