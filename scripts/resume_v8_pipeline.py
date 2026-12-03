"""Resume completed V8 jobs unchanged after a preserved native process failure."""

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    state = read_json(output / "status.json")
    state["resumed_at"] = timestamp()
    state["resume_script_sha256"] = sha256_file(__file__)
    def execute(arguments):
        print(f"{timestamp()} EXEC {' '.join(arguments)}", flush=True)
        subprocess.run([sys.executable, "-u", *arguments], cwd=ROOT, check=True)
    try:
        for variant, dataset in state["jobs"]:
            folder = output / variant / dataset
            if [variant, dataset] in state["completed"]:
                summary, provenance = read_json(folder / "summary.json"), read_json(folder / "provenance.json")
                if summary["folds"] != [1, 2, 3, 4, 5]:
                    raise RuntimeError("Cannot reuse incomplete folds")
                for relative, expected in provenance["sources"].items():
                    if sha256_file(ROOT / relative) != expected:
                        raise RuntimeError(f"Cannot reuse changed V8 source: {relative}")
                print(f"{timestamp()} REUSE verified {variant}/{dataset}", flush=True)
                continue
            state.update(status="training", current_model=variant, current_dataset=dataset, updated_at=timestamp())
            write_json(output / "status.json", state)
            execute(["scripts/v8.py", "--train", "--model", variant, "--dataset", dataset,
                     "--device", "cuda", "--run-dir", str(folder)])
            if read_json(folder / "summary.json")["folds"] != [1, 2, 3, 4, 5]:
                raise RuntimeError("Incomplete resumed V8 run")
            state["completed"].append([variant, dataset])
            write_json(output / "status.json", state)
        evaluation = output / "original_test"
        state.update(status="freezing_before_test", updated_at=timestamp())
        write_json(output / "status.json", state)
        execute(["scripts/v8_final_evaluation.py", "--phase", "lock", "--training-root", str(output), "--output", str(evaluation)])
        state.update(status="extracting_test_features", updated_at=timestamp())
        write_json(output / "status.json", state)
        execute(["scripts/extract_v8_embeddings.py", "--split", "test", "--test-lock", str(evaluation / "evaluation_lock.json"), "--device", "cuda"])
        state.update(status="evaluating_original_tests", updated_at=timestamp())
        write_json(output / "status.json", state)
        execute(["scripts/v8_final_evaluation.py", "--phase", "evaluate", "--training-root", str(output), "--output", str(evaluation), "--device", "cuda"])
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
