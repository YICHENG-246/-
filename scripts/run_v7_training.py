"""Run the user-authorized V7_Full fivefold jobs sequentially on CUDA."""

import argparse
import os
import subprocess
import sys
import traceback
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import write_json, read_json, timestamp, sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "status.json").exists():
        raise FileExistsError("Select a new output directory; preserve the existing run")
    state = {"model": "V7_Full", "device": "cuda", "seed": 42,
             "datasets": ["Protein", "Peptide", "Combined"], "n_folds": 5,
             "max_epochs_per_fold": 100, "early_stopping_patience": 15,
             "started_at": timestamp(), "status": "starting", "completed": [],
             "independent_test_enabled": False,
             "orchestrator_sha256": sha256_file(__file__)}
    write_json(output / "status.json", state)
    try:
        environment_code = (
            "import json,torch; from src.engine import collect_environment_snapshot; "
            "assert torch.cuda.is_available(), 'CUDA required'; "
            "print(json.dumps(collect_environment_snapshot(torch.device('cuda'))))"
        )
        snapshot = subprocess.run([sys.executable, "-c", environment_code], cwd=ROOT,
                                  capture_output=True, text=True, encoding="utf-8", check=True)
        import json
        write_json(output / "environment.json", json.loads(snapshot.stdout))
        for dataset in state["datasets"]:
            state.update(status="running", current_dataset=dataset, updated_at=timestamp())
            write_json(output / "status.json", state)
            command = [sys.executable, "-u", str(ROOT / "scripts/v7.py"), "--dataset", dataset,
                       "--model", "V7_Full", "--train", "--fivefold", "--device", "cuda",
                       "--run-dir", str(output / dataset)]
            print(f"{timestamp()} START {dataset}: five folds, CUDA, max 100 epochs/fold", flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
            summary = read_json(output / dataset / "summary.json")
            if summary["folds"] != [1, 2, 3, 4, 5] or summary["independent_test_evaluated"]:
                raise RuntimeError("Unexpected fivefold completion metadata")
            state["completed"].append(dataset)
            state["updated_at"] = timestamp()
            write_json(output / "status.json", state)
            print(f"{timestamp()} COMPLETED {dataset}: OOF AUC={summary['fixed_threshold_metrics']['auc']:.6f}", flush=True)
        state.update(status="completed", completed_at=timestamp(), current_dataset=None)
        write_json(output / "status.json", state)
        print(f"{timestamp()} ALL V7_Full fivefold jobs completed", flush=True)
    except BaseException as error:
        state.update(status="failed", failed_at=timestamp(), error=str(error))
        write_json(output / "status.json", state)
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
