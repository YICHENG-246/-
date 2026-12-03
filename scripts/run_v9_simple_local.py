"""Train the V9 simple local residual variants under the locked nested-CV protocol.

Training-only: the independent test split is never opened by this script.
Each (variant, dataset) run is a complete five-outer-fold nested-CV experiment,
so the standard V9 final-evaluation lock can consume it directly.
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import PROJECT_ROOT as ROOT, timestamp, write_json
from src.v9_engine import run_v9_experiment
from src.v9_protocol import load_v9_config

DATASETS = ("Protein", "Peptide", "Combined")
VARIANTS = ("V9_LocalSimple", "V9_GatedLocal", "V9_NoMask", "V9_NoScaler")
SUFFIX = "20261201v2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    plan = [{"variant": v, "dataset": d, "run_dir": f"v9_nestedcv_{v}_{d}_{SUFFIX}"}
            for v in args.variants for d in args.datasets]
    write_json(ROOT / "artifacts" / f"v9_simple_local_run_manifest_{SUFFIX}.json",
               {"created": timestamp(), "independent_test_loaded": False, "runs": plan})
    if args.dry_run:
        for item in plan:
            print(item["variant"], item["dataset"], item["run_dir"])
        return

    for index, item in enumerate(plan, 1):
        run_dir = ROOT / "runs" / item["run_dir"]
        if run_dir.exists() and not (run_dir / "summary.json").is_file():
            print(f"{timestamp()} REMOVE incomplete {item['run_dir']}", flush=True)
            shutil.rmtree(run_dir)
        if run_dir.exists() and any(run_dir.iterdir()):
            print(f"{timestamp()} SKIP complete {item['run_dir']}", flush=True)
            continue
        cfg = load_v9_config(item["variant"])
        cfg["ablation_id"] = f"simple_local_residual_{'gated' if item['variant'] == 'V9_GatedLocal' else 'plain'}"
        cfg["research_note"] = (
            "Staged local-residual ablation. Anchor path and training protocol are unchanged; "
            "a minimal depthwise kernel-5 local branch with masked mean/max pooling feeds a "
            "zero-initialized scalar correction (optionally gated by normalized log length and "
            "the anchor hidden summary)."
        )
        started = time.monotonic()
        print(f"{timestamp()} START {index}/{len(plan)} {item['variant']} {item['dataset']}", flush=True)
        run_v9_experiment(item["dataset"], cfg, run_dir, "cuda", folds_to_run=(1, 2, 3, 4, 5))
        print(f"{timestamp()} DONE {item['run_dir']} seconds={time.monotonic() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
