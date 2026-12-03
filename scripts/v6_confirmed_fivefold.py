"""Run a new V6 fivefold only if the prewritten three-seed gate is met."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.full_engine import load_full_config, run_full_experiment, verify_full_run

DEV = ROOT / "runs" / "v6_controlled_20261118" / "Combined"
OUT = ROOT / "runs" / "v6_confirmed_c5_20261118"
SEEDS = (42, 2026, 3407)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exploratory-fivefold", action="store_true",
                        help="Run the user-requested unified fivefold while disclosing a missed confirmation threshold")
    args = parser.parse_args()
    paired = []
    for seed in SEEDS:
        baseline = json.loads((DEV / "full" / f"seed{seed}" / "result.json").read_text(encoding="utf-8"))
        candidate = json.loads((DEV / "c5" / f"seed{seed}" / "result.json").read_text(encoding="utf-8"))
        paired.append(candidate["validation"]["auc"] - baseline["validation"]["auc"])
    mean_delta = sum(paired) / len(paired)
    criterion_met = all(delta > 0 for delta in paired) and mean_delta >= 0.005
    decision = {"candidate": "c5", "paired_auc_deltas": paired, "mean_delta": mean_delta,
                "all_seeds_positive": all(delta > 0 for delta in paired),
                "threshold": 0.005, "confirmation_criterion_met": criterion_met,
                "exploratory_fivefold_override": args.exploratory_fivefold,
                "run_fivefold": criterion_met or args.exploratory_fivefold,
                "independent_test_used": False}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(decision, flush=True)
    if not decision["run_fivefold"]:
        return
    cfg = load_full_config("V6_routed")
    cfg["training"]["learning_rate"] = 3e-4
    cfg["training"]["weight_decay"] = 1e-2
    cfg["model_params"]["dropout"] = 0.3
    for dataset in ("Protein", "Peptide", "Combined"):
        path = OUT / dataset
        if not (path / "summary.json").exists():
            run_full_experiment(dataset, cfg, fivefold=True, run_dir=path)
        verify_full_run(path)


if __name__ == "__main__":
    main()
