"""Run the controlled Anchor head ablation matched to the V9_Std classifier."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import PROJECT_ROOT as ROOT
from src.v9_engine import run_v9_experiment
from src.v9_protocol import load_v9_config


def main():
    for dataset in ("Protein", "Peptide", "Combined"):
        config = load_v9_config("V9_Anchor")
        config["ablation_id"] = "Anchor_1Hidden_matched_to_Std_head"
        config["model_params"].update(anchor_hidden_dims=[128], dropout=.4)
        config["training"]["anchor_weight_decay"] = .001
        config["research_note"] = (
            "Controlled module ablation: 640-d mean input with the same 128-hidden-unit, "
            "dropout=.4, weight_decay=.001 classifier as V9_Std. Compare with V9_Std to isolate the std feature.")
        run = ROOT / "runs" / f"v9_ablation_anchor1h_{dataset}_20261201"
        run_v9_experiment(dataset, config, run, "cuda")
        print(f"COMPLETED {dataset}: {run}", flush=True)


if __name__ == "__main__":
    main()
