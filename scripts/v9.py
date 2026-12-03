"""V9 training-only entry point. Never loads an independent test split."""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import count_parameters
from src.v9_engine import run_v9_experiment
from src.v9_protocol import VARIANTS, build_v9_model, load_v9_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=VARIANTS, default="V9_Anchor")
    parser.add_argument("--dataset", choices=["Protein", "Peptide", "Combined"], default="Protein")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--fold", type=int, choices=range(1, 6))
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cfg = load_v9_config(args.model)
    if not args.train:
        print(f"{args.model}: trainable_parameters={count_parameters(build_v9_model(cfg))[1]:,}")
        return
    if args.run_dir is None:
        parser.error("--train requires --run-dir")
    run_v9_experiment(args.dataset, cfg, args.run_dir, args.device,
                      [args.fold] if args.fold else [1, 2, 3, 4, 5], args.max_epochs)


if __name__ == "__main__":
    main()
