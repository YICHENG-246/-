"""Dedicated V8 entry point; training requires --train explicitly."""

import argparse
import os
import sys
from pathlib import Path
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.v8_protocol import load_v8_config, build_v8_model, VARIANTS
from src.v8_engine import run_v8_experiment
from src.models import count_parameters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=VARIANTS, default="V8_Full")
    parser.add_argument("--dataset", choices=["Protein", "Peptide", "Combined"], default="Combined")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--run-dir")
    parser.add_argument("--fold", type=int, choices=range(1, 6))
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cfg = load_v8_config(args.model)
    if args.train:
        if not args.run_dir:
            parser.error("--train requires a new --run-dir")
        run_v8_experiment(args.dataset, cfg, args.run_dir, args.device,
                          [args.fold] if args.fold else [1, 2, 3, 4, 5], args.max_epochs)
    else:
        print(f"{args.model}: params={count_parameters(build_v8_model(cfg))[1]:,}; no training")


if __name__ == "__main__":
    main()
