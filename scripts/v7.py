"""V7 defaults to read-only preflight. Model training requires --train explicitly."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.lean_protocol import VARIANTS, load_lean_config
from src.lean_engine import preflight, run_lean_experiment
from src.utils import write_json, PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["Protein", "Peptide", "Combined", "ALL"], default="Combined")
    parser.add_argument("--model", choices=list(VARIANTS), default="V7_Full")
    parser.add_argument("--config")
    parser.add_argument("--train", action="store_true", help="Explicitly start training; omitted by default")
    parser.add_argument("--fivefold", action="store_true")
    parser.add_argument("--fold", type=int, choices=range(1, 6))
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--device")
    parser.add_argument("--run-dir")
    parser.add_argument("--report", help="Optional preflight JSON output")
    args = parser.parse_args()
    if args.fivefold and args.fold is not None:
        parser.error("Choose --fivefold or --fold")
    if args.train and (not args.run_dir or not (args.fivefold or args.fold)):
        parser.error("--train requires --run-dir and either --fivefold or --fold")
    if not args.train and (args.fivefold or args.fold or args.max_epochs is not None or args.run_dir):
        parser.error("Training flags require --train; omit them for preflight")
    if args.train and args.report:
        parser.error("--report is for preflight")
    if args.train and args.dataset == "ALL":
        parser.error("Train one explicitly named dataset per run directory")
    cfg = load_lean_config(args.model, args.config)
    datasets = ["Protein", "Peptide", "Combined"] if args.dataset == "ALL" else [args.dataset]
    reports = []
    for dataset in datasets:
        if args.train:
            run_lean_experiment(dataset, cfg, args.run_dir, args.fivefold, args.fold or 1, args.max_epochs, args.device)
        else:
            report = preflight(dataset, cfg)
            reports.append(report)
            print(f"{dataset} {args.model}: preflight OK; params={report['trainable_parameters']:,}; "
                  f"descriptors={report['raw_descriptor_dim']} -> {report['model_descriptor_dim']}; optimizer_steps=0", flush=True)
    if args.report:
        write_json(args.report, reports)


if __name__ == "__main__":
    main()
