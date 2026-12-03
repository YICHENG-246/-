"""Select a V9 configuration using completed training CV only."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import read_json, write_json, sha256_file
from src.v9_protocol import select_v9_candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--local-film", type=Path)
    parser.add_argument("--std", type=Path)
    parser.add_argument("--anchor-len", type=Path)
    parser.add_argument("--dataset", choices=["Protein", "Peptide", "Combined"], default="Protein")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    folders = {"V9_Anchor": args.anchor, "V9_AnchorLen": args.anchor_len, "V9_Local": args.local,
               "V9_LocalFiLM": args.local_film, "V9_Std": args.std}
    summaries = {name: read_json(folder / "summary.json") for name, folder in folders.items() if folder}
    for name, summary in summaries.items():
        if summary["model_id"] != name or summary["dataset"] != args.dataset:
            raise ValueError("Selection requires same-dataset CV summaries for the named candidate")
        provenance = read_json(folders[name] / "provenance.json")
        drift = [path for path, digest in provenance["sources"].items()
                 if sha256_file(Path(__file__).resolve().parents[1] / path) != digest]
        if drift:
            raise ValueError(f"Stale source hashes in {name}: {drift}")
    historical = read_json(Path(__file__).resolve().parents[1] /
                           f"runs/{args.dataset}_B0_residue_mean_mlp_seed42/summary.json")["oof_metrics"]["auc"]
    result = select_v9_candidate(summaries, historical)
    result["runs"] = {name: str(folder.resolve()) for name, folder in folders.items() if folder}
    write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
