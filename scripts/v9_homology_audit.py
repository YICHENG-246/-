"""Training/test homology audit using CD-HIT-2D at 90%, 80%, and 40% identity."""

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from src.utils import PROJECT_ROOT as ROOT, write_json

CDHIT = "/tmp/cd-hit-user/root/usr/bin/cd-hit-2d"


def wsl_path(path):
    resolved = Path(path).resolve()
    drive = resolved.drive.rstrip(":").lower()
    tail = str(resolved)[len(resolved.drive):].replace("\\", "/")
    return f"/mnt/{drive}{tail}"


def write_fasta(path, prefix, sequences):
    with path.open("w", encoding="ascii", newline="\n") as stream:
        for i, sequence in enumerate(sequences):
            stream.write(f">{prefix}_{i}\n{sequence}\n")


def unmatched_query_ids(path):
    return {line[1:].split()[0] for line in path.read_text(encoding="ascii").splitlines() if line.startswith(">")}


def run_dataset(dataset, output):
    train = pd.read_csv(ROOT / "data/raw" / dataset / "train.csv")
    test = pd.read_csv(ROOT / "data/raw" / dataset / "test.csv")
    folder = output / dataset
    folder.mkdir(parents=True, exist_ok=True)
    train_fasta, test_fasta = folder / "train.fasta", folder / "test.fasta"
    write_fasta(train_fasta, "train", train.Sequence.tolist())
    write_fasta(test_fasta, "test", test.Sequence.tolist())
    identities = {}
    for threshold, word in ((0.9, 5), (0.8, 5), (0.4, 2)):
        prefix = folder / f"cdhit2d_{int(threshold * 100)}"
        args = [CDHIT, "-i", wsl_path(train_fasta), "-i2", wsl_path(test_fasta), "-o", wsl_path(prefix),
                "-c", str(threshold), "-n", str(word), "-G", "1", "-g", "1", "-p", "1", "-d", "0",
                "-aS", "0.8", "-aL", "0.8", "-M", "6000", "-T", "4"]
        result = subprocess.run(["wsl.exe", "-d", "Ubuntu", "--", *args], capture_output=True,
                                text=True, encoding="utf-8", errors="replace")
        if result.returncode != 0:
            raise RuntimeError(f"CD-HIT-2D failed at {threshold:.0%}: {result.stderr[-1500:]}")
        clusters = Path(str(prefix) + ".clstr")
        if not clusters.exists():
            raise FileNotFoundError(f"CD-HIT-2D cluster report missing: {clusters}")
        unmatched = unmatched_query_ids(prefix)
        identities[threshold] = {i for i in range(len(test)) if f"test_{i}" not in unmatched}
    rows = []
    for i, row in test.iterrows():
        record = {"test_row": int(i), "label": int(row.Label), "sequence_length": len(row.Sequence)}
        for threshold in (0.9, 0.8, 0.4):
            record[f"train_match_ge_{int(threshold * 100)}pct"] = i in identities[threshold]
            record[f"reported_identity_at_{int(threshold * 100)}pct"] = None
        rows.append(record)
    table = pd.DataFrame(rows)
    table.to_csv(folder / "test_train_homology.csv", index=False)
    summary = {"dataset": dataset, "program": "CD-HIT-2D 4.8.1", "identity_definition": "global identity divided by shorter sequence length",
        "alignment_coverage": {"shorter_sequence": 0.8, "longer_sequence": 0.8},
        "n_train": len(train), "n_test": len(test),
        "test_fraction_with_train_match": {f"at_least_{int(t*100)}pct": float(table[f"train_match_ge_{int(t*100)}pct"].mean()) for t in (0.9, 0.8, 0.4)},
        "matched_test_counts": {f"at_least_{int(t*100)}pct": int(table[f"train_match_ge_{int(t*100)}pct"].sum()) for t in (0.9, 0.8, 0.4)},
        "match_counts_derived_from_unmatched_query_output": True,
        "exact_best_match_identity_not_reported_by_cd_hit_2d": True}
    write_json(folder / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = {d: run_dataset(d, args.output.resolve()) for d in ("Protein", "Peptide", "Combined")}
    write_json(args.output / "summary.json", summaries)
    print(summaries)


if __name__ == "__main__":
    main()
