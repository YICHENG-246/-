"""Create byte-identical local dataset snapshots; never overwrite changes."""

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import frame_summary, read_dataset_csv
from src.utils import PROJECT_ROOT, json_bytes, load_protocol, sha256_file, write_frozen


def main():
    protocol = load_protocol()
    source = (PROJECT_ROOT / protocol["source_project"]).resolve()
    manifest = {"schema_version": 1, "datasets": {}, "resources": {}}
    # Validate all inputs first, before creating any snapshots.
    prepared = []
    for dataset in protocol["datasets"]:
        manifest["datasets"][dataset] = {}
        for split in ("train", "test"):
            original = source / "Dataset" / dataset / f"{split}.csv"
            frame = read_dataset_csv(original, dataset, protocol)
            summary = frame_summary(frame)
            for key, expected in protocol["datasets"][dataset][split].items():
                if summary[key] != expected:
                    raise ValueError(f"Unexpected {dataset}/{split} {key}")
            relative = f"{protocol['raw_data_dir']}/{dataset}/{split}.csv"
            record = {"source_path": f"../BiToxNet/Dataset/{dataset}/{split}.csv", "snapshot_path": relative, "sha256": sha256_file(original), **summary}
            manifest["datasets"][dataset][split] = record
            prepared.append((original, PROJECT_ROOT / relative))
        # Stage 2 can reuse these resources; do not load test features here.
        for name in ("esm_train.csv", "esm_train.json"):
            feature = source / "Derived" / dataset / name
            if not feature.is_file():
                raise FileNotFoundError(feature)
            manifest["resources"][f"{dataset}/{name}"] = {"path": f"../BiToxNet/Derived/{dataset}/{name}", "sha256": sha256_file(feature)}
    manifest_path = PROJECT_ROOT / "artifacts" / "data_manifest.json"
    if manifest_path.exists() and manifest_path.read_bytes() != json_bytes(manifest):
        raise ValueError("Existing data manifest differs; investigate instead of overwriting")
    for original, target in prepared:
        write_frozen(target, original.read_bytes())
        print(f"Ready: {target.relative_to(PROJECT_ROOT)}", flush=True)
    write_frozen(manifest_path, json_bytes(manifest))
    for name in ("cache", "runs", "artifacts/splits", "docs"):
        (PROJECT_ROOT / name).mkdir(parents=True, exist_ok=True)
    for name in ("TASK3_PROJECT_BRIEF_FOR_AI.md", "TASK3_LITERATURE_REVIEW.md"):
        # Documentation is a dated planning snapshot, separate from live protocol.
        original = PROJECT_ROOT.parent / name
        target = PROJECT_ROOT / "docs" / name
        if not target.exists():
            shutil.copyfile(original, target)
    print("Prepared six exact dataset snapshots and training-feature references.", flush=True)


if __name__ == "__main__":
    main()
