"""Extract train-only float32 ESM2 residue caches; resumable by sequence hash."""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import PROJECT_ROOT, read_json, sha256_file, sequence_hash, sequence_order_hash, write_json, write_frozen, json_bytes, timestamp

os.environ.setdefault("HF_HOME", str(PROJECT_ROOT.parent / ".hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
import numpy as np
from transformers import AutoTokenizer, EsmModel
from src.data import load_split, load_folds
from src.features import EMBEDDING_CONFIG, embedding_config, cache_root, window_spans, merge_windows, read_cached_residues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["Protein", "Peptide", "Combined", "ALL"], default="ALL")
    parser.add_argument("--smoke", action="store_true", help="First, shortest and longest rows; a separate incomplete index")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()
    cfg = embedding_config()
    model_dir = (PROJECT_ROOT / cfg["model_path"]).resolve()
    if sha256_file(model_dir / "model.safetensors") != cfg["weights_sha256"]:
        raise ValueError("ESM2 weights hash mismatch")
    model_file_hashes = {p.name: sha256_file(p) for p in sorted(model_dir.iterdir()) if p.is_file()}
    cache = cache_root()
    cache.mkdir(parents=True, exist_ok=True)
    extraction_lock = {"embedding_config_sha256": sha256_file(EMBEDDING_CONFIG), "model_file_hashes": model_file_hashes, "torch": str(torch.__version__)}
    write_frozen(cache / "extraction_lock.json", json_bytes(extraction_lock))
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    torch.set_num_threads(2)
    # Disable TF32 so the locked float32 feature definition is explicit.
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = EsmModel.from_pretrained(str(model_dir), local_files_only=True, add_pooling_layer=False).float().to(device).eval()
    model.requires_grad_(False)
    if model.config.hidden_size != cfg["hidden_size"]:
        raise ValueError("Unexpected hidden size")
    datasets = ["Peptide", "Protein", "Combined"] if args.dataset == "ALL" else [args.dataset]
    print(f"Frozen ESM2; device={device}; windows={cfg['window_size']}/{cfg['stride']}; float32; train only", flush=True)
    for dataset in datasets:
        started = time.monotonic()
        frame = load_split(dataset)
        load_folds(dataset, frame)
        selected = sorted({0, int(frame.Sequence.str.len().idxmin()), int(frame.Sequence.str.len().idxmax())}) if args.smoke else list(range(len(frame)))
        entries, reused, extracted = [], 0, 0
        for number, row in enumerate(selected, start=1):
            sequence = frame.Sequence.iloc[row]
            key = sequence_hash(sequence)
            folder = cache / "residues"
            array_path, meta_path = folder / f"{key}.npy", folder / f"{key}.json"
            if array_path.exists() and meta_path.exists():
                _, meta = read_cached_residues(sequence, cfg)
                reused += 1
            else:
                spans = window_spans(len(sequence), cfg["window_size"], cfg["stride"])
                arrays = []
                for start, end in spans:
                    batch = tokenizer(sequence[start:end], return_tensors="pt", return_special_tokens_mask=True)
                    special = batch.pop("special_tokens_mask")[0].bool()
                    mask = (batch["attention_mask"][0] == 1) & ~special
                    with torch.inference_mode():
                        hidden = model(**{k: v.to(device) for k, v in batch.items()}).last_hidden_state
                    array = hidden[0, mask.to(device)].float().cpu().numpy()
                    if len(array) != end - start:
                        raise ValueError("Tokenizer/residue alignment mismatch")
                    arrays.append(array)
                values = merge_windows(len(sequence), spans, arrays, cfg["hidden_size"])
                folder.mkdir(parents=True, exist_ok=True)
                temporary = array_path.with_suffix(".partial")
                with temporary.open("wb") as stream:
                    np.save(stream, values, allow_pickle=False)
                temporary.replace(array_path)
                meta = {"sequence_sha256": key, "length": len(sequence), "windows": [list(x) for x in spans], "array_sha256": sha256_file(array_path), "embedding_config_sha256": sha256_file(EMBEDDING_CONFIG), "weights_sha256": cfg["weights_sha256"]}
                write_json(meta_path, meta)
                extracted += 1
            entries.append({"row_index": row, "sequence_sha256": key, "length": len(sequence), "array_sha256": meta["array_sha256"]})
            if number == 1 or number % 50 == 0 or number == len(selected):
                print(f"{dataset}: {number}/{len(selected)}; extracted={extracted}, reused={reused}, seconds={time.monotonic()-started:.1f}", flush=True)
        index = {"dataset": dataset, "split": "train", "complete": not args.smoke, "embedding_config_sha256": sha256_file(EMBEDDING_CONFIG), "raw_train_sha256": sha256_file(PROJECT_ROOT / "data" / "raw" / dataset / "train.csv"), "sequence_order_sha256": sequence_order_hash(frame.Sequence.tolist()), "rows": entries}
        suffix = "_smoke" if args.smoke else ""
        write_frozen(cache / "indices" / f"{dataset}_train{suffix}.json", json_bytes(index))
        write_json(PROJECT_ROOT / "artifacts" / f"embedding_{dataset}{suffix}.json", {"created_at": timestamp(), "dataset": dataset, "status": "passed", "rows": len(entries), "complete": not args.smoke, "extracted": extracted, "reused": reused, "seconds": time.monotonic()-started, "test_loaded": False})


if __name__ == "__main__":
    main()
