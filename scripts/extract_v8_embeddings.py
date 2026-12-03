"""Extract a new six-layer frozen ESM2 cache without modifying any V7 cache."""

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_cache"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from transformers import AutoTokenizer, EsmModel
from src.data import load_split, load_folds
from src.features import embedding_config, EMBEDDING_CONFIG, window_spans
from src.utils import read_json, write_json, write_frozen, json_bytes, sha256_file, sequence_hash, sequence_order_hash, timestamp

CONFIG = ROOT / "configs/v8_embedding.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--test-lock", type=Path, help="Required frozen decision lock for explicit test extraction")
    args = parser.parse_args()
    if args.split == "test" and (args.test_lock is None or not args.test_lock.is_file()):
        parser.error("Test extraction requires a previously frozen V8 test lock")
    if args.split == "test":
        decision = read_json(args.test_lock)
        if decision.get("phase") != "v8_frozen_before_test" or decision.get("test_fitting_allowed") is not False:
            raise ValueError("Invalid V8 evaluation lock")
        for relative, expected in decision["file_hashes"].items():
            if sha256_file(ROOT / relative) != expected:
                raise ValueError(f"Frozen V8 artifact changed: {relative}")
    cfg, base = read_json(CONFIG), embedding_config()
    cache = ROOT / "cache" / cfg["cache_version"]
    model_dir = (ROOT / base["model_path"]).resolve()
    if sha256_file(model_dir / "model.safetensors") != base["weights_sha256"]:
        raise ValueError("Frozen ESM2 weights changed")
    lock = {"v8_embedding_config_sha256": sha256_file(CONFIG), "base_config_sha256": sha256_file(EMBEDDING_CONFIG),
            "weights_sha256": base["weights_sha256"], "layers": cfg["layers"], "torch": str(torch.__version__)}
    write_frozen(cache / "extraction_lock.json", json_bytes(lock))
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = EsmModel.from_pretrained(str(model_dir), local_files_only=True, add_pooling_layer=False).float().to(args.device).eval()
    model.requires_grad_(False)
    if model.config.hidden_size != 640 or model.config.num_hidden_layers != 30:
        raise ValueError("Unexpected ESM2 architecture")
    started = time.monotonic()
    for dataset in ("Peptide", "Protein", "Combined"):
        frame = load_split(dataset, args.split)
        if args.split == "train":
            load_folds(dataset, frame)
        entries = []
        for row, sequence in enumerate(frame.Sequence):
            key = sequence_hash(sequence)
            folder = cache / "residues"
            array_path, meta_path = folder / f"{key}.npy", folder / f"{key}.json"
            if array_path.exists() or meta_path.exists():
                if not array_path.exists() or not meta_path.exists():
                    raise ValueError(f"Incomplete V8 cache entry: {key}")
                meta = read_json(meta_path)
                if meta["sequence_sha256"] != key or meta["config_sha256"] != sha256_file(CONFIG) or meta["array_sha256"] != sha256_file(array_path):
                    raise ValueError(f"Invalid V8 cache entry: {key}")
            else:
                spans = window_spans(len(sequence), cfg["window_size"], cfg["stride"])
                summed = np.zeros((6, len(sequence), 640), dtype=np.float32)
                counts = np.zeros(len(sequence), dtype=np.int32)
                for start, end in spans:
                    tokens = tokenizer(sequence[start:end], return_tensors="pt", return_special_tokens_mask=True)
                    special = tokens.pop("special_tokens_mask")[0].bool()
                    valid = tokens["attention_mask"][0].bool() & ~special
                    with torch.inference_mode():
                        output = model(**{k: v.to(args.device) for k, v in tokens.items()}, output_hidden_states=True)
                        values = torch.stack([output.hidden_states[i][0, valid.to(args.device)] for i in cfg["layers"]]).float().cpu().numpy()
                    if values.shape != (6, end - start, 640):
                        raise ValueError("Multilayer token/residue alignment mismatch")
                    summed[:, start:end] += values
                    counts[start:end] += 1
                if (counts == 0).any():
                    raise ValueError("Uncovered residue")
                values = (summed / counts[None, :, None]).astype(np.float16)
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite fp16 ESM2 cache")
                folder.mkdir(parents=True, exist_ok=True)
                temporary = array_path.with_suffix(".partial")
                with temporary.open("wb") as stream:
                    np.save(stream, values, allow_pickle=False)
                temporary.replace(array_path)
                meta = {"sequence_sha256": key, "length": len(sequence), "layers": cfg["layers"],
                        "config_sha256": sha256_file(CONFIG), "weights_sha256": base["weights_sha256"],
                        "array_sha256": sha256_file(array_path), "shape": list(values.shape), "dtype": "float16"}
                write_json(meta_path, meta)
            entries.append({"row_index": row, "sequence_sha256": key, "array_sha256": meta["array_sha256"]})
            if row == 0 or (row + 1) % 50 == 0 or row + 1 == len(frame):
                print(f"{timestamp()} V8 ESM2 {dataset}/{args.split} {row+1}/{len(frame)} elapsed={time.monotonic()-started:.1f}s", flush=True)
        index = {"dataset": dataset, "split": args.split, "complete": True, "config_sha256": sha256_file(CONFIG),
                 "raw_csv_sha256": sha256_file(ROOT / "data/raw" / dataset / f"{args.split}.csv"),
                 "sequence_order_sha256": sequence_order_hash(frame.Sequence.tolist()), "rows": entries}
        write_frozen(cache / "indices" / f"{dataset}_{args.split}.json", json_bytes(index))
    print(f"{timestamp()} V8 {args.split} multilayer cache COMPLETE", flush=True)


if __name__ == "__main__":
    main()
