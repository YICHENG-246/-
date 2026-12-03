"""Engineering acceptance of the complete framework; no formal CV is run."""

import copy
import io
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import numpy as np

from src.full_engine import load_full_config, verify_full_run, source_hashes, collate_full
from src.descriptors import sequence_descriptors, load_descriptors
from src.data import load_split
from src.models import build_model, count_parameters
from src.engine import set_global_seed, resolve_device
from src.utils import PROJECT_ROOT, write_json, write_frozen, json_bytes, timestamp, read_json, sha256_file


def synthetic_capacity_check():
    """Memorize four synthetic items to catch a disconnected training graph."""
    device = resolve_device()
    set_global_seed(321)
    cfg = load_full_config()
    cfg["model_params"]["dropout"] = 0.
    model = build_model(cfg).to(device)
    items = []
    for i, sequence in enumerate(["ACDEFGH", "KKLLAAC", "ACDEFGHIKLMNPQRSTVWY" * 3, "KKLLAACDD" * 7]):
        items.append({"sequence": sequence, "label": i % 2, "row_index": i,
                      "residue_embeddings": np.random.default_rng(i).normal(size=(len(sequence), 640)).astype(np.float32),
                      "global_descriptors": sequence_descriptors(sequence)})
    from sklearn.preprocessing import StandardScaler
    scaled = StandardScaler().fit_transform(np.stack([x["global_descriptors"] for x in items])).astype(np.float32)
    for item, descriptor in zip(items, scaled):
        item["global_descriptors"] = descriptor
    batch = collate_full(items)
    inputs = {k: batch[k].to(device) for k in ("residue_embeddings", "mask", "aa_ids", "residue_attributes", "global_descriptors")}
    labels = batch["labels"].to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.)
    model.train()
    criterion = torch.nn.BCEWithLogitsLoss()
    initial = float(criterion(model(inputs), labels).detach().cpu())
    # Fixed engineering diagnostic, not a candidate real-data learning rate.
    for _ in range(60):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(inputs), labels)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        logits, aux = model(inputs, return_aux=True)
        final = float(criterion(logits, labels).cpu())
        accuracy = float(((torch.sigmoid(logits) > 0.5) == labels.bool()).float().mean().cpu())
    if not np.isfinite(final) or final >= initial * 0.4 or accuracy != 1.:
        raise ValueError(f"Synthetic capacity check failed: {initial} -> {final}, acc={accuracy}")
    return {"purpose": "synthetic_engineering_check_not_performance_estimate", "items": 4, "steps": 60,
            "dropout_disabled_for_check": True, "initial_loss": initial, "final_loss": final, "training_accuracy": accuracy}


def main():
    log = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(PROJECT_ROOT / "tests"))
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    print(log.getvalue(), end="", flush=True)
    (PROJECT_ROOT / "artifacts" / "full_framework_tests.txt").write_text(log.getvalue(), encoding="utf-8")
    if not result.wasSuccessful():
        raise ValueError("Full framework functional checks failed")
    report = {"created_at": timestamp(), "status": "passed", "tests_run": result.testsRun,
              "formal_fivefold_run_in_this_stage": False, "independent_test_evaluated": False,
              "variants": {name: {"trainable_params": count_parameters(build_model(load_full_config(name)))[1]} for name in ("V2_hierarchical", "V3_physchem", "V4_full")},
              "capacity_check": synthetic_capacity_check(), "development_runs": {}, "source_hashes": source_hashes()}
    memo = {}
    for dataset in ("Protein", "Peptide", "Combined"):
        folder = PROJECT_ROOT / "runs" / "development" / f"{dataset}_V4_full_seed42"
        verification = verify_full_run(folder)
        summary = read_json(folder / "summary.json")
        if not summary["is_development_run"] or summary["folds_executed"] != [1]:
            raise ValueError("This acceptance expects only fixed fold-1 development runs")
        frame = load_split(dataset)
        descriptors, provenance = load_descriptors(dataset, frame)
        for sequence, values in zip(frame.Sequence, descriptors):
            if sequence in memo:
                np.testing.assert_array_equal(values, memo[sequence])
            else:
                memo[sequence] = values
        report["development_runs"][dataset] = {"verification": verification, "summary_sha256": sha256_file(folder / "summary.json"),
            "descriptor_provenance": provenance, "descriptor_shape": list(descriptors.shape)}
    if len(memo) != 2643:
        raise ValueError("Unexpected number of descriptor source sequences")
    archive = PROJECT_ROOT / "artifacts" / "full_framework_source"
    for relative, expected in report["source_hashes"].items():
        if sha256_file(PROJECT_ROOT / relative) != expected:
            raise ValueError("Source changed during acceptance")
        write_frozen(archive / relative, (PROJECT_ROOT / relative).read_bytes())
    write_frozen(archive / "manifest.json", json_bytes(report["source_hashes"]))
    report["source_archive"] = str(archive)
    write_json(PROJECT_ROOT / "artifacts" / "full_framework_verification.json", report)
    print("Full framework engineering acceptance PASSED; no formal five-fold CV or independent test was run.", flush=True)


if __name__ == "__main__":
    main()
