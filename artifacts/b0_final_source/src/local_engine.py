"""Train-only five-fold runner and reload verification for local residue CNNs."""

import copy
import time
from pathlib import Path

import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Subset

from src.data import load_folds
from src.local_data import LocalTrainingDataset, collate_local, PROPERTIES_PATH
from src.models import build_model, count_parameters
from src.engine import EarlyStopper, set_global_seed, resolve_device, compute_binary_metrics, collect_environment_snapshot
from src.utils import PROJECT_ROOT, read_json, write_json, sha256_file, timestamp, load_protocol

CONFIG_PATH = PROJECT_ROOT / "configs" / "neurohiera.json"
METRIC_KEYS = ("accuracy", "sensitivity", "specificity", "mcc", "auc")


def implementation_hashes():
    paths = [*sorted((PROJECT_ROOT / "src").glob("*.py")), PROJECT_ROOT / "scripts" / "train.py",
             CONFIG_PATH, PROPERTIES_PATH, PROJECT_ROOT / "configs" / "embedding.json",
             PROJECT_ROOT / "artifacts" / "protocol_lock.json"]
    return {p.relative_to(PROJECT_ROOT).as_posix(): sha256_file(p) for p in paths}


def load_local_config(path=None):
    cfg = read_json(Path(path) if path else CONFIG_PATH)
    protocol = load_protocol()
    t = cfg["training"]
    if cfg["model_id"] != "V1_local" or cfg["architecture"] != "LocalResidueCNN":
        raise ValueError("Stage 4 supports only V1_local / LocalResidueCNN")
    if t["threshold"] != protocol["threshold"] or t["n_splits"] != protocol["n_folds"]:
        raise ValueError("Classification threshold/folds must match locked protocol")
    if t["effective_batch_size"] % t["micro_batch_size"] or t["precision"] != "float32":
        raise ValueError("Require integer gradient accumulation and float32")
    for key in ("patience", "min_delta", "mode"):
        if t["early_stopping"][key] != protocol["early_stopping"][key]:
            raise ValueError("Early stopping must match locked protocol")
    return cfg


def loader_for(dataset, indices, batch_size, shuffle=False, seed=42):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(Subset(dataset, [int(i) for i in indices]), batch_size=batch_size,
                      shuffle=shuffle, generator=generator, num_workers=0, collate_fn=collate_local)


def move_inputs(batch, device):
    keys = ["residue_embeddings", "mask", "aa_ids", "residue_attributes"]
    for optional in ("global_descriptors", "mean_features"):
        if optional in batch:
            keys.append(optional)
    return {k: batch[k].to(device) for k in keys}


@torch.inference_mode()
def predict_local(model, loader, device):
    was_training = model.training
    model.eval()
    rows, labels, probabilities = [], [], []
    try:
        for batch in loader:
            logits = model(move_inputs(batch, device))
            probabilities.extend(torch.sigmoid(logits).cpu().double().tolist())
            rows.extend(batch["row_indices"].tolist())
            labels.extend(batch["labels"].long().tolist())
    finally:
        model.train(was_training)
    return np.asarray(rows, dtype=np.int64), np.asarray(labels, dtype=np.int64), np.asarray(probabilities)


def train_local_epoch(model, loader, optimizer, device, effective_batch_size, micro_batch_size):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    accumulation = effective_batch_size // micro_batch_size
    sample_count = len(loader.dataset)
    total_loss = 0.0
    for batch_id, batch in enumerate(loader):
        group_start = (batch_id // accumulation) * effective_batch_size
        group_count = min(effective_batch_size, sample_count - group_start)
        logits = model(move_inputs(batch, device))
        summed_loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, batch["labels"].to(device), reduction="sum")
        if not torch.isfinite(summed_loss):
            raise RuntimeError("Nonfinite local model loss")
        (summed_loss / group_count).backward()
        total_loss += float(summed_loss.detach().cpu())
        if (batch_id + 1) % accumulation == 0 or batch_id + 1 == len(loader):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    return total_loss / sample_count


def train_fold(dataset, train_indices, val_indices, fold, cfg, folder, device, smoke):
    start = time.monotonic()
    t = cfg["training"]
    seed = int(t["seed"]) + fold
    set_global_seed(seed, deterministic=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    folder.mkdir(parents=True, exist_ok=False)
    model = build_model(cfg).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
    training = loader_for(dataset, train_indices, t["micro_batch_size"], True, seed)
    validation = loader_for(dataset, val_indices, t["micro_batch_size"])
    stopper = EarlyStopper(**{k: t["early_stopping"][k] for k in ("patience", "min_delta", "mode")})
    maximum = cfg["smoke_test"]["max_epochs"] if smoke else t["max_epochs"]
    write_json(folder / "preprocessing.json", {"population_scaler_fitted": False,
        "normalization": "learned LayerNorm inside the network", "training_row_indices": train_indices.tolist(),
        "validation_row_indices": val_indices.tolist(), "residue_properties_sha256": sha256_file(PROPERTIES_PATH)})
    history, best_probabilities = [], None
    for epoch in range(1, maximum + 1):
        loss = train_local_epoch(model, training, optimizer, device, t["effective_batch_size"], t["micro_batch_size"])
        rows, labels, probabilities = predict_local(model, validation, device)
        metrics = compute_binary_metrics(labels, probabilities, t["threshold"])
        is_best = stopper.step(metrics["auc"], epoch)
        if is_best:
            best_probabilities = probabilities.copy()
            checkpoint = {"config": copy.deepcopy(cfg), "fold": fold, "seed": seed, "best_epoch": epoch,
                          "best_validation_metrics": metrics, "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            temporary = folder / "model.pt.tmp"
            torch.save(checkpoint, temporary)
            temporary.replace(folder / "model.pt")
        history.append({"epoch": epoch, "train_loss": loss, **{f"val_{k}": metrics[k] for k in METRIC_KEYS}, "is_best": is_best})
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        if epoch == 1 or epoch % 5 == 0 or stopper.should_stop:
            print(f"  fold={fold}, epoch={epoch}, loss={loss:.4f}, val_auc={metrics['auc']:.4f}, best_epoch={stopper.best_epoch}, seconds={time.monotonic()-start:.1f}", flush=True)
        if stopper.should_stop:
            break
    checkpoint = torch.load(folder / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    rows, labels, probabilities = predict_local(model, validation, device)
    difference = float(np.max(np.abs(probabilities - best_probabilities)))
    if difference > 1e-6 or not np.array_equal(rows, val_indices):
        raise ValueError("Reload probability or validation row mismatch")
    result = {"fold": fold, "best_epoch": checkpoint["best_epoch"], "epochs_ran": len(history),
              "seconds": time.monotonic()-start, "reload_max_abs_diff": difference,
              "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else 0,
              **compute_binary_metrics(labels, probabilities, t["threshold"])}
    write_json(folder / "result.json", result)
    return probabilities, result


def run_local_experiment(dataset_name, config, smoke=False, run_dir=None, device_str=None):
    cfg = copy.deepcopy(config)
    cfg.update(dataset=dataset_name, is_smoke_run=smoke)
    device = resolve_device(device_str)
    torch.set_num_threads(2)
    dataset = LocalTrainingDataset(dataset_name)
    folds = load_folds(dataset_name, dataset.frame)
    t = cfg["training"]
    folder = Path(run_dir).resolve() if run_dir else PROJECT_ROOT / "runs" / ("smoke" if smoke else "") / f"{dataset_name}_V1_local_seed{t['seed']}"
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Preserve existing run; specify a new --run-dir: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "config.json", cfg)
    write_json(folder / "environment.json", collect_environment_snapshot(device))
    provenance = {"dataset": dataset_name, "independent_test_loaded": False, "features": dataset.provenance,
                  "protocol_lock_sha256": sha256_file(PROJECT_ROOT / "artifacts" / "protocol_lock.json"),
                  "folds_sha256": sha256_file(PROJECT_ROOT / "artifacts" / "splits" / f"{dataset_name}_folds.csv"),
                  "source_hashes": implementation_hashes()}
    write_json(folder / "provenance.json", provenance)
    assignments = folds.fold.to_numpy()
    probabilities = np.full(len(dataset), np.nan)
    results = []
    folds_to_run = range(1, (cfg["smoke_test"]["max_folds"] if smoke else t["n_splits"]) + 1)
    print(f"{dataset_name} V1_local: device={device}, sequences={len(dataset)}, micro={t['micro_batch_size']}, effective={t['effective_batch_size']}, run={folder}", flush=True)
    for fold in folds_to_run:
        train_indices, val_indices = np.flatnonzero(assignments != fold), np.flatnonzero(assignments == fold)
        p, result = train_fold(dataset, train_indices, val_indices, fold, cfg, folder / f"fold_{fold}", device, smoke)
        probabilities[val_indices] = p
        results.append(result)
        pd.DataFrame(results).to_csv(folder / "fold_metrics.csv", index=False)
    valid = np.isfinite(probabilities)
    if not smoke and not valid.all():
        raise ValueError("Incomplete OOF coverage")
    oof = folds.rename(columns={"sequence_sha256": "seq_sha256"}).copy()
    oof["probability"] = probabilities
    oof = oof.loc[valid]
    oof.to_csv(folder / "oof_predictions.csv", index=False)
    metrics = compute_binary_metrics(oof.label.to_numpy(), oof.probability.to_numpy(), t["threshold"])
    params = count_parameters(build_model(cfg))
    summary = {"dataset": dataset_name, "model_id": "V1_local", "is_smoke_run": smoke, "seed": t["seed"],
               "folds_executed": [r["fold"] for r in results], "n_evaluated_samples": len(oof),
               "oof_metrics": metrics, "total_params": params[0], "trainable_params": params[1],
               "median_best_epoch": int(np.median([r["best_epoch"] for r in results])), "independent_test_evaluated": False,
               "fold_mean_metrics": {k: float(np.mean([r[k] for r in results])) for k in METRIC_KEYS}}
    write_json(folder / "summary.json", summary)
    print(f"{dataset_name} finished: OOF Acc={metrics['accuracy']:.4f}, MCC={metrics['mcc']:.4f}, AUC={metrics['auc']:.4f}", flush=True)
    return folder


def verify_local_run(run_dir, device_str=None, tolerance=1e-6):
    folder = Path(run_dir).resolve()
    cfg = read_json(folder / "config.json")
    summary = read_json(folder / "summary.json")
    saved = read_json(folder / "provenance.json")
    if saved["independent_test_loaded"] or summary["independent_test_evaluated"]:
        raise ValueError("Independent test was used during model development")
    for relative, expected in saved["source_hashes"].items():
        if sha256_file(PROJECT_ROOT / relative) != expected:
            raise ValueError(f"Training implementation/protocol changed: {relative}")
    dataset = LocalTrainingDataset(cfg["dataset"])
    if dataset.provenance != saved["features"]:
        raise ValueError("Residue cache provenance changed")
    folds = load_folds(cfg["dataset"], dataset.frame)
    if sha256_file(PROJECT_ROOT / "artifacts" / "splits" / f"{cfg['dataset']}_folds.csv") != saved["folds_sha256"]:
        raise ValueError("Saved fold file changed")
    oof = pd.read_csv(folder / "oof_predictions.csv")
    expected_rows = np.flatnonzero(np.isin(folds.fold.to_numpy(), summary["folds_executed"]))
    if not np.array_equal(oof.row_index.to_numpy(), expected_rows):
        raise ValueError("OOF rows are incomplete or repeated")
    if not summary["is_smoke_run"] and summary["folds_executed"] != [1, 2, 3, 4, 5]:
        raise ValueError("Formal run must contain all five folds")
    for key in ("seq_sha256", "label", "fold"):
        expected = folds.rename(columns={"sequence_sha256": "seq_sha256"}).iloc[expected_rows][key].tolist()
        if oof[key].tolist() != expected:
            raise ValueError(f"OOF mapping differs: {key}")
    device = resolve_device(device_str)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    maximum, recomputed = 0.0, np.full(len(dataset), np.nan)
    fold_metrics = pd.read_csv(folder / "fold_metrics.csv")
    for fold in summary["folds_executed"]:
        pre = read_json(folder / f"fold_{fold}" / "preprocessing.json")
        if pre["training_row_indices"] != np.flatnonzero(folds.fold.to_numpy() != fold).tolist() or pre["population_scaler_fitted"]:
            raise ValueError("Training-only normalization record mismatch")
        val_indices = np.flatnonzero(folds.fold.to_numpy() == fold)
        if pre["validation_row_indices"] != val_indices.tolist() or pre["residue_properties_sha256"] != sha256_file(PROPERTIES_PATH):
            raise ValueError("Validation or property table mismatch")
        checkpoint = torch.load(folder / f"fold_{fold}" / "model.pt", map_location=device, weights_only=True)
        if checkpoint["fold"] != fold or checkpoint["config"] != cfg:
            raise ValueError("Checkpoint configuration/fold mismatch")
        model = build_model(cfg).to(device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        rows, labels, p = predict_local(model, loader_for(dataset, val_indices, cfg["training"]["micro_batch_size"]), device)
        previous = oof.loc[oof.fold == fold].probability.to_numpy()
        difference = float(np.max(np.abs(p - previous)))
        if difference > tolerance:
            raise ValueError(f"Reload mismatch: {difference}")
        maximum = max(maximum, difference)
        recomputed[rows] = p
        measures = compute_binary_metrics(labels, p, cfg["training"]["threshold"])
        original = fold_metrics.loc[fold_metrics.fold == fold].iloc[0]
        for key in (*METRIC_KEYS, "tn", "fp", "fn", "tp"):
            if abs(measures[key] - original[key]) > tolerance:
                raise ValueError(f"Fold metric mismatch: {key}")
    metrics = compute_binary_metrics(oof.label.to_numpy(), recomputed[expected_rows], cfg["training"]["threshold"])
    for key in (*METRIC_KEYS, "tn", "fp", "fn", "tp"):
        if abs(metrics[key] - summary["oof_metrics"][key]) > tolerance:
            raise ValueError(f"OOF metric mismatch: {key}")
    report = {"created_at": timestamp(), "status": "PASSED", "dataset": cfg["dataset"], "model_id": "V1_local",
              "is_smoke_run": summary["is_smoke_run"], "n_verified_samples": len(oof), "folds_verified": summary["folds_executed"],
              "global_max_probability_abs_diff": maximum, "recomputed_oof_metrics": metrics, "independent_test_untouched": True}
    write_json(folder / "verification_report.json", report)
    print(f"Verified {cfg['dataset']} V1_local, rows={len(oof)}, max probability difference={maximum:.3e}", flush=True)
    return report
