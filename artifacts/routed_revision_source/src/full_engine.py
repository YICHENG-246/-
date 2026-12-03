"""Full-model development runner. Default: one fixed fold, three epochs."""

import copy
import time
from pathlib import Path
import joblib
import torch
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Subset

from src.data import load_folds
from src.local_data import LocalTrainingDataset, collate_local
from src.descriptors import load_descriptors, SCHEMA_PATH
from src.models import build_model, count_parameters
from src.engine import EarlyStopper, compute_binary_metrics, set_global_seed, resolve_device, collect_environment_snapshot
from src.local_engine import train_local_epoch, predict_local, METRIC_KEYS
from src.utils import PROJECT_ROOT, read_json, write_json, sha256_file, timestamp, load_protocol

FULL_CONFIG = PROJECT_ROOT / "configs" / "full_model.json"
ROUTED_CONFIG = PROJECT_ROOT / "configs" / "routed_model.json"
VARIANTS = ("V2_hierarchical", "V3_physchem", "V4_full", "V6_routed")


def load_full_config(model_id="V4_full", path=None):
    cfg = read_json(Path(path) if path else ROUTED_CONFIG if model_id == "V6_routed" else FULL_CONFIG)
    architecture = "RoutedHierarchicalNeuroNet" if model_id == "V6_routed" else "HierarchicalNeuroNet"
    if model_id not in VARIANTS or cfg["architecture"] != architecture:
        raise ValueError("Unsupported full-model variant")
    cfg["model_id"] = model_id
    cfg["model_params"]["use_physchem"] = model_id != "V2_hierarchical"
    cfg["model_params"]["use_type_heads"] = model_id == "V4_full"
    protocol, t = load_protocol(), cfg["training"]
    if t["threshold"] != protocol["threshold"] or t["n_splits"] != 5 or t["precision"] != "float32":
        raise ValueError("Full model must use the locked threshold/fold protocol")
    if t["effective_batch_size"] % t["micro_batch_size"]:
        raise ValueError("Invalid gradient accumulation")
    for key in ("patience", "min_delta", "mode"):
        if t["early_stopping"][key] != protocol["early_stopping"][key]:
            raise ValueError("Early stopping differs from locked protocol")
    return cfg


class DescribedDataset:
    def __init__(self, residues, descriptors):
        self.residues, self.descriptors = residues, descriptors
    def __len__(self):
        return len(self.residues)
    def __getitem__(self, index):
        item = dict(self.residues[index])
        item["global_descriptors"] = self.descriptors[index]
        return item


def collate_full(items):
    batch = collate_local(items)
    batch["global_descriptors"] = torch.from_numpy(np.stack([x["global_descriptors"] for x in items]).astype(np.float32))
    return batch


def full_loader(view, indices, batch_size, shuffle=False, seed=42):
    return DataLoader(Subset(view, [int(x) for x in indices]), batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed), num_workers=0, collate_fn=collate_full)


def fit_descriptor_scaler(values, training_indices):
    return StandardScaler().fit(np.asarray(values[training_indices], dtype=np.float64))


def source_hashes():
    files = [*sorted((PROJECT_ROOT / "src").glob("*.py")), PROJECT_ROOT / "scripts" / "train.py",
             FULL_CONFIG, ROUTED_CONFIG, SCHEMA_PATH, PROJECT_ROOT / "configs" / "residue_properties.json",
             PROJECT_ROOT / "configs" / "embedding.json", PROJECT_ROOT / "artifacts" / "protocol_lock.json"]
    return {p.relative_to(PROJECT_ROOT).as_posix(): sha256_file(p) for p in files}


def run_full_experiment(dataset_name, config, fivefold=False, fold=None, dev_epochs=None, run_dir=None, device_str=None):
    cfg = copy.deepcopy(config)
    t = cfg["training"]
    cfg["dataset"] = dataset_name
    fold = cfg["development"]["fold"] if fold is None else fold
    if fold not in range(1, 6):
        raise ValueError("Fold must be 1..5")
    epochs = t["max_epochs"] if fivefold else (dev_epochs if dev_epochs is not None else cfg["development"]["max_epochs"])
    if epochs < 1:
        raise ValueError("Epoch count must be positive")
    cfg["runtime"] = {"mode": "fivefold" if fivefold else "single_fold_development", "folds": list(range(1, 6)) if fivefold else [fold], "max_epochs": epochs}
    device = resolve_device(device_str)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    residues = LocalTrainingDataset(dataset_name)
    raw, descriptor_provenance = load_descriptors(dataset_name, residues.frame)
    folds = load_folds(dataset_name, residues.frame)
    folder = Path(run_dir).resolve() if run_dir else PROJECT_ROOT / "runs" / ("" if fivefold else "development") / f"{dataset_name}_{cfg['model_id']}_seed{t['seed']}"
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Preserve existing run; choose a new --run-dir: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "config.json", cfg)
    write_json(folder / "environment.json", collect_environment_snapshot(device))
    write_json(folder / "provenance.json", {"residues": residues.provenance, "descriptors": descriptor_provenance,
        "source_hashes": source_hashes(), "independent_test_loaded": False,
        "folds_sha256": sha256_file(PROJECT_ROOT / "artifacts" / "splits" / f"{dataset_name}_folds.csv")})
    assignments = folds.fold.to_numpy()
    all_probabilities = np.full(len(residues), np.nan)
    records = []
    print(f"{dataset_name} {cfg['model_id']}: {cfg['runtime']['mode']}, folds={cfg['runtime']['folds']}, epochs<={epochs}; train data only", flush=True)
    for current in cfg["runtime"]["folds"]:
        start = time.monotonic()
        training_indices, validation_indices = np.flatnonzero(assignments != current), np.flatnonzero(assignments == current)
        fold_dir = folder / f"fold_{current}"
        fold_dir.mkdir()
        if cfg["model_params"]["use_physchem"]:
            scaler = fit_descriptor_scaler(raw, training_indices)
            scaled = scaler.transform(raw.astype(np.float64)).astype(np.float32)
            joblib.dump(scaler, fold_dir / "descriptor_scaler.joblib")
        else:
            scaled = np.zeros_like(raw)
        write_json(fold_dir / "preprocessing.json", {"descriptor_scaler_fitted": cfg["model_params"]["use_physchem"],
            "training_row_indices": training_indices.tolist(), "validation_row_indices": validation_indices.tolist(), "descriptor_schema_sha256": sha256_file(SCHEMA_PATH)})
        seed = t["seed"] + current
        set_global_seed(seed, deterministic=True)
        model = build_model(cfg).to(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        view = DescribedDataset(residues, scaled)
        training = full_loader(view, training_indices, t["micro_batch_size"], True, seed)
        validation = full_loader(view, validation_indices, t["micro_batch_size"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
        stopper = EarlyStopper(**{k: t["early_stopping"][k] for k in ("patience", "min_delta", "mode")})
        history, best_probabilities = [], None
        for epoch in range(1, epochs + 1):
            loss = train_local_epoch(model, training, optimizer, device, t["effective_batch_size"], t["micro_batch_size"])
            rows, labels, probabilities = predict_local(model, validation, device)
            metrics = compute_binary_metrics(labels, probabilities, t["threshold"])
            best = stopper.step(metrics["auc"], epoch)
            if best:
                best_probabilities = probabilities.copy()
                checkpoint = {"config": cfg, "fold": current, "best_epoch": epoch, "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
                temporary = fold_dir / "model.pt.tmp"
                torch.save(checkpoint, temporary)
                temporary.replace(fold_dir / "model.pt")
            history.append({"epoch": epoch, "train_loss": loss, **{f"val_{k}": metrics[k] for k in METRIC_KEYS}, "is_best": best})
            pd.DataFrame(history).to_csv(fold_dir / "history.csv", index=False)
            if not fivefold or epoch == 1 or epoch % 5 == 0 or stopper.should_stop:
                print(f"  fold={current}, epoch={epoch}, loss={loss:.4f}, validation_auc={metrics['auc']:.4f}, elapsed={time.monotonic()-start:.1f}s", flush=True)
            if stopper.should_stop:
                break
        checkpoint = torch.load(fold_dir / "model.pt", map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        rows, labels, probabilities = predict_local(model, validation, device)
        difference = float(np.max(np.abs(probabilities - best_probabilities)))
        if difference > 1e-6 or not np.array_equal(rows, validation_indices):
            raise ValueError("Checkpoint reload or row mapping mismatch")
        all_probabilities[rows] = probabilities
        result = {"fold": current, "best_epoch": checkpoint["best_epoch"], "epochs_ran": len(history), "reload_max_abs_diff": difference,
                  "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else 0,
                  **compute_binary_metrics(labels, probabilities, t["threshold"])}
        records.append(result)
        write_json(fold_dir / "result.json", result)
        pd.DataFrame(records).to_csv(folder / "fold_metrics.csv", index=False)
    included = np.isfinite(all_probabilities)
    predictions = folds.rename(columns={"sequence_sha256": "seq_sha256"}).copy()
    predictions["probability"] = all_probabilities
    predictions = predictions.loc[included]
    prediction_file = "oof_predictions.csv" if fivefold else "validation_predictions.csv"
    predictions.to_csv(folder / prediction_file, index=False)
    metrics = compute_binary_metrics(predictions.label.to_numpy(), predictions.probability.to_numpy(), t["threshold"])
    summary = {"dataset": dataset_name, "model_id": cfg["model_id"], "evaluation": cfg["runtime"]["mode"], "is_development_run": not fivefold,
        "folds_executed": cfg["runtime"]["folds"], "n_evaluated_samples": len(predictions), "prediction_file": prediction_file,
        "trainable_params": count_parameters(model)[1], "median_best_epoch": int(np.median([r["best_epoch"] for r in records])),
        "independent_test_evaluated": False, "oof_metrics" if fivefold else "validation_metrics": metrics}
    write_json(folder / "summary.json", summary)
    return folder


def verify_full_run(run_dir, device_str=None, tolerance=1e-6):
    folder = Path(run_dir).resolve()
    cfg, summary, provenance = (read_json(folder / name) for name in ("config.json", "summary.json", "provenance.json"))
    if provenance["independent_test_loaded"] or summary["independent_test_evaluated"]:
        raise ValueError("Development must not use independent test")
    if summary["is_development_run"]:
        if cfg["runtime"]["mode"] != "single_fold_development" or len(cfg["runtime"]["folds"]) != 1 or summary["prediction_file"] != "validation_predictions.csv":
            raise ValueError("A development run must remain a single-fold validation")
    elif cfg["runtime"]["mode"] != "fivefold" or cfg["runtime"]["folds"] != [1, 2, 3, 4, 5] or summary["prediction_file"] != "oof_predictions.csv":
        raise ValueError("Formal OOF requires all five folds")
    if summary["folds_executed"] != cfg["runtime"]["folds"] or summary["evaluation"] != cfg["runtime"]["mode"]:
        raise ValueError("Summary mode differs from runtime configuration")
    for relative, expected in provenance["source_hashes"].items():
        if sha256_file(PROJECT_ROOT / relative) != expected:
            raise ValueError(f"Implementation/configuration changed: {relative}")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    residues = LocalTrainingDataset(cfg["dataset"])
    raw, descriptor_provenance = load_descriptors(cfg["dataset"], residues.frame)
    if residues.provenance != provenance["residues"] or descriptor_provenance != provenance["descriptors"]:
        raise ValueError("Feature provenance changed")
    fold_path = PROJECT_ROOT / "artifacts" / "splits" / f"{cfg['dataset']}_folds.csv"
    if sha256_file(fold_path) != provenance["folds_sha256"]:
        raise ValueError("Training folds changed")
    folds = load_folds(cfg["dataset"], residues.frame)
    predictions = pd.read_csv(folder / summary["prediction_file"])
    expected_rows = np.flatnonzero(np.isin(folds.fold, cfg["runtime"]["folds"]))
    if not np.array_equal(predictions.row_index.to_numpy(), expected_rows):
        raise ValueError("Prediction row coverage differs from declared folds")
    for key in ("seq_sha256", "label", "fold"):
        if predictions[key].tolist() != folds.rename(columns={"sequence_sha256": "seq_sha256"}).iloc[expected_rows][key].tolist():
            raise ValueError(f"Prediction mapping mismatch: {key}")
    device = resolve_device(device_str)
    reloaded = np.full(len(residues), np.nan)
    maximum = 0.
    fold_metrics = pd.read_csv(folder / "fold_metrics.csv")
    for fold in cfg["runtime"]["folds"]:
        training_indices, validation_indices = np.flatnonzero(folds.fold != fold), np.flatnonzero(folds.fold == fold)
        subdir = folder / f"fold_{fold}"
        pre = read_json(subdir / "preprocessing.json")
        if pre["training_row_indices"] != training_indices.tolist() or pre["validation_row_indices"] != validation_indices.tolist():
            raise ValueError("Fold preprocessing records differ")
        if pre["descriptor_schema_sha256"] != sha256_file(SCHEMA_PATH) or pre["descriptor_scaler_fitted"] != cfg["model_params"]["use_physchem"]:
            raise ValueError("Descriptor preprocessing definition differs")
        if pre["descriptor_scaler_fitted"]:
            scaler = joblib.load(subdir / "descriptor_scaler.joblib")
            expected = fit_descriptor_scaler(raw, training_indices)
            if scaler.n_samples_seen_ != len(training_indices) or not np.allclose(scaler.mean_, expected.mean_, atol=1e-12, rtol=0) or not np.allclose(scaler.var_, expected.var_, atol=1e-12, rtol=0):
                raise ValueError("Descriptor scaler includes wrong rows")
            scaled = scaler.transform(raw.astype(np.float64)).astype(np.float32)
        else:
            scaled = np.zeros_like(raw)
        checkpoint = torch.load(subdir / "model.pt", map_location=device, weights_only=True)
        if checkpoint["config"] != cfg or checkpoint["fold"] != fold:
            raise ValueError("Checkpoint configuration differs")
        model = build_model(cfg).to(device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        rows, labels, p = predict_local(model, full_loader(DescribedDataset(residues, scaled), validation_indices, cfg["training"]["micro_batch_size"]), device)
        difference = float(np.max(np.abs(p - predictions.loc[predictions.fold == fold].probability.to_numpy())))
        if difference > tolerance:
            raise ValueError(f"Reload mismatch: {difference}")
        maximum = max(maximum, difference)
        reloaded[rows] = p
        metrics = compute_binary_metrics(labels, p, cfg["training"]["threshold"])
        original = fold_metrics.loc[fold_metrics.fold == fold].iloc[0]
        for key in (*METRIC_KEYS, "tn", "fp", "fn", "tp"):
            if abs(metrics[key] - original[key]) > tolerance:
                raise ValueError(f"Fold metric differs: {key}")
    metrics = compute_binary_metrics(predictions.label.to_numpy(), reloaded[expected_rows], cfg["training"]["threshold"])
    metric_key = "validation_metrics" if summary["is_development_run"] else "oof_metrics"
    for key in (*METRIC_KEYS, "tn", "fp", "fn", "tp"):
        if abs(metrics[key] - summary[metric_key][key]) > tolerance:
            raise ValueError(f"Summary metric differs: {key}")
    if summary["is_development_run"] and (len(cfg["runtime"]["folds"]) != 1 or summary["prediction_file"] != "validation_predictions.csv"):
        raise ValueError("Development results must not be labeled full OOF")
    report = {"created_at": timestamp(), "status": "PASSED", "dataset": cfg["dataset"], "model_id": cfg["model_id"],
              "evaluation": summary["evaluation"], "rows_verified": len(predictions), "maximum_probability_difference": maximum,
              "descriptor_scaler_training_only": True, "independent_test_evaluated": False}
    write_json(folder / "verification_report.json", report)
    print(f"Verified {cfg['dataset']} {cfg['model_id']}: {summary['evaluation']}, rows={len(predictions)}, difference={maximum:.3e}", flush=True)
    return report
