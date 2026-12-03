"""Explicit-opt-in V7 runner: fit / stop / calibrate / outer validation."""

import copy
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from torch.utils.data import DataLoader, Subset

from src.data import load_split, load_folds
from src.local_data import LocalTrainingDataset
from src.full_engine import DescribedDataset, collate_full
from src.local_engine import move_inputs
from src.models import build_model, count_parameters
from src.engine import EarlyStopper, set_global_seed, resolve_device, compute_binary_metrics
from src.utils import PROJECT_ROOT, write_json, sha256_file, timestamp
from src.lean_protocol import (CONFIG_PATH, inner_partitions, JointStratifiedSampler,
    load_lean_descriptors, fit_preprocessing, install_preprocessing, smooth_labels,
    fit_temperature, calibration_metrics, select_oof_threshold)


def preflight(dataset, cfg):
    """No residue inference, scaler fitting, selector fitting, or optimizer steps."""
    frame = load_split(dataset)
    folds = load_folds(dataset, frame)
    raw, names, provenance = load_lean_descriptors(dataset, frame, cfg["features"]["source"])
    params = copy.deepcopy(cfg)
    params["model_params"]["descriptor_dim"] = (cfg["features"]["selected_features"]
        if cfg["features"]["selection"] == "rfe" else raw.shape[1])
    model = build_model(params)
    counts = []
    for fold in range(1, 6):
        outer = np.flatnonzero(folds.fold.to_numpy() != fold)
        fitting, stopping, calibration = inner_partitions(frame, outer, dataset,
            cfg["training"]["seed"] + fold, **cfg["partitions"])
        validation = np.flatnonzero(folds.fold.to_numpy() == fold)
        partitions = (fitting, stopping, calibration, validation)
        if len(np.unique(np.concatenate(partitions))) != len(frame):
            raise ValueError("Inner/outer partitions overlap or leave rows out")
        counts.append(dict(fold=fold, fitting=len(fitting), stopping=len(stopping),
                           calibration=len(calibration), validation=len(validation)))
    return {"dataset": dataset, "model_id": cfg["model_id"], "mode": "preflight_no_training",
            "created_at": timestamp(), "rows": len(frame), "raw_descriptor_dim": len(names),
            "model_descriptor_dim": params["model_params"]["descriptor_dim"],
            "trainable_parameters": count_parameters(model)[1], "partitions": counts,
            "descriptor_provenance": provenance, "independent_test_loaded": False,
            "optimizer_steps": 0, "scaler_fitted": False, "feature_selector_fitted": False}


def loader(view, indices, batch_size, training=False, seed=42):
    subset = Subset(view, [int(i) for i in indices])
    sampler = None
    if training:
        frame = view.residues.frame.iloc[indices]
        strata = [f"{y}_{int(len(s) <= 50)}" for y, s in zip(frame.Label, frame.Sequence)]
        sampler = JointStratifiedSampler(strata, seed)
    return DataLoader(subset, batch_size=batch_size, sampler=sampler, shuffle=False,
                      num_workers=0, collate_fn=collate_full)


@torch.inference_mode()
def evaluate(model, batches, device):
    model.eval()
    rows, labels, logits = [], [], []
    deltas = {k: [] for k in ("anchor_logit", "desc_delta", "local_delta", "interaction_delta")}
    for batch in batches:
        z, aux = model(move_inputs(batch, device), return_aux=True)
        if not torch.isfinite(z).all():
            raise RuntimeError("Nonfinite V7 inference logits")
        rows.extend(batch["row_indices"].tolist())
        labels.extend(batch["labels"].tolist())
        logits.extend(z.cpu().double().tolist())
        for key in deltas:
            deltas[key].extend(aux[key].cpu().double().tolist())
    return (np.asarray(rows, dtype=int), np.asarray(labels, dtype=int), np.asarray(logits),
            {f"{key}_{stat}": float(function(values)) for key, values in deltas.items()
             for stat, function in (("mean", np.mean), ("std", np.std))})


def make_optimizer(model, cfg):
    anchor, residual = [], []
    for name, parameter in model.named_parameters():
        (anchor if name.startswith(("anchor.", "mean_normalizer.")) else residual).append(parameter)
    return torch.optim.AdamW([
        {"params": anchor, "weight_decay": cfg["anchor_weight_decay"]},
        {"params": residual, "weight_decay": cfg["residual_weight_decay"]}], lr=cfg["learning_rate"])


def train_epoch(model, batches, optimizer, device, cfg):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    accumulation = cfg["effective_batch_size"] // cfg["micro_batch_size"]
    n = len(batches.dataset)
    smoothed_total, hard_total = 0., 0.
    for step, batch in enumerate(batches):
        logits = model(move_inputs(batch, device))
        hard = batch["labels"].to(device)
        targets = smooth_labels(hard, cfg["label_smoothing"])
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="sum")
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite V7 training loss")
        group_count = min(cfg["effective_batch_size"], n - (step // accumulation) * cfg["effective_batch_size"])
        (loss / group_count).backward()
        smoothed_total += loss.detach().item()
        hard_total += torch.nn.functional.binary_cross_entropy_with_logits(logits.detach(), hard, reduction="sum").item()
        if (step + 1) % accumulation == 0 or step + 1 == len(batches):
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip_norm"], error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    return {"train_smoothed_loss": smoothed_total / n, "train_hard_bce_online": hard_total / n}


def run_lean_experiment(dataset, config, run_dir, fivefold=False, fold=1, max_epochs=None, device_str=None):
    cfg = copy.deepcopy(config)
    t = cfg["training"]
    maximum = t["max_epochs"] if max_epochs is None else max_epochs
    if maximum < 1 or fold not in range(1, 6):
        raise ValueError("Invalid epoch count/fold")
    folder = Path(run_dir).resolve()
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("Preserve existing results; select an empty V7 run directory")
    # All entry points here are training-only. Never call a legacy final-test runner.
    residues = LocalTrainingDataset(dataset)
    frame, device = residues.frame, resolve_device(device_str)
    folds = load_folds(dataset, frame)
    descriptors, names, feature_provenance = load_lean_descriptors(dataset, frame, cfg["features"]["source"])
    means = np.stack([x.mean(axis=0, dtype=np.float64).astype(np.float32) for x in residues.arrays])
    cfg["dataset"] = dataset
    cfg["runtime"] = {"folds": list(range(1, 6)) if fivefold else [fold], "max_epochs": maximum,
                      "selection": "internal_stopping_auc", "calibration": "disjoint_internal_holdout"}
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "config.json", cfg)
    sources = [*sorted((PROJECT_ROOT / "src").glob("*.py")), CONFIG_PATH,
               PROJECT_ROOT / "scripts" / "v7.py", PROJECT_ROOT / "artifacts" / "protocol_lock.json"]
    write_json(folder / "provenance.json", {"independent_test_loaded": False,
        "residues": residues.provenance, "descriptors": feature_provenance,
        "folds_sha256": sha256_file(PROJECT_ROOT / "artifacts" / "splits" / f"{dataset}_folds.csv"),
        "sources": {p.relative_to(PROJECT_ROOT).as_posix(): sha256_file(p) for p in sources}})
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    predictions, records = [], []
    for current in cfg["runtime"]["folds"]:
        seed = t["seed"] + current
        set_global_seed(seed, deterministic=True)
        outer = np.flatnonzero(folds.fold.to_numpy() != current)
        validation = np.flatnonzero(folds.fold.to_numpy() == current)
        fitting, stopping, calibration = inner_partitions(frame, outer, dataset, seed, **cfg["partitions"])
        fold_dir = folder / f"fold_{current}"
        fold_dir.mkdir()
        pre = fit_preprocessing(means, descriptors, frame.Label.to_numpy(), fitting, cfg["features"])
        joblib.dump(pre, fold_dir / "preprocessing.joblib")
        selected = pre["selected_columns"]
        write_json(fold_dir / "partitions.json", {"fitting": fitting.tolist(), "stopping": stopping.tolist(),
            "calibration": calibration.tolist(), "outer_validation": validation.tolist(),
            "selected_feature_names": [names[i] for i in selected]})
        fold_cfg = copy.deepcopy(cfg)
        fold_cfg["model_params"]["descriptor_dim"] = len(selected)
        model = build_model(fold_cfg).to(device)
        install_preprocessing(model, pre)
        view = DescribedDataset(residues, descriptors[:, selected])
        training = loader(view, fitting, t["micro_batch_size"], True, seed)
        stop_loader = loader(view, stopping, t["micro_batch_size"])
        optimizer = make_optimizer(model, t)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, maximum, eta_min=t["minimum_learning_rate"])
        stopper = EarlyStopper(**t["early_stopping"])
        history = []
        for epoch in range(1, maximum + 1):
            losses = train_epoch(model, training, optimizer, device, t)
            _, fit_y, fit_z, fit_aux = evaluate(model, loader(view, fitting, t["micro_batch_size"]), device)
            _, stop_y, stop_z, stop_aux = evaluate(model, stop_loader, device)
            stop_metrics = compute_binary_metrics(stop_y, expit(stop_z), 0.5)
            improved = stopper.step(stop_metrics["auc"], epoch)
            if improved:
                checkpoint = {"config": fold_cfg, "fold": current, "best_epoch": epoch,
                    "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
                temporary = fold_dir / "model.pt.tmp"
                torch.save(checkpoint, temporary)
                temporary.replace(fold_dir / "model.pt")
            history.append({"epoch": epoch, **losses, "fitting_bce": calibration_metrics(fit_y, expit(fit_z))["bce"],
                "stopping_bce": calibration_metrics(stop_y, expit(stop_z))["bce"], "stopping_auc": stop_metrics["auc"],
                "learning_rate": optimizer.param_groups[0]["lr"], "best": improved,
                **{f"fitting_{k}": v for k, v in fit_aux.items()}, **{f"stopping_{k}": v for k, v in stop_aux.items()}})
            pd.DataFrame(history).to_csv(fold_dir / "history.csv", index=False)
            scheduler.step()
            print(f"{dataset} fold={current} epoch={epoch} fitting_bce={history[-1]['fitting_bce']:.4f} stopping_auc={stop_metrics['auc']:.4f}", flush=True)
            if stopper.should_stop:
                break
        checkpoint = torch.load(fold_dir / "model.pt", map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        cal_rows, cal_y, cal_z, _ = evaluate(model, loader(view, calibration, t["micro_batch_size"]), device)
        temperature = fit_temperature(cal_z, cal_y)
        write_json(fold_dir / "calibration.json", {"temperature": temperature, "rows": cal_rows.tolist(),
            "before": calibration_metrics(cal_y, expit(cal_z)), "after": calibration_metrics(cal_y, expit(cal_z / temperature))})
        rows, labels, logits, aux = evaluate(model, loader(view, validation, t["micro_batch_size"]), device)
        if not np.array_equal(rows, validation):
            raise ValueError("V7 outer-validation row mismatch")
        # Rebuild and verify checkpoint + normalization independently of the trained object.
        reloaded = build_model(fold_cfg).to(device)
        reloaded.load_state_dict(checkpoint["model_state_dict"], strict=True)
        _, _, repeat, _ = evaluate(reloaded, loader(view, validation, t["micro_batch_size"]), device)
        difference = float(np.max(np.abs(repeat - logits)))
        if difference > 1e-6:
            raise ValueError("V7 checkpoint reload differs")
        p = expit(logits / temperature)
        output = folds.iloc[rows].copy()
        output["logit"], output["raw_probability"], output["probability"] = logits, expit(logits), p
        output["temperature"] = temperature
        predictions.append(output)
        record = {"fold": current, "best_epoch": checkpoint["best_epoch"], "temperature": temperature,
            "reload_max_logit_diff": difference, **compute_binary_metrics(labels, p, 0.5),
            **calibration_metrics(labels, p),
            **{f"raw_{k}": v for k, v in compute_binary_metrics(labels, expit(logits), 0.5).items()},
            **{f"raw_{k}": v for k, v in calibration_metrics(labels, expit(logits)).items()}, **aux}
        records.append(record)
        write_json(fold_dir / "result.json", record)
    oof = pd.concat(predictions).sort_values("row_index")
    name = "oof_predictions.csv" if fivefold else "validation_predictions.csv"
    oof.to_csv(folder / name, index=False)
    pd.DataFrame(records).to_csv(folder / "fold_metrics.csv", index=False)
    summary = {"dataset": dataset, "model_id": cfg["model_id"], "folds": cfg["runtime"]["folds"],
        "evaluation": "outer_oof" if fivefold else "single_outer_fold_development", "independent_test_evaluated": False,
        "fixed_threshold_metrics": compute_binary_metrics(oof.label.to_numpy(), oof.probability.to_numpy(), 0.5),
        "raw_fixed_threshold_metrics": compute_binary_metrics(oof.label.to_numpy(), oof.raw_probability.to_numpy(), 0.5),
        "pooled_calibration_before": calibration_metrics(oof.label.to_numpy(), oof.raw_probability.to_numpy()),
        "pooled_calibration_after": calibration_metrics(oof.label.to_numpy(), oof.probability.to_numpy()),
        "fold_mean_sd": {key: {"mean": float(np.mean([r[key] for r in records])),
            "sd": float(np.std([r[key] for r in records], ddof=1)) if fivefold else None}
            for key in ("auc", "mcc", "accuracy", "sensitivity", "specificity")},
        "deployment": "five_calibrated_folds_probability_mean; no full_train_refit",
        "trainable_parameters": count_parameters(model)[1]}
    if fivefold:
        threshold = select_oof_threshold(oof.label.to_numpy(), oof.probability.to_numpy())
        summary["selected_threshold"] = threshold
        summary["threshold_selection_warning"] = "OOF-selected MCC reuses labels; ensemble-average probability scale may differ from individual-fold OOF. Validate on a fresh external set."
        summary["apparent_tuned_oof_metrics"] = compute_binary_metrics(oof.label.to_numpy(), oof.probability.to_numpy(), threshold)
        write_json(folder / "ensemble.json", {"folds": [1, 2, 3, 4, 5], "threshold": threshold,
            "source": "training_only_oof", "aggregation": "mean_calibrated_probability", "config": "config.json"})
    write_json(folder / "summary.json", summary)
    return folder


def load_lean_ensemble(run_dir, device_str=None):
    """Rebuild five persisted members; never loads a dataset or a test split."""
    from src.utils import read_json
    folder = Path(run_dir).resolve()
    manifest = read_json(folder / "ensemble.json")
    if manifest["folds"] != [1, 2, 3, 4, 5] or manifest["source"] != "training_only_oof":
        raise ValueError("Incomplete or unsupported ensemble")
    device, members = resolve_device(device_str), []
    for fold in manifest["folds"]:
        subdir = folder / f"fold_{fold}"
        checkpoint = torch.load(subdir / "model.pt", map_location=device, weights_only=True)
        if checkpoint["fold"] != fold:
            raise ValueError("Ensemble checkpoint fold mismatch")
        model = build_model(checkpoint["config"]).to(device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        pre = joblib.load(subdir / "preprocessing.joblib")
        temperature = read_json(subdir / "calibration.json")["temperature"]
        members.append((model, pre["selected_columns"].tolist(), temperature))
    return members, manifest["threshold"]
