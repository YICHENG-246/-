"""Training-only V8 fivefold development with disjoint stopping/calibration."""

import copy
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from src.data import load_folds
from src.engine import EarlyStopper, set_global_seed, collect_environment_snapshot, compute_binary_metrics
from src.lean_protocol import inner_partitions, calibration_metrics, smooth_labels
from src.local_engine import move_inputs
from src.models import count_parameters
from src.utils import PROJECT_ROOT as ROOT, read_json, write_json, sha256_file, sequence_hash, timestamp
from src.v8_data import V8Dataset, v8_loader
from src.v8_protocol import build_v8_model, epoch_learning_rate, v8_temperature, balanced_oof_threshold


def implementation_hashes():
    paths = [*sorted((ROOT / "src").glob("*.py")), ROOT / "scripts/v8.py",
             ROOT / "scripts/run_v8_pipeline.py", ROOT / "configs/v8_model.json",
             ROOT / "configs/v8_embedding.json", ROOT / "configs/embedding.json",
             ROOT / "configs/descriptors.json", ROOT / "artifacts/protocol_lock.json"]
    return {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in paths}


@torch.inference_mode()
def evaluate_v8(model, batches, device):
    model.eval()
    rows, labels, logits = [], [], []
    anchors, deltas = [], []
    for batch in batches:
        z, aux = model(move_inputs(batch, device), return_aux=True)
        if not torch.isfinite(z).all():
            raise RuntimeError("Nonfinite V8 predictions")
        rows.extend(batch["row_indices"].tolist())
        labels.extend(batch["labels"].long().tolist())
        logits.extend(z.cpu().double().tolist())
        anchors.extend(aux["anchor_logit"].cpu().double().tolist())
        deltas.extend(aux.get("cross_delta", torch.zeros_like(z)).cpu().double().tolist())
    return (np.array(rows, dtype=int), np.array(labels, dtype=int), np.array(logits),
        {"anchor_logit_mean": float(np.mean(anchors)), "anchor_logit_std": float(np.std(anchors)),
         "cross_delta_mean": float(np.mean(deltas)), "cross_delta_std": float(np.std(deltas)),
         "prototype_diversity_loss": float(model.prototype_diversity_loss().cpu())})


def optimizer_v8(model, cfg):
    regular, strong = [], []
    for name, parameter in model.named_parameters():
        (strong if name.startswith(("cross_head.", "desc_encoder.")) else regular).append(parameter)
    return torch.optim.AdamW([{"params": regular, "weight_decay": cfg["anchor_weight_decay"]},
                             {"params": strong, "weight_decay": cfg["cross_weight_decay"]}], lr=cfg["learning_rate"])


def train_v8_epoch(model, batches, optimizer, device, cfg):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    accumulation = cfg["effective_batch_size"] // cfg["micro_batch_size"]
    count = len(batches.dataset)
    sums = {"train_total_loss": 0., "train_smoothed_bce": 0., "train_proto_diversity": 0.}
    for step, batch in enumerate(batches):
        logits = model(move_inputs(batch, device))
        target = smooth_labels(batch["labels"].to(device), cfg["label_smoothing"])
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
        diversity = model.prototype_diversity_loss()
        loss = bce + cfg["prototype_diversity_weight"] * diversity
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite V8 training loss")
        group_size = min(cfg["effective_batch_size"], count - (step // accumulation) * cfg["effective_batch_size"])
        size = len(target)
        (loss * size / group_size).backward()
        for key, value in (("train_total_loss", loss), ("train_smoothed_bce", bce), ("train_proto_diversity", diversity)):
            sums[key] += value.detach().item() * size
        if (step + 1) % accumulation == 0 or step + 1 == len(batches):
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip_norm"], error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    return {key: value / count for key, value in sums.items()}


@torch.inference_mode()
def export_validation_maps(model, view, validation, fold_dir, device):
    if not model.use_mil_proto:
        return
    model.eval()
    chosen = []
    for label in (0, 1):
        chosen.extend([int(i) for i in validation if int(view.frame.iloc[i].Label) == label][:2])
    examples = []
    for batch in v8_loader(view, chosen, 1):
        _, aux = model(move_inputs(batch, device), return_aux=True)
        row = int(batch["row_indices"][0])
        sequence = view.frame.iloc[row].Sequence
        attention = aux["mil_attention"][0, :len(sequence)].cpu().numpy()
        similarity = aux["residue_proto_sim"][0, :len(sequence)].cpu().numpy()
        top = np.argsort(-attention)[:max(1, int(np.ceil(.1 * len(sequence))))]
        examples.append({"row_index": row, "sequence_sha256": sequence_hash(sequence),
            "sequence": sequence, "label": int(view.frame.iloc[row].Label),
            "mil_attention": attention.tolist(), "residue_proto_similarity": similarity.tolist(),
            "top_attention_positions_1based": (top + 1).tolist(),
            "cysteine_fraction_top_attention": float(np.mean([sequence[i] == "C" for i in top])),
            "cysteine_fraction_sequence": sequence.count("C") / len(sequence),
            "interpretation": "exploratory attention/prototype similarity; not validated causal toxicity attribution"})
    write_json(fold_dir / "validation_residue_maps.json", examples)


def run_v8_experiment(dataset, config, run_dir, device_str="cuda", folds_to_run=(1, 2, 3, 4, 5), max_epochs=None):
    folder, cfg = Path(run_dir).resolve(), copy.deepcopy(config)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("Preserve prior V8 run; select a new directory")
    t = cfg["training"]
    maximum = t["max_epochs"] if max_epochs is None else max_epochs
    if maximum < 1 or any(f not in range(1, 6) for f in folds_to_run):
        raise ValueError("Invalid V8 epochs/folds")
    view = V8Dataset(dataset, cfg["model_params"]["num_esm_layers"], "train")
    folds = load_folds(dataset, view.frame)
    device = torch.device(device_str)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    device_cache = view.prepare_device_cache(device)
    print(f"{timestamp()} {cfg['model_id']} {dataset}: equivalent CUDA input cache={device_cache}", flush=True)
    cfg["dataset"] = dataset
    cfg["runtime"] = {"folds": list(folds_to_run), "max_epochs": maximum, "independent_test_loaded": False}
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "config.json", cfg)
    write_json(folder / "environment.json", collect_environment_snapshot(device))
    write_json(folder / "provenance.json", {"inputs": view.provenance, "sources": implementation_hashes(),
        "folds_sha256": sha256_file(ROOT / "artifacts/splits" / f"{dataset}_folds.csv"), "independent_test_loaded": False})
    records, outputs = [], []
    for current in folds_to_run:
        started = time.monotonic()
        seed = t["seed"] + current
        set_global_seed(seed, deterministic=True)
        fitting, stopping, calibration = inner_partitions(view.frame, np.flatnonzero(folds.fold.to_numpy() != current),
            dataset, seed, **cfg["partitions"])
        validation = np.flatnonzero(folds.fold.to_numpy() == current)
        fold_dir = folder / f"fold_{current}"
        fold_dir.mkdir()
        write_json(fold_dir / "partitions.json", {"fitting": fitting.tolist(), "stopping": stopping.tolist(),
            "calibration": calibration.tolist(), "outer_validation": validation.tolist(),
            "normalization": "BatchNorm running statistics updated on fitting batches only"})
        model = build_v8_model(cfg).to(device)
        optimizer = optimizer_v8(model, t)
        training = v8_loader(view, fitting, t["micro_batch_size"], True, seed)
        stop_batches = v8_loader(view, stopping, t["micro_batch_size"])
        stopper = EarlyStopper(**t["early_stopping"])
        history = []
        for epoch in range(1, maximum + 1):
            lr = epoch_learning_rate(epoch, maximum, t)
            for group in optimizer.param_groups:
                group["lr"] = lr
            loss = train_v8_epoch(model, training, optimizer, device, t)
            _, fit_y, fit_z, fit_aux = evaluate_v8(model, v8_loader(view, fitting, t["micro_batch_size"]), device)
            _, stop_y, stop_z, stop_aux = evaluate_v8(model, stop_batches, device)
            metrics = compute_binary_metrics(stop_y, expit(stop_z), .5)
            improved = stopper.step(metrics["auc"], epoch)
            if improved:
                checkpoint = {"config": cfg, "fold": current, "seed": seed, "best_epoch": epoch,
                    "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
                temporary = fold_dir / "model.pt.tmp"
                torch.save(checkpoint, temporary)
                temporary.replace(fold_dir / "model.pt")
            history.append({"epoch": epoch, "learning_rate": lr, "is_best": improved, **loss,
                "fitting_bce": calibration_metrics(fit_y, expit(fit_z))["bce"],
                "stopping_bce": calibration_metrics(stop_y, expit(stop_z))["bce"], "stopping_auc": metrics["auc"],
                **{f"fitting_{k}": v for k, v in fit_aux.items()}, **{f"stopping_{k}": v for k, v in stop_aux.items()}})
            pd.DataFrame(history).to_csv(fold_dir / "history.csv", index=False)
            print(f"{timestamp()} {cfg['model_id']} {dataset} fold={current} epoch={epoch} fit_bce={history[-1]['fitting_bce']:.4f} stop_auc={metrics['auc']:.4f} seconds={time.monotonic()-started:.1f}", flush=True)
            if stopper.should_stop:
                break
        checkpoint = torch.load(fold_dir / "model.pt", map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        cal_rows, cal_y, cal_z, _ = evaluate_v8(model, v8_loader(view, calibration, t["micro_batch_size"]), device)
        temperature = v8_temperature(cal_z, cal_y, cfg["evaluation"]["temperature_bounds"])
        write_json(fold_dir / "calibration.json", {"temperature": temperature, "rows": cal_rows.tolist(),
            "before": calibration_metrics(cal_y, expit(cal_z)), "after": calibration_metrics(cal_y, expit(cal_z / temperature))})
        rows, y, z, aux = evaluate_v8(model, v8_loader(view, validation, t["micro_batch_size"]), device)
        reloaded = build_v8_model(cfg).to(device)
        reloaded.load_state_dict(checkpoint["model_state_dict"], strict=True)
        _, _, repeat, _ = evaluate_v8(reloaded, v8_loader(view, validation, t["micro_batch_size"]), device)
        difference = float(np.abs(repeat - z).max())
        if difference > 1e-6 or not np.array_equal(rows, validation):
            raise ValueError("V8 checkpoint/row mapping differs")
        output = folds.iloc[rows].copy()
        output["logit"], output["raw_probability"], output["probability"] = z, expit(z), expit(z / temperature)
        output["temperature"] = temperature
        outputs.append(output)
        record = {"fold": current, "best_epoch": checkpoint["best_epoch"], "epochs_ran": len(history),
            "temperature": temperature, "reload_max_logit_difference": difference, **aux,
            **compute_binary_metrics(y, expit(z / temperature), .5), **calibration_metrics(y, expit(z / temperature)),
            "raw_auc": compute_binary_metrics(y, expit(z), .5)["auc"]}
        records.append(record)
        write_json(fold_dir / "result.json", record)
        if model.layer_mixer.num_layers > 1:
            write_json(fold_dir / "layer_weights.json", {"layers": [6, 12, 18, 24, 27, 30],
                "global": model.layer_mixer.global_logits.softmax(0).detach().cpu().tolist(),
                "local": model.layer_mixer.local_logits.softmax(0).detach().cpu().tolist()})
        export_validation_maps(model, view, validation, fold_dir, device)
        pd.DataFrame(records).to_csv(folder / "fold_metrics.csv", index=False)
    oof = pd.concat(outputs).sort_values("row_index")
    complete = list(folds_to_run) == [1, 2, 3, 4, 5]
    oof.to_csv(folder / ("oof_predictions.csv" if complete else "validation_predictions.csv"), index=False)
    summary = {"dataset": dataset, "model_id": cfg["model_id"], "folds": list(folds_to_run),
        "independent_test_evaluated": False, "trainable_parameters": count_parameters(model)[1],
        "fixed_threshold_metrics": compute_binary_metrics(oof.label.to_numpy(), oof.probability.to_numpy(), .5),
        "raw_fixed_threshold_metrics": compute_binary_metrics(oof.label.to_numpy(), oof.raw_probability.to_numpy(), .5),
        "fold_mean_sd": {k: {"mean": float(np.mean([r[k] for r in records])),
                            "sd": float(np.std([r[k] for r in records], ddof=1)) if complete else None}
                         for k in ("auc", "mcc", "sensitivity", "specificity", "accuracy")},
        "pooled_calibration_before": calibration_metrics(oof.label, oof.raw_probability),
        "pooled_calibration_after": calibration_metrics(oof.label, oof.probability)}
    if complete:
        selection = balanced_oof_threshold(oof.label.to_numpy(), oof.probability.to_numpy(), cfg["evaluation"]["max_sensitivity_specificity_gap"])
        summary["threshold_selection"] = selection
        write_json(folder / "ensemble.json", {"folds": [1, 2, 3, 4, 5], "model_id": cfg["model_id"],
            "threshold": selection["threshold"], "source": "training_only_calibrated_oof",
            "aggregation": "mean_calibrated_probability", "threshold_constraint": selection})
    write_json(folder / "summary.json", summary)
    return folder


def load_v8_ensemble(folder, device):
    folder = Path(folder)
    manifest = read_json(folder / "ensemble.json")
    if manifest["folds"] != [1, 2, 3, 4, 5] or manifest["source"] != "training_only_calibrated_oof":
        raise ValueError("Incomplete V8 ensemble")
    members = []
    for fold in range(1, 6):
        subdir = folder / f"fold_{fold}"
        checkpoint = torch.load(subdir / "model.pt", map_location=device, weights_only=True)
        if checkpoint["fold"] != fold:
            raise ValueError("Wrong V8 checkpoint fold")
        model = build_v8_model(checkpoint["config"]).to(device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        temperature = read_json(subdir / "calibration.json")["temperature"]
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Invalid V8 temperature")
        members.append((model, list(range(432)), temperature))
    return members, manifest["threshold"]
