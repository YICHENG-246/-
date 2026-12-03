"""Training-only V9 fivefold development with train-only candidate selection."""

import copy
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from scipy.special import expit
from src.data import load_folds
from src.engine import EarlyStopper, set_global_seed, collect_environment_snapshot, compute_binary_metrics
from src.lean_protocol import calibration_metrics, smooth_labels
from src.local_engine import move_inputs
from src.models import count_parameters
from src.utils import PROJECT_ROOT as ROOT, read_json, write_json, sha256_file, sequence_hash, timestamp
from src.v8_data import V8Dataset, v8_loader
from src.v9_protocol import build_v9_model, epoch_learning_rate, v8_temperature, balanced_oof_threshold
from src.v9_preflight import run_preflight


def implementation_hashes():
    paths = [*sorted((ROOT / "src").glob("*.py")), ROOT / "scripts/v9.py",
             ROOT / "configs/v9_model.json",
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
            raise RuntimeError("Nonfinite V9 predictions")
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
        (strong if name.startswith(("residual_head.", "film.")) else regular).append(parameter)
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
            raise RuntimeError("Nonfinite V9 training loss")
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


def run_v9_experiment(dataset, config, run_dir, device_str="cuda", folds_to_run=(1, 2, 3, 4, 5), max_epochs=None):
    folder, cfg = Path(run_dir).resolve(), copy.deepcopy(config)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("Preserve prior V9 run; select a new directory")
    t = cfg["training"]
    maximum = t["max_epochs"] if max_epochs is None else max_epochs
    if maximum < 1 or any(f not in range(1, 6) for f in folds_to_run):
        raise ValueError("Invalid V9 epochs/folds")
    view = V8Dataset(dataset, 1, "train")
    # Residue summaries are computed once; every scaler is fitted within one inner fold.
    means = np.stack([array.mean(axis=0, dtype=np.float64) for array in view.arrays])
    stds = None
    if cfg["model_params"].get("use_std_anchor", False):
        stds = np.stack([np.sqrt(array.astype(np.float64).var(axis=0, ddof=1) + 1e-5) for array in view.arrays])
    features = np.concatenate([means, stds], axis=1) if stds is not None else means
    if cfg["model_params"].get("use_log_length", False):
        features = np.concatenate([features, np.log(view.frame.Sequence.str.len().to_numpy()[:, None])], axis=1)
    folds = load_folds(dataset, view.frame)
    device = torch.device(device_str)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    device_cache = view.prepare_device_cache(device)
    print(f"{timestamp()} {cfg['model_id']} {dataset}: equivalent CUDA input cache={device_cache}", flush=True)
    cfg["dataset"] = dataset
    cfg["runtime"] = {"folds": list(folds_to_run), "max_epochs": maximum, "inner_splits": 5,
                       "independent_test_loaded": False, "aggregation": "mean of inner-member calibrated probabilities"}
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "config.json", cfg)
    write_json(folder / "environment.json", collect_environment_snapshot(device))
    write_json(folder / "provenance.json", {"inputs": view.provenance, "sources": implementation_hashes(),
        "folds_sha256": sha256_file(ROOT / "artifacts/splits" / f"{dataset}_folds.csv"), "independent_test_loaded": False})
    records, outputs = [], []
    for current in folds_to_run:
        started = time.monotonic()
        outer_training = np.flatnonzero(folds.fold.to_numpy() != current)
        validation = np.flatnonzero(folds.fold.to_numpy() == current)
        fold_dir = folder / f"fold_{current}"
        fold_dir.mkdir()
        strata = np.where(view.frame.Sequence.str.len().to_numpy()[outer_training] <= 50, "Peptide", "Protein")
        if dataset != "Combined":
            strata = np.repeat(dataset, len(outer_training))
        strata = np.char.add(np.char.add(view.frame.Label.to_numpy()[outer_training].astype(str), "_"), strata)
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=t["seed"] + current)
        inner_splits = list(splitter.split(outer_training, strata))
        write_json(fold_dir / "partitions.json", {"inner_folds": [
            {"fitting": outer_training[fit].tolist(), "validation_and_early_stopping": outer_training[val].tolist()}
            for fit, val in inner_splits], "outer_validation": validation.tolist(),
            "normalization": "StandardScaler fitted separately on each inner fitting fold"})
        member_models, member_checkpoints = [], []
        oof_rows, oof_y, oof_z = [], [], []
        inner_records = []
        for inner, (fit_rel, val_rel) in enumerate(inner_splits, start=1):
            seed = t["seed"] + current * 100 + inner
            set_global_seed(seed, deterministic=True)
            fitting, stopping = outer_training[fit_rel], outer_training[val_rel]
            member_dir = fold_dir / f"inner_{inner}"
            member_dir.mkdir()
            model = build_v9_model(cfg).to(device)
            scaler = StandardScaler().fit(features[fitting])
            model.mean_normalizer.set_statistics(scaler.mean_, scaler.scale_)
            if getattr(model, "gate_local", False):
                lengths = np.log(view.frame.Sequence.str.len().to_numpy(dtype=np.float64)[fitting][:, None])
                length_scaler = StandardScaler().fit(lengths)
                model.length_normalizer.set_statistics(length_scaler.mean_, length_scaler.scale_)
            if model.use_film:
                stat_scaler = StandardScaler().fit(view.descriptors[fitting, 421:432].astype(np.float64))
                model.stat_normalizer.set_statistics(stat_scaler.mean_, stat_scaler.scale_)
            optimizer = optimizer_v8(model, t)
            training = v8_loader(view, fitting, t["micro_batch_size"], True, seed)
            stop_batches = v8_loader(view, stopping, t["micro_batch_size"])
            first_batch = next(iter(v8_loader(view, fitting[:min(4, len(fitting))], 4)))
            audit_batch = move_inputs(first_batch, device)
            audit_batch["labels"] = first_batch["labels"].to(device)
            audit = run_preflight(model, audit_batch, cfg["preflight"]["max_parameters"],
                cfg["preflight"]["max_aux_gradient_ratio"], t["prototype_diversity_weight"])
            if inner == 1:
                write_json(fold_dir / "preflight.json", audit)
            stopper, history = EarlyStopper(**t["early_stopping"]), []
            for epoch in range(1, maximum + 1):
                lr = epoch_learning_rate(epoch, maximum, t)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                loss = train_v8_epoch(model, training, optimizer, device, t)
                _, stop_y, stop_z, _ = evaluate_v8(model, stop_batches, device)
                metrics = compute_binary_metrics(stop_y, expit(stop_z), .5)
                improved = stopper.step(metrics["auc"], epoch)
                if improved:
                    checkpoint = {"config": cfg, "fold": current, "inner_fold": inner, "seed": seed,
                        "best_epoch": epoch, "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
                    temporary = member_dir / "model.pt.tmp"
                    torch.save(checkpoint, temporary)
                    temporary.replace(member_dir / "model.pt")
                history.append({"epoch": epoch, "learning_rate": lr, "is_best": improved, **loss, "stopping_auc": metrics["auc"]})
                pd.DataFrame(history).to_csv(member_dir / "history.csv", index=False)
                if stopper.should_stop:
                    break
            checkpoint = torch.load(member_dir / "model.pt", map_location=device, weights_only=True)
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            rows, y, z, _ = evaluate_v8(model, stop_batches, device)
            oof_rows.extend(rows.tolist()); oof_y.extend(y.tolist()); oof_z.extend(z.tolist())
            member_models.append(model); member_checkpoints.append(checkpoint)
            inner_records.append({"inner_fold": inner, "best_epoch": checkpoint["best_epoch"], "epochs_ran": len(history),
                                  "n_fitting": len(fitting), "n_oof": len(stopping)})
            write_json(member_dir / "result.json", inner_records[-1])
            print(f"{timestamp()} {cfg['model_id']} {dataset} outer={current} inner={inner} best_epoch={checkpoint['best_epoch']} seconds={time.monotonic()-started:.1f}", flush=True)
        temperature = v8_temperature(np.asarray(oof_z), np.asarray(oof_y), cfg["evaluation"]["temperature_bounds"])
        write_json(fold_dir / "calibration.json", {"temperature": temperature, "rows": oof_rows,
            "method": "single scalar fit to pooled inner five-fold OOF logits", "before": calibration_metrics(oof_y, expit(oof_z)),
            "after": calibration_metrics(oof_y, expit(np.asarray(oof_z) / temperature))})
        outer_logits, outer_probs, aux_list, differences = [], [], [], []
        for inner, (model, checkpoint) in enumerate(zip(member_models, member_checkpoints), start=1):
            rows, y, z, aux = evaluate_v8(model, v8_loader(view, validation, t["micro_batch_size"]), device)
            reloaded = build_v9_model(cfg).to(device)
            reloaded.load_state_dict(checkpoint["model_state_dict"], strict=True)
            _, _, repeat, _ = evaluate_v8(reloaded, v8_loader(view, validation, t["micro_batch_size"]), device)
            difference = float(np.abs(repeat - z).max())
            differences.append(difference); outer_logits.append(z); outer_probs.append(expit(z / temperature)); aux_list.append(aux)
            torch.save({**checkpoint, "model_state_dict": {k: v.detach().cpu() for k, v in checkpoint["model_state_dict"].items()}},
                       fold_dir / f"inner_{inner}" / "model.pt")
            del reloaded
        if max(differences) > 1e-6 or not np.array_equal(rows, validation):
            raise ValueError("V9 checkpoint/row mapping differs")
        z = np.mean(outer_logits, axis=0)
        raw_probability = np.mean([expit(q) for q in outer_logits], axis=0)
        probability = np.mean(outer_probs, axis=0)
        aux = {k: float(np.mean([a[k] for a in aux_list])) for k in aux_list[0]}
        output = folds.iloc[rows].copy()
        output["logit"], output["raw_probability"], output["probability"] = z, raw_probability, probability
        output["temperature"] = temperature
        outputs.append(output)
        record = {"fold": current, "inner_best_epochs": [r["best_epoch"] for r in inner_records],
            "temperature": temperature, "reload_max_logit_difference": max(differences), **aux,
            **compute_binary_metrics(y, probability, .5), **calibration_metrics(y, probability),
            "raw_auc": compute_binary_metrics(y, raw_probability, .5)["auc"]}
        records.append(record)
        write_json(fold_dir / "result.json", record)
        write_json(fold_dir / "inner_results.json", inner_records)
        export_validation_maps(member_models[0], view, validation, fold_dir, device)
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


def load_v9_ensemble(folder, device):
    folder = Path(folder)
    manifest = read_json(folder / "ensemble.json")
    if manifest["folds"] != [1, 2, 3, 4, 5] or manifest["source"] != "training_only_calibrated_oof":
        raise ValueError("Incomplete V9 ensemble")
    members = []
    for fold in range(1, 6):
        subdir = folder / f"fold_{fold}"
        temperature = read_json(subdir / "calibration.json")["temperature"]
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Invalid V9 temperature")
        for inner in range(1, 6):
            checkpoint = torch.load(subdir / f"inner_{inner}" / "model.pt", map_location=device, weights_only=True)
            if checkpoint["fold"] != fold or checkpoint["inner_fold"] != inner:
                raise ValueError("Wrong nested V9 checkpoint fold")
            model = build_v9_model(checkpoint["config"]).to(device)
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            model.eval()
            members.append((model, list(range(432)), temperature))
    return members, manifest["threshold"]

