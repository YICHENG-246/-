"""Train-only V6 branch controls and bounded hyperparameter search.

All comparisons use the existing fold assignments. No independent-test file is read.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_folds
from src.descriptors import load_descriptors
from src.engine import EarlyStopper, compute_binary_metrics, resolve_device, set_global_seed
from src.full_engine import DescribedDataset, fit_descriptor_scaler, full_loader
from src.local_data import LocalTrainingDataset
from src.local_engine import move_inputs
from src.routed_model import RoutedHierarchicalNeuroNet
from src.layers import clear_padding, masked_mean
from src.utils import sha256_file

OUT = ROOT / "runs" / "v6_controlled_20261118"
THRESHOLD = 0.5
MAX_EPOCHS = 100
PATIENCE = 15
SEEDS = (42, 2026, 3407)

# Frozen before observing this search's validation results. Baseline is c0.
CANDIDATES = {
    "c0": (1e-3, 1e-4, 0.3),
    "c1": (3e-4, 1e-4, 0.3),
    "c2": (1e-4, 1e-4, 0.3),
    "c3": (1e-3, 1e-3, 0.3),
    "c4": (3e-4, 1e-3, 0.3),
    "c5": (3e-4, 1e-2, 0.3),
    "c6": (1e-3, 1e-4, 0.5),
    "c7": (3e-4, 1e-3, 0.5),
}


class ControlledV6(RoutedHierarchicalNeuroNet):
    def __init__(self, mode="full", **kwargs):
        super().__init__(**kwargs)
        if mode not in {"full", "mean", "deep"}:
            raise ValueError(mode)
        self.mode = mode

    def forward(self, batch, return_aux=False):
        mask = batch["mask"]
        if self.mode != "mean":
            values = self.projection(batch["residue_embeddings"], batch["aa_ids"],
                                     batch["residue_attributes"], mask)
            for block in self.blocks:
                values = block(values, mask)
            values = clear_padding(self.local_norm(values), mask)
            biochemical = self.descriptor_encoder(batch["global_descriptors"].index_select(1, self.biochemical_indices))
            deep, _ = self.pooling(values, mask, biochemical)
            deep = self.deep_norm(deep)
        else:
            deep = None
        mean = self.mean_branch(masked_mean(batch["residue_embeddings"], mask)) if self.mode != "deep" else None
        if self.mode == "full":
            lengths = mask.sum(dim=1)
            routing_inputs = torch.stack([torch.log1p(lengths.to(deep.dtype)) / math.log1p(1000),
                                          (lengths <= 50).to(deep.dtype)], dim=-1)
            alpha = torch.sigmoid(self.router(routing_inputs))
            features = alpha * deep + (1 - alpha) * mean
        elif self.mode == "mean":
            features, alpha = mean, None
        else:
            features, alpha = deep, None
        logits = self.shared_head(features).squeeze(-1)
        return (logits, {"fusion_gate": alpha}) if return_aux else logits


def load_data(dataset):
    residues = LocalTrainingDataset(dataset)
    raw, _ = load_descriptors(dataset, residues.frame)
    folds = load_folds(dataset, residues.frame)
    assignments = folds.fold.to_numpy()
    train_idx = np.flatnonzero(assignments != 1)
    val_idx = np.flatnonzero(assignments == 1)
    scaler = fit_descriptor_scaler(raw, train_idx)
    scaled = scaler.transform(raw.astype(np.float64)).astype(np.float32)
    return DescribedDataset(residues, scaled), train_idx, val_idx


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    rows, labels, probs, gates = [], [], [], []
    loss_sum = 0.0
    for batch in loader:
        logits, aux = model(move_inputs(batch, device), return_aux=True)
        y = batch["labels"].to(device)
        loss_sum += F.binary_cross_entropy_with_logits(logits, y, reduction="sum").item()
        rows.extend(batch["row_indices"].tolist())
        labels.extend(y.cpu().int().tolist())
        probs.extend(torch.sigmoid(logits).cpu().tolist())
        if aux["fusion_gate"] is not None:
            gates.extend(aux["fusion_gate"].flatten().cpu().tolist())
    metrics = compute_binary_metrics(np.asarray(labels), np.asarray(probs), THRESHOLD)
    return {"bce": loss_sum / len(labels), **metrics, "gate_mean": float(np.mean(gates)) if gates else None,
            "gate_std": float(np.std(gates)) if gates else None}, pd.DataFrame({"row_index": rows, "label": labels, "probability": probs})


def gradient_diagnostics(model, loader, device):
    model.train()
    batch = next(iter(loader))
    model.zero_grad(set_to_none=True)
    logits = model(move_inputs(batch, device))
    F.binary_cross_entropy_with_logits(logits, batch["labels"].to(device)).backward()
    def norm(module):
        return float(math.sqrt(sum(float(p.grad.detach().square().sum()) for p in module.parameters() if p.grad is not None)))
    result = {"deep_projection": norm(model.projection), "deep_blocks": norm(model.blocks),
              "deep_pooling": norm(model.pooling), "mean_branch": norm(model.mean_branch),
              "router": norm(model.router), "head": norm(model.shared_head)}
    model.zero_grad(set_to_none=True)
    return result


def train_one(dataset, view, train_idx, val_idx, name, mode, lr, wd, dropout, alpha, seed, device):
    path = OUT / dataset / name / f"seed{seed}"
    if (path / "result.json").exists():
        return json.loads((path / "result.json").read_text(encoding="utf-8"))
    path.mkdir(parents=True, exist_ok=True)
    params = json.loads((ROOT / "configs" / "routed_model.json").read_text(encoding="utf-8"))["model_params"]
    params.update(dropout=dropout, initial_deep_weight=alpha)
    # Same full-model initialization for all branch modes with identical seed.
    set_global_seed(seed + 1, deterministic=True)
    model = ControlledV6(mode=mode, **params).to(device)
    train_loader = full_loader(view, train_idx, 16, True, seed + 1)
    train_eval_loader = full_loader(view, train_idx, 16)
    val_loader = full_loader(view, val_idx, 16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    stopper = EarlyStopper(patience=PATIENCE, min_delta=1e-6, mode="max")
    history = []
    start = time.monotonic()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        batch_total = len(train_loader)
        train_loss_sum = 0.0
        for batch_id, batch in enumerate(train_loader):
            group_start = (batch_id // 4) * 64
            group_count = min(64, len(train_idx) - group_start)
            logits = model(move_inputs(batch, device))
            loss = F.binary_cross_entropy_with_logits(logits, batch["labels"].to(device), reduction="sum")
            (loss / group_count).backward()
            train_loss_sum += loss.detach().item()
            if (batch_id + 1) % 4 == 0 or batch_id + 1 == batch_total:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        val_metrics, _ = evaluate(model, val_loader, device)
        best = stopper.step(val_metrics["auc"], epoch)
        history.append({"epoch": epoch, "train_minibatch_bce": train_loss_sum / len(train_idx),
                        "val_bce": val_metrics["bce"], "val_auc": val_metrics["auc"],
                        "val_mcc": val_metrics["mcc"], "best": best})
        if best:
            torch.save({"state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "epoch": epoch, "params": params, "mode": mode, "seed": seed}, path / "best.pt")
        if epoch == 1 or epoch % 10 == 0 or stopper.should_stop:
            print(f"{dataset} {name} seed={seed} epoch={epoch} auc={val_metrics['auc']:.4f} best={stopper.best_epoch} time={time.monotonic()-start:.0f}s", flush=True)
        if stopper.should_stop:
            break
    checkpoint = torch.load(path / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    train_metrics, _ = evaluate(model, train_eval_loader, device)
    val_metrics, predictions = evaluate(model, val_loader, device)
    gradients = gradient_diagnostics(model, train_eval_loader, device)
    result = {"dataset": dataset, "name": name, "mode": mode, "seed": seed, "fold": 1,
              "lr": lr, "weight_decay": wd, "dropout": dropout, "initial_deep_weight": alpha,
              "best_epoch": checkpoint["epoch"], "epochs_ran": len(history),
              "seconds": time.monotonic()-start, "train": train_metrics, "validation": val_metrics,
              "gradient_norms": gradients, "n_train": len(train_idx), "n_validation": len(val_idx),
              "folds_sha256": sha256_file(ROOT / "artifacts" / "splits" / f"{dataset}_folds.csv"),
              "independent_test_loaded": False}
    pd.DataFrame(history).to_csv(path / "history.csv", index=False)
    predictions.to_csv(path / "validation_predictions.csv", index=False)
    (path / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def run(stage):
    OUT.mkdir(parents=True, exist_ok=True)
    plan = {"fold": 1, "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "threshold": THRESHOLD,
            "selection_metric": "validation_auc", "seeds": SEEDS, "candidates": CANDIDATES,
            "gate_candidates": [0.1, 0.3, 0.5], "test_use": False}
    plan_path = OUT / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != json.loads(json.dumps(plan)):
        raise ValueError("Frozen experiment plan differs")
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    device = resolve_device(None)
    torch.set_num_threads(2)
    datasets = ("Protein", "Peptide", "Combined") if stage == "ablation" else ("Combined",)
    rows = []
    for dataset in datasets:
        view, train_idx, val_idx = load_data(dataset)
        if stage == "ablation":
            specs = [(mode, mode, *CANDIDATES["c0"], 0.1, 42) for mode in ("mean", "deep", "full")]
        elif stage == "search":
            specs = [(name, "full", *values, 0.1, 42) for name, values in CANDIDATES.items() if name != "c0"]
            specs.append(("full", "full", *CANDIDATES["c0"], 0.1, 42))
        elif stage == "gate":
            specs = [("full" if a == 0.1 else f"gate{a}", "full", *CANDIDATES["c0"], a, 42) for a in (0.1, 0.3, 0.5)]
        elif stage == "baseline_seeds":
            specs = [("full", "full", *CANDIDATES["c0"], 0.1, seed) for seed in SEEDS]
        elif stage == "c5_seeds":
            specs = [("c5", "full", *CANDIDATES["c5"], 0.1, seed) for seed in SEEDS]
        elif stage == "confirm":
            search = pd.read_csv(OUT / "search_summary.csv")
            gates = pd.read_csv(OUT / "gate_summary.csv")
            best_search = search.loc[search.val_auc.idxmax(), "name"]
            best_gate = gates.loc[gates.val_auc.idxmax(), "name"]
            selected = ["full", best_search, best_gate]
            selected = list(dict.fromkeys(selected))
            specs = []
            for name in selected:
                if name == "full":
                    lr, wd, dropout = CANDIDATES["c0"]
                    alpha = 0.1
                elif name.startswith("gate"):
                    lr, wd, dropout = CANDIDATES["c0"]
                    alpha = float(name.removeprefix("gate"))
                else:
                    lr, wd, dropout = CANDIDATES[name]
                    alpha = 0.1
                specs.extend((name, "full", lr, wd, dropout, alpha, seed) for seed in SEEDS)
        else:
            raise ValueError(stage)
        for spec in specs:
            rows.append(train_one(dataset, view, train_idx, val_idx, *spec, device))
    pd.DataFrame([{"dataset": r["dataset"], "name": r["name"], "seed": r["seed"],
                   "lr": r["lr"], "weight_decay": r["weight_decay"], "dropout": r["dropout"],
                   "alpha0": r["initial_deep_weight"], "best_epoch": r["best_epoch"],
                   "train_bce": r["train"]["bce"], "train_auc": r["train"]["auc"],
                   "val_bce": r["validation"]["bce"], "val_auc": r["validation"]["auc"],
                   "val_mcc": r["validation"]["mcc"], "gate_mean": r["validation"]["gate_mean"]}
                  for r in rows]).to_csv(OUT / f"{stage}_summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("ablation", "search", "gate", "baseline_seeds", "c5_seeds", "confirm"))
    run(parser.parse_args().stage)
