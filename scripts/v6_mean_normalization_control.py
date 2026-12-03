"""Matched B0 classifier control: fold-fitted StandardScaler vs input LayerNorm."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_folds
from src.engine import EarlyStopper, compute_binary_metrics, set_global_seed
from src.features import load_training_features
from src.models import MeanEmbeddingMLP
from src.utils import sha256_file

OUT = ROOT / "runs" / "v6_controlled_20261118" / "normalization"


class InputControl(nn.Module):
    def __init__(self, classifier, layer_norm):
        super().__init__()
        self.norm = nn.LayerNorm(640, elementwise_affine=False) if layer_norm else nn.Identity()
        self.classifier = classifier

    def forward(self, x):
        return self.classifier(self.norm(x))


@torch.inference_mode()
def evaluate(model, x, y):
    model.eval()
    logits = torch.cat([model(chunk) for chunk in x.split(256)])
    prob = torch.sigmoid(logits).numpy()
    return {"bce": float(F.binary_cross_entropy_with_logits(logits, y).item()),
            **compute_binary_metrics(y.numpy().astype(int), prob, 0.5)}, prob


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    rows = []
    for dataset in ("Protein", "Peptide", "Combined"):
        frame, values, _ = load_training_features(dataset, "B0_residue_mean_mlp")
        folds = load_folds(dataset, frame[["Sequence", "Label"]])
        train_idx = np.flatnonzero(folds.fold.to_numpy() != 1)
        val_idx = np.flatnonzero(folds.fold.to_numpy() == 1)
        scaler = StandardScaler().fit(values[train_idx])
        set_global_seed(43, deterministic=True)
        initial = copy.deepcopy(MeanEmbeddingMLP(dropout=0.3).state_dict())
        for norm in ("standard", "layernorm"):
            out = OUT / dataset / norm
            out.mkdir(parents=True, exist_ok=True)
            x = scaler.transform(values).astype(np.float32) if norm == "standard" else values.astype(np.float32)
            xtrain = torch.from_numpy(x[train_idx]); ytrain = torch.tensor(frame.Label.to_numpy()[train_idx], dtype=torch.float32)
            xval = torch.from_numpy(x[val_idx]); yval = torch.tensor(frame.Label.to_numpy()[val_idx], dtype=torch.float32)
            classifier = MeanEmbeddingMLP(dropout=0.3)
            classifier.load_state_dict(initial)
            model = InputControl(classifier, norm == "layernorm")
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            loader = DataLoader(TensorDataset(xtrain, ytrain), batch_size=64, shuffle=True,
                                generator=torch.Generator().manual_seed(43))
            stopper = EarlyStopper(patience=15, min_delta=1e-6, mode="max")
            history = []
            for epoch in range(1, 101):
                model.train()
                total = 0.0
                for xb, yb in loader:
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(xb)
                    loss = F.binary_cross_entropy_with_logits(logits, yb)
                    loss.backward(); optimizer.step()
                    total += F.binary_cross_entropy_with_logits(logits.detach(), yb, reduction="sum").item()
                vm, _ = evaluate(model, xval, yval)
                best = stopper.step(vm["auc"], epoch)
                history.append({"epoch": epoch, "train_minibatch_bce": total / len(train_idx),
                                "val_bce": vm["bce"], "val_auc": vm["auc"], "best": best})
                if best:
                    torch.save({"state_dict": copy.deepcopy(model.state_dict()), "epoch": epoch}, out / "best.pt")
                if stopper.should_stop:
                    break
            ckpt = torch.load(out / "best.pt", weights_only=True)
            model.load_state_dict(ckpt["state_dict"])
            tm, _ = evaluate(model, xtrain, ytrain)
            vm, prob = evaluate(model, xval, yval)
            result = {"dataset": dataset, "normalization": norm, "seed": 42, "fold": 1,
                      "classifier_initialization_shared": True, "best_epoch": ckpt["epoch"],
                      "epochs_ran": len(history), "train": tm, "validation": vm,
                      "folds_sha256": sha256_file(ROOT / "artifacts" / "splits" / f"{dataset}_folds.csv"),
                      "independent_test_loaded": False}
            (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            pd.DataFrame(history).to_csv(out / "history.csv", index=False)
            pd.DataFrame({"row_index": val_idx, "label": yval.numpy().astype(int),
                          "probability": prob}).to_csv(out / "validation_predictions.csv", index=False)
            rows.append({"dataset": dataset, "normalization": norm, "best_epoch": ckpt["epoch"],
                         "train_bce": tm["bce"], "train_auc": tm["auc"],
                         "val_bce": vm["bce"], "val_auc": vm["auc"], "val_mcc": vm["mcc"]})
            print(f"{dataset} {norm} epoch={ckpt['epoch']} val_auc={vm['auc']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "normalization_summary.csv", index=False)


if __name__ == "__main__":
    main()
