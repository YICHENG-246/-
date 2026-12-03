"""V7-only preprocessing, disjoint inner partitions, calibration and diagnostics.

The historical V6 protocol and its immutable splits are never rewritten.
"""

import copy
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from torch.utils.data import Sampler

from src.descriptors import load_descriptors, descriptor_names
from src.engine import compute_binary_metrics
from src.utils import PROJECT_ROOT, read_json, sha256_file, sequence_order_hash

CONFIG_PATH = PROJECT_ROOT / "configs" / "lean_model.json"
VARIANTS = {
    "V7_B0": (False, False, "additive"),
    "V7_Desc432": (True, False, "additive"),
    "V7_Full": (True, True, "additive"),
    "V7_Desc10": (True, True, "additive"),
    "V7_Bilinear": (True, True, "bilinear"),
}


def load_lean_config(model_id="V7_Full", path=None):
    cfg = copy.deepcopy(read_json(path or CONFIG_PATH))
    if model_id not in VARIANTS or cfg["architecture"] != "LeanResidualNeuroNet":
        raise ValueError("Unsupported V7 variant")
    cfg["model_id"] = model_id
    desc, local, fusion = VARIANTS[model_id]
    cfg["model_params"].update(use_desc_residual=desc, use_local_residual=local, fusion=fusion)
    if model_id == "V7_Desc10":
        cfg["features"].update(source="traditional10", selection="rfe", selected_features=256)
        cfg["model_params"]["descriptor_dim"] = cfg["features"]["selected_features"]
    else:
        cfg["features"].update(source="cached432", selection="none")
        cfg["model_params"]["descriptor_dim"] = 432
    t = cfg["training"]
    if t["n_splits"] != 5 or t["precision"] != "float32" or cfg["independent_test_enabled"]:
        raise ValueError("V7 requires five frozen train folds, float32, and no independent test")
    if not 0 <= t["label_smoothing"] < 1 or not 0 < t["micro_batch_size"] <= t["effective_batch_size"]:
        raise ValueError("Invalid smoothing/batch size")
    if t["effective_batch_size"] % t["micro_batch_size"] or t["max_epochs"] < 1:
        raise ValueError("Invalid accumulation/epoch count")
    if t["optimizer"] != "AdamW" or t["scheduler"] != "cosine" or t["gradient_clip_norm"] <= 0:
        raise ValueError("Unsupported V7 optimizer/scheduler/clipping")
    if t["early_stopping"]["mode"] != "max" or t["early_stopping"]["patience"] < 1:
        raise ValueError("V7 selects internal stopping AUC")
    if cfg["evaluation"]["primary_threshold"] != 0.5 or cfg["evaluation"]["temperature_bounds"] != [0.05, 20.0]:
        raise ValueError("This V7 protocol fixes the reporting threshold and temperature bounds")
    fractions = cfg["partitions"]
    if not 0 < fractions["stopping_fraction"] < 1 or not 0 < fractions["calibration_fraction"] < 1:
        raise ValueError("Inner holdouts must be positive")
    if fractions["stopping_fraction"] + fractions["calibration_fraction"] >= 1:
        raise ValueError("No fitting partition remains")
    return cfg


def inner_partitions(frame, outer_training, dataset, seed, stopping_fraction=0.15, calibration_fraction=0.15):
    """Neither stopping nor calibration rows participate in preprocessing/model fitting."""
    outer_training = np.asarray(outer_training, dtype=np.int64)
    if len(np.unique(outer_training)) != len(outer_training):
        raise ValueError("Duplicate outer-training rows")
    kinds = np.where(frame.Sequence.str.len().to_numpy() <= 50, "Peptide", "Protein")
    strata = np.array([f"{y}_{k}" if dataset == "Combined" else str(y)
                       for y, k in zip(frame.Label, kinds)])
    remaining, calibration = train_test_split(outer_training, test_size=calibration_fraction,
        stratify=strata[outer_training], random_state=seed)
    fitting, stopping = train_test_split(remaining, test_size=stopping_fraction / (1 - calibration_fraction),
        stratify=strata[remaining], random_state=seed + 1000)
    return tuple(np.sort(x) for x in (fitting, stopping, calibration))


class JointStratifiedSampler(Sampler):
    """Interleave shuffled label/type strata without replacement or dropped rows."""
    def __init__(self, strata, seed):
        self.strata, self.seed, self.epoch = np.asarray(strata), seed, 0

    def __len__(self):
        return len(self.strata)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        groups = [rng.permutation(np.flatnonzero(self.strata == s)).tolist()
                  for s in np.unique(self.strata)]
        # Proportional interleaving keeps the dataset's empirical class prior.
        order = []
        for group in groups:
            order.extend((j / len(group) + rng.uniform(0, 1 / len(group)), i)
                         for j, i in enumerate(group))
        return iter([i for _, i in sorted(order)])


def load_lean_descriptors(dataset, frame, source="cached432"):
    if source == "cached432":
        values, provenance = load_descriptors(dataset, frame)
        return values, descriptor_names(), provenance
    if source != "traditional10":
        raise ValueError("Unknown descriptor source")
    folder = PROJECT_ROOT.parent / "BiToxNet" / "Derived" / dataset
    path, meta_path = folder / "trad_train.csv", folder / "trad_train.json"
    metadata = read_json(meta_path)
    if metadata["input_sha256"] != sha256_file(PROJECT_ROOT / "data" / "raw" / dataset / "train.csv"):
        raise ValueError("Traditional feature input hash mismatch")
    if metadata["sequence_order_sha256"] != sequence_order_hash(frame.Sequence.tolist()):
        raise ValueError("Traditional feature sequence order mismatch")
    table = pd.read_csv(path)
    pd.testing.assert_frame_equal(table[["Sequence", "Label"]], frame[["Sequence", "Label"]], check_dtype=False)
    names = table.columns[2:].tolist()
    families = {name.split("_", 1)[0] for name in names}
    if len(names) != 2268 or families != {"AAC", "DPC", "PAAC", "CKSAAGP", "DDE", "QSOrder", "DistancePair", "BLOSUM62", "ZScale", "PHYC"}:
        raise ValueError("Unexpected ten-family descriptor schema")
    values = table.iloc[:, 2:].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite traditional descriptors")
    return values, names, {"path": str(path), "sha256": sha256_file(path),
        "metadata_sha256": sha256_file(meta_path), "definition": "existing reproduction; PHYC approximated; Protein positions binned to 50"}


def fit_preprocessing(means, descriptors, labels, fitting, features):
    """Only called during explicitly requested training; RFE never sees holdouts."""
    mean_scaler = StandardScaler().fit(means[fitting].astype(np.float64))
    desc_scaler = StandardScaler().fit(descriptors[fitting].astype(np.float64))
    selected = np.arange(descriptors.shape[1])
    if features["selection"] == "rfe":
        selector = RFE(LogisticRegression(max_iter=2000, C=1., random_state=42),
                       n_features_to_select=features["selected_features"], step=0.2)
        selector.fit(desc_scaler.transform(descriptors[fitting].astype(np.float64)), labels[fitting])
        selected = np.flatnonzero(selector.support_)
    elif features["selection"] != "none":
        raise ValueError("Unsupported feature selection")
    return {"mean_scaler": mean_scaler, "descriptor_scaler": desc_scaler,
            "selected_columns": selected, "fitting_rows": np.asarray(fitting).copy()}


def install_preprocessing(model, pre):
    from src.lean_model import FrozenStandardScaler
    if isinstance(model.mean_normalizer, FrozenStandardScaler):
        model.mean_normalizer.set_statistics(pre["mean_scaler"].mean_, pre["mean_scaler"].scale_)
    chosen, scaler = pre["selected_columns"], pre["descriptor_scaler"]
    model.descriptor_normalizer.set_statistics(scaler.mean_[chosen], scaler.scale_[chosen])


def smooth_labels(labels, epsilon):
    if not 0 <= epsilon < 1:
        raise ValueError("Invalid label smoothing")
    return labels * (1 - epsilon) + 0.5 * epsilon


def fit_temperature(logits, labels):
    z, y = np.asarray(logits, dtype=np.float64), np.asarray(labels, dtype=np.float64)
    if z.shape != y.shape or z.ndim != 1 or not np.isfinite(z).all() or set(np.unique(y)) != {0., 1.}:
        raise ValueError("Temperature calibration needs finite logits and both labels")
    objective = lambda log_t: float(np.mean(np.logaddexp(0., z / np.exp(log_t)) - y * z / np.exp(log_t)))
    result = minimize_scalar(objective, bounds=(np.log(0.05), np.log(20.)), method="bounded")
    if not result.success or objective(0.) <= result.fun:
        return 1.
    return float(np.exp(result.x))


def calibration_metrics(labels, probabilities, bins=10):
    y, p = np.asarray(labels), np.asarray(probabilities)
    ece = 0.
    indices = np.minimum((p * bins).astype(int), bins - 1)
    for b in range(bins):
        selected = indices == b
        if selected.any():
            ece += selected.mean() * abs(p[selected].mean() - y[selected].mean())
    clipped = np.clip(p, 1e-12, 1 - 1e-12)
    return {"brier": float(np.mean((p - y) ** 2)), "ece": float(ece),
            "bce": float(np.mean(-y * np.log(clipped) - (1 - y) * np.log1p(-clipped)))}


def select_oof_threshold(labels, probabilities):
    """Development selection only; tuned OOF MCC is an apparent, reused-data metric."""
    candidates = np.linspace(0.01, 0.99, 197)
    scores = [compute_binary_metrics(labels, probabilities, float(t))["mcc"] for t in candidates]
    best = sorted(range(len(candidates)), key=lambda i: (-scores[i], abs(candidates[i] - 0.5)))[0]
    return float(candidates[best])


@torch.inference_mode()
def predict_ensemble(batch, members):
    """members = [(model, selected_raw_columns, temperature), ...]; batch contains raw descriptors."""
    if len(members) != 5:
        raise ValueError("Deployment requires all five calibrated fold checkpoints")
    probabilities = []
    for model, columns, temperature in members:
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Invalid checkpoint temperature")
        model.eval()
        view = dict(batch)
        view["global_descriptors"] = batch["global_descriptors"][:, columns]
        probabilities.append(torch.sigmoid(model(view) / temperature))
    return torch.stack(probabilities).mean(dim=0)
