"""V9 candidate definitions and training-only selection rules."""

import copy
import numpy as np
from sklearn.model_selection import train_test_split

from src.utils import PROJECT_ROOT as ROOT, read_json
from src.v8_protocol import epoch_learning_rate, v8_temperature, balanced_oof_threshold
from src.v9_model import V9NeuroNet

CONFIG = ROOT / "configs/v9_model.json"
VARIANTS = ("V9_Anchor", "V9_AnchorLen", "V9_Local", "V9_LocalFiLM", "V9_Std",
            "V9_LocalSimple", "V9_GatedLocal", "V9_NoMask", "V9_NoScaler")


def load_v9_config(model_id="V9_Anchor"):
    if model_id not in VARIANTS:
        raise ValueError("Unknown V9 candidate")
    cfg = copy.deepcopy(read_json(CONFIG))
    cfg["model_id"] = model_id
    cfg["model_params"].update(use_local=model_id in ("V9_Local", "V9_LocalFiLM"),
        use_film=model_id == "V9_LocalFiLM", use_std_anchor=model_id == "V9_Std",
        use_log_length=model_id == "V9_AnchorLen", dropout=.4 if model_id == "V9_Std" else .3,
        anchor_hidden_dims=[128] if model_id == "V9_Std" else [128, 64],
        use_local_simple=model_id in ("V9_LocalSimple", "V9_GatedLocal"),
        gate_local=model_id == "V9_GatedLocal",
        ignore_mask=model_id == "V9_NoMask", use_scaler=model_id != "V9_NoScaler")
    if model_id == "V9_Std":
        cfg["training"]["anchor_weight_decay"] = 0.001
    return cfg


def build_v9_model(cfg):
    if cfg["architecture"] != "V9NeuroNet" or cfg["model_id"] not in VARIANTS:
        raise ValueError("Invalid V9 configuration")
    return V9NeuroNet(**cfg["model_params"])


def v9_partitions(frame, outer_training, dataset, seed, stopping_fraction=.15):
    """Two disjoint parts; the independent outer fold remains untouched."""
    outer_training = np.asarray(outer_training, dtype=np.int64)
    if len(np.unique(outer_training)) != len(outer_training) or not 0 < stopping_fraction < 1:
        raise ValueError("Invalid fitting/stopping partition")
    kind = np.where(frame.Sequence.str.len().to_numpy() <= 50, "Peptide", "Protein")
    strata = np.array([f"{y}_{k}" if dataset == "Combined" else str(y)
                       for y, k in zip(frame.Label, kind)])
    fitting, stopping = train_test_split(outer_training, test_size=stopping_fraction,
                                         stratify=strata[outer_training], random_state=seed)
    return np.sort(fitting), np.sort(stopping)


def select_v9_candidate(summaries, reference_auc):
    """Select only from complete training CV; report historical B0 separately."""
    if "V9_Anchor" not in summaries:
        raise ValueError("Anchor CV required")
    aucs, mccs = {}, {}
    for name, summary in summaries.items():
        if name not in VARIANTS or summary["folds"] != [1, 2, 3, 4, 5]:
            raise ValueError("Only completed V9 five-fold summaries can be selected")
        aucs[name] = float(summary["fixed_threshold_metrics"]["auc"])
        mccs[name] = float(summary["fixed_threshold_metrics"]["mcc"])
    anchor = aucs["V9_Anchor"]
    eligible = [name for name in aucs if name == "V9_Anchor" or
                (aucs[name] - anchor >= .005 and mccs[name] >= mccs["V9_Anchor"])]
    winner = max(eligible, key=lambda name: aucs[name])
    return {"selected": winner, "reason": "training_only_same_protocol_cv", "aucs": aucs, "mccs": mccs,
            "historical_b0_auc": reference_auc, "historical_b0_comparable": False,
            "historical_b0_note": "B0 used outer validation for early stopping; V9 uses an inner stopping split",
            "minimum_local_gain": .005, "local_mcc_must_not_drop": True,
            "anchor_below_historical_b0": anchor < reference_auc}
