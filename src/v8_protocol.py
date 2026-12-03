"""V8 locked ablations, warmup schedule and balanced OOF threshold selection."""

import copy
import math
import numpy as np
from scipy.optimize import minimize_scalar
from src.lean_protocol import calibration_metrics
from src.engine import compute_binary_metrics
from src.utils import PROJECT_ROOT as ROOT, read_json
from src.v8_protomil_model import ProtoMILNeuroNet

CONFIG = ROOT / "configs/v8_model.json"
VARIANTS = ("V8_A0", "V8_A1", "V8_A2", "V8_Full")


def load_v8_config(model_id="V8_Full"):
    if model_id not in VARIANTS:
        raise ValueError("Unknown V8 variant")
    cfg = copy.deepcopy(read_json(CONFIG))
    cfg["model_id"] = model_id
    cfg["model_params"].update(num_esm_layers=6 if model_id == "V8_Full" else 1,
        use_mil_proto=model_id != "V8_A0", use_film=model_id in ("V8_A2", "V8_Full"))
    return cfg


def build_v8_model(cfg):
    if cfg["architecture"] != "ProtoMILNeuroNet" or cfg["model_id"] not in VARIANTS:
        raise ValueError("Invalid V8 model configuration")
    return ProtoMILNeuroNet(**cfg["model_params"])


def epoch_learning_rate(epoch, total_epochs, cfg):
    warmup, peak, minimum = cfg["warmup_epochs"], cfg["learning_rate"], cfg["minimum_learning_rate"]
    if epoch <= warmup:
        return peak * epoch / warmup
    progress = (epoch - warmup) / max(total_epochs - warmup, 1)
    return minimum + .5 * (peak - minimum) * (1 + math.cos(math.pi * progress))


def v8_temperature(logits, labels, bounds=(.05, 10.)):
    z, y = np.asarray(logits, dtype=float), np.asarray(labels, dtype=float)
    if z.ndim != 1 or z.shape != y.shape or not np.isfinite(z).all() or set(np.unique(y)) != {0., 1.}:
        raise ValueError("Invalid internal calibration data")
    objective = lambda x: float(np.mean(np.logaddexp(0, z / np.exp(x)) - y * z / np.exp(x)))
    result = minimize_scalar(objective, bounds=np.log(bounds), method="bounded")
    return float(np.exp(result.x)) if result.success and result.fun < objective(0.) else 1.


def balanced_oof_threshold(labels, probabilities, max_gap=.05):
    rows = [compute_binary_metrics(labels, probabilities, float(t)) for t in np.linspace(.01, .99, 197)]
    feasible = [r for r in rows if abs(r["sensitivity"] - r["specificity"]) <= max_gap]
    if feasible:
        best = sorted(feasible, key=lambda r: (-r["mcc"], abs(r["threshold"] - .5)))[0]
    else:
        best = sorted(rows, key=lambda r: (abs(r["sensitivity"] - r["specificity"]), -r["mcc"], abs(r["threshold"] - .5)))[0]
    return {"threshold": best["threshold"], "constraint_met": bool(feasible), "max_gap": max_gap,
            "sensitivity_specificity_gap": abs(best["sensitivity"] - best["specificity"]),
            "apparent_tuned_oof_metrics": best,
            "warning": "Threshold-selected OOF metrics reuse labels; not an independent estimate. Constraint applies to OOF, not guaranteed on test."}
