"""Cheap V9 checks run once before a training fold starts."""

import torch
from torch.nn import functional as F


def run_preflight(model, batch, max_parameters=200_000, max_aux_gradient_ratio=.15,
                  prototype_diversity_weight=.001):
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    count = sum(p.numel() for p in parameters)
    if count > max_parameters:
        raise RuntimeError(f"V9 parameter budget exceeded: {count} > {max_parameters}")
    logits, aux = model(batch, return_aux=True)
    if not torch.isfinite(logits).all():
        raise RuntimeError("Nonfinite V9 preflight logits")
    init_delta = (logits - aux["anchor_logit"]).abs().max().item()
    if init_delta > 1e-6:
        raise RuntimeError(f"V9 residual not zero initialized: {init_delta}")
    main = F.binary_cross_entropy_with_logits(logits, batch["labels"].to(logits.dtype))
    main_grads = torch.autograd.grad(main, parameters, retain_graph=model.use_local, allow_unused=True)
    main_norm = sum(float(g.square().sum()) for g in main_grads if g is not None) ** .5
    if not 0 < main_norm < float("inf"):
        raise RuntimeError("Invalid V9 BCE gradient")
    aux_norm = 0.
    if model.use_local and prototype_diversity_weight:
        aux_grads = torch.autograd.grad(prototype_diversity_weight * model.prototype_diversity_loss(),
                                        parameters, allow_unused=True)
        aux_norm = sum(float(g.square().sum()) for g in aux_grads if g is not None) ** .5
    ratio = aux_norm / main_norm
    if ratio > max_aux_gradient_ratio:
        raise RuntimeError(f"V9 auxiliary gradient too large: {ratio:.3f}")
    model.zero_grad(set_to_none=True)
    return {"trainable_parameters": count, "initial_residual_max_abs": init_delta,
            "main_gradient_norm": main_norm, "aux_gradient_norm": aux_norm, "aux_main_gradient_ratio": ratio}
