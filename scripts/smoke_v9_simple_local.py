"""Synthetic smoke checks for the V9 simple/gated local residual variants."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import count_parameters
from src.v9_protocol import build_v9_model, load_v9_config
from src.v9_model import V9NeuroNet


def main():
    torch.manual_seed(42)
    for model_id in ("V9_LocalSimple", "V9_GatedLocal"):
        cfg = load_v9_config(model_id)
        model = build_v9_model(cfg)
        params = count_parameters(model)[1]
        batch_size, length, dim = 3, 37, 640
        embeddings = torch.randn(batch_size, length, dim)
        mask = torch.ones(batch_size, length, dtype=torch.bool)
        mask[1, 25:] = False
        batch = {"residue_embeddings": embeddings, "mask": mask,
                 "aa_ids": torch.zeros(batch_size, length, dtype=torch.long),
                 "residue_attributes": torch.zeros(batch_size, length, 8),
                 "global_descriptors": torch.zeros(batch_size, 432)}
        raw_mean = (embeddings * mask[:, :, None]).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        model.mean_normalizer.set_statistics(raw_mean.mean(dim=0).numpy(), raw_mean.std(dim=0).numpy() + 1e-3)
        if model.gate_local:
            model.length_normalizer.set_statistics(np.array([3.9]), np.array([0.6]))
        logits, aux = model(batch, return_aux=True)
        assert logits.shape == (batch_size,)
        assert torch.isfinite(logits).all()
        assert float(aux["cross_delta"].abs().max()) <= 1e-6, "local head must start at zero"
        assert float((logits - aux["anchor_logit"]).abs().max()) <= 1e-6, "residual must start at zero"
        rebuilt = V9NeuroNet(**{k: v for k, v in model.get_config().items() if k != "architecture"})
        assert count_parameters(rebuilt)[1] == params
        print(f"{model_id}: params={params:,} smoke_ok")


if __name__ == "__main__":
    main()
