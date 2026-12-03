import numpy as np
import torch

from src.v9_model import V9NeuroNet
from src.v9_preflight import run_preflight


def batch(length=9, padded=12):
    torch.manual_seed(7)
    mask = torch.zeros(3, padded, dtype=torch.bool)
    mask[:, :length] = True
    return {"residue_embeddings": torch.randn(3, padded, 640), "mask": mask,
            "aa_ids": torch.randint(0, 20, (3, padded)),
            "residue_attributes": torch.randn(3, padded, 8),
            "global_descriptors": torch.randn(3, 432), "labels": torch.tensor([0., 1., 0.])}


def fit_dummy_scalers(model):
    model.mean_normalizer.set_statistics(np.zeros(640), np.ones(640))
    if model.use_film:
        model.stat_normalizer.set_statistics(np.zeros(11), np.ones(11))


def test_v9_anchor_exact_b0_forward_and_padding():
    model = V9NeuroNet()
    fit_dummy_scalers(model)
    model.eval()
    inputs = batch()
    with torch.no_grad():
        actual = model(inputs)
        expected = model.anchor(inputs["residue_embeddings"][:, :9].mean(dim=1))
        assert torch.allclose(actual, expected, atol=1e-6)
        inputs["residue_embeddings"][:, 9:] = 1000.
        assert torch.allclose(model(inputs), actual, atol=1e-6)


def test_v9_local_preflight_and_short_sequences():
    for use_film in (False, True):
        model = V9NeuroNet(use_local=True, use_film=use_film)
        fit_dummy_scalers(model)
        inputs = batch(length=2, padded=7)
        report = run_preflight(model, inputs)
        assert report["initial_residual_max_abs"] == 0.
        assert report["trainable_parameters"] < 200000
        model.eval()
        with torch.no_grad():
            logits, aux = model(inputs, return_aux=True)
        assert torch.isfinite(logits).all()
        assert torch.isfinite(aux["proto_scores"]).all()
        assert torch.all(aux["mil_attention"][:, 2:] == 0)


def test_v9_std_anchor_padding_and_scaler_dimension():
    model = V9NeuroNet(use_std_anchor=True)
    model.mean_normalizer.set_statistics(np.zeros(1280), np.ones(1280))
    model.eval()
    inputs = batch()
    with torch.no_grad():
        original = model(inputs)
        inputs["residue_embeddings"][:, 9:] = -999.
        assert torch.allclose(model(inputs), original, atol=1e-6)
    assert sum(p.numel() for p in model.parameters()) < 200000
