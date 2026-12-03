"""Synthetic checks only: no real-data model fitting or optimizer steps."""

import copy
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from src.models import build_model, count_parameters
from src.lean_model import FrozenStandardScaler
from src.lean_protocol import (load_lean_config, inner_partitions, JointStratifiedSampler,
    fit_preprocessing, smooth_labels, fit_temperature, calibration_metrics, predict_ensemble)
from src.full_engine import collate_full
from src.descriptors import sequence_descriptors
from src.engine import compute_binary_metrics


def synthetic_batch(sequences=("ACD", "A" * 51)):
    rng = np.random.default_rng(7)
    return collate_full([{"sequence": s, "residue_embeddings": rng.normal(size=(len(s), 640)).astype(np.float32),
        "label": i % 2, "row_index": i, "global_descriptors": sequence_descriptors(s)}
        for i, s in enumerate(sequences)])


def initialized_model(model_id="V7_Full", normalization="standard"):
    cfg = load_lean_config(model_id)
    cfg["model_params"]["mean_normalization"] = normalization
    model = build_model(cfg).eval()
    if isinstance(model.mean_normalizer, FrozenStandardScaler):
        model.mean_normalizer.set_statistics(np.zeros(640), np.ones(640))
    model.descriptor_normalizer.set_statistics(np.zeros(432), np.ones(432))
    return model


class LeanModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_full_default_parameter_budget_and_no_transformer(self):
        model = initialized_model()
        self.assertLess(count_parameters(model)[1], 220000)
        self.assertFalse(any(isinstance(m, torch.nn.TransformerEncoder) for m in model.modules()))
        self.assertFalse(hasattr(model, "router"))

    def test_zero_residuals_exactly_reproduce_anchor(self):
        model, batch = initialized_model(), synthetic_batch()
        logits, aux = model(batch, return_aux=True)
        torch.testing.assert_close(logits, aux["anchor_logit"], atol=0, rtol=0)
        for key in ("desc_delta", "local_delta", "interaction_delta"):
            self.assertEqual(torch.count_nonzero(aux[key]).item(), 0)

    def test_all_432_descriptor_columns_are_connected(self):
        model = initialized_model("V7_Desc432")
        torch.nn.init.normal_(model.desc_output.weight)
        batch = synthetic_batch()
        batch["global_descriptors"].requires_grad_()
        model(batch).sum().backward()
        grad = batch["global_descriptors"].grad.abs().sum(dim=0)
        self.assertTrue((grad > 0).all())

    def test_padding_invariance_with_active_residuals(self):
        model, batch = initialized_model(), synthetic_batch()
        torch.nn.init.normal_(model.local_output.weight)
        before, aux = model(batch, True)
        single = {k: v[:1] for k, v in batch.items() if isinstance(v, torch.Tensor)}
        for key in ("residue_embeddings", "aa_ids", "residue_attributes", "mask"):
            single[key] = single[key][:, :3]
        # Float32 GEMM/Conv reductions can differ slightly with the batch shape.
        torch.testing.assert_close(model(single)[0], before[0], atol=1e-5, rtol=1e-5)
        batch["residue_embeddings"][~batch["mask"]] = float("nan")
        batch["aa_ids"][~batch["mask"]] = 999
        batch["residue_attributes"][~batch["mask"]] = float("nan")
        torch.testing.assert_close(model(batch), before, atol=1e-6, rtol=1e-6)
        self.assertTrue((aux["attention_weights"][~batch["mask"]] == 0).all())

    def test_short_singleton_and_empty_guard(self):
        for normalization in ("standard", "batchnorm"):
            model = initialized_model(normalization=normalization).train()
            batch = synthetic_batch(("C",))
            self.assertTrue(torch.isfinite(model(batch)).all())
            batch["mask"].fill_(False)
            with self.assertRaises(ValueError):
                model(batch)

    def test_scaler_matches_sklearn_and_requires_fitting(self):
        values = np.random.default_rng(12).normal(size=(10, 640))
        values[:, 0] = 2
        scaler = StandardScaler().fit(values[:7])
        module = FrozenStandardScaler(640)
        with self.assertRaises(RuntimeError):
            module(torch.tensor(values, dtype=torch.float32))
        module.set_statistics(scaler.mean_, scaler.scale_)
        np.testing.assert_allclose(module(torch.tensor(values, dtype=torch.float32)).numpy(),
                                   scaler.transform(values), atol=1e-6, rtol=1e-5)

    def test_checkpoint_roundtrip_includes_preprocessing(self):
        import io
        model = initialized_model()
        torch.nn.init.normal_(model.local_output.weight)
        stream = io.BytesIO()
        torch.save(model.state_dict(), stream)
        stream.seek(0)
        restored = build_model(load_lean_config()).eval()
        restored.load_state_dict(torch.load(stream, weights_only=True), strict=True)
        batch = synthetic_batch()
        torch.testing.assert_close(restored(batch), model(batch), atol=0, rtol=0)

    def test_first_backward_only_zero_output_layers_receive_residual_gradients(self):
        model = initialized_model()
        batch = synthetic_batch()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(batch), batch["labels"])
        loss.backward()
        self.assertGreater(model.desc_output.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.local_output.weight.grad.abs().sum().item(), 0)
        self.assertEqual(model.projection.projection[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.anchor.classifier.weight.grad.abs().sum().item(), 0)

    def test_b0_needs_no_descriptors_or_local_features(self):
        model, batch = initialized_model("V7_B0"), synthetic_batch()
        keep = {k: batch[k] for k in ("residue_embeddings", "mask")}
        torch.testing.assert_close(model(keep), model(batch), atol=0, rtol=0)

    def test_bilinear_is_zero_initialized_and_uses_same_inputs(self):
        model = initialized_model("V7_Bilinear")
        logits, aux = model(synthetic_batch(), True)
        torch.testing.assert_close(logits, aux["anchor_logit"], atol=0, rtol=0)
        self.assertTrue(hasattr(model, "interaction_output"))

    def test_smoothing_formula(self):
        torch.testing.assert_close(smooth_labels(torch.tensor([0., 1.]), 0.05), torch.tensor([0.025, 0.975]))

    def test_both_scalers_exclude_holdout_extremes(self):
        mean = np.array([[0., 1.], [2., 3.], [1.e8, -1.e8]])
        desc = np.array([[1., 2., 3.], [3., 4., 5.], [1.e9, -1.e9, 1.e9]])
        pre = fit_preprocessing(mean, desc, np.array([0, 1, 0]), np.array([0, 1]), {"selection": "none"})
        np.testing.assert_allclose(pre["mean_scaler"].mean_, [1., 2.])
        np.testing.assert_allclose(pre["descriptor_scaler"].mean_, [2., 3., 4.])
        self.assertEqual(pre["descriptor_scaler"].n_samples_seen_, 2)

    def test_preflight_does_not_fit_scalers_selectors_or_optimizers(self):
        from src.lean_engine import preflight
        with patch("sklearn.preprocessing.StandardScaler.fit", side_effect=AssertionError("No fitting")), \
             patch("sklearn.feature_selection.RFE.fit", side_effect=AssertionError("No selection")), \
             patch("torch.optim.AdamW", side_effect=AssertionError("No optimizer")):
            report = preflight("Combined", load_lean_config())
        self.assertEqual(report["optimizer_steps"], 0)
        self.assertFalse(report["independent_test_loaded"])

    def test_disjoint_stratified_inner_partitions(self):
        frame = pd.DataFrame({"Sequence": ["A" * (10 if i % 2 else 60) for i in range(400)],
                              "Label": [(i // 2) % 2 for i in range(400)]})
        outer = np.arange(320)
        fitting, stopping, calibration = inner_partitions(frame, outer, "Combined", 43)
        np.testing.assert_array_equal(np.sort(np.concatenate((fitting, stopping, calibration))), outer)
        for part in (fitting, stopping, calibration):
            self.assertEqual(len(set(zip(frame.iloc[part].Label, frame.iloc[part].Sequence.str.len()))), 4)

    def test_joint_sampler_no_duplicates_drops_or_prior_changes(self):
        strata = ["0_p"] * 21 + ["1_p"] * 20 + ["0_r"] * 15 + ["1_r"] * 17
        sampler = JointStratifiedSampler(strata, 42)
        first, second = list(sampler), list(sampler)
        self.assertEqual(sorted(first), list(range(len(strata))))
        self.assertNotEqual(first, second)
        self.assertEqual(first, list(JointStratifiedSampler(strata, 42)))

    def test_temperature_preserves_fold_ranking_and_improves_synthetic_nll(self):
        z = np.array([-8., -4., -1., 1., 4., 8.])
        y = np.array([0, 1, 0, 1, 0, 1])
        from scipy.special import expit
        temperature = fit_temperature(z, y)
        before, after = expit(z), expit(z / temperature)
        self.assertGreater(temperature, 0)
        self.assertLessEqual(calibration_metrics(y, after)["bce"], calibration_metrics(y, before)["bce"] + 1e-9)
        self.assertEqual(compute_binary_metrics(y, before)["auc"], compute_binary_metrics(y, after)["auc"])

    def test_ensemble_requires_five_members_and_averages_probabilities(self):
        batch = synthetic_batch()
        model = initialized_model()
        members = [(model, list(range(432)), t) for t in (1., 2., 3., 4., 5.)]
        actual = predict_ensemble(batch, members)
        expected = torch.stack([torch.sigmoid(model(batch) / t) for _, _, t in members]).mean(0)
        torch.testing.assert_close(actual, expected)
        with self.assertRaises(ValueError):
            predict_ensemble(batch, members[:4])


if __name__ == "__main__":
    unittest.main()
