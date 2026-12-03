"""Full architecture correctness, not a performance benchmark."""

import unittest
from unittest.mock import patch
import torch
import numpy as np

from src.models import build_model
from src.full_engine import load_full_config, fit_descriptor_scaler, collate_full
from src.descriptors import sequence_descriptors, descriptor_names
from src.hierarchical_layers import HierarchicalPooling
from src.local_data import collate_local
from test_stage4 import item


def tiny_config(model_id="V4_full"):
    cfg = load_full_config(model_id)
    cfg["model_params"].update(hidden_dim=32, aa_embedding_dim=4, num_blocks=1, segment_size=8,
                                attention_dim=16, transformer_ff_dim=64, descriptor_hidden_dim=16,
                                head_dims=[16, 8], dropout=0.)
    return cfg


def batch_for(sequences):
    items = []
    for i, sequence in enumerate(sequences):
        entry = item(sequence, seed=i + 42)
        entry["global_descriptors"] = sequence_descriptors(sequence)
        items.append(entry)
    return collate_full(items)


class FullModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_descriptor_counts_and_short_sequence_boundaries(self):
        values = sequence_descriptors("ACAC")
        self.assertEqual(values.shape, (432,))
        self.assertEqual(len(set(descriptor_names())), 432)
        self.assertAlmostEqual(float(values[:20].sum()), 1.)
        self.assertAlmostEqual(float(values[20:420].sum()), 1.)
        names = descriptor_names()
        self.assertAlmostEqual(float(values[names.index("DPC_AC")]), 2 / 3, places=6)
        self.assertAlmostEqual(float(values[names.index("DPC_CA")]), 1 / 3, places=6)
        single = sequence_descriptors("C")
        self.assertEqual(float(single[20:420].sum()), 0.)
        self.assertEqual(single[-1], 1.)
        self.assertTrue(np.isfinite(single).all())
        with self.assertRaises(ValueError):
            sequence_descriptors("ACX")

    def test_descriptor_scaler_excludes_validation_extremes(self):
        raw = np.array([[1., 2.], [3., 4.], [1000., -1000.]], dtype=np.float32)
        scaler = fit_descriptor_scaler(raw, np.array([0, 1]))
        np.testing.assert_array_equal(scaler.mean_, [2., 3.])
        self.assertEqual(int(scaler.n_samples_seen_), 2)

    def test_all_variants_build_and_backpropagate(self):
        for model_id in ("V2_hierarchical", "V3_physchem", "V4_full"):
            with self.subTest(model=model_id):
                torch.manual_seed(2)
                model = build_model(tiny_config(model_id))
                batch = batch_for(["ACDEFGH", "ACDEFGHIKLMNPQRSTVWY" * 3])
                logits = model(batch)
                self.assertEqual(tuple(logits.shape), (2,))
                torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([0., 1.])).backward()
                self.assertGreater(float(model.pooling.residue_projection.weight.grad.abs().sum()), 0.)
                self.assertGreater(float(model.pooling.transformer[0].qkv.weight.grad.abs().sum()), 0.)
                if model_id != "V2_hierarchical":
                    for parameter in (model.descriptor_encoder[0].weight, model.pooling.condition_projection.weight, model.fusion.gate.weight):
                        self.assertTrue(torch.isfinite(parameter.grad).all())
                        self.assertGreater(float(parameter.grad.abs().sum()), 0.)

    def test_empty_segments_and_padding_do_not_change_prediction(self):
        torch.manual_seed(19)
        model = build_model(tiny_config()).eval()
        short = "ACDEFGH"
        alone = model(batch_for([short]))
        batch = batch_for([short, "ACDEFGHIKLMNPQRSTVWY" * 3])
        expected, aux = model(batch, return_aux=True)
        torch.testing.assert_close(alone[0], expected[0], atol=1e-6, rtol=1e-6)
        self.assertTrue(torch.isfinite(expected).all())
        self.assertEqual(aux["segment_mask"][0].sum().item(), 1)
        attention = aux["residue_attention"]
        torch.testing.assert_close(attention.sum(-1), aux["segment_mask"].to(attention.dtype))
        batch["residue_embeddings"][~batch["mask"]] = float("nan")
        batch["aa_ids"][~batch["mask"]] = 999
        batch["residue_attributes"][~batch["mask"]] = float("nan")
        torch.testing.assert_close(model(batch), expected, atol=1e-6, rtol=1e-6)

    def test_conditional_attention_changes_with_condition(self):
        torch.manual_seed(6)
        pooling = HierarchicalPooling(32, 8, 16, 16, 1, 4, 64, 0.).eval()
        values = torch.randn(2, 12, 32)
        mask = torch.ones(2, 12, dtype=torch.bool)
        _, zero = pooling(values, mask, torch.zeros(2, 16))
        _, one = pooling(values, mask, torch.ones(2, 16))
        self.assertGreater(float((zero["residue_attention"] - one["residue_attention"]).abs().max()), 1e-6)

    def test_type_routing_boundary_and_zero_initial_residual(self):
        model = build_model(tiny_config()).eval()
        batch = batch_for(["A" * 50, "A" * 51])
        logits, aux = model(batch, return_aux=True)
        torch.testing.assert_close(logits, aux["shared_logits"], atol=0, rtol=0)
        with torch.no_grad():
            model.type_heads["Peptide"][-1].bias.fill_(1.)
            model.type_heads["Protein"][-1].bias.fill_(2.)
        logits, aux = model(batch, return_aux=True)
        torch.testing.assert_close(logits - aux["shared_logits"], torch.tensor([1., 2.]), atol=1e-6, rtol=1e-6)

    def test_type_head_gradients_are_routed_only_to_present_type(self):
        model = build_model(tiny_config())
        batch = batch_for(["ACDEFGH", "ACDEFGHIK"])
        model(batch).sum().backward()
        self.assertIsNone(model.type_heads["Protein"][-1].weight.grad)
        self.assertGreater(float(model.type_heads["Peptide"][-1].weight.grad.abs().sum()), 0.)
        model.zero_grad(set_to_none=True)
        model(batch_for(["ACDEFGH", "A" * 51])).sum().backward()
        self.assertGreater(float(model.type_heads["Protein"][-1].weight.grad.abs().sum()), 0.)

    def test_v2_ignores_descriptors_and_variant_flags_are_enforced(self):
        model = build_model(tiny_config("V2_hierarchical")).eval()
        batch = batch_for(["ACDEFGH", "ACDEFGHIKLMNPQ"])
        previous = model(batch)
        batch["global_descriptors"].fill_(999.)
        torch.testing.assert_close(model(batch), previous, atol=0, rtol=0)
        bad = tiny_config("V2_hierarchical")
        bad["model_params"]["use_physchem"] = True
        with self.assertRaises(ValueError):
            build_model(bad)

    def test_default_development_is_one_fold_three_epochs(self):
        cfg = load_full_config()
        self.assertEqual(cfg["default_mode"], "single_fold_development")
        self.assertEqual(cfg["development"], {"fold": 1, "max_epochs": 3})
        self.assertTrue(cfg["fivefold_requires_explicit_flag"])

    def test_checkpoint_rebuilds_exact_full_variant(self):
        cfg = tiny_config()
        model = build_model(cfg).eval()
        other = build_model(cfg).eval()
        other.load_state_dict(model.state_dict(), strict=True)
        batch = batch_for(["ACDEFGH", "A" * 60])
        torch.testing.assert_close(model(batch), other(batch), atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
