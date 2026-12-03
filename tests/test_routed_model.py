"""Validate information paths, padding, gradient flow and reconstruction of V6."""

import unittest
import torch

from src.models import build_model
from src.full_engine import load_full_config
from test_full_model import batch_for


def tiny_config():
    cfg = load_full_config("V6_routed")
    cfg["model_params"].update(hidden_dim=32, aa_embedding_dim=4, num_blocks=1,
                                segment_size=8, attention_dim=16, transformer_ff_dim=64,
                                descriptor_hidden_dim=16, head_dims=[16, 8], dropout=0.)
    return cfg


class RoutedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(71)
        self.model = build_model(tiny_config()).eval()

    def test_initial_gate_and_explicit_fusion_equation(self):
        logits, aux = self.model(batch_for(["ACDEFGH", "ACDEFGHIKLMNPQRSTVWY" * 3]), True)
        self.assertEqual(logits.shape, (2,))
        torch.testing.assert_close(aux["fusion_gate"], torch.full((2, 1), .1))
        torch.testing.assert_close(aux["fused_features"],
                                   aux["fusion_gate"] * aux["deep_features"] +
                                   (1 - aux["fusion_gate"]) * aux["mean_features"])

    def test_router_only_depends_on_actual_length(self):
        batch = batch_for(["ACDEFGH", "A" * 51])
        # Make the router nonconstant so isolation is tested beyond initialization.
        with torch.no_grad():
            self.model.router[-1].weight.fill_(.2)
        _, first = self.model(batch, True)
        batch["global_descriptors"] = torch.randn_like(batch["global_descriptors"]) * 200
        batch["residue_embeddings"] *= -13
        batch["mean_features"] = torch.full((2, 640), float("nan"))
        batch["type"] = torch.zeros(2)
        _, second = self.model(batch, True)
        torch.testing.assert_close(first["fusion_gate"], second["fusion_gate"], atol=0, rtol=0)
        torch.testing.assert_close(second["routing_inputs"][:, 1], torch.tensor([1., 0.]))
        self.assertTrue(torch.isfinite(second["fused_features"]).all())

    def test_unused_dpc_aac_and_cached_length_cannot_affect_output(self):
        batch = batch_for(["ACDEFGH", "A" * 51])
        before = self.model(batch)
        batch["global_descriptors"][:, :421] = float("nan")
        torch.testing.assert_close(self.model(batch), before, atol=0, rtol=0)

    def test_biochemistry_conditions_deep_branch_but_not_mean_or_gate(self):
        batch = batch_for(["ACDEFGHIKLMNPQRSTVWY" * 3])
        _, before = self.model(batch, True)
        batch["global_descriptors"][:, 421:] = torch.randn(1, 11) * 10
        _, after = self.model(batch, True)
        torch.testing.assert_close(before["mean_features"], after["mean_features"], atol=0, rtol=0)
        torch.testing.assert_close(before["fusion_gate"], after["fusion_gate"], atol=0, rtol=0)
        self.assertGreater(float((before["deep_features"] - after["deep_features"]).abs().max()), 1e-7)

    def test_no_direct_biochemistry_path_at_late_fusion(self):
        # Holding the deep representation fixed must eliminate descriptor effects.
        fixed = torch.randn(1, 32)
        handle = self.model.pooling.register_forward_hook(lambda module, args, out: (fixed, {}))
        try:
            batch = batch_for(["ACDEFGH"])
            before = self.model(batch)
            batch["global_descriptors"][:, 421:] *= -100
            torch.testing.assert_close(self.model(batch), before, atol=0, rtol=0)
        finally:
            handle.remove()

    def test_padding_and_mixed_length_batch_do_not_change_predictions(self):
        sequence = "ACDEFGH"
        single = self.model(batch_for([sequence]))
        mixed = batch_for([sequence, "ACDEFGHIKLMNPQRSTVWY" * 3])
        mixed["residue_embeddings"][~mixed["mask"]] = float("nan")
        mixed["residue_attributes"][~mixed["mask"]] = float("nan")
        mixed["aa_ids"][~mixed["mask"]] = 999
        torch.testing.assert_close(self.model(mixed)[:1], single, atol=2e-6, rtol=2e-6)

    def test_gradients_reach_all_branches(self):
        self.model.train()
        batch = batch_for(["ACDEFGHIKLMNPQRSTVWY" * 3, "A" * 51])
        loss = torch.nn.functional.binary_cross_entropy_with_logits(self.model(batch), torch.tensor([0., 1.]))
        loss.backward()
        for parameter in (self.model.projection.projection[0].weight,
                          self.model.descriptor_encoder[0].weight,
                          self.model.pooling.transformer[0].qkv.weight,
                          self.model.mean_branch[1].weight, self.model.router[-1].weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()), 0.)

    def test_rebuild_and_empty_sequence_guard(self):
        cfg = tiny_config()
        other = build_model({"model_id": "V6_routed", "architecture": "RoutedHierarchicalNeuroNet",
                             "model_params": {k: v for k, v in self.model.get_config().items() if k != "architecture"}}).eval()
        other.load_state_dict(self.model.state_dict(), strict=True)
        batch = batch_for(["C", "A" * 51])
        torch.testing.assert_close(other(batch), self.model(batch), atol=0, rtol=0)
        batch["mask"][0].fill_(False)
        with self.assertRaises(ValueError):
            self.model(batch)
        cfg["model_params"]["biochemical_indices"] = [420, 421]
        with self.assertRaises(ValueError):
            build_model(cfg)

    def test_original_training_configuration_is_preserved(self):
        self.assertEqual(load_full_config("V6_routed")["training"], load_full_config("V4_full")["training"])
        self.assertEqual(load_full_config("V6_routed")["development"], {"fold": 1, "max_epochs": 3})


if __name__ == "__main__":
    unittest.main()
