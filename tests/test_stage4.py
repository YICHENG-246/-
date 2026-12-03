"""Local model padding, gradients, properties and accumulation boundaries."""

import copy
import unittest
import torch
import numpy as np

from src.local_data import residue_attributes, collate_local
from src.models import build_model
from src.local_engine import load_local_config, train_local_epoch
from src.layers import masked_mean


def item(sequence, seed=42):
    return {"sequence": sequence, "residue_embeddings": np.random.default_rng(seed).normal(size=(len(sequence), 640)).astype(np.float32), "row_index": seed, "label": seed % 2}


class LocalModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_properties_and_position_edges(self):
        ids, attributes = residue_attributes("ACD")
        self.assertEqual(len(set(ids)), 3)
        np.testing.assert_allclose(attributes[:, 5], [0, 1, 0])
        np.testing.assert_allclose(attributes[:, 6], [0, 0.5, 1])
        np.testing.assert_allclose(attributes[:, 7], [1, 0.5, 0])
        self.assertEqual(residue_attributes("A")[1][0, 6:].tolist(), [0, 0])
        self.assertEqual(attributes[1, 2], np.float32(3.71))
        with self.assertRaises(ValueError):
            residue_attributes("ACX")

    def test_padding_and_batch_partner_do_not_change_output(self):
        torch.manual_seed(7)
        model = build_model(load_local_config()).eval()
        short = item("ACDEFGH")
        alone = model(collate_local([short]))
        batch = collate_local([short, item("ACDEFGHIKLMNPQRSTVWYACDEFGHIK")])
        paired = model(batch)
        torch.testing.assert_close(alone[0], paired[0], atol=1e-6, rtol=1e-6)
        mask = batch["mask"]
        batch["residue_embeddings"][~mask] = float("nan")
        batch["residue_attributes"][~mask] = 999
        batch["aa_ids"][~mask] = 999  # must be cleared before the embedding lookup
        contaminated = model(batch)
        torch.testing.assert_close(paired, contaminated, atol=1e-6, rtol=1e-6)

    def test_padding_has_zero_gradient_and_all_local_branches_learn(self):
        torch.manual_seed(12)
        model = build_model(load_local_config())
        batch = collate_local([item("ACDEFGH"), item("ACDEFGHIKLMN")])
        batch["residue_embeddings"].requires_grad_()
        logits = model(batch)
        self.assertEqual(tuple(logits.shape), (2,))
        torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([0., 1.])).backward()
        padded_gradient = batch["residue_embeddings"].grad[~batch["mask"]]
        self.assertEqual(int(torch.count_nonzero(padded_gradient)), 0)
        for block in model.blocks:
            for branch in block.branches:
                gradient = branch[0].weight.grad
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(float(gradient.abs().sum()), 0)
        self.assertGreater(float(model.projection.amino_acids.weight.grad[1:].abs().sum()), 0)
        self.assertEqual(float(model.projection.amino_acids.weight.grad[0].abs().sum()), 0)

    def test_single_residue_and_all_padding_rejection(self):
        model = build_model(load_local_config()).eval()
        batch = collate_local([item("A")])
        self.assertTrue(torch.isfinite(model(batch)).all())
        with self.assertRaises(ValueError):
            masked_mean(torch.zeros(1, 3, 2), torch.zeros(1, 3, dtype=torch.bool))

    def test_local_registry_rejects_wrong_architecture(self):
        with self.assertRaises(ValueError):
            build_model({"model_id": "V1_local", "architecture": "MeanEmbeddingMLP"})

    def test_exact_checkpoint_reconstruction(self):
        cfg = load_local_config()
        model = build_model(cfg).eval()
        other = build_model(cfg).eval()
        other.load_state_dict(model.state_dict(), strict=True)
        batch = collate_local([item("ACDEFGH")])
        torch.testing.assert_close(model(batch), other(batch), atol=0, rtol=0)

    def test_accumulation_matches_macro_batches_including_short_last_group(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 1)
            def forward(self, batch):
                return self.linear(batch["residue_embeddings"][:, 0, :2]).squeeze(-1)

        torch.manual_seed(33)
        x = torch.randn(70, 1, 2)
        y = torch.arange(70).remainder(2).float()
        class Batches:
            dataset = range(70)
            def __len__(self):
                return 5
            def __iter__(self):
                for start in range(0, 70, 16):
                    yield {"residue_embeddings": x[start:start+16], "labels": y[start:start+16], "mask": torch.ones(len(x[start:start+16]), 1, dtype=torch.bool), "aa_ids": torch.zeros(len(x[start:start+16]), 1, dtype=torch.long), "residue_attributes": torch.zeros(len(x[start:start+16]), 1, 8)}
        accumulated = TinyModel()
        macro = copy.deepcopy(accumulated)
        optimizer = torch.optim.SGD(accumulated.parameters(), lr=0.01)
        train_local_epoch(accumulated, Batches(), optimizer, torch.device("cpu"), 64, 16)
        optimizer = torch.optim.SGD(macro.parameters(), lr=0.01)
        for start in (0, 64):
            optimizer.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(macro.linear(x[start:start+64, 0]).squeeze(-1), y[start:start+64])
            loss.backward()
            optimizer.step()
        for actual, expected in zip(accumulated.parameters(), macro.parameters()):
            torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-7)


if __name__ == "__main__":
    unittest.main()
