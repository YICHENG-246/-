"""Synthetic V8 correctness checks; no real model training in this test module."""

import copy
import unittest
import numpy as np
import torch
from src.v8_protocol import load_v8_config, build_v8_model, balanced_oof_threshold, epoch_learning_rate
from src.v8_protomil_model import masked_mean_std, ToxicPrototypeMILPool, V8TrainingCriterion
from src.v8_data import collate_v8
from src.local_data import residue_attributes
from src.models import count_parameters


def batch(layers=1, sequences=("ACD", "ACDEFGHIKLMN")):
    rng = np.random.default_rng(42)
    return collate_v8([{"sequence": sequence, "row_index": i, "label": i % 2,
        "residue_embeddings": rng.normal(size=((layers, len(sequence), 640) if layers > 1 else (len(sequence), 640))).astype(np.float16 if layers > 1 else np.float32),
        "global_descriptors": rng.normal(size=432).astype(np.float32)} for i, sequence in enumerate(sequences)])


class V8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_all_variants_build_under_parameter_budget(self):
        for name in ("V8_A0", "V8_A1", "V8_A2", "V8_Full"):
            cfg = load_v8_config(name)
            model = build_v8_model(cfg).eval()
            self.assertLess(count_parameters(model)[1], 300000)
            logits, aux = model(batch(cfg["model_params"]["num_esm_layers"]), True)
            self.assertEqual(tuple(logits.shape), (2,))
            torch.testing.assert_close(logits, aux["anchor_logit"], atol=0, rtol=0)

    def test_mean_std_ignores_nan_padding_and_singletons(self):
        x = torch.tensor([[[1., 3.], [3., 5.], [float("nan"), float("nan")]]])
        mean, std = masked_mean_std(x, torch.tensor([[True, True, False]]))
        torch.testing.assert_close(mean, torch.tensor([[2., 4.]]))
        torch.testing.assert_close(std, torch.full((1, 2), (1 + 1e-5) ** .5))
        mean, std = masked_mean_std(x[:, :1], torch.ones(1, 1, dtype=torch.bool))
        self.assertTrue(torch.isfinite(std).all())

    def test_multilayer_shapes_weights_and_strict_cache_guard(self):
        model = build_v8_model(load_v8_config()).eval()
        _, aux = model(batch(6), True)
        self.assertAlmostEqual(aux["global_layer_weights"].sum().item(), 1., places=6)
        self.assertAlmostEqual(aux["local_layer_weights"].sum().item(), 1., places=6)
        self.assertFalse(torch.equal(aux["global_layer_weights"], aux["local_layer_weights"]))
        with self.assertRaises(ValueError):
            model(batch(1))

    def test_padding_and_nan_invariance_with_active_cross_head(self):
        model = build_v8_model(load_v8_config()).eval()
        torch.nn.init.normal_(model.cross_head[-1].weight, std=.03)
        data = batch(6)
        original, aux = model(data, True)
        data["residue_embeddings"] = data["residue_embeddings"].masked_fill(~data["mask"][:, None, :, None], float("nan"))
        data["residue_attributes"][~data["mask"]] = float("nan")
        data["aa_ids"][~data["mask"]] = 999
        torch.testing.assert_close(model(data), original, atol=1e-6, rtol=1e-6)
        self.assertTrue((aux["mil_attention"][~data["mask"]] == 0).all())
        self.assertTrue((aux["residue_proto_sim"][~data["mask"]] == 0).all())
        self.assertTrue((aux["proto_scores"].abs() <= 1.000001).all())

    def test_batch_partner_and_padding_length_do_not_change_eval(self):
        model = build_v8_model(load_v8_config("V8_A2")).eval()
        torch.nn.init.normal_(model.cross_head[-1].weight, std=.03)
        data = batch(1)
        single = {k: v[:1] for k, v in data.items() if isinstance(v, torch.Tensor)}
        for key in ("mask", "residue_embeddings", "residue_attributes", "aa_ids"):
            single[key] = single[key][:, :3]
        torch.testing.assert_close(model(data)[0], model(single)[0], atol=1e-5, rtol=1e-5)

    def test_film_is_identity_initially_and_has_gradients_when_active(self):
        model = build_v8_model(load_v8_config("V8_A2")).eval()
        h, mask = torch.randn(2, 5, 64), torch.ones(2, 5, dtype=torch.bool)
        output, gamma, beta = model.film(h, torch.randn(2, 64), mask)
        torch.testing.assert_close(output, h, atol=0, rtol=0)
        self.assertEqual(gamma.abs().sum().item(), 0)
        torch.nn.init.normal_(model.cross_head[-1].weight, std=.03)
        model(batch()).sum().backward()
        self.assertGreater(model.film.film_gen.weight.grad.abs().sum().item(), 0)

    def test_prototype_diversity_detects_collapse(self):
        pool = ToxicPrototypeMILPool(64)
        self.assertLess(pool.diversity_loss().item(), 1e-8)
        with torch.no_grad():
            pool.prototypes.copy_(torch.ones_like(pool.prototypes))
        self.assertGreater(pool.diversity_loss().item(), .5)

    def test_loss_matches_smoothed_bce_plus_diversity(self):
        model = build_v8_model(load_v8_config("V8_A2")).eval()
        data = batch()
        logits = model(data)
        criterion = V8TrainingCriterion(.05, .05)
        loss, aux = criterion(logits, data["labels"], model)
        expected = torch.nn.functional.binary_cross_entropy_with_logits(logits, data["labels"] * .95 + .025) + .05 * model.prototype_diversity_loss()
        torch.testing.assert_close(loss, expected)
        self.assertIn("proto_div_loss", aux)

    def test_zero_head_first_step_and_later_full_gradient_flow(self):
        model = build_v8_model(load_v8_config()).eval()
        data = batch(6)
        logits = model(data)
        logits.sum().backward()
        self.assertGreater(model.anchor_head[-1].weight.grad.abs().sum().item(), 0)
        self.assertEqual(model.residue_proj.projection[0].weight.grad.abs().sum().item(), 0)
        model.zero_grad()
        torch.nn.init.normal_(model.cross_head[-1].weight, std=.03)
        model(data).sum().backward()
        for p in (model.residue_proj.projection[0].weight, model.mil_pool.prototypes, model.layer_mixer.local_logits):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0)

    def test_empty_sequences_rejected_and_singleton_batch_safe(self):
        model = build_v8_model(load_v8_config("V8_A2")).train()
        data = batch(1, ("C",))
        self.assertTrue(torch.isfinite(model(data)).all())
        data["mask"].fill_(False)
        with self.assertRaises(ValueError):
            model(data)

    def test_batchnorm_eval_does_not_update_training_statistics(self):
        model = build_v8_model(load_v8_config("V8_A2"))
        model(batch())
        before = model.anchor_encoder[0].running_mean.clone()
        model.eval()
        model(batch())
        torch.testing.assert_close(model.anchor_encoder[0].running_mean, before, atol=0, rtol=0)

    def test_checkpoint_roundtrip(self):
        import io
        model = build_v8_model(load_v8_config()).eval()
        stream = io.BytesIO()
        torch.save(model.state_dict(), stream)
        stream.seek(0)
        other = build_v8_model(load_v8_config()).eval()
        other.load_state_dict(torch.load(stream, weights_only=True), strict=True)
        data = batch(6)
        torch.testing.assert_close(model(data), other(data), atol=0, rtol=0)

    def test_balanced_threshold_constraint_and_explicit_fallback(self):
        labels = np.array([0, 0, 1, 1])
        result = balanced_oof_threshold(labels, np.array([.1, .2, .8, .9]))
        self.assertTrue(result["constraint_met"])
        self.assertLessEqual(result["sensitivity_specificity_gap"], .05)
        impossible = balanced_oof_threshold(labels, np.full(4, .5))
        self.assertFalse(impossible["constraint_met"])

    def test_three_epoch_warmup_and_cosine_endpoint(self):
        cfg = load_v8_config()["training"]
        self.assertAlmostEqual(epoch_learning_rate(1, 100, cfg), cfg["learning_rate"] / 3)
        self.assertAlmostEqual(epoch_learning_rate(3, 100, cfg), cfg["learning_rate"])
        self.assertAlmostEqual(epoch_learning_rate(100, 100, cfg), cfg["minimum_learning_rate"])

    def test_device_collation_is_value_identical_to_cpu_path(self):
        for layers in (1, 6):
            rng = np.random.default_rng(42)
            items = [{"sequence": s, "row_index": i, "label": i,
                "residue_embeddings": rng.normal(size=(layers, len(s), 640) if layers > 1 else (len(s), 640)).astype(np.float16 if layers > 1 else np.float32),
                "global_descriptors": rng.normal(size=432).astype(np.float32)} for i, s in enumerate(("ACD", "ACDEFG"))]
            expected = collate_v8(items)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            converted = []
            for item in items:
                ids, attrs = residue_attributes(item["sequence"])
                converted.append(dict(item, residue_embeddings=torch.from_numpy(item["residue_embeddings"]).to(device),
                    aa_ids=torch.from_numpy(ids).to(device), residue_attributes=torch.from_numpy(attrs).to(device)))
            actual = collate_v8(converted)
            for key in ("residue_embeddings", "mask", "aa_ids", "residue_attributes", "global_descriptors", "labels", "row_indices"):
                torch.testing.assert_close(actual[key].cpu(), expected[key], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
