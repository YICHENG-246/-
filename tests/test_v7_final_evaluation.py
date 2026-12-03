"""Inference-only regression checks for the authorized original-test evaluator."""

import copy
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from v7_final_evaluation import predict_members, audit_scaler, metric_rows, freeze_evaluation
from src.full_engine import collate_full


class ToyClassifier(torch.nn.Module):
    def forward(self, batch):
        if "labels" in batch or "label" in batch:
            raise AssertionError("Labels entered model inputs")
        return batch["global_descriptors"][:, 0]


def batch():
    return collate_full([{"sequence": "AC", "row_index": i, "label": i,
        "residue_embeddings": np.zeros((2, 640), dtype=np.float32),
        "global_descriptors": np.array([z], dtype=np.float32)} for i, z in enumerate([-2., 2.])])


class V7FinalEvaluationTests(unittest.TestCase):
    def test_members_average_calibrated_probabilities(self):
        members = [(ToyClassifier(), [0], t) for t in [1., 2., 3., 4., 5.]]
        actual = predict_members(members, [batch()], torch.device("cpu"))
        expected = torch.stack([torch.sigmoid(torch.tensor([-2., 2.]) / t) for _, _, t in members]).mean(0)
        np.testing.assert_allclose(actual.probability, expected.numpy(), atol=0, rtol=0)
        self.assertEqual(actual.row_index.tolist(), [0, 1])
        self.assertEqual(actual.label.tolist(), [0, 1])

    def test_prediction_is_invariant_to_labels(self):
        members = [(ToyClassifier(), [0], 1.) for _ in range(5)]
        first = batch()
        second = copy.deepcopy(first)
        second["labels"] = 1 - first["labels"]
        original = predict_members(members, [first], torch.device("cpu"))
        changed = predict_members(members, [second], torch.device("cpu"))
        np.testing.assert_array_equal(original.probability, changed.probability)

    def test_partial_ensemble_is_rejected(self):
        with self.assertRaises(ValueError):
            predict_members([(ToyClassifier(), [0], 1.)] * 4, [batch()], torch.device("cpu"))

    def test_preprocessing_audit_rejects_wrong_rows(self):
        x = np.array([[0., 2.], [2., 4.]])
        scaler = SimpleNamespace(n_samples_seen_=2, mean_=np.array([1., 3.]), var_=np.array([1., 1.]))
        audit_scaler(scaler, x)
        with self.assertRaises(ValueError):
            audit_scaler(scaler, np.vstack([x, [999., 999.]]))
        scaler.mean_[0] = 2.
        with self.assertRaises(ValueError):
            audit_scaler(scaler, x)

    def test_comparison_difference_is_measured_minus_paper(self):
        paper = dict(accuracy=.9, sensitivity=.8, specificity=1., mcc=.8, auc=.95)
        actual = dict(accuracy=.8, sensitivity=.8, specificity=.8, mcc=.6, auc=.9)
        rows = metric_rows("Protein", paper, actual)
        self.assertAlmostEqual(rows[-1]["accuracy"], -.1)
        self.assertAlmostEqual(rows[-1]["auc"], -.05)

    def test_unfinished_training_cannot_start_evaluation(self):
        with patch("v7_final_evaluation.read_json", return_value={"status": "running"}):
            with self.assertRaises(ValueError):
                freeze_evaluation(Path("unused_training"), Path("unused_output"))


if __name__ == "__main__":
    unittest.main()
