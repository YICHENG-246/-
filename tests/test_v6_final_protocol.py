"""Check that final evaluation cannot select a fold or silently change inputs."""

import unittest
import uuid

import pandas as pd
import torch

from scripts.v6_final_evaluation import select_refit_epochs, check_hashes, predict_routed
from src.models import build_model
from test_routed_model import tiny_config
from test_full_model import batch_for
from src.utils import sha256_file
from src.utils import PROJECT_ROOT


class FinalProtocolTests(unittest.TestCase):
    def test_prediction_preserves_rows_and_does_not_use_labels(self):
        torch.set_num_threads(2)
        model = build_model(tiny_config()).eval()
        batch = batch_for(["ACDEFGH", "A" * 51])
        first = predict_routed(model, [batch], torch.device("cpu"))
        self.assertEqual(first.row_index.tolist(), batch["row_indices"].tolist())
        self.assertEqual(first.length.tolist(), [7, 51])
        batch["labels"] = 1 - batch["labels"]
        second = predict_routed(model, [batch], torch.device("cpu"))
        self.assertEqual(first.probability.tolist(), second.probability.tolist())
        self.assertEqual(first.deep_gate_alpha.tolist(), second.deep_gate_alpha.tolist())
        self.assertEqual(second.label.tolist(), batch["labels"].long().tolist())

    def test_refit_uses_median_epochs_not_best_auc_fold(self):
        table = pd.DataFrame({"fold": [1, 2, 3, 4, 5], "best_epoch": [2, 40, 7, 3, 9],
                              "auc": [.9, .99, .85, .91, .89]})
        self.assertEqual(select_refit_epochs(table), 7)
        self.assertEqual(select_refit_epochs(table.iloc[::-1]), 7)

    def test_partial_and_repeated_folds_cannot_determine_final_training(self):
        for folds in ([1, 2, 3, 4], [1, 2, 3, 4, 4], [0, 1, 2, 3, 4]):
            with self.subTest(folds=folds), self.assertRaises(ValueError):
                select_refit_epochs(pd.DataFrame({"fold": folds, "best_epoch": [3] * len(folds)}))

    def test_invalid_selected_epochs_are_rejected(self):
        for invalid in (0, 101, 2.5, float("nan")):
            with self.subTest(epoch=invalid), self.assertRaises(ValueError):
                select_refit_epochs(pd.DataFrame({"fold": [1, 2, 3, 4, 5], "best_epoch": [3, 3, invalid, 3, 3]}))

    def test_frozen_input_changes_fail_before_evaluation(self):
        folder = PROJECT_ROOT / "artifacts" / "protocol_test_fixtures"
        folder.mkdir(exist_ok=True)
        path = folder / f"model_config_{uuid.uuid4().hex}.json"
        try:
            path.write_text('original', encoding="utf-8")
            expected = {path.name: sha256_file(path)}
            check_hashes(folder, expected)
            path.write_text('changed', encoding="utf-8")
            with self.assertRaises(ValueError):
                check_hashes(folder, expected)
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
