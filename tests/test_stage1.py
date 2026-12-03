"""Check concrete evaluation and data-integrity failure modes."""

import math
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd

from src.data import fold_indices, load_folds, load_split, make_folds, read_dataset_csv
from src.metrics import binary_metrics
from src.utils import PROJECT_ROOT, read_json, sha256_file, write_frozen


@contextmanager
def scratch_directory():
    # Windows tempfile's mode=0700 can create an inaccessible ACL under a
    # restricted token. A normal workspace directory inherits working ACLs.
    root = (PROJECT_ROOT / "cache").resolve()
    path = root / f"stage1_test_{uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        if path.resolve().parent != root:
            raise RuntimeError("Unexpected test cleanup target")
        for child in path.iterdir():
            child.unlink()
        path.rmdir()


class MetricTests(unittest.TestCase):
    def test_known_ranking_and_confusion(self):
        result = binary_metrics([0, 0, 1, 1], [0.1, 0.8, 0.6, 0.9])
        self.assertEqual(result["confusion_matrix"], {"tn": 1, "fp": 1, "fn": 0, "tp": 2})
        self.assertEqual(result["accuracy"], 0.75)
        self.assertEqual(result["sensitivity"], 1.0)
        self.assertEqual(result["specificity"], 0.5)
        self.assertAlmostEqual(result["mcc"], 1 / math.sqrt(3))
        self.assertEqual(result["auc"], 0.75)

    def test_exact_threshold_is_negative_and_auc_uses_scores(self):
        result = binary_metrics([0, 1], [0.5, 0.5])
        self.assertEqual(result["confusion_matrix"], {"tn": 1, "fp": 0, "fn": 1, "tp": 0})
        self.assertEqual(result["auc"], 0.5)
        self.assertEqual(result["mcc"], 0.0)

    def test_invalid_inputs_rejected(self):
        for labels, probabilities in (([0, 1], [0.1, np.nan]), ([0, 1], [-0.1, 0.9]), ([0, 2], [0.1, 0.9]), ([1, 1], [0.1, 0.9]), ([0, 1], [[0.1], [0.9]])):
            with self.subTest(labels=labels, probabilities=probabilities), self.assertRaises(ValueError):
                binary_metrics(labels, probabilities)


class DataTests(unittest.TestCase):
    def test_default_training_load_does_not_open_test(self):
        original_open = Path.open
        original_read_csv = pd.read_csv
        accessed = []

        def tracked_open(path, *args, **kwargs):
            accessed.append(str(path))
            return original_open(path, *args, **kwargs)

        def tracked_read_csv(path, *args, **kwargs):
            accessed.append(str(path))
            return original_read_csv(path, *args, **kwargs)

        with patch.object(Path, "open", tracked_open), patch.object(pd, "read_csv", tracked_read_csv):
            frame = load_split("Peptide")
            load_folds("Peptide", frame)
        self.assertFalse(any(Path(p).name == "test.csv" for p in accessed))

    def test_all_folds_partition_train_and_are_reproducible(self):
        for dataset in ("Protein", "Peptide", "Combined"):
            frame = load_split(dataset)
            folds = load_folds(dataset, frame)
            pd.testing.assert_frame_equal(folds, make_folds(frame, dataset), check_dtype=False)
            covered = []
            for fold in range(1, 6):
                training, validation = fold_indices(dataset, fold, frame)
                self.assertEqual(len(set(training) & set(validation)), 0)
                self.assertEqual(len(training) + len(validation), len(frame))
                covered.extend(validation.tolist())
            self.assertEqual(sorted(covered), list(range(len(frame))))
            counts = pd.crosstab(folds.stratum, folds.fold)
            self.assertTrue(((counts.max(axis=1) - counts.min(axis=1)) <= 1).all())

    def test_reordered_rows_rejected_by_saved_folds(self):
        frame = load_split("Protein").iloc[::-1].reset_index(drop=True)
        with self.assertRaises(AssertionError):
            load_folds("Protein", frame)

    def test_tampered_snapshot_is_rejected(self):
        with patch("src.data.sha256_file", return_value="wrong_hash"):
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_split("Protein")

    def test_immutable_artifact_rejects_change(self):
        with scratch_directory() as folder:
            path = Path(folder) / "frozen.csv"
            write_frozen(path, b"original")
            write_frozen(path, b"original")
            with self.assertRaises(ValueError):
                write_frozen(path, b"modified")
            self.assertEqual(path.read_bytes(), b"original")

    def test_bad_raw_labels_and_sequences_are_rejected(self):
        with scratch_directory() as folder:
            path = Path(folder) / "bad.csv"
            for content in ("Sequence,Label\nACDE,0.5\n", "Sequence,Label\nACDX,1\n", "Sequence,Label\nacde,1\n", "Sequence,Label\nACDE,0\nACDE,1\n"):
                path.write_text(content, encoding="utf-8")
                with self.subTest(content=content), self.assertRaises(ValueError):
                    read_dataset_csv(path, "Peptide")

    def test_lock_hashes_match(self):
        lock = read_json(PROJECT_ROOT / "artifacts" / "protocol_lock.json")
        self.assertEqual(len(lock["file_hashes"]), 5)
        for relative, expected in lock["file_hashes"].items():
            self.assertEqual(sha256_file(PROJECT_ROOT / relative), expected)


if __name__ == "__main__":
    unittest.main()
