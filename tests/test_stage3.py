"""Window coverage, true residue features, padding, and baseline dispatch."""

import unittest
from unittest.mock import patch
import torch
import numpy as np

from src.features import window_spans, merge_windows, read_cached_residues, embedding_config, EMBEDDING_CONFIG
from src.data import collate_residues
from src.models import build_model
from src.engine import compute_binary_metrics
from src.utils import sha256_file, sequence_hash, write_json
from test_stage1 import scratch_directory


class ResidueFeatureTests(unittest.TestCase):
    def test_coverage_at_boundaries_and_longest_sequence(self):
        for length in (1, 7, 50, 999, 1000, 1001, 1487, 2500):
            spans = window_spans(length)
            counts = np.zeros(length, dtype=int)
            for start, end in spans:
                counts[start:end] += 1
                self.assertLessEqual(end - start, 1000)
            self.assertTrue((counts > 0).all())
            self.assertEqual(spans[-1][1], length)
        self.assertEqual(window_spans(1487), [(0, 1000), (750, 1487)])

    def test_overlap_is_averaged_at_original_positions(self):
        merged = merge_windows(6, [(0, 4), (2, 6)], [np.ones((4, 2), np.float32), np.full((4, 2), 3, np.float32)], dim=2)
        np.testing.assert_array_equal(merged[:, 0], [1, 1, 2, 2, 3, 3])
        with self.assertRaises(ValueError):
            merge_windows(6, [(0, 4)], [np.ones((4, 2), np.float32)], dim=2)

    def test_padding_has_a_mask_and_does_not_change_means(self):
        items = [{"sequence": "AC", "residue_embeddings": np.full((2, 640), 3, np.float32), "label": 1, "row_index": 8}, {"sequence": "ACDE", "residue_embeddings": np.full((4, 640), 5, np.float32), "label": 0, "row_index": 2}]
        batch = collate_residues(items)
        self.assertEqual(batch["mask"].tolist(), [[True, True, False, False], [True, True, True, True]])
        mean = (batch["residue_embeddings"] * batch["mask"].unsqueeze(-1)).sum(1) / batch["lengths"].unsqueeze(-1)
        self.assertTrue(torch.equal(mean[:, 0], torch.tensor([3., 5.])))
        self.assertEqual(batch["row_indices"].tolist(), [8, 2])

    def test_corrupt_cache_cannot_be_silently_reused(self):
        sequence = "ACD"
        key = sequence_hash(sequence)
        cfg = embedding_config()
        with scratch_directory() as root:
            # scratch cleanup expects files, so put the synthetic residue files
            # in root and use a flat virtual /residues path with a sub-patch.
            folder = root / "residues"
            folder.mkdir()
            array_path = folder / f"{key}.npy"
            np.save(array_path, np.ones((3, 640), np.float32), allow_pickle=False)
            meta_path = folder / f"{key}.json"
            write_json(meta_path, {"embedding_config_sha256": sha256_file(EMBEDDING_CONFIG), "weights_sha256": cfg["weights_sha256"], "sequence_sha256": key, "length": 3, "windows": [[0, 3]], "array_sha256": sha256_file(array_path)})
            try:
                with patch("src.features.cache_root", return_value=root):
                    self.assertEqual(read_cached_residues(sequence)[0].shape, (3, 640))
                    np.save(array_path, np.zeros((3, 640), np.float32), allow_pickle=False)
                    with self.assertRaisesRegex(ValueError, "Corrupt"):
                        read_cached_residues(sequence)
            finally:
                array_path.unlink()
                meta_path.unlink()
                folder.rmdir()

    def test_future_model_is_not_silently_an_mlp(self):
        with self.assertRaises(ValueError):
            build_model({"model_id": "unknown_variant"})
        model = build_model({"model_id": "B0_residue_mean_mlp"}).eval()
        self.assertEqual(model(torch.ones(3, 640)).shape, (3,))

    def test_training_metrics_reject_coerced_invalid_labels(self):
        with self.assertRaises(ValueError):
            compute_binary_metrics([0, 0.5, 1], [0.1, 0.5, 0.9])


if __name__ == "__main__":
    unittest.main()
