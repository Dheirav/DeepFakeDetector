"""AUROC and the log parser behind the matched-set verdict."""
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "evaluation"))

from matched_report import auc, auc_diff_ci, load  # noqa: E402


class AucTest(unittest.TestCase):
    def test_perfect_and_inverted(self):
        self.assertEqual(auc(np.array([0.9, 0.8]), np.array([0.1, 0.2])), 1.0)
        self.assertEqual(auc(np.array([0.1, 0.2]), np.array([0.9, 0.8])), 0.0)

    def test_ties_count_half(self):
        self.assertEqual(auc(np.array([0.5, 0.5]), np.array([0.5, 0.5])), 0.5)

    def test_matches_the_pairwise_definition(self):
        rng = np.random.default_rng(0)
        p, n = rng.random(30), rng.random(40)
        brute = np.mean([(a > b) + 0.5 * (a == b) for a in p for b in n])
        self.assertAlmostEqual(auc(p, n), brute)

    def test_a_better_model_has_a_positive_difference_interval(self):
        rng = np.random.default_rng(1)
        neg = rng.random(200) * 0.6
        pos_a, pos_b = rng.random(100) * 0.7 + 0.1, rng.random(100) * 0.4 + 0.6
        lo, hi = auc_diff_ci(pos_a, neg, pos_b, neg, n=200)
        self.assertGreater(lo, 0)


class LoadTest(unittest.TestCase):
    def test_parses_prediction_rows_and_ignores_the_rest(self):
        text = ("  clip:ViT_B_16 @ 448px\n  image  real gen edit verdict mask area\n"
                "  a_photo.JPG        0.990  0.000  0.010   real   1.1%\n"
                "  b.png     0.100  0.200  0.700   cannot tell   2.0%\n")
        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
            f.write(text)
        try:
            d = load(f.name)
        finally:
            os.remove(f.name)
        self.assertEqual(sorted(d), ["a_photo.JPG", "b.png"])
        self.assertEqual(d["b.png"], [0.1, 0.2, 0.7])

    def test_missing_file_is_none(self):
        self.assertIsNone(load("/nonexistent/x.log"))


if __name__ == "__main__":
    unittest.main()
