"""Pair accuracy and the exact McNemar used to compare the two pair-experiment arms.

The McNemar values are checked against hand-computed binomial tails, and the
pair finder against names shaped like the real split.json entries.
"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "evaluation"))

from compare_arms import compare, mcnemar_exact, verdict  # noqa: E402
from pair_accuracy import find_pairs, pair_outcomes, summarise  # noqa: E402

REAL, GEN, EDIT = 0, 1, 2


def toy():
    """Two pairs (a, b), one lone real, one generated; order as in split.json."""
    names = ["real/partial_a.jpg", "real/partial_b.jpg", "real/solo.jpg",
             "ai_generated/g1.jpg", "ai_edited/partial_a.jpg", "ai_edited/partial_b.jpg"]
    y = np.array([REAL, REAL, REAL, GEN, EDIT, EDIT])
    return names, y


class FindPairsTest(unittest.TestCase):
    def test_pairs_match_on_stem_across_classes_only(self):
        names, _ = toy()
        self.assertEqual(find_pairs(names), [(0, 4), (1, 5)])

    def test_extension_does_not_matter(self):
        names = ["real/partial_x.png", "ai_edited/partial_x.jpg"]
        self.assertEqual(find_pairs(names), [(0, 1)])

    def test_no_pairs_found_is_an_error_not_an_empty_score(self):
        with self.assertRaises(SystemExit):
            pair_outcomes(["real/a.jpg", "ai_edited/b.jpg"], np.array([REAL, EDIT]),
                          np.array([REAL, EDIT]))

    def test_misaligned_labels_are_refused(self):
        names, y = toy()
        with self.assertRaises(SystemExit):
            pair_outcomes(names, y[::-1].copy(), y)


class PairAccuracyTest(unittest.TestCase):
    def test_a_pair_needs_both_halves_right(self):
        names, y = toy()
        # pair a: original right, edit called real; pair b: both right
        pred = np.array([REAL, REAL, REAL, GEN, REAL, EDIT])
        _, real_ok, edit_ok = pair_outcomes(names, y, pred)
        s = summarise(real_ok, edit_ok)
        self.assertEqual((s["n_pairs"], s["both_right"], s["only_original_right"]), (2, 1, 1))
        self.assertAlmostEqual(s["pair_accuracy"], 0.5)

    def test_a_model_that_follows_the_photograph_scores_zero_on_pairs(self):
        names, y = toy()
        pred = np.array([REAL, REAL, REAL, GEN, REAL, REAL])   # edits called real
        _, real_ok, edit_ok = pair_outcomes(names, y, pred)
        self.assertEqual(summarise(real_ok, edit_ok)["pair_accuracy"], 0.0)


class McNemarTest(unittest.TestCase):
    def test_matches_the_binomial_tail(self):
        # 8 discordant, split 7 to 1: two-sided p = 2 * (1 + 8) / 256
        a = np.array([True] * 7 + [False] * 1)
        b = ~a
        r = mcnemar_exact(a, b)
        self.assertEqual((r["only_a_right"], r["only_b_right"]), (7, 1))
        self.assertAlmostEqual(r["p_value"], 18 / 256)

    def test_even_split_is_p_one(self):
        a = np.array([True, True, False, False])
        self.assertEqual(mcnemar_exact(a, ~a)["p_value"], 1.0)

    def test_no_discordant_items_is_p_one_not_a_crash(self):
        a = np.array([True, False, True])
        self.assertEqual(mcnemar_exact(a, a.copy())["p_value"], 1.0)

    def test_concordant_items_do_not_count(self):
        a = np.array([True] * 50 + [True, False])
        b = np.array([True] * 50 + [False, True])
        self.assertEqual(mcnemar_exact(a, b)["p_value"], 1.0)


class CompareTest(unittest.TestCase):
    def test_real_edited_errors_count_only_that_confusion(self):
        names, y = toy()
        a = np.array([REAL, REAL, REAL, GEN, REAL, REAL])      # both edits called real
        b = np.array([REAL, REAL, GEN, GEN, EDIT, EDIT])       # solo real called generated
        r = compare(names, y, a, b)
        e = r["real_edited_errors"]
        self.assertEqual((e["n"], e["errors_a"], e["errors_b"]), (5, 2, 0))
        self.assertEqual(r["pairs"]["acc_a"], 0.0)
        self.assertEqual(r["pairs"]["acc_b"], 1.0)


class VerdictTest(unittest.TestCase):
    RES = {"real_edited_errors": {"errors_a": 300, "errors_b": 200, "p_value": 0.001}}

    def test_win_needs_fewer_errors_significance_and_the_guard(self):
        self.assertTrue(verdict(self.RES, 0.72, 0.73)["b_wins"])

    def test_a_held_out_drop_beyond_the_margin_blocks_the_win(self):
        self.assertFalse(verdict(self.RES, 0.72, 0.69)["b_wins"])

    def test_a_drop_inside_the_margin_is_allowed(self):
        self.assertTrue(verdict(self.RES, 0.72, 0.710)["b_wins"])

    def test_not_significant_is_not_a_win(self):
        res = {"real_edited_errors": {"errors_a": 300, "errors_b": 290, "p_value": 0.4}}
        self.assertFalse(verdict(res, 0.72, 0.72)["b_wins"])

    def test_missing_held_out_numbers_leave_it_undecided(self):
        self.assertIsNone(verdict(self.RES, None, 0.72)["b_wins"])


if __name__ == "__main__":
    unittest.main()
