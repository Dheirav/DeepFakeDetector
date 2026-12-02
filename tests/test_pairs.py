"""Pair-aware pool, grouped split and control arm for train_mask_head.py.

OpenSDI edits the same photograph it keeps as a real original, and the model did
far worse on a photo whose twin it had trained on (0.43 / 0.49 against about
0.72). These tests pin the properties that make a paired-versus-control
comparison valid: originals are actually pulled into the pool, a pair never
straddles the split, the test split is identical across arms, and the control
breaks the pairing on the training side only.
"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from training.train_mask_head import (build_pool, make_group_splits, make_splits,
                                      swap_train_originals)

CAP = 40


def listing():
    real = [f"entire_{i:04d}.jpg" for i in range(10)] + [f"partial_{i:04d}.jpg" for i in range(100)]
    gen = [f"entire_g{i:04d}.jpg" for i in range(60)]
    # 10 edited images have an original (ids 50 to 59); 30 do not
    edited = ([f"partial_{i:04d}.jpg" for i in range(50, 60)]
              + [f"partial_{i:04d}.jpg" for i in range(1000, 1030)])
    return {"real": sorted(real), "ai_generated": sorted(gen), "ai_edited": sorted(edited)}


def pool(mode):
    entries, groups, reserve = build_pool(listing(), CAP, mode)
    return entries, groups, reserve, np.array([c for c, _ in entries])


class BuildPoolTest(unittest.TestCase):
    def test_off_is_the_original_selection(self):
        entries, groups, reserve, _ = pool("off")
        self.assertIsNone(groups)
        self.assertEqual(reserve, [])
        want = ([(0, n) for n in listing()["real"][:CAP]] + [(1, n) for n in listing()["ai_generated"][:CAP]]
                + [(2, n) for n in listing()["ai_edited"][:CAP]])
        self.assertEqual(entries, want)
        # the sorted real prefix holds none of the originals, which is the problem
        self.assertEqual(sum(1 for n in listing()["real"][:CAP] if n.startswith("partial_005")), 0)

    def test_paired_pulls_every_original_in_and_keeps_class_sizes(self):
        entries, groups, _, labels = pool("paired")
        self.assertEqual(np.bincount(labels).tolist(), [CAP, CAP, CAP])
        self.assertEqual(int((groups >= 0).sum()), 20)
        by_gid = {}
        for (c, n), g in zip(entries, groups):
            if g >= 0:
                by_gid.setdefault(int(g), []).append((c, os.path.splitext(n)[0]))
        self.assertEqual(len(by_gid), 10)
        for members in by_gid.values():
            self.assertEqual(sorted(c for c, _ in members), [0, 2])
            self.assertEqual(len({s for _, s in members}), 1)

    def test_reserve_is_real_and_outside_the_pool(self):
        entries, _, reserve, _ = pool("paired")
        in_pool = {n for c, n in entries if c == 0}
        self.assertTrue(reserve)
        self.assertFalse(set(reserve) & in_pool)
        self.assertTrue(set(reserve) <= set(listing()["real"]))


class GroupSplitTest(unittest.TestCase):
    def split(self, val=0.0, seed=42):
        _, groups, _, labels = pool("paired")
        return make_group_splits(labels, groups, 0.3, val, seed), groups, labels

    def test_disjoint_and_covering(self):
        (tr, va, te), groups, _ = self.split(0.15)
        allx = np.concatenate([tr, va, te])
        self.assertEqual(sorted(allx.tolist()), list(range(len(groups))))

    def test_no_pair_straddles(self):
        (tr, va, te), groups, _ = self.split(0.15)
        side = lambda idx: set(groups[idx][groups[idx] >= 0].tolist())
        self.assertFalse(side(tr) & side(te))
        self.assertFalse(side(va) & side(te))
        self.assertFalse(side(tr) & side(va))

    def test_both_members_present_on_their_side(self):
        (tr, va, te), groups, labels = self.split()
        for idx in (tr, te):
            for g in set(groups[idx][groups[idx] >= 0].tolist()):
                self.assertEqual(sorted(labels[idx][groups[idx] == g].tolist()), [0, 2])

    def test_test_split_unchanged_by_val_and_deterministic(self):
        (_, _, te0), _, _ = self.split(0.0)
        (_, _, te1), _, _ = self.split(0.15)
        np.testing.assert_array_equal(te0, te1)
        (_, _, te2), _, _ = self.split(0.0)
        np.testing.assert_array_equal(te0, te2)

    def test_test_is_class_balanced(self):
        (_, _, te), _, labels = self.split()
        counts = np.bincount(labels[te], minlength=3)
        self.assertLessEqual(counts.max() - counts.min(), 2)
        self.assertAlmostEqual(len(te) / len(labels), 0.3, delta=0.04)


class ControlTest(unittest.TestCase):
    def test_control_breaks_training_pairs_and_leaves_test_alone(self):
        entries, groups, reserve, labels = pool("paired")
        tr, va, te = make_group_splits(labels, groups, 0.3, 0.0, 42)
        new, n = swap_train_originals(entries, groups, reserve, tr)
        orig_in_train = [j for j in tr if groups[j] >= 0 and entries[j][0] == 0]
        self.assertEqual(n, len(orig_in_train))
        self.assertGreater(n, 0)
        self.assertEqual([new[j] for j in te], [entries[j] for j in te])
        stem = lambda e: os.path.splitext(e[1])[0]
        tr_edit = {stem(new[j]) for j in tr if new[j][0] == 2}
        tr_real = {stem(new[j]) for j in tr if new[j][0] == 0}
        self.assertFalse(tr_edit & tr_real)
        self.assertEqual(len(new), len(entries))
        self.assertEqual(np.bincount([c for c, _ in new]).tolist(), [CAP, CAP, CAP])
        # replacements are real photographs the pool did not contain
        pool_real = {e[1] for e in entries if e[0] == 0}
        self.assertTrue(all(new[j][1] not in pool_real for j in orig_in_train))
        self.assertEqual(len({new[j][1] for j in orig_in_train}), n)


if __name__ == "__main__":
    unittest.main()
