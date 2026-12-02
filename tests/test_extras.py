"""The matched extra set: the three images made from one photo stay on one side.

If validation held the edit of a photo whose original was trained on, the validation
score (which chooses the epoch) would be inflated by exactly the twin effect the
matched set exists to remove.
"""
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from training.train_mask_head import CLASSES, build_extras


def listing(n=40):
    names = [f"ph_{i:03d}.jpg" for i in range(n)]
    return {c: list(names) for c in CLASSES}


class BuildExtrasTest(unittest.TestCase):
    def test_a_photos_three_images_share_a_side(self):
        entries, is_val = build_extras(listing(), 0.25, 42)
        side = {}
        for (ci, n), v in zip(entries, is_val):
            side.setdefault(os.path.splitext(n)[0], set()).add(bool(v))
        self.assertTrue(all(len(s) == 1 for s in side.values()))

    def test_val_share_is_close_to_the_request(self):
        entries, is_val = build_extras(listing(40), 0.25, 42)
        self.assertEqual(int(is_val.sum()), 3 * 10)

    def test_zero_val_frac_puts_everything_in_train(self):
        _, is_val = build_extras(listing(), 0.0, 42)
        self.assertFalse(is_val.any())

    def test_every_class_is_present_and_labelled(self):
        entries, _ = build_extras(listing(10), 0.0, 42)
        self.assertEqual(sorted({ci for ci, _ in entries}), [0, 1, 2])
        self.assertEqual(len(entries), 30)

    def test_deterministic_for_a_seed(self):
        a = build_extras(listing(), 0.25, 7)[1]
        b = build_extras(listing(), 0.25, 7)[1]
        self.assertTrue((a == b).all())


if __name__ == "__main__":
    unittest.main()
