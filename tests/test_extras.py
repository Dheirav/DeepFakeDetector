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


class ResumeFileTest(unittest.TestCase):
    """The per-epoch resume file survives a round trip and never leaves a half-written file."""

    def test_round_trip_keeps_weights_best_and_history(self):
        import tempfile
        import numpy as np
        import torch
        from training.train_mask_head import load_resume, save_resume
        net = torch.nn.Linear(3, 2)
        opt = torch.optim.AdamW(net.parameters())
        net(torch.ones(1, 3)).sum().backward()
        opt.step()
        state = {"epoch": 4, "decoder": net.state_dict(), "optimizer": opt.state_dict(),
                 "history": [{"epoch": 1, "accuracy": 0.7}],
                 "best": {"epoch": 3, "accuracy": 0.77, "probs": np.arange(6.0).reshape(2, 3)},
                 "rng": torch.get_rng_state()}
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "resume.pt")
            save_resume(p, state)
            self.assertEqual(os.listdir(d), ["resume.pt"])      # the .tmp was replaced, not left
            got = load_resume(p)
        self.assertEqual(got["epoch"], 4)
        self.assertEqual(got["best"]["epoch"], 3)
        self.assertTrue((got["best"]["probs"] == state["best"]["probs"]).all())
        self.assertTrue(torch.equal(got["decoder"]["weight"], net.state_dict()["weight"]))
        net2 = torch.nn.Linear(3, 2)
        opt2 = torch.optim.AdamW(net2.parameters())
        net2.load_state_dict(got["decoder"]); opt2.load_state_dict(got["optimizer"])   # loadable

    def test_missing_file_is_none(self):
        from training.train_mask_head import load_resume
        self.assertIsNone(load_resume("/nonexistent/resume.pt"))
