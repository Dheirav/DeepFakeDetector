"""Accuracy on the test pairs: an edited image and the original it was made from.

A pair is one `ai_edited` image and one `real` image with the same file stem (an
OpenSDI edit keeps the photograph, and its original is the `partial_` real file).
A pair counts as right only when the original is called real AND the edit is
called ai_edited, so a model that follows the photograph and not the edit scores
well on neither half and badly here.

Reads y_true.npy / y_pred.npy and split.json from a run made with
train_mask_head.py --pairs. split.json["test"] lists the test images in the order
the arrays were written, which is what lets the pairs be found without a model.
CPU only, nothing is loaded onto the GPU.

Replaces "twin recall" from the earlier analysis: the grouped split never puts a
twin on the other side, so recall on twins that were seen in training cannot be
measured any more. With about 280 pairs the 95 percent interval is roughly 6
points each way, so only a large difference between two runs will show.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calibration_report import CLASSES, wilson  # noqa: E402

REAL, EDITED = CLASSES.index("real"), CLASSES.index("ai_edited")


def find_pairs(test_names):
    """Index pairs (real_idx, edited_idx) among test entries named 'class/file'."""
    stem = lambda n: os.path.splitext(n.split("/", 1)[1])[0]
    real = {stem(n): i for i, n in enumerate(test_names) if n.startswith("real/")}
    return sorted((real[stem(n)], i) for i, n in enumerate(test_names)
                  if n.startswith("ai_edited/") and stem(n) in real)


def pair_outcomes(test_names, y_true, y_pred):
    """Boolean arrays over pairs: original called real, edit called ai_edited."""
    pairs = find_pairs(test_names)
    if not pairs:
        raise SystemExit("no real/ai_edited pairs among the test images; "
                         "this run was not made with --pairs paired or control")
    r, e = np.array(pairs).T
    if not (np.all(y_true[r] == REAL) and np.all(y_true[e] == EDITED)):
        raise SystemExit("split.json does not line up with y_true.npy "
                         "(the test order must match the saved arrays)")
    return pairs, y_pred[r] == REAL, y_pred[e] == EDITED


def load_run(run):
    with open(os.path.join(run, "split.json")) as f:
        names = json.load(f)["test"]
    y_true = np.load(os.path.join(run, "y_true.npy"))
    y_pred = np.load(os.path.join(run, "y_pred.npy"))
    if len(names) != len(y_true):
        raise SystemExit(f"{len(names)} test names but {len(y_true)} labels in {run}")
    return names, y_true, y_pred


def summarise(real_ok, edit_ok):
    n = len(real_ok)
    both = real_ok & edit_ok
    out = {"n_pairs": int(n),
           "pair_accuracy": float(both.mean()),
           "pair_accuracy_wilson95": list(wilson(int(both.sum()), n)),
           "original_called_real": float(real_ok.mean()),
           "edit_called_edited": float(edit_ok.mean()),
           "both_right": int(both.sum()),
           "only_original_right": int((real_ok & ~edit_ok).sum()),
           "only_edit_right": int((~real_ok & edit_ok).sum()),
           "both_wrong": int((~real_ok & ~edit_ok).sum())}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="mask-head run directory")
    ap.add_argument("--out", help="write the summary here (default: <run>/pair_accuracy.json)")
    a = ap.parse_args()
    names, y_true, y_pred = load_run(a.run)
    _, real_ok, edit_ok = pair_outcomes(names, y_true, y_pred)
    s = summarise(real_ok, edit_ok)
    path = a.out or os.path.join(a.run, "pair_accuracy.json")
    with open(path, "w") as f:
        json.dump(s, f, indent=2)
    lo, hi = s["pair_accuracy_wilson95"]
    print(f"{s['n_pairs']} test pairs: pair accuracy {s['pair_accuracy']:.4f} "
          f"(Wilson 95% {lo:.4f} to {hi:.4f})")
    print(f"  original called real {s['original_called_real']:.4f}   "
          f"edit called ai_edited {s['edit_called_edited']:.4f}")
    print(f"  both right {s['both_right']}  only original right {s['only_original_right']}  "
          f"only edit right {s['only_edit_right']}  both wrong {s['both_wrong']}")
    print(f"  saved -> {path}")


if __name__ == "__main__":
    main()
