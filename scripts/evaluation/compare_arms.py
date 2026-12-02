"""Paired McNemar between two mask-head runs scored on the same test split.

Built for the pair experiment (control vs paired), but it works for any two runs
whose split.json test lists are identical, and refuses to run otherwise: McNemar
is only valid when both models saw the same images.

Three comparisons, each a two-sided exact McNemar on the discordant images:
  all images          correct vs wrong
  real/edited errors  over the real and ai_edited images, whether the model made
                      a real-versus-edited mistake (real called ai_edited, or
                      edited called real). This is the one the pair experiment's
                      decision rule is written on, since nearly all errors are
                      of that kind.
  pairs               whether the original is called real AND the edit called
                      ai_edited, over the test pairs

The decision rule in NEXT.md also needs held-out mean recall for each run. It is
read from <run>/calibration.json when calibration_report.py has been run, and
reported as missing otherwise. The rule is applied to arm B (the candidate)
against arm A (the baseline).

Exact test, not chi-square, because the discordant counts can be small. CPU only.
"""
import argparse
import json
import os
import sys
from math import comb

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calibration_report import CLASSES  # noqa: E402
from pair_accuracy import load_run, pair_outcomes  # noqa: E402

REAL, EDITED = CLASSES.index("real"), CLASSES.index("ai_edited")
HELDOUT_MARGIN = 0.015   # the half-width of the current bootstrap interval, see NEXT.md
ALPHA = 0.05


def mcnemar_exact(a_ok, b_ok):
    """Two-sided exact McNemar. a_ok, b_ok: boolean arrays over the same items."""
    a_ok, b_ok = np.asarray(a_ok, bool), np.asarray(b_ok, bool)
    only_a = int((a_ok & ~b_ok).sum())    # A right, B wrong
    only_b = int((~a_ok & b_ok).sum())    # B right, A wrong
    n = only_a + only_b
    if n == 0:
        p = 1.0
    else:
        k = min(only_a, only_b)
        p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"only_a_right": only_a, "only_b_right": only_b, "p_value": float(p)}


def compare(names, y_true, pred_a, pred_b):
    out = {}
    out["all_images"] = {"n": int(len(y_true)),
                         "acc_a": float((pred_a == y_true).mean()),
                         "acc_b": float((pred_b == y_true).mean()),
                         **mcnemar_exact(pred_a == y_true, pred_b == y_true)}

    sel = np.isin(y_true, [REAL, EDITED])
    other = np.where(y_true == REAL, EDITED, REAL)
    conf_a, conf_b = (pred_a == other)[sel], (pred_b == other)[sel]
    # a "right" for this test means no real/edited confusion, so invert the flag
    out["real_edited_errors"] = {"n": int(sel.sum()),
                                 "errors_a": int(conf_a.sum()), "errors_b": int(conf_b.sum()),
                                 **mcnemar_exact(~conf_a, ~conf_b)}

    _, ra, ea = pair_outcomes(names, y_true, pred_a)
    _, rb, eb = pair_outcomes(names, y_true, pred_b)
    out["pairs"] = {"n": int(len(ra)),
                    "acc_a": float((ra & ea).mean()), "acc_b": float((rb & eb).mean()),
                    **mcnemar_exact(ra & ea, rb & eb)}
    return out


def heldout_mean(run):
    path = os.path.join(run, "calibration.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f).get("heldout", {}).get("mean_recall")


def verdict(res, held_a, held_b):
    """The pre-registered rule from NEXT.md, applied to B against A."""
    r = res["real_edited_errors"]
    fewer = r["errors_b"] < r["errors_a"]
    significant = r["p_value"] < ALPHA
    if held_a is None or held_b is None:
        guard, guard_text = None, "held-out recall missing; run calibration_report.py on both runs"
    else:
        guard = held_b >= held_a - HELDOUT_MARGIN
        guard_text = (f"held-out mean recall B {held_b:.4f} vs A {held_a:.4f}, "
                      f"margin {HELDOUT_MARGIN:.3f}")
    win = bool(fewer and significant and guard) if guard is not None else None
    return {"fewer_errors": bool(fewer), "significant": bool(significant),
            "heldout_guard": guard, "heldout_guard_detail": guard_text,
            "b_wins": win}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--a", required=True, help="baseline run directory (the control)")
    ap.add_argument("--b", required=True, help="candidate run directory (paired)")
    ap.add_argument("--out", help="write the result here (default: <b>/compare_vs_a.json)")
    a = ap.parse_args()

    names_a, y_a, p_a = load_run(a.a)
    names_b, y_b, p_b = load_run(a.b)
    if names_a != names_b or not np.array_equal(y_a, y_b):
        raise SystemExit("the two runs do not share one test split, so McNemar does not apply")

    res = compare(names_a, y_a, p_a, p_b)
    res["verdict"] = verdict(res, heldout_mean(a.a), heldout_mean(a.b))
    res["a"], res["b"] = a.a, a.b
    path = a.out or os.path.join(a.b, "compare_vs_a.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=2)

    print(f"A (baseline) {a.a}\nB (candidate) {a.b}")
    x = res["all_images"]
    print(f"all images       n={x['n']}  acc A {x['acc_a']:.4f}  B {x['acc_b']:.4f}  "
          f"only A right {x['only_a_right']}  only B right {x['only_b_right']}  p={x['p_value']:.4f}")
    x = res["real_edited_errors"]
    print(f"real/edited errs n={x['n']}  errors A {x['errors_a']}  B {x['errors_b']}  "
          f"p={x['p_value']:.4f}")
    x = res["pairs"]
    print(f"pairs            n={x['n']}  pair acc A {x['acc_a']:.4f}  B {x['acc_b']:.4f}  "
          f"p={x['p_value']:.4f}")
    v = res["verdict"]
    print(f"rule: fewer errors {v['fewer_errors']}, p<{ALPHA} {v['significant']}, "
          f"{v['heldout_guard_detail']} -> guard {v['heldout_guard']}")
    print("B wins:", {True: "YES", False: "NO", None: "undecided (guard missing)"}[v["b_wins"]])
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
