"""Did adding matched phone-photo triples fix the narrow real class? One table, one verdict.

Reads the prediction logs written by predict_mask_head.py (the rows are
`name p_real p_gen p_edit verdict mask%`), the run's own summary files, and the earlier
headline model's logs as the baseline. CPU only.

The criteria were fixed before the new model had any result (see NEXT.md), all must hold:
  1. real phone photos called real, default pipeline, at least 0.80 (headline: 70 of 102)
  2. AUROC of p(real), 102 phone photos against 600 native unseen-generator fakes
     (flux, sdxl, sd3), above the headline's, with the 95 percent bootstrap interval of the
     difference above zero. A shift of the operating point alone does not pass
  3. OpenSDI test accuracy at least 0.78 and held-out mean recall at least 0.70, i.e. no more
     than about two points below the headline's 0.8040 and 0.723

What it cannot show: the fakes on phone photos come from one old generator (SD 1.5), so a
pass says nothing about newer generators on phone photos, and the 102 photos are one
household's devices.
"""
import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calibration_report import wilson  # noqa: E402
from compare_arms import mcnemar_exact  # noqa: E402

ROW = re.compile(r"\s+(\S+\.(?:jpe?g|png))\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+", re.I)


def load(path):
    if not os.path.exists(path):
        return None
    out = {}
    for line in open(path):
        m = ROW.match(line)
        if m:
            out[m.group(1)] = [float(m.group(i)) for i in (2, 3, 4)]
    return out or None


def arr(d):
    return np.array([d[k] for k in sorted(d)])


def auc(pos, neg):
    """P(pos > neg) with ties as half, by rank (Mann-Whitney)."""
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    s = allv[order]
    rk = np.empty(len(allv))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        rk[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return (rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def auc_diff_ci(pos_a, neg_a, pos_b, neg_b, n=1000, seed=0):
    """Bootstrap the AUROC difference b minus a, resampling photos and fakes jointly."""
    rng = np.random.default_rng(seed)
    ip, ineg = len(pos_a), len(neg_a)
    d = []
    for _ in range(n):
        p, q = rng.integers(0, ip, ip), rng.integers(0, ineg, ineg)
        d.append(auc(pos_b[p], neg_b[q]) - auc(pos_a[p], neg_a[q]))
    return np.percentile(d, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--new", default="results/mask_head_clip448_phone_matched")
    ap.add_argument("--base", default="results/mask_head_clip448_balanced")
    ap.add_argument("--photos", default="my_photos")
    ap.add_argument("--native", default="data_sources", help="holds native_check_{flux,sdxl,sd3}")
    ap.add_argument("--test-triples", default="data_sources/phone_matched_test")
    a = ap.parse_args()
    notes, ok = [], {}

    # 1 and 2: phone photos against the unseen native fakes, default pipeline
    nb, nn = load(f"{a.photos}/pred_balanced.log"), load(f"{a.photos}/pm_enc_real.log")
    if nb and nn and sorted(nb) == sorted(nn):
        rb, rn = arr(nb)[:, 0], arr(nn)[:, 0]
        cb, cn = arr(nb).argmax(1) == 0, arr(nn).argmax(1) == 0
        lo, hi = wilson(int(cn.sum()), len(cn))
        print(f"phone photos called real  headline {cb.sum()}/{len(cb)} = {cb.mean():.3f}   "
              f"new {cn.sum()}/{len(cn)} = {cn.mean():.3f} (Wilson {lo:.2f}-{hi:.2f})   "
              f"McNemar {mcnemar_exact(cb, cn)}")
        ok[1] = cn.mean() >= 0.80
        fb, fn = [], []
        for g in ("flux", "sdxl", "sd3"):
            x = load(f"{a.native}/native_check/{g}_enc.log")
            y = load(f"{a.native}/native_check_{g}/pm_enc_ai_generated.log")
            if x and y:
                fb.append(arr(x)[:, 0]); fn.append(arr(y)[:, 0])
        if len(fb) == 3:
            fb, fn = np.concatenate(fb), np.concatenate(fn)
            # sizes differ between the two samples of fakes only if a log is partial
            ab, an = auc(rb, fb), auc(rn, fn)
            m = min(len(fb), len(fn))
            ci = auc_diff_ci(rb, fb[:m], rn, fn[:m])
            print(f"AUROC phone-real vs 600 unseen native fakes  headline {ab:.3f}  new {an:.3f}  "
                  f"difference {an - ab:+.3f} (95% {ci[0]:+.3f} to {ci[1]:+.3f})")
            ok[2] = ci[0] > 0
        else:
            notes.append("native-fake logs for the new model missing, criterion 2 not scored")
    else:
        notes.append("phone-photo logs missing or different for the two models, criteria 1 and 2 not scored")

    # matched test triples: the same 102 photos as real, edited and generated
    print("\nmatched test triples (102 photos, three images each), default pipeline, 3-class recall")
    for lab, base in (("headline", f"{a.test_triples}/hl_enc_"), ("new", f"{a.test_triples}/pm_enc_")):
        r = []
        for ci, c in enumerate(("real", "ai_edited", "ai_generated")):
            d = load(f"{base}{c}.log")
            want = {"real": 0, "ai_generated": 1, "ai_edited": 2}[c]
            r.append(None if d is None else float((arr(d).argmax(1) == want).mean()))
        print(f"  {lab:9s} real {r[0]}  ai_edited {r[1]}  ai_generated {r[2]}")

    # 3: OpenSDI
    def summary(run):
        p = os.path.join(run, "training_summary.json")
        return json.load(open(p)) if os.path.exists(p) else {}

    def heldout(run):
        p = os.path.join(run, "calibration.json")
        return json.load(open(p)).get("heldout", {}).get("mean_recall") if os.path.exists(p) else None
    sn, hn = summary(a.new), heldout(a.new)
    print(f"\nOpenSDI test accuracy  new {sn.get('accuracy')}  (headline 0.8040)   "
          f"held-out mean recall new {hn}  (headline 0.723)")
    if sn.get("accuracy") is not None and hn is not None:
        ok[3] = sn["accuracy"] >= 0.78 and hn >= 0.70
    else:
        notes.append("new run's summary or calibration.json missing, criterion 3 not scored")

    print()
    for n in notes:
        print("NOTE:", n)
    for k in (1, 2, 3):
        print(f"criterion {k}: {'PASS' if ok.get(k) else ('FAIL' if k in ok else 'not scored')}")
    print("FIX WORKS:", "YES" if all(ok.get(k) for k in (1, 2, 3)) else
          ("NO" if len(ok) == 3 else "undecided"))


if __name__ == "__main__":
    main()
