# Next

What to do next, in order. `docs/HANDOVER.md` is the state of the project and
this is the queue: when a step finishes, delete it here and put its result in the
handover.

## Where things stand

The headline model (CLIP ViT-B/16 mask head, 0.8040 on a split that also picked
its best epoch, 0.723 mean recall on unseen generators) is unchanged since
September. Two things were measured on 2 December 2026:

- The pair experiment (one seed per arm) improved the OpenSDI numbers but made
  real photos worse, so it is not adopted.
- The model flags about a third of 102 real photos from the author's phones, and
  27 of the 32 flagged are called `ai_edited`. This is now the project's biggest
  weakness, and the earlier "one real photo in fourteen" figure was wrong for
  photographs from outside the dataset.

Numbers and caveats are in the handover; do not quote them from here.

## Before any GPU step

The machine is shared with the poker work (NashForge). Check before you start,
because a 3 to 5 GB job on an 8 GB box can get something killed, and start GPU
jobs detached (`setsid nohup`).

```bash
free -m | sed -n 2p
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
ps -eo pid,pcpu,rss,etime,args --sort=-rss | head -5 | cut -c1-150
df -h /mnt/c | tail -1      # the real free disk, not df /
```

## 1. The matched-set experiment (running)

The fix chosen on 2 December 2026 is to add real phone photos to the training data
in all three classes, so the source cannot decide the label. 1,080 photos from the
author's year folders (date-disjoint from the 102 test photos and from their event
folders, edit-tagged photos dropped) each become a real image, an SD 1.5 inpainted
edit composited into the original (so nothing outside the edit changes), and an SD
1.5 full regeneration, all squashed to 512 and saved as JPEG q90 like the rest of the
data. `tools/matched-chain.sh` then makes the same three images from the 102 test
photos, trains with the matched set added (`--extra-dir`, `--pairs off`, so the
OpenSDI test split is the headline run's and 0.8040 is comparable), and evaluates.
`tools/matched-extra-eval.sh` runs the paired inputs and writes the verdict with
`scripts/evaluation/matched_report.py`. Watch: `tools/matched-progress.sh --watch`.

Criteria, fixed before any result and all required:

1. real phone photos called real, default pipeline, at least 0.80 (headline 70 of 102);
2. AUROC of p(real), 102 phone photos against 600 native unseen-generator fakes,
   above the headline's 0.797 with the 95 percent bootstrap interval of the
   difference above zero, because a shift of the operating point alone must not pass;
3. OpenSDI test accuracy at least 0.78 and held-out mean recall at least 0.70.

What a pass would not show: the fakes on phone photos come from one old generator
and crude prompts, so it says nothing about newer generators on phone photos, and the
photos are one household's devices. If it fails, record that and what it did to each
number; the remaining options are a stricter abstain rule, or stating the limitation.

Do not open the photos or the generated images without asking, because they are
personal.

## 3. Measure whether the quality gate helps

Its thresholds (withhold under 256px or JPEG quality 65, warn under 448px or 85)
are read off a 7-cell grid where size and quality were lowered together, and
nothing has measured the effect. Rerun the degradation grid with the gate in
front and report coverage and accuracy-when-answered against the current figures
(0.958 clean down to 0.705 at 224px q50). The own photos are all 540px or larger
with JPEG quality 54 or above, so they say nothing about the gate.

## 4. A second seed of the pair experiment (optional)

Only if the twin lead is worth pursuing. Each arm took about 75 minutes. The
bootstrap intervals are over images, not seeds, so one seed cannot say how much of
the 0.658 to 0.732 held-out gain is the pairing. The mechanism is also unexplained:
the gain is on `ai_generated` cells, where the hypothesis predicts nothing.

## 5. Backups

Done on 2026-12-02: the archive and the model checkpoints (including `clipL448`) are
copied and verified on the real D: drive at `D:\Backups\deepfake\`. Note that
`/mnt/c/d_drive` is a folder on C:, not the D drive. Anything new that matters
(the matched set's checkpoint, once trained) should be added there.

## What not to do

- Do not compare anything from the pair experiment with 0.8040, because the test
  split is different.
- Do not restart the closed levers (bigger encoder, more epochs, threshold tuning,
  smoothing augmentation, partial fine-tuning). The handover lists why each was
  closed.
- Do not commit anything under `my_photos/`.
- Do not quote a number from a run that has not finished.
