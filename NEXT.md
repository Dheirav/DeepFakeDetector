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

## 1. Decide the fix for real photos

Measured so far (numbers in the handover): about a third of 102 own photos are
flagged; editing-software tags are not the cause; skipping the re-encode (`--raw`)
trades real-photo recall for missed fakes without better separation, so the
default stays; native COCO photos separate from fakes at AUROC 0.933 and phone
photos at 0.797, which says the model's real class is too narrow.

The options, cheapest first:

- state the limitation and keep this a research prototype, which the evidence
  already supports and costs nothing;
- a stricter abstain rule, which only costs coverage (at 0.90 the headline model
  answers 34 of 102 own photos and gets 6 wrong, and the 0.90 line was chosen on
  OpenSDI, so it should not be retuned on these photos and then reported on them);
- real phone-camera photos in the real training class. This probably addresses
  the cause but is a retrain and needs the author's decision on which photos and
  how many. The handover warns that a new real source reintroduces a
  one-source-one-class confound unless the same source appears in the other
  classes too, so it needs matching edited and generated images, and a held-out
  slice of the photos kept for measuring.

Do not open the photos without asking, because they are personal.

## 2. If a retrain is chosen

Split the 102 sampled photos by year or by device into a training and a held-out
part first, so the held-out rate stays clean. Then the real-photo rate is a
measurement and not a fit.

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

## 5. A backup

`results/mask_head_clipL448/best_model.pth` is untracked and has no copy. The ft4
checkpoint is already on the D drive at
`/mnt/c/d_drive/projects/deepfake_models/mask_head_clip448_ft4/`.

## What not to do

- Do not compare anything from the pair experiment with 0.8040, because the test
  split is different.
- Do not restart the closed levers (bigger encoder, more epochs, threshold tuning,
  smoothing augmentation, partial fine-tuning). The handover lists why each was
  closed.
- Do not commit anything under `my_photos/`.
- Do not quote a number from a run that has not finished.
