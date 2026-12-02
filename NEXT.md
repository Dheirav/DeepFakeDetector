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

## 1. Find out why real photos are flagged

Metadata says it is not JPEG quality or size. Still to look at, all CPU or a few
minutes of GPU:

- the mask areas and probabilities of the flagged photos against the others (the
  prediction logs are in `my_photos/pred_*.log`);
- the 0.90 abstain rule on these photos for the headline model: 34 of 102
  answered, 6 wrong. Is there a line that does better, and at what coverage?
- the 6 photos with a Picasa tag and the other software-tagged ones: remove them
  and see whether the rate moves, because the ground truth is not clean;
- whether the real-photo rate depends on the 512px q90 re-encode the model was
  trained with (`--raw` skips it; the README says the conference photo moved from
  `ai_edited` 0.82 to `real` 0.69 that way).

Do not open the photos without asking, because they are personal.

## 2. Decide the fix

Only after step 1. The options, cheapest first: a stricter abstain rule or gate
(costs coverage), real phone-camera photos in the training data (probably fixes
the cause, needs the author's decision on which photos and how many, and a
retrain), or stating the limitation and keeping this a research prototype. The
handover says adding a real source reintroduces a one-source-one-class confound
unless the source appears in every class, so a new real source needs a matching
edited and generated one.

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
