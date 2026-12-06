# Next

What to do next, in order. `docs/HANDOVER.md` is the state of the project and
this is the queue: when a step finishes, delete it here and put its result in the
handover.

## Where things stand

The headline model (CLIP ViT-B/16 mask head, 0.8040 on a split that also picked
its best epoch, 0.723 mean recall on unseen generators) is unchanged since
September. Three things were measured, on 2 and 6 December 2026:

- The pair experiment (one seed per arm) improved the OpenSDI numbers but made
  real photos worse, so it is not adopted.
- The model flags about a third of 102 real photos from the author's phones, and
  27 of the 32 flagged are called `ai_edited`. This is now the project's biggest
  weakness, and the earlier "one real photo in fourteen" figure was wrong for
  photographs from outside the dataset.

- Adding matched phone-photo training data (6 December) did not fix it: all three
  pre-registered criteria failed.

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

## 1. Decide what to do about the real-photo weakness

The matched-set experiment (6 December 2026, one seed) failed all three criteria
set in advance, so it is closed and its result is in the handover. What is left
is a choice, cheapest first:

- State the limitation and keep this a research prototype. The evidence for it
  is already in the handover and `LIMITATIONS.md`.
- A stricter abstain rule or gate. It costs only coverage, but do not tune it on the
  102 photos and then report on them; hold some photos back first.
- A larger or different data recipe (more photos, newer generators for the matched
  fakes, a second seed). A big step, and the first attempt gives no sign it works.

Do not open the photos or the generated images without asking, because they are
personal.

## 2. Measure whether the quality gate helps

Its thresholds (withhold under 256px or JPEG quality 65, warn under 448px or 85)
are read off a 7-cell grid where size and quality were lowered together, and
nothing has measured the effect. Rerun the degradation grid with the gate in
front and report coverage and accuracy-when-answered against the current figures
(0.958 clean down to 0.705 at 224px q50). The own photos are all 540px or larger
with JPEG quality 54 or above, so they say nothing about the gate.

## 3. A second seed of the pair experiment (optional)

Only if the twin lead is worth pursuing. Each arm took about 75 minutes. The
bootstrap intervals are over images, not seeds, so one seed cannot say how much of
the 0.658 to 0.732 held-out gain is the pairing. The mechanism is also unexplained:
the gain is on `ai_generated` cells, where the hypothesis predicts nothing.

## 4. Backups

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
