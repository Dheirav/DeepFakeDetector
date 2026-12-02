# Next

What to do next, in order. `docs/HANDOVER.md` is the state of the project and
this is the queue: when a step finishes, delete it here and put its result in the
handover.

## Where things stand

The headline model (CLIP ViT-B/16 mask head, 0.8040 on a split that also picked
its best epoch, 0.723 mean recall on unseen generators) is unchanged since
September. Since then the work has been code and measurement around it, not a new
model: a calibration report, a validation-split option, an input quality gate, and
a lead about twin photographs. Nothing has been trained, so every step below that
needs the GPU is still open.

## Before any GPU step

The machine is shared with the poker work (NashForge), and a training job there
has run for many hours. Check before you start, because a 3 to 5 GB job on an 8 GB
box can get something killed.

```bash
free -m | sed -n 2p
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
ps -eo pid,pcpu,rss,etime,args --sort=-rss | head -5 | cut -c1-150
```

The sessions I used to coordinate with are gone, so there is nobody to ask: the
decision to start is yours.

## 1. Run the pair experiment

Why: nearly all test errors are real versus edited, and on photographs whose twin
the model had trained on it scored 0.43 and 0.49 against about 0.72 overall. That
is a post-hoc lead on small subsets, and this is the experiment that tests it.
Both arms use the same 13,500 images and the identical test split. Paired keeps
the 935 edit and original pairs intact in training, while the control swaps the
training originals for unrelated real images, so only the pairing differs.

```bash
setsid nohup tools/pair-experiment.sh >/dev/null 2>&1 &
tools/pair-progress.sh --watch        # per arm, ETA from the measured rate
```

It must be started detached, because from a Claude Code shell the harness kills a
CUDA job at zero progress. I have no measured duration for these runs. The old
headline run took about 90 minutes on a larger training set, and the second arm
has no ETA until it has run.

Check in the control arm's log (`logs/pairs_control.log`) before leaving it, since
the training loop has never run in these modes:

- `pairs: 935  in train 557  val 98  test 280  split across sets 0`
- `control: 655 training-side originals swapped for unrelated real images`
- `4050 ... test class counts [1350, 1350, 1350]`
- epoch 1 finishes with a falling loss and no `Traceback` or `Killed`

The control arm is also the current recipe on a clean split with the epoch chosen
on validation, so it gives the first honest in-distribution number. It will not be
comparable to 0.8040, because the test split is new.

## 2. Evaluate both arms the same way

Run for `results/mask_head_clip448_pairs_control` and `..._paired`, in this order,
because the calibration report reads the held-out probabilities the second step
writes:

```bash
venv-linux/bin/python scripts/evaluation/abstain_sweep.py --run results/<arm> --split val
venv-linux/bin/python scripts/evaluation/mask_head_generalisation.py --checkpoint results/<arm>/best_model.pth
venv-linux/bin/python scripts/evaluation/calibration_report.py --run results/<arm>
venv-linux/bin/python scripts/evaluation/mask_head_degradation.py --checkpoint results/<arm>/best_model.pth
```

`tools/heldout-progress.sh <log> --watch` reads the held-out step's log if you
redirect it to one. The generalisation script's default checkpoint is an old run,
so always pass `--checkpoint`.

Two CPU-only scripts do this part, and neither loads a model:

```bash
venv-linux/bin/python scripts/evaluation/pair_accuracy.py --run results/<arm>
venv-linux/bin/python scripts/evaluation/compare_arms.py \
    --a results/mask_head_clip448_pairs_control --b results/mask_head_clip448_pairs_paired
```

- `pair_accuracy.py` is the share of the 280 test pairs where both the edit and its
  original are classified correctly. It replaces "twin recall", which cannot be
  measured any more because the grouped split never puts a twin on the other side.
  With 280 pairs the interval is about 6 points each way, so only a large
  difference will show.
- `compare_arms.py` is an exact paired McNemar between the arms on the shared test
  split (it refuses if the splits differ), on all images, on real versus edited
  errors, and on pairs. It applies the rule below, and reads each arm's held-out
  mean recall from `calibration.json`, so run `calibration_report.py` on both arms
  first or the verdict says it is undecided.

Decide the rule before looking at the numbers, so the result cannot choose its own
test. This is my proposal, change it if you disagree: paired counts as a win if it
makes fewer real-versus-edited errors than the control with a paired McNemar
p under 0.05 on those images, and its held-out mean recall is not lower than the
control's by more than about 1.5 points (the half-width of the current bootstrap
interval). If it does not win, close the twin lead, write that up in the handover
and the README, and say it was a lead that did not hold. Do not read a partial
result as a result while the arms are still running.

## 3. The real-photo test

Why: the false-positive rate on real photos from outside any dataset rests on one
conference-room photo, and nothing else on the open list matters as much.

Put 30 or more unedited photos in `my_photos/real/` (only you can supply them) and
run `venv-linux/bin/python scripts/inference/predict_mask_head.py my_photos/`.
With 30 photos the 95 percent interval is about 16 points each way, and with 100
about 9. The photos should be unedited and ideally straight off a phone or camera,
because that is the case the tool is for. This is also the first time the quality
gate's CLI wiring runs with a model.

## 4. Measure whether the quality gate helps

Its thresholds (withhold under 256px or JPEG quality 65, warn under 448px or 85)
are read off a 7-cell grid where size and quality were lowered together, so they
are coarse, and nothing has measured the effect. Rerun the degradation grid with
the gate in front and report coverage and accuracy-when-answered against the
current figures (0.958 clean down to 0.705 at 224px q50).

## 5. Only if step 2 shows a gain

Consider downloading more OpenSDI shards for more pairs. It is not verified that
more pairs exist, so check that on a small sample of the metadata before
committing disk and time.

## 6. A backup

`results/mask_head_clipL448/best_model.pth` is untracked and has no copy. The ft4
checkpoint is already on the D drive at
`/mnt/c/d_drive/projects/deepfake_models/mask_head_clip448_ft4/`.

## What not to do

- Do not compare anything from the pair experiment with 0.8040, because the test
  split is different.
- Do not restart the closed levers (bigger encoder, more epochs, threshold tuning,
  smoothing augmentation, partial fine-tuning). The handover lists why each was
  closed.
- Do not quote a number from a run that has not finished.
