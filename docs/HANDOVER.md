# Handover

The live state of the project. Read this first; the README is the account and
may lag behind by a run or two, this file should not. Last updated 2026-12-02,
on top of commit `78887ca2`. Uncommitted: the `--pairs` option, `split.json`
handling in `mask_head_degradation.py`, `tests/test_pairs.py`,
`tools/pair-experiment.sh`, `tools/pair-progress.sh`, and the doc updates from
that day. No training has been run since the headline model; every retrain
below is still waiting on the GPU.

## What this is, in three sentences

A three-class detector (real / AI-generated / AI-edited) whose first version
scored 89% by recognising which dataset a file came from, not what was in the
image. It was rebuilt on a corpus where that shortcut measurably does not exist,
and the rebuilt model scores 0.8040 in-distribution and 0.723 mean recall on
generators it never saw. Everything in between is measured, including the
things that did not work, and the write-up is the deliverable.

## The state of things

**The model in the frontend** is `results/mask_head_clip448_balanced/best_model.pth`:
frozen CLIP ViT-B/16 at 448px with interpolated positional embeddings, a
four-block mask decoder, and a small classifier. Trained on 4,500 images per
class from OpenSDI's sd15 shards, re-encoded to 512px JPEG q90.

| number | value | where measured |
|---|---|---|
| 3-class accuracy, balanced test split (4,050) | 0.8040 | `training_summary.json` |
| per-class F1 real / gen / edit | 0.727 / 0.961 / 0.722 | same |
| mask IoU on edited (1,350) | 0.272 | same |
| mean held-out-generator recall, 9 rows | 0.723 | `heldout_generators.json` |
| abstain line (top prob) | 0.90: answers 56%, right 94% of those | `decision_rule.json` |
| compression: clean / 256px q80 / 224px q50 | 0.832 / 0.680 / 0.605 | `degradation.json` |
| 95% intervals: accuracy / held-out mean recall | 0.791 to 0.816 / 0.708 to 0.737 | `calibration.json` |
| ECE (15 bins), mean confidence vs accuracy | 0.060, 0.864 vs 0.804 (overconfident) | `calibration.json` |

The 0.8040 and the ECE are on the same split the best epoch was chosen on (epoch
4 of 10, picked by accuracy on the test split in `train_mask_head.py`; there is no
separate validation split), so they are slightly optimistic. The abstain line was
also chosen on saved probabilities from that split. The held-out cells are clean
of this. Confusion is almost entirely real versus edited (about 25 percent each
way); `ai_generated` is 96.7 percent correct. Figures and the script:
`results/mask_head_clip448_balanced/calibration_*.png`,
`scripts/evaluation/calibration_report.py`.

**Two other trained models exist and are not the headline:**

- `results/mask_head_clip448_ft4/`: last 4 encoder blocks trained. 0.9015
  in-distribution, held-out mean 0.657, flux generated recall 0.240. Learned the
  training generator's fingerprint. Its 116 MB checkpoint is not in git; a copy
  with sha256 is at `/mnt/c/d_drive/projects/deepfake_models/mask_head_clip448_ft4/`.
- `results/mask_head_clip448_smoothaug/`: smooth-patch augmentation on real
  training images. Worse on every measurement (0.7911, held-out 0.689). Kept as
  a negative result.

**The original models** (ConvNeXt, ResNet) are what `LIMITATIONS.md` sections 1
to 8 are about. Do not quote their numbers as detection results. Only runs 17
(the frontend's comparison model) and 19 (the slow gradcam test) are kept in
`models/`. The other 24 runs, `stage2_refiner`, `sweep_w150_100_150` and the old
`data_sources/ai_generated` downloads were moved on 2026-10-26 to
`/mnt/c/d_drive/projects/deepfake_archive/` (same relative paths, checksum
verified, 6,233 files). `models/` is gitignored, so that copy is the only one;
copy a folder back to rerun it. The `.venv/` was an empty duplicate of
`venv-linux/` and was deleted.

## Next, in order

Everything below needs the GPU except item 3's preparation. Nothing has been run in
the new modes yet, so the first epoch of the first arm is also the test of the code.

1. **Run the pair experiment** when the GPU and about 3 to 5 GB of RAM are free:
   `setsid nohup tools/pair-experiment.sh >/dev/null 2>&1 &`, watched with
   `tools/pair-progress.sh --watch`. The control arm is the current recipe on the
   new grouped split with the epoch chosen on validation, so it also gives the
   first honest in-distribution number. Watch epoch 1 of the control arm before
   leaving it. Check what else is running first; the machine is shared and has been
   busy.
2. **Evaluate both arms** the same way: `abstain_sweep.py --split val`,
   `mask_head_generalisation.py`, `calibration_report.py`, then
   `mask_head_degradation.py`, which reads `split.json`. Compare control and paired
   with a paired McNemar on the shared test split, and judge them on the
   real-versus-edited confusion and on twin recall, not accuracy alone. If paired
   does not beat control, the twin lead is closed and should be written up as
   such.
3. **Run the real-photo test.** Put 30 or more unedited photos in
   `my_photos/real/` (only you can supply them) and run
   `scripts/inference/predict_mask_head.py my_photos/`. With 30 photos the 95
   percent interval on the false-positive rate is about 16 points wide each way,
   with 100 about 9. This is also the first run of the quality gate's CLI wiring
   with a model.
4. **Measure whether the quality gate helps.** Rerun the degradation grid with the
   gate in front. Until then its thresholds are read off a grid where size and
   quality were lowered together, and they are coarse.
5. **Only if item 2 shows a gain,** consider downloading more OpenSDI shards for
   more pairs. Whether more pairs exist is not verified.
6. **Back up `results/mask_head_clipL448/best_model.pth`.** It is untracked and has
   no copy; the ft4 checkpoint is already on the D drive.

## What is open

1. **A false-positive rate on real photos from outside any dataset.** The one
   photo tested (a conference room) came back `ai_edited` at 0.82 with the mask
   on a glossy tablecloth; under the abstain rule it is a "cannot tell". One
   photo is an anecdote. Thirty or more unedited photos in `my_photos/real/`
   and `venv-linux/bin/python scripts/inference/predict_mask_head.py my_photos/`
   gives the number. Nothing else on this list matters as much.
2. **The two first-person passages in the README** ("The rebuild" opening
   paragraph; "What I take from this") were drafted from the author's own
   account and should be read and edited by the author.
3. **The abstain rule does not detect degraded input.** Coverage stays at 50 to
   55 percent across the compression grid while accuracy-when-answered falls
   from 0.958 to 0.705. `frontend/quality.py` now gates on the raw upload: short
   side under 256px or JPEG quality under 65 withholds the verdict ("cannot
   tell"), short side under 448 or quality under 85 shows a warning. The bands
   are read off the 7-cell degradation grid, where size and quality were lowered
   together, so they are coarse and not fitted. Blur is not gated because it was
   never measured. Wired into the CLI (`--no-quality-gate` turns it off) and the
   UI. The module and its 8 tests pass and it reads q90 / 512px on 450 sampled
   training and held-out files, but the CLI and UI wiring has only been
   compile-checked, not run with a model. Whether the gate actually helps is not
   measured: that needs the degradation grid rerun with it in front, on the GPU.
4. **Localisation.** IoU 0.272 against the paper's 0.671, and the DINOv2 head
   that classifies worse localises better (0.385). Not pursued; one paragraph in
   LIMITATIONS.

## The pair experiment (code written, not run)

OpenSDI keeps each edited photograph's original in the real class under the same
stem (`partial_<id>`): 935 of the 4,500 edited images have one, and pixels
outside the edit differ by 2.5 of 255 (median of 60 pairs) against 83.6 for
unrelated real images.
The balanced runs use only 274 of those pairs (the first 4,500 sorted real
images barely contain the originals), and the random split puts 109 of them
across train and test. On those twins the headline model scored 0.43 on edited
(n = 56) and 0.49 on real (n = 53) against about 0.72 overall, while pairs that
were both in test scored 0.76 on edited (n = 25). That is a post-hoc look at
small subsets, so read it as a lead, not a result. It fits the model following
the photograph more than the edit, and real versus edited holds about 87 percent
of all test errors (689 of 794).

The experiment: `train_mask_head.py --pairs paired` puts all 935 originals in the
real class and never splits a pair; `--pairs control` has the same pool and the
identical test split but swaps the training-side originals for unrelated real
images, so only the pairing differs. Both write `split.json` next to the
checkpoint, and `mask_head_degradation.py` reads it. `tools/pair-experiment.sh`
runs control then paired with `--val-frac 0.15`, started detached;
`tools/pair-progress.sh --watch` shows each arm with an ETA from the measured
rate. Dry run on the real corpus: test split 4,050 with 1,350 per class, no pair
split across sets, 655 originals swapped in the control, `off` mode still
reproduces the old test split exactly. The training loop itself has not been run
in these modes. Compare the arms with a paired McNemar on the shared test split,
and judge them on real-versus-edited confusion and twin recall, not accuracy
alone. This test split is new, so none of the earlier runs are comparable to it.

## What is deliberately not going to be done

Each of these was considered and either measured or reasoned out. Do not
restart them without a new reason.

- More encoder capacity (S vs L p = 1.000; ViT-L/14 at 2+ hours per epoch under
  thermal throttling, see `results/mask_head_clipL448/PARTIAL.md`).
- More epochs, more data at the same source, 672px, threshold tuning, class
  rebalancing: six levers, all flat, table in the README.
- Milder augmentation variants of the smooth-patch idea: the frozen features
  have no better cue to move to, so the mechanism is the problem, not the dose.
- Training on more generators or adding a second real-photo source: both would
  help and both reintroduce a one-source-one-class confound unless the new
  source appears in every class. Only worth it with the photo set from item 1
  to measure against.
- Uploading checkpoints to Hugging Face (account creation failed; the D-drive
  backup is the mirror).

## How to run things

```bash
# UI (verdict, cannot-tell, predicted mask, token Grad-CAM)
venv-linux/bin/python -m streamlit run frontend/app.py

# your own photos
venv-linux/bin/python scripts/inference/predict_mask_head.py my_photos/

# tests: 68 in the files, 66 run by default; RUN_SLOW=1 adds the two that load the model on CPU
venv-linux/bin/python -m unittest discover -s tests -t .

# retrain the headline model (about 90 minutes on the RTX 4060 laptop GPU)
venv-linux/bin/python scripts/training/train_mask_head.py \
    --encoder clip:ViT_B_16 --size 448 --data_dir data_sources/opensdi_large \
    --mask_dir data_sources/opensdi_large_masks --max-per-class 4500 \
    --epochs 10 --batch 8 --class-weights 1.5 1.0 1.0 --out results/<name>

# same, but choosing the epoch on a validation split instead of the test split
# (adds --val-frac 0.15; frozen encoder only; the test split does not move).
# NOT yet run end to end: the split logic is unit-tested (tests/test_val_split.py),
# the training loop change was only compile-checked. Run it once, watch epoch 1.
#   ... same flags ... --val-frac 0.15 --out results/<name>
# then pick the abstain line on validation, not test:
#   venv-linux/bin/python scripts/evaluation/abstain_sweep.py --run results/<name> --split val
#   venv-linux/bin/python scripts/evaluation/abstain_sweep.py --run results/<name> --split val --choose <tau>

# then the three evaluations, in this order
venv-linux/bin/python scripts/evaluation/mask_head_generalisation.py --checkpoint results/<name>/best_model.pth
venv-linux/bin/python scripts/evaluation/abstain_sweep.py --run results/<name> --choose 0.9
venv-linux/bin/python scripts/evaluation/mask_head_degradation.py --checkpoint results/<name>/best_model.pth
```

Progress readers: `tools/train-progress.sh <log> --watch`,
`tools/heldout-progress.sh <log> --watch`, and `tools/pair-progress.sh --watch`
for the two-arm pair experiment. All derive the ETA from the measured rate and
say so when there is no rate yet; the second pair arm has none until it runs.

## Things that will bite you

- **The GPU jobs must be started detached** (`setsid nohup ... &`). Started from
  a Claude Code shell, CUDA initialisation trips the harness's low-memory
  heuristic on this 8 GB box and the job is killed at zero progress. The kernel
  never OOMs; it is the harness.
- **Never compare two models on raw held-out recall unless they trained on the
  same class mix.** The first CLIP vs DINOv2 comparison was off by 13 to 29
  points from exactly this, and prior correction narrowed it without fixing it.
  `--max-per-class 4500` is how the balanced runs were made.
- **The test split is deterministic** (sorted listing, stratified 30 percent,
  seed 42) and every mask-head run shares it, which is what makes McNemar valid
  across runs. Changing `--max-per-class` or the data directory changes the
  split.
- **Every training image was re-encoded to 512px JPEG q90.** Inputs at inference
  should go through the same step (the CLI and UI do it by default). Raw phone
  JPEGs are a distribution shift and give different answers, sometimes better.
- **`pkill -f` on a pattern that appears in your own command line kills your own
  shell.** Use `pgrep` and check the process name first.
- **`*.log` is gitignored.** The logs that documents cite were force-added; do
  the same for any new one you cite.
- **No pip installs into `venv-linux/`.** `statsmodels` is not there; McNemar is
  done by hand with `scipy.stats.chi2` (see the commit messages for the formula).

## Where the data is

`data_sources/` (2.1 GB since the old `ai_generated` downloads were archived, not in git): `opensdi_large/` is the training corpus
(12,175 real / 4,500 / 4,500, of which the balanced runs use the first 4,500 of
each in sorted order), `opensdi_large_masks/` its masks, `heldout/{flux,sd15,
sd2,sd3,sdxl}` the cross-generator test sets at 400 per class where present,
`opensdi/` the original 3,600-image slice the probe used. Rebuilt with
`dataset_builder/tools/convert_opensdi.py`, which deletes shards after
conversion. The metadata probe (`scripts/data/metadata_confound.py`) must sit at
the majority baseline on any directory before it is trained on.

## Where to read

In order: `README.md` (the account), `LIMITATIONS.md` section 9 (what the
current model cannot do), `docs/BENCHMARK_COMPARISON.md` (against the paper),
`results/README.md` (every run and which numbers are corrupt). The original
system's manual is `docs/LEGACY_PIPELINE.md`; the audit that started the
rebuild is `docs/REVIEW_2026-09-08.md`; the plan and its outcome is
`docs/SALVAGE_PLAN.md`. Documents in `docs/` dated 2026-09-08 or earlier that
quote accuracies above 80% are describing the confounded models.
