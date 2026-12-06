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
  with sha256 is at `/mnt/c/d_drive/projects/deepfake_models/mask_head_clip448_ft4/`
  and, on the real D: drive, in `D:\Backups\deepfake\deepfake_models\`.
- `results/mask_head_clip448_smoothaug/`: smooth-patch augmentation on real
  training images. Worse on every measurement (0.7911, held-out 0.689). Kept as
  a negative result.

**The original models** (ConvNeXt, ResNet) are what `LIMITATIONS.md` sections 1
to 8 are about. Do not quote their numbers as detection results. Only runs 17
(the frontend's comparison model) and 19 (the slow gradcam test) are kept in
`models/`. The other 24 runs, `stage2_refiner`, `sweep_w150_100_150` and the old
`data_sources/ai_generated` downloads were moved on 2026-10-26 to
`/mnt/c/d_drive/projects/deepfake_archive/` (same relative paths, checksum
verified, 6,233 files). `/mnt/c/d_drive` is a plain folder on C:, the same physical
disk as WSL, so it only guards against deleting a file by mistake. A second copy,
checked by file count, byte count and a checksum, is on the real D: drive at
`D:\Backups\deepfake\` (`tools/backup-to-d.sh`, 2026-12-02). `models/` is
gitignored, so those copies are the only ones; copy a folder back to rerun it. The `.venv/` was an empty duplicate of
`venv-linux/` and was deleted.

## Next, in order

The queue lives in [`../NEXT.md`](../NEXT.md), with the commands, what to check
before and during each step, and the rule for judging the pair experiment. It is
there and not here so that there is one copy to keep current. When a step
finishes, delete it from NEXT.md and record its result in this file.

## What is open

1. **Real photos are flagged far too often, and the cause is not known.** On 102
   photos from the author's phones (2010 to 2026, assumed real) the headline model
   called 70 real (69 percent, Wilson 59 to 77), so 32 were flagged, 27 of them as
   `ai_edited`. Under the 0.90 abstain rule 34 of 102 are answered and 6 of those
   are wrong (18 percent, 8 to 34). Held-out `real` recall of 0.93 (one generator's
   real images) did not predict this. Metadata only: the flagged photos do not
   differ in JPEG quality (median 95 for both groups) or megapixels, and they have a
   lower bits per pixel (1.65 against 2.05 for real-called). By device, the
   headline model flags 0 of 15 iPhone 5s photos, but 11 of 18 with no EXIF and 5
   of 9 from one Huawei. Device and era are confounded, and 6 photos carry a Picasa
   tag and others other software tags, so the ground truth is not clean. The
   headline model's errors are mostly low confidence (16 of 32 under 0.70), while
   the pair arms' are mostly confident (control 21 of 41 at 0.90 or above, paired
   23 of 59). Not yet done: what the flagged photos have in common beyond
   metadata, and any fix. The sample is `my_photos/real/` (102 photos, 6 per year,
   seed 42, ignored by git, never commit it); `my_photos/manifest.csv` lists the
   sources.

   Checked afterwards: dropping the 9 photos with Picasa, Photoshop or Windows
   Photo Viewer tags (13 with a broader list) moves the headline rate only from 69
   to 71 percent called real, so edited photos in the sample are not the cause.
   `predict_mask_head.py --raw` (skip the 512px q90 re-encode) lifts it to 88
   percent (90 of 102; control 61 to 83, paired 43 to 74), with no photo going the
   other way. But raw mode is a shift of the operating point and not better
   separation: on 600 unseen-generator fakes kept as shipped (200 each from the
   first `ai_generated` shard of flux, sdxl and sd3, 1248 by 832 and similar), the
   share called anything but real falls from 0.69 to 0.56 (flux), 0.845 to 0.60
   (sdxl) and 0.715 to 0.635 (sd3), and AUROC of p(real) for the 102 photos against
   those fakes goes from 0.797 to 0.778 (bootstrap 0.75 to 0.83 and 0.73 to 0.82).
   On the seen generator (sd15, 200 fakes and 200 real as shipped) both modes are
   fine (balanced 0.950 and 0.955). So the default stays the re-encode, which
   matches training. Against native COCO real photos the same fakes separate at
   AUROC 0.933, so the model separates the training source's real photos well and
   phone photos worse: the real class is too narrow. The cause of the re-encode
   effect (the 512 by 512 squash distorts aspect ratio, q90 adds blocking) is a
   hypothesis. The native fakes are one shard per generator and differ in size from
   the real photos. `tools/native_extract.py` pulls shipped bytes from a shard;
   `tools/native-progress.sh` follows the check.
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

## The pair experiment (run 2 Dec 2026, one seed per arm)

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
images, so only the pairing differs. `--val-frac 0.15`, epoch chosen on
validation, test scored once. `tools/pair-experiment.sh` trained both arms
(control 11:45 to 13:01 IST, paired 13:01 to 14:16) and `tools/pair-eval.sh` ran
the held-out generators, the calibration report and `compare_arms.py`. Runs are in
`results/mask_head_clip448_pairs_{control,paired}`; the test split is new, so
none of the earlier runs are comparable to it.

| | control | paired |
|---|---|---|
| test accuracy (4,050) | 0.8044 | 0.8146 (McNemar p = 0.061) |
| real-versus-edited errors (of 2,700) | 700 | 646 (p = 0.0071) |
| accuracy on the 280 test pairs | 0.321 | 0.371 (p = 0.14) |
| held-out mean recall (9 cells) | 0.658 | 0.732 |
| 102 own photos called real | 61 | 43 (19 against 1, p = 0.00004) |

On the rule written before the results (fewer real-versus-edited errors with
p < 0.05, held-out mean recall not more than 1.5 points lower) paired wins. It is
not adopted. The held-out gain is mostly on `ai_generated` cells (flux 0.46 to
0.63, sd3 0.55 to 0.71, sdxl 0.47 to 0.66), which the twin hypothesis does not
predict, so the mechanism is unexplained, and `real` recall on sd2 fell from 0.95
to 0.90. On the author's own photos paired is clearly worse than the control. It
is one seed per arm and the intervals above are over images, not seeds, so a
second seed would be the next step if the lead is pursued. The control is also the
honest in-distribution number for the current recipe: 0.8044 with the epoch chosen
on validation. Pair accuracy is low for both arms, so the twin problem is not
solved.

## The matched-set experiment (run 6 Dec 2026, one seed): did not work

The fix tried for the real-photo weakness was to widen the real class with phone
photos in all three classes, so the source cannot decide the label. 1,080 of the
author's photos (date-disjoint from the 102 test photos and from their event
folders, edit-tagged photos dropped) each became a real image, an SD 1.5 inpainted
edit composited into the original, and an SD 1.5 full regeneration, all squashed to
512 and saved as JPEG q90. They were added to the OpenSDI training data only
(`--extra-dir`, `--pairs off`), so the OpenSDI test split is the headline run's.
The criteria were written before any result and all three were required.

| criterion | needed | result |
|---|---|---|
| phone photos called real, default pipeline | at least 0.80 | 78 of 102 = 0.765 (Wilson 0.67 to 0.84), headline 70 (McNemar p = 0.17) |
| AUROC, 102 photos against 600 native unseen fakes | above 0.797, interval of the difference above 0 | 0.782, difference -0.016 (95 percent -0.047 to +0.018) |
| OpenSDI accuracy and held-out mean recall | at least 0.78 and 0.70 | 0.779 and 0.6925 (headline 0.8040 and 0.723) |

All three failed, so the fix did not work. The photo gain is within noise, the
separation did not improve (which is the check against a shift of the operating
point), and OpenSDI got a little worse. On the matched test triples the new model
reads 0.745 real, 0.549 edited and 0.961 generated against 0.657, 0.373 and 0.176
for the headline, but the large gain is on full regenerations from the same
generator that made the training fakes, so it shows the model learned that
generator on phone photos and says nothing about newer ones. One seed, one old
generator with fixed prompts, one household's devices. It shows that this recipe
did not fix the weakness, not that no data recipe would. Run folder:
`results/mask_head_clip448_phone_matched` (the training run was killed twice from
outside by WSL restarts before it completed; `train_mask_head.py --resume` now
saves state each epoch).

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
- Uploading checkpoints to Hugging Face (account creation failed; the copy on
  `D:\Backups\deepfake\` is the mirror).

## How to run things

```bash
# UI (verdict, cannot-tell, predicted mask, token Grad-CAM)
venv-linux/bin/python -m streamlit run frontend/app.py

# your own photos
venv-linux/bin/python scripts/inference/predict_mask_head.py my_photos/

# tests: 84 in the files, 82 run by default; RUN_SLOW=1 adds the two that load the model on CPU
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
- **No pip installs into `venv-linux/`.** `statsmodels` is not there; use
  `scripts/evaluation/compare_arms.py` for the exact McNemar between two runs.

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
