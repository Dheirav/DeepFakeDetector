#!/usr/bin/env bash
# After the matched training set is built: make matched test triples from the 102 held-out
# photos, train with the matched set added, then evaluate. One GPU job after another, since
# the generator, the trainer and the evaluation cannot share 8 GB with NashForge.
# Start detached:  setsid nohup tools/matched-chain.sh >/dev/null 2>&1 &
# Watch with:      tools/matched-progress.sh --watch
cd "$(dirname "$0")/.." || exit 1
S=logs/matched_status.log; R=results/mask_head_clip448_phone_matched; PY=venv-linux/bin/python
export PYTHONUNBUFFERED=1
: > $S
st() { echo "$1 $(date +%s)" >> $S; }
while pgrep -f "[m]ake_matched_fakes.py --src /mnt" >/dev/null; do sleep 20; done
st train-set-built
if [ "$(ls data_sources/phone_matched_test/real 2>/dev/null | wc -l)" -lt 102 ]; then   # skipped on a restart
  $HOME/venvs/gen/bin/python tools/make_matched_fakes.py --src my_photos/real --out data_sources/phone_matched_test \
    > logs/make_matched_test.log 2>&1 || { st FAILED-test-triples; exit 1; }
fi
st test-triples-built
nice -n 10 $PY -u scripts/training/train_mask_head.py \
  --encoder clip:ViT_B_16 --size 448 --data_dir data_sources/opensdi_large \
  --mask_dir data_sources/opensdi_large_masks --max-per-class 4500 --epochs 10 --batch 8 \
  --class-weights 1.5 1.0 1.0 --pairs off --val-frac 0.15 --workers ${WORKERS:-2} \
  --extra-dir data_sources/phone_matched --out $R > logs/matched_train.log 2>&1 \
  || { st FAILED-train; exit 1; }
st trained
nice -n 10 $PY scripts/evaluation/mask_head_generalisation.py --checkpoint $R/best_model.pth > logs/matched_heldout.log 2>&1
$PY scripts/evaluation/calibration_report.py --run $R > logs/matched_calib.log 2>&1
for mode in "" "--raw"; do
  tag=${mode#--}; tag=${tag:-enc}
  $PY scripts/inference/predict_mask_head.py my_photos/real $mode --no-overlay --no-quality-gate \
    --checkpoint $R/best_model.pth --out my_photos/pm_$tag > my_photos/pm_${tag}_real.log 2>&1
  for c in real ai_edited ai_generated; do
    $PY scripts/inference/predict_mask_head.py data_sources/phone_matched_test/$c $mode --no-overlay --no-quality-gate \
      --checkpoint $R/best_model.pth --out data_sources/phone_matched_test/pm_${tag}_$c > data_sources/phone_matched_test/pm_${tag}_$c.log 2>&1
  done
done
st ALLDONE
