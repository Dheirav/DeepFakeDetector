#!/usr/bin/env bash
# Evaluate both pair-experiment arms, then compare them.
# Per arm: abstain sweep on the validation split (CPU), then the held-out
# generators (GPU, the slow part). Then the calibration report for both (it reads
# the held-out probabilities) and the McNemar comparison with the decision rule.
# GPU job, so start it detached or the harness kills it at zero progress:
#   setsid nohup tools/pair-eval.sh >/dev/null 2>&1 &
# Watch with: tools/pair-eval-progress.sh --watch
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
export PYTHONUNBUFFERED=1
PY=venv-linux/bin/python
R=results/mask_head_clip448_pairs
: > logs/pairs_eval_status.log
for arm in control paired; do
  echo "start $arm $(date +%s)" >> logs/pairs_eval_status.log
  $PY scripts/evaluation/abstain_sweep.py --run ${R}_$arm --split val \
    > logs/pairs_abstain_$arm.log 2>&1
  nice -n 10 $PY scripts/evaluation/mask_head_generalisation.py \
    --checkpoint ${R}_$arm/best_model.pth > logs/pairs_heldout_$arm.log 2>&1 \
    || { echo "FAILED $arm" >> logs/pairs_eval_status.log; exit 1; }
  echo "done $arm $(date +%s)" >> logs/pairs_eval_status.log
done
for arm in control paired; do
  $PY scripts/evaluation/calibration_report.py --run ${R}_$arm > logs/pairs_calib_$arm.log 2>&1
done
$PY scripts/evaluation/compare_arms.py --a ${R}_control --b ${R}_paired > logs/pairs_compare.log 2>&1
echo ALLDONE >> logs/pairs_eval_status.log
