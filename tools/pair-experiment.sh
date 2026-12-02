#!/usr/bin/env bash
# The pair experiment: the control arm, then the paired arm, one after the other.
# Both arms share the pool (935 edit/original pairs) and the identical test split;
# only the training-side pairing differs (see train_mask_head.py --pairs).
# GPU jobs must be started detached or the harness kills them at zero progress:
#   setsid nohup tools/pair-experiment.sh >/dev/null 2>&1 &
# Watch with: tools/pair-progress.sh --watch
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
: > logs/pairs_status.log
for arm in control paired; do
  echo "start $arm $(date +%s)" >> logs/pairs_status.log
  nice -n 10 venv-linux/bin/python -u scripts/training/train_mask_head.py \
    --encoder clip:ViT_B_16 --size 448 --data_dir data_sources/opensdi_large \
    --mask_dir data_sources/opensdi_large_masks --max-per-class 4500 \
    --epochs 10 --batch 8 --class-weights 1.5 1.0 1.0 \
    --pairs "$arm" --val-frac 0.15 --workers 2 \
    --out "results/mask_head_clip448_pairs_$arm" > "logs/pairs_$arm.log" 2>&1 \
    || { echo "FAILED $arm" >> logs/pairs_status.log; exit 1; }
  echo "done $arm $(date +%s)" >> logs/pairs_status.log
done
echo ALLDONE >> logs/pairs_status.log
