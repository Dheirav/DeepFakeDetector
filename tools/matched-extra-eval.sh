#!/usr/bin/env bash
# After matched-chain.sh: the runs that need both models on the same inputs, and the verdict.
# Headline model on the matched test triples; the new model on the 600 native unseen fakes;
# then scripts/evaluation/matched_report.py. Start detached after the chain:
#   setsid nohup tools/matched-extra-eval.sh >/dev/null 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY=venv-linux/bin/python; R=results/mask_head_clip448_phone_matched; H=results/mask_head_clip448_balanced
export PYTHONUNBUFFERED=1
until grep -qE 'ALLDONE|FAILED' logs/matched_status.log 2>/dev/null; do sleep 30; done
grep -q FAILED logs/matched_status.log && exit 1
T=data_sources/phone_matched_test
for c in real ai_edited ai_generated; do
  $PY scripts/inference/predict_mask_head.py $T/$c --no-overlay --no-quality-gate --checkpoint $H/best_model.pth \
    --out $T/hl_enc_$c > $T/hl_enc_$c.log 2>&1
done
for g in flux sdxl sd3; do
  $PY scripts/inference/predict_mask_head.py data_sources/native_check_$g/ai_generated --no-overlay --no-quality-gate \
    --checkpoint $R/best_model.pth --out data_sources/native_check_$g/pm_enc > data_sources/native_check_$g/pm_enc_ai_generated.log 2>&1
done
$PY scripts/evaluation/matched_report.py > logs/matched_report.log 2>&1
echo done >> logs/matched_status.log
