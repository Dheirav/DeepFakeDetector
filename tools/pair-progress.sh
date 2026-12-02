#!/usr/bin/env bash
# Progress for tools/pair-experiment.sh: one block per arm, each from train-progress.sh,
# which derives its ETA from the measured batch rate. The second arm has no ETA
# until it has run; there is deliberately no up-front estimate for it.
# Usage: tools/pair-progress.sh [--watch]
cd "$(dirname "$0")/.." || exit 1
show() {
  echo "$(TZ=Asia/Kolkata date +%H:%M:%S) IST"
  for arm in control paired; do
    state="not finished"; grep -q "^done $arm" logs/pairs_status.log 2>/dev/null && state="finished"
    echo "--- $arm ($state)"
    if [ -f "logs/pairs_$arm.log" ]; then tools/train-progress.sh "logs/pairs_$arm.log" | head -8; else echo "not started"; fi
  done
  grep FAILED logs/pairs_status.log 2>/dev/null || true
}
if [ "${1:-}" = "--watch" ]; then
  while true; do clear; show; grep -qE "ALLDONE|FAILED" logs/pairs_status.log 2>/dev/null && break; sleep 30; done
else show; fi
