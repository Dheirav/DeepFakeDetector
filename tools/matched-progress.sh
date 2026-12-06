#!/usr/bin/env bash
# Progress for tools/matched-chain.sh: which stage, and while it trains the batch counter with
# an ETA from the measured rate (via train-progress.sh). Before that, the triples counter.
# Usage: tools/matched-progress.sh [--watch]
cd "$(dirname "$0")/.." || exit 1
S=logs/matched_status.log
show() {
  date '+%H:%M:%S IST'
  echo "--- matched training set"; tools/gen-progress.sh | sed -n 2,3p
  [ -s "$S" ] || { echo "chain not started"; return; }
  echo "--- stages: $(cut -d' ' -f1 $S | tr '\n' ' ')"
  if grep -q test-triples-built "$S" && ! grep -q trained "$S"; then echo "--- training"; START=$(awk '$1=="test-triples-built"{print $2}' "$S") tools/train-progress.sh logs/matched_train.log | head -8
  elif grep -q train-set-built "$S" && ! grep -q test-triples-built "$S"; then echo "--- test triples: $(ls data_sources/phone_matched_test/real 2>/dev/null | wc -l)/102"; fi
  grep -q FAILED "$S" && echo "A STAGE FAILED, see logs/matched_*.log"
  grep -q ALLDONE "$S" && echo ALLDONE
}
if [ "${1:-}" = "--watch" ]; then while true; do clear; show; grep -qE 'ALLDONE|FAILED' logs/matched_status.log 2>/dev/null && break; sleep 20; done; else show; fi
