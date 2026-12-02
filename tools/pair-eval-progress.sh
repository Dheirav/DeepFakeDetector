#!/usr/bin/env bash
# Progress for tools/pair-eval.sh: held-out rows done per arm, rate from the log.
# Usage: tools/pair-eval-progress.sh [--watch]
cd "$(dirname "$0")/.." || exit 1
S=logs/pairs_eval_status.log
total=$(ls -d data_sources/heldout/*/*/ 2>/dev/null | grep -vc _masks)
show() {
  date '+%H:%M:%S IST'
  [ -f "$S" ] || { echo "not started"; return; }
  for arm in control paired; do
    log=logs/pairs_heldout_$arm.log
    echo "--- $arm"
    if [ ! -f "$log" ]; then echo "not started"; continue; fi
    rows=$(grep -cE '^\s+\S+\s+(real|ai_generated|ai_edited)\s+[0-9]+' "$log")
    st=$(awk -v a=$arm '$1=="start"&&$2==a{print $3}' $S); en=$(awk -v a=$arm '$1=="done"&&$2==a{print $3}' $S)
    now=${en:-$(date +%s)}; el=$((now - st))
    printf "rows %d/%d  elapsed %dm%02ds" "$rows" "$total" $((el/60)) $((el%60))
    if [ -n "$en" ]; then printf "  DONE"
    elif [ "$rows" -gt 0 ]; then printf "  ETA %dm (measured rate)" $(( (total-rows)*el/rows/60 ))
    else printf "  no rows yet, no rate to derive an ETA from"; fi
    echo
  done
  grep -q FAILED $S && echo "FAILED, see logs/pairs_heldout_*.log"
  grep -q ALLDONE $S && { echo "ALLDONE"; cat logs/pairs_compare.log; }
}
if [ "${1:-}" = "--watch" ]; then
  while true; do clear; show; grep -qE 'ALLDONE|FAILED' $S 2>/dev/null && break; sleep 15; done
else show; fi
