#!/usr/bin/env bash
# Progress for the native-format check: per generator, extract then two predict runs
# (9 steps for flux, sdxl, sd3). Reads data_sources/native_check/status2.log.
# Usage: tools/native-progress.sh [--watch]
cd "$(dirname "$0")/.." || exit 1
S=data_sources/native_check/status2.log; total=9
show() {
  date '+%H:%M:%S IST'
  [ -f "$S" ] || { echo "not started"; return; }
  done_=$(grep -cE '^(extracted|done) ' "$S"); st=$(stat -c %W "$S"); [ "$st" = 0 ] && st=$(stat -c %Y "$S")
  el=$(( $(date +%s) - st ))
  printf "steps %d/%d  elapsed %dm%02ds" "$done_" "$total" $((el/60)) $((el%60))
  [ "$done_" -gt 0 ] && printf "  ETA %dm (measured rate)" $(( (total-done_)*el/done_/60 )) || printf "  no step done yet, no rate"
  echo; tail -n 4 "$S"
  grep -q FAILED "$S" && echo "A STEP FAILED, see data_sources/native_check/extract_*.log"
}
if [ "${1:-}" = "--watch" ]; then
  while true; do clear; show; grep -qE 'ALLDONE' "$S" 2>/dev/null && break; sleep 10; done
else show; fi
