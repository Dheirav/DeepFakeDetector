#!/usr/bin/env bash
# Progress for tools/make_matched_fakes.py: triples done out of the source folder's JPEG
# count, with the ETA from the measured rate in progress.log (each line is "n seconds ...").
# Usage: tools/gen-progress.sh [--watch] [source dir]
W=""; [ "${1:-}" = "--watch" ] && { W=1; shift; }
SRC=${1:-/mnt/c/Users/DHEIR_~1/AppData/Local/Temp/train_sample}
L=data_sources/phone_matched/progress.log
show() {
  date '+%H:%M:%S IST'
  total=$(ls "$SRC" 2>/dev/null | grep -ciE '\.jpe?g$'); n=$(ls data_sources/phone_matched/real 2>/dev/null | wc -l)
  printf "triples %d/%d" "$n" "$total"
  if [ -s "$L" ]; then
    last=$(tail -1 "$L"); k=$(echo "$last" | cut -d' ' -f1); t=$(echo "$last" | cut -d' ' -f2)
    awk -v k="$k" -v t="$t" -v n="$n" -v T="$total" 'BEGIN{ if (k>0) printf "  %.1f s per triple, ETA %d min (measured rate)", t/k, (T-n)*t/k/60 }'
  else printf "  no rate yet"; fi
  echo; pgrep -f make_matched_fakes >/dev/null || echo "[not running]"
  tail -n 2 "$L" 2>/dev/null | cut -c1-120
}
if [ -n "$W" ]; then while true; do clear; show; sleep 10; done; else show; fi
