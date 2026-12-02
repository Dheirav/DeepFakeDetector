#!/usr/bin/env bash
# Progress for tools/backup-to-d.sh: bytes on D: against the source's 9.5 GB, rate from elapsed time.
# Usage: tools/backup-progress.sh [--watch]
S=$HOME/venvs/backup-status.log
show() {
  date '+%H:%M:%S IST'; [ -s "$S" ] || { echo "not started"; return; }
  t0=$(awk '$1=="start"{print $2}' "$S")
  src=$(du -sb /mnt/c/d_drive/projects/deepfake_archive /mnt/c/d_drive/projects/deepfake_models 2>/dev/null | awk '{s+=$1} END{print s}')
  dst=$(powershell.exe -NoProfile -Command "(Get-ChildItem 'D:\Backups\deepfake' -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum" 2>/dev/null | tr -d '\r')
  el=$(( $(date +%s) - t0 )); [ "$el" -lt 1 ] && el=1; dst=${dst:-0}
  awk -v d="$dst" -v s="$src" -v e="$el" 'BEGIN{printf "copied %.2f of %.2f GB  elapsed %dm%02ds", d/1e9, s/1e9, e/60, e%60; if (d>0) printf "  ETA %d min (measured rate)", (s-d)/(d/e)/60; printf "\n"}'
  echo "stages: $(cut -d' ' -f1-2 "$S" | tr '\n' ';')"
  grep -q FAILED "$S" && grep FAILED "$S"
}
if [ "${1:-}" = "--watch" ]; then while true; do clear; show; grep -qE 'ALLDONE|FAILED' "$S" 2>/dev/null && break; sleep 10; done; else show; fi
