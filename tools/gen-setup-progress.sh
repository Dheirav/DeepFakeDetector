#!/usr/bin/env bash
# Progress for tools/gen-setup.sh: 5 steps, plus the venv's size and the model
# download's bytes against its known 2.1 GB. No ETA for the pip steps, because
# their size is not known up front; the model download shows a measured rate.
# Usage: tools/gen-setup-progress.sh [--watch]
S=$HOME/venvs/gen-status.log; V=$HOME/venvs/gen
show() {
  date '+%H:%M:%S IST'; [ -s "$S" ] || { echo "not started"; return; }
  steps=$(grep -cE '^(venv|torch|libs|model)-done' "$S"); t0=$(awk '$1=="start"{print $2}' "$S")
  printf "steps %d/5 done  elapsed %dm%02ds   last: %s\n" "$steps" $(( ($(date +%s)-t0)/60 )) $(( ($(date +%s)-t0)%60 )) "$(tail -1 "$S" | cut -d' ' -f1)"
  [ -d "$V" ] && printf "venv size %s\n" "$(du -sh "$V" 2>/dev/null | cut -f1)"
  m=$(du -sb "$HOME/.cache/huggingface/hub/models--stable-diffusion-v1-5--stable-diffusion-inpainting" 2>/dev/null | cut -f1)
  if [ -n "$m" ] && grep -q libs-done "$S"; then
    t1=$(awk '$1=="libs-done"{print $2}' "$S"); el=$(( $(date +%s)-t1 )); [ $el -lt 1 ] && el=1
    printf "model %d of ~2100 MB" $((m/1000000))
    [ "$m" -gt 0 ] && ! grep -q model-done "$S" && printf "  ETA %dm (measured rate)" $(( (2100000000-m)*el/m/60 ))
    echo
  fi
  grep -q FAILED "$S" && { echo "FAILED, see $HOME/venvs/gen-setup.log"; tail -5 "$HOME/venvs/gen-setup.log"; }
  grep -q ALLDONE "$S" && grep smoke "$HOME/venvs/gen-setup.log"
}
if [ "${1:-}" = "--watch" ]; then while true; do clear; show; grep -qE 'ALLDONE|FAILED' "$S" 2>/dev/null && break; sleep 10; done; else show; fi
