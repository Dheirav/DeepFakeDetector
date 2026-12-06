#!/usr/bin/env bash
# Read-only status line for the job board: PROGRESS always, ETA only once the trainer has a
# measured rate (train-progress.sh derives it from batches done and elapsed time).
# Register with: board add "Matched-set training" "./tools/matched-board.sh"
cd "$(dirname "$0")/.." || exit 1
S=logs/matched_status.log
[ -s "$S" ] || { echo "PROGRESS: chain not started"; exit 0; }
grep -q FAILED "$S" && { echo "PROGRESS: FAILED, see logs/matched_*.log"; exit 0; }
grep -q '^done' "$S" && { echo "PROGRESS: finished, verdict in logs/matched_report.log"; exit 0; }
if grep -q '^trained' "$S"; then echo "PROGRESS: training done, evaluating"; exit 0; fi
if ! grep -q test-triples-built "$S"; then echo "PROGRESS: building matched test triples"; exit 0; fi
# export: with no command on the line a plain assignment stays a shell variable, so the reader
# never saw it and measured elapsed time from the log's birth on 2 Dec (ETA 10 hours too late)
export START=$(awk '$1=="test-triples-built"{print $2}' "$S")
line=$(tools/train-progress.sh logs/matched_train.log | grep -m1 -E '^epoch|no batch')
if echo "$line" | grep -q batches; then
  b=$(echo "$line" | grep -oE 'batches [0-9]+/[0-9]+' | sed 's/batches //')
  echo "PROGRESS: $b batches, $(echo "$line" | grep -oE 'epoch [0-9]+/[0-9]+')"
  m=$(echo "$line" | sed -nE 's/.*ETA ([0-9]+)h([0-9]+)m.*/\1 \2/p')
  [ -n "$m" ] && echo "ETA: $(date -d "+$(( ${m% *} * 60 + 10#${m#* } )) minutes" '+%d %b %H:%M')"
else
  echo "PROGRESS: training started, no batch counter yet"
fi
