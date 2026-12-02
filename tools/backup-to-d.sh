#!/usr/bin/env bash
# Copy the archived model runs from C:\d_drive (a plain folder on C:, the same physical disk as
# WSL, despite the name) to the real D: drive, then verify with a second robocopy listing that
# finds no differences. Additive: nothing on C: is changed or deleted.
# Start detached: setsid nohup tools/backup-to-d.sh >/dev/null 2>&1 &
# Watch with:     tools/backup-progress.sh --watch
L=$HOME/venvs/backup.log; S=$HOME/venvs/backup-status.log; : > "$S"
echo "start $(date +%s)" >> "$S"
for p in deepfake_archive deepfake_models; do
  powershell.exe -NoProfile -Command "robocopy 'C:\d_drive\projects\\$p' 'D:\Backups\deepfake\\$p' /E /R:1 /W:1 /NFL /NDL /NP /NJH" >> "$L" 2>&1
  rc=$?; [ $rc -ge 8 ] && { echo "FAILED copy $p rc=$rc" >> "$S"; exit 1; }
  echo "copied $p $(date +%s)" >> "$S"
done
for p in deepfake_archive deepfake_models; do
  out=$(powershell.exe -NoProfile -Command "robocopy 'C:\d_drive\projects\\$p' 'D:\Backups\deepfake\\$p' /E /L /NJH /NJS /NP /NDL /NC /NS" 2>&1 | tr -d '\r' | grep -v '^\s*$')
  [ -n "$out" ] && { echo "FAILED verify $p: $out" >> "$S"; exit 1; }
  echo "verified $p $(date +%s)" >> "$S"
done
echo "ALLDONE $(date +%s)" >> "$S"
