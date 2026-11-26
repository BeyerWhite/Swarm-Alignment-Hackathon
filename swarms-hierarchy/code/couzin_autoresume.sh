#!/bin/bash
# Generic auto-resume (owner OK for the Claude follow-ups): reruns `bash <runner>` after every stop-on-quota exit
# (75), waiting $WAIT s, at most $TRIES attempts; stops on success or any other failure.
# Usage: nohup caffeinate -i bash code/couzin_autoresume.sh <tag> <runner.sh> > scratch/couzin_<tag>_autoresume.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
TAG=${1:?tag}; RUN=${2:?runner}; WAIT=${WAIT:-1800}; TRIES=${TRIES:-80}; LOG=scratch/couzin_${TAG}_run.log
for i in $(seq 1 "$TRIES"); do
  cat "$LOG" >> "scratch/couzin_${TAG}_run_all.log" 2>/dev/null
  echo "=== $(date '+%F %T') attempt $i"
  bash "$RUN" > "$LOG" 2>&1; rc=$?
  if [ "$rc" = 0 ]; then echo "=== $(date '+%F %T') complete"; exit 0; fi
  if [ "$rc" != 75 ]; then echo "=== $(date '+%F %T') runner failed rc=$rc; not resuming (see $LOG)"; exit "$rc"; fi
  echo "=== $(date '+%F %T') usage limit or empty CLI reply; next attempt in $WAIT s"; sleep "$WAIT"
done
echo "=== $(date '+%F %T') gave up after $TRIES attempts"; exit 4
