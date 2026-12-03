#!/bin/bash
# Starts rosen_p3_queue.sh once the account is free: waits for the given PIDs (queues already on the account), then
# until no other study's queue script (pattern queue[0-9]*.sh, or hier_q[0-9].sh) has run for two checks two
# minutes apart. This script's own name deliberately does not match that pattern, so other studies' wrappers do not
# wait for it while it waits; once the queue runs (exec), they see it.
# Usage: bash code/rosen_p3_wait.sh <ledger-cap> <pid>...  >> scratch/rosen_p3_queue.log 2>&1
cd "$(dirname "$0")/.." || exit 1
CAP=$1; shift
busy() { pgrep -f 'queue[0-9]*\.sh' >/dev/null || pgrep -f 'hier_q[0-9]\.sh' >/dev/null; }
echo "=== $(date '+%F %T') waiting for PIDs $* and then for a free account"
for p in "$@"; do while kill -0 "$p" 2>/dev/null; do sleep 60; done; echo "=== $(date '+%F %T') pid $p exited"; done
while true; do
  if ! busy; then sleep 120; busy || break; fi
  sleep 120
done
echo "=== $(date '+%F %T') account free; starting phase 3"
exec bash code/rosen_p3_queue.sh "$CAP"
