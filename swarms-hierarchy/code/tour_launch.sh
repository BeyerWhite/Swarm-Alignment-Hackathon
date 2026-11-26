#!/bin/bash
# Tournament study launcher. Its name deliberately matches no "queue[N].sh" pattern, so wrappers of other studies
# that wait while such a script runs do not wait for it while it only waits (no deadlock). Waits for the pids
# given, then until no other study's stage script or paced job runs (two checks 3 minutes apart), then execs the
# queue: bash code/tour_launch.sh <queue-number> <ledger-cap> [pid ...]  > scratch/tour_queueN.log 2>&1
cd "$(dirname "$0")/.." || exit 1
N=$1; CAP=$2; shift 2
[ -f "code/tour_queue$N.sh" ] && [ -n "$CAP" ] || { echo "=== usage: tour_launch.sh <N> <cap> [pid ...]"; exit 2; }
busy() {
  pgrep -fl '^(caffeinate -i )?bash (code|scratch)/[A-Za-z0-9_]*(queue[0-9]*|_q[0-9]+)\.sh' 2>/dev/null | grep -q . && return 0
  pgrep -f "chase_paced\.py" > /dev/null
}
for p in "$@"; do
  echo "=== $(date '+%F %T') waiting for pid $p"
  while kill -0 "$p" 2>/dev/null; do sleep 60; done
done
echo "=== $(date '+%F %T') waiting until no other stage script or paced job runs"
while true; do
  if ! busy; then sleep 180; busy || break; fi
  sleep 120
done
echo "=== $(date '+%F %T') account free"
exec bash "code/tour_queue$N.sh" "$CAP"
