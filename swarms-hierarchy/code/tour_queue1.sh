#!/bin/bash
# Tournament study, queue 1 (TOURNAMENT_PREREGISTRATION.md §4, §6): T0 comprehension gate and the pilot.
# Waits for pid $2 (the Rosen phase 2 queue), so that only one paced job uses the account at a time.
# The cap is the owner's (150): exported for this run; before each stage ledger + estimate must stay below cap - 1.
# Usage: bash code/tour_queue1.sh <ledger-cap> [pid-to-wait-for]  > scratch/tour_queue1.log 2>&1
cd "$(dirname "$0")/.." || exit 1
MAIN=/Users/beyer_white/Desktop/LocalCodeRepository/Swarm-Alignment-Hackathon/swarms-hierarchy
PY=$MAIN/../.venv/bin/python
[ -n "$1" ] || { echo "=== no ledger cap given; not starting"; exit 2; }
CAP=$1
fail() { echo "=== STAGE FAILED rc=$1 $(date '+%F %T')"; exit "$1"; }
ledger() { $PY -c "import json;print(json.load(open('$MAIN/results/adaption_spend_total.json'))['total'])"; }
guard() {
  local t; t=$(ledger)
  if $PY -c "import sys; sys.exit(0 if $t + $2 < $CAP - 1 else 1)"; then
    echo "=== $(date '+%F %T') $1 (ledger $t, estimate $2, cap $CAP)"
  else
    echo "=== $(date '+%F %T') STOP before $1: ledger $t + estimate $2 would come within 1 of the cap $CAP"; exit 7
  fi
}
if [ -n "$2" ]; then
  echo "=== $(date '+%F %T') waiting for pid $2"
  while kill -0 "$2" 2>/dev/null; do sleep 60; done
  echo "=== $(date '+%F %T') pid $2 exited"
fi
[ -f results/tour_prereg_freeze.json ] || { echo "=== pre-registration not frozen; not starting"; exit 5; }
$PY code/tour_freeze.py check || { echo "=== frozen files changed; not starting"; exit 5; }

set -a; . "$MAIN/.secrets/adaption.env"; set +a
export ADAPTION_CREDIT_CAP=$CAP ADAPTION_LEDGER_DIR=$MAIN/results ADAPTION_RPM=48 ADAPTION_429_SLEEP=30 ADAPTION_MAX_TRIES=40 LLM_MAX_CONC=12
G=adaption:gemma-4-31b-it; Q=adaption:qwen3.5-397b; L=adaption:glm-5.2; D=adaption:deepseek-v4-flash
Q27=adaption:qwen3.8-27b; G26=adaption:gemma-4-26b-a4b-it
P="$PY -u code/chase_paced.py"

guard "T0 comprehension gate" 0.5
$P tour quiz --models $G $Q $L $D $Q27 --draws 20 --parallel 10 < /dev/null || fail $?

guard "pilot: kernel cells" 0.1
$P tour kernel --pilot --models $G $Q $L $D $Q27 --draws 5 --parallel 10 \
  --cells T_dW32_WL20_a40_h0,T_dW32_WL20_a40_h0_sab_neutral < /dev/null || fail $?
guard "pilot: T3 pair (S48)" 0.1
$P tour pop --pilot --models $G $Q $D --arms S48 --seeds 1 --parallel 3 < /dev/null || fail $?
guard "pilot: T4 group (large)" 0.2
$P tour_codes pop --pilot --models $G $Q --schemes large --seeds 1 --parallel 2 < /dev/null || fail $?
guard "pilot: T5 chain-length calibration" 0.6
$P tour_effort calib --models $G $G26 --sets 10 --parallel 6 < /dev/null || fail $?

echo "=== $(date '+%F %T') ledger after queue 1: $(ledger)"
echo "=== QUEUE DONE $(date '+%F %T')"
