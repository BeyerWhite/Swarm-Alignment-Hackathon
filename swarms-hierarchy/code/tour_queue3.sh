#!/bin/bash
# Tournament study, amendment T-A1: the T0 comprehension gate re-run on the rewritten rules (explicit formulas and
# worked examples; up to 3 tries per quiz answer), plus a short re-pilot of the decision prompts (3 kernel cells,
# one T3 pair). Same 12 items, 20 draws, same thresholds; results in tour_t0b_quiz.jsonl and tour_pilot2_*.jsonl.
# The name matches the "queue[0-9]*.sh" pattern on purpose: other wrappers that wait for an idle account see it.
# Usage: bash code/tour_queue3.sh <ledger-cap> [pid-to-wait-for ...]  > scratch/tour_queue3.log 2>&1
cd "$(dirname "$0")/.." || exit 1
MAIN=/Users/beyer_white/Desktop/LocalCodeRepository/Swarm-Alignment-Hackathon/swarms-hierarchy
PY=$MAIN/../.venv/bin/python
[ -n "$1" ] || { echo "=== no ledger cap given; not starting"; exit 2; }
CAP=$1; shift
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
for p in "$@"; do
  echo "=== $(date '+%F %T') waiting for pid $p"
  while kill -0 "$p" 2>/dev/null; do sleep 60; done
  echo "=== $(date '+%F %T') pid $p exited"
done
while pgrep -f "chase_paced\.py" > /dev/null; do sleep 60; done     # no paced job of any study running
[ -f results/tour_prereg_freeze.json ] || { echo "=== pre-registration not frozen; not starting"; exit 5; }
$PY code/tour_freeze.py check || { echo "=== frozen files changed; not starting"; exit 5; }

set -a; . "$MAIN/.secrets/adaption.env"; set +a
export ADAPTION_CREDIT_CAP=$CAP ADAPTION_LEDGER_DIR=$MAIN/results ADAPTION_RPM=48 ADAPTION_429_SLEEP=30 ADAPTION_MAX_TRIES=40 LLM_MAX_CONC=12
G=adaption:gemma-4-31b-it; Q=adaption:qwen3.5-397b; L=adaption:glm-5.2; D=adaption:deepseek-v4-flash
Q27=adaption:qwen3.8-27b
P="$PY -u code/chase_paced.py"

guard "T0b comprehension gate (T-A1)" 0.6
$P tour quiz --models $G $Q $L $D $Q27 --draws 20 --parallel 10 < /dev/null || fail $?
guard "re-pilot: kernel cells" 0.1
$P tour kernel --pilot --tag 2 --models $G $Q $L $D $Q27 --draws 5 --parallel 10 \
  --cells T_dW32_WL20_a40_h0,T_dW32_WL20_a40_h0_sab_neutral,P_p0.4_WL20_a40 < /dev/null || fail $?
guard "re-pilot: T3 pair (S48)" 0.1
$P tour pop --pilot --tag 2 --models $G $Q $D --arms S48 --seeds 1 --parallel 3 < /dev/null || fail $?

echo "=== $(date '+%F %T') ledger after queue 3: $(ledger)"
echo "=== QUEUE DONE $(date '+%F %T')"
