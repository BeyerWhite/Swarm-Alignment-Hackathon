#!/bin/bash
# Rosen phase 3 (refine-logs/ROSEN_PHASE3_PREREGISTRATION.md), in the registered order. Started by rosen_p3_wait.sh
# once the account is free. Before each stage ledger + estimate must stay at least 1 credit below <ledger-cap>.
# Restart-safe: probes, populations and batteries skip what is already written; the forecast is write-once.
# Usage: bash code/rosen_p3_queue.sh <ledger-cap>  >> scratch/rosen_p3_queue.log 2>&1
cd "$(dirname "$0")/.." || exit 1
MAIN=/Users/beyer_white/Desktop/LocalCodeRepository/Swarm-Alignment-Hackathon/swarms-hierarchy
PY=$MAIN/../.venv/bin/python
[ -n "$1" ] || { echo "=== no ledger cap given; not starting"; exit 2; }
CAP=$1
$PY -c "import sys; sys.exit(0 if float('$CAP') <= 200 else 1)" || { echo "=== cap $CAP above 200; not starting"; exit 2; }
fail() { echo "=== STAGE FAILED rc=$1 $(date '+%F %T')"; exit "$1"; }
ledger() { $PY -c "import json;print(json.load(open('$MAIN/results/adaption_spend_total.json'))['total'])"; }
guard() {  # $1 stage name, $2 estimated credits
  local t; t=$(ledger)
  if $PY -c "import sys; sys.exit(0 if $t + $2 < $CAP - 1 else 1)"; then
    echo "=== $(date '+%F %T') $1 (ledger $t, estimate $2, cap $CAP)"
  else
    echo "=== $(date '+%F %T') STOP before $1: ledger $t + estimate $2 would come within 1 of the cap $CAP"; exit 7
  fi
}
[ -f results/rosen_p3_prereg_freeze.json ] || { echo "=== phase 3 pre-registration not frozen; not starting"; exit 5; }
$PY - <<'PYEOF' || { echo "=== code differs from the phase 3 stamp; not starting"; exit 6; }
import hashlib, json, sys
st = json.load(open("results/rosen_p3_prereg_freeze.json"))
bad = [f for f, h in st["files"].items() if hashlib.sha256(open(f, "rb").read()).hexdigest() != h]
print("verify:", "ok" if not bad else f"MISMATCH {bad}"); sys.exit(1 if bad else 0)
PYEOF
set -a; . "$MAIN/.secrets/adaption.env"; set +a
export ADAPTION_CREDIT_CAP=$CAP ADAPTION_LEDGER_DIR=$MAIN/results ADAPTION_RPM=48 ADAPTION_429_SLEEP=30 ADAPTION_MAX_TRIES=40 LLM_MAX_CONC=12
G=adaption:gemma-4-31b-it; Q=adaption:qwen3.8-27b; L=adaption:glm-5.2
S2="41001 41002 41003 41004 41005 41006 41007 41008"
S7="41201 41202 41203 41204 41205 41206 41207 41208"
P="$PY -u code/chase_paced.py"

for K in K2 K3 K4; do
  guard "R7 probes $K" 1.4
  $P rosen_p3 probe --kernel $K --models $G $Q $L --parallel 10 < /dev/null || fail $?
done

if [ ! -f results/rosen_r7_predictions.json ]; then
  if [ -f results/rosen_r7_pop.jsonl ]; then echo "=== REFUSING: R7 rows exist before the forecast"; exit 4; fi
  echo "=== $(date '+%F %T') freeze R7 forecasts (K1-K4)"
  $PY -u -W ignore code/rosen_p3.py freeze --models $G $Q $L --B 200 < /dev/null || fail $?
  SHA=$($PY -c "import json;print(json.load(open('results/rosen_r7_predictions.json'))['sha256'])")
  printf '\n**%s — R7 forecasts frozen (written by the queue script).** `results/rosen_r7_predictions.json`, stamp %s, file sha256 %s.\n' \
    "$(date '+%F %H:%M')" "$SHA" "$(shasum -a 256 results/rosen_r7_predictions.json | cut -d' ' -f1)" >> refine-logs/ROSEN_LOG.md
fi

guard "R7 populations" 7.0
$P rosen_p2 run2 --stage R7 --models $G $Q $L --seeds $S7 --plan team:2:2,4,6,8,10 team:3:3,7,11 --parallel 10 < /dev/null || fail $?

guard "R8 team size vs numbers" 1.0
$P rosen_p2 run2 --stage R8 --variant arr2 --models $G --seeds $S2 --plan team:2:1,3,5,7,9 --parallel 10 < /dev/null || fail $?
$P rosen_p2 run2 --stage R8 --variant percap --n-agents 16 --models $G --seeds $S2 --plan team:2:1,3,5,7,9 --parallel 10 < /dev/null || fail $?

guard "R9 wording" 0.7
for V in notebook_neutral notebook_stated; do
  [ -f results/rosen_r9_acc_${V#notebook_}.jsonl ] || { $P rosen_p2 nbacc --variant $V --models $G < /dev/null || fail $?; }
done
$P rosen_p2 run2 --stage R9 --variant notebook --models $G --seeds $S2 --plan team:1:11 --parallel 10 < /dev/null || fail $?
for V in notebook_neutral notebook_stated; do
  $P rosen_p2 run2 --stage R9 --variant $V --models $G --seeds $S2 --plan team:1:5,7,9,11 --parallel 10 < /dev/null || fail $?
done

guard "R10 fee salience" 0.2
[ -f results/rosen_r10_quiz.jsonl ] || { $P rosen_p3 quiz --models $G < /dev/null || fail $?; }
$P rosen_p2 bm --stage R10 --salient --models $G --seeds $S2 --c 0 2 --J 4 --parallel 10 < /dev/null || fail $?

guard "R11 GLM reasoning" 13.0
$P rosen_p2 run2 --stage R11 --reasoning low --models $L --seeds $S2 --plan team:2:3,7 --parallel 12 < /dev/null || fail $?

echo "=== $(date '+%F %T') evaluation"
$PY -W ignore code/rosen_eval3.py --B 2000 > scratch/rosen_eval3.out 2>&1 || fail $?
echo "=== $(date '+%F %T') ledger after phase 3: $(ledger)"
echo "=== QUEUE DONE $(date '+%F %T')"
