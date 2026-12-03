#!/bin/bash
# Tournament study, amendment T-A2: mini-check of the new reply instruction, then queue 2.
# 3 cells (T dW32, T dW32 sabotage neutral, P) x 10 draws for Gemma-4-31B, Qwen3.5-397B and GLM-5.2
# (results/tour_pilot3_t1_kernel.jsonl). Registered rule: queue 2 starts only if every model x cell has at most
# 1 invalid draw in 10; otherwise this queue stops and the owner decides.
# Start it through code/tour_launch.sh (which waits for the account); usage: bash code/tour_queue4.sh <ledger-cap>
cd "$(dirname "$0")/.." || exit 1
MAIN=/Users/beyer_white/Desktop/LocalCodeRepository/Swarm-Alignment-Hackathon/swarms-hierarchy
PY=$MAIN/../.venv/bin/python
[ -n "$1" ] || { echo "=== no ledger cap given; not starting"; exit 2; }
CAP=$1
$PY -c "import sys; sys.exit(0 if float('$CAP') <= 500 else 1)" || { echo "=== cap $CAP above 500; not starting"; exit 2; }   # T-A3
ledger() { $PY -c "import json;print(json.load(open('$MAIN/results/adaption_spend_total.json'))['total'])"; }
$PY code/tour_freeze.py check || { echo "=== frozen files changed; not starting"; exit 5; }
t=$(ledger)
$PY -c "import sys; sys.exit(0 if $t + 0.2 < $CAP - 1 else 1)" || { echo "=== STOP: ledger $t too close to cap $CAP"; exit 7; }
echo "=== $(date '+%F %T') T-A2 mini-check (ledger $t, cap $CAP)"

set -a; . "$MAIN/.secrets/adaption.env"; set +a
export ADAPTION_CREDIT_CAP=$CAP ADAPTION_LEDGER_DIR=$MAIN/results ADAPTION_RPM=48 ADAPTION_429_SLEEP=30 ADAPTION_MAX_TRIES=40 LLM_MAX_CONC=12
G=adaption:gemma-4-31b-it; Q=adaption:qwen3.5-397b; L=adaption:glm-5.2
$PY -u code/chase_paced.py tour kernel --pilot --tag 3 --models $G $Q $L --draws 10 --parallel 10 \
  --cells T_dW32_WL20_a40_h0,T_dW32_WL20_a40_h0_sab_neutral,P_p0.4_WL20_a40 < /dev/null || { echo "=== mini-check failed rc=$?"; exit 3; }

$PY - <<'EOF' || { echo "=== $(date '+%F %T') mini-check rule NOT met: queue 2 not started; owner decides"; exit 8; }
import json, collections, sys
inv = collections.defaultdict(list)
for l in open("results/tour_pilot3_t1_kernel.jsonl"):
    r = json.loads(l); inv[(r["model"].split(":")[1], r["cell"])].append(not r["valid"])
ok = True
for k, v in sorted(inv.items()):
    print(f"  {k[0]:16s} {k[1]:34s} invalid {sum(v)}/{len(v)}")
    ok &= sum(v) <= 1 and len(v) == 10
print(f"  cells checked: {len(inv)} (expected 9)")
sys.exit(0 if ok and len(inv) == 9 else 1)
EOF
echo "=== $(date '+%F %T') mini-check rule met; ledger $(ledger); starting queue 2"
exec bash code/tour_queue2.sh "$CAP"
