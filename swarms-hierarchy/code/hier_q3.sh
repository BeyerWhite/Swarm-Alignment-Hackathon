#!/bin/bash
# Hierarchy study phase 2, part 2: G5 kernel -> write-once forecasts -> populations -> evaluation, on the models that
# passed the G5 gate. Launched by hand after the gate is inspected. Restart-safe.
# Usage: bash code/hier_q3.sh <ledger-cap>  > scratch/hier_q3.log 2>&1
cd "$(dirname "$0")/.." || exit 1
. code/hier_common.sh
[ -n "$1" ] || { echo "=== no ledger cap given; not starting"; exit 2; }
CAP=$1
other_queue
verify
M=$($PY -c "import json;print(' '.join(json.load(open('results/hier_g5_gate.json'))['passed']))") || exit 4
[ -n "$M" ] || { echo "=== no model passed the G5 gate"; exit 4; }
echo "=== models passing the G5 gate: $M"
env_setup
guard "G5 kernel" 1.5
$P helpdesk kernel --models $M < /dev/null || fail $?
[ -f results/hier_g5_freeze.json ] || $PY code/helpdesk.py freeze --models $M || fail $?
echo "=== G5 freeze sha256 $(shasum -a 256 results/hier_g5_freeze.json | cut -d' ' -f1)"
guard "G5 populations" 10.5
$P helpdesk pop --models $M --parallel 8 < /dev/null || fail $?
$PY code/helpdesk.py eval || fail $?
echo "=== $(date '+%F %T') phase 2 complete (ledger $(ledger))"
