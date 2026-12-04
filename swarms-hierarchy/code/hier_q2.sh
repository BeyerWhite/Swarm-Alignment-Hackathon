#!/bin/bash
# Hierarchy study phase 2 (refine-logs/HIERARCHY_PHASE2_PREREGISTRATION.md), part 1: G6 (kernels -> write-once
# forecasts -> populations -> evaluation), then the G5 gate (quiz + pilot). Stops after the G5 gate; G5 kernel and
# populations (hier_q3.sh) are launched after the gate is inspected. Restart-safe.
# Usage: bash code/hier_q2.sh <ledger-cap>  > scratch/hier_q2.log 2>&1   (normally started by a waiting wrapper)
cd "$(dirname "$0")/.." || exit 1
. code/hier_common.sh
[ -n "$1" ] || { echo "=== no ledger cap given; not starting"; exit 2; }
CAP=$1
other_queue
verify
env_setup
S12="62001 62002 62003 62004 62005 62006 62007 62008 62009 62010 62011 62012"

guard "G6 kernels (following and role-taking, 3 conditions)" 5.0
$P hier_measure g6e < /dev/null || fail $?
$P hier_measure g6d < /dev/null || fail $?
$PY code/hier_measure.py g6summ || fail $?
[ -f results/hier_g6_freeze.json ] || $PY code/hier_sim.py freeze_g6 || fail $?
echo "=== G6 freeze sha256 $(shasum -a 256 results/hier_g6_freeze.json | cut -d' ' -f1)"
guard "G6 populations (3 conditions x 2 mixes x 12 + 12 drift control)" 8.4
$P office g6 --seeds $S12 --parallel 8 < /dev/null || fail $?
$PY code/hier_eval_g6.py || fail $?
guard "G5 gate (quiz + 2 pilot populations per model)" 0.8
$P helpdesk gate --parallel 6 < /dev/null || fail $?
echo "=== $(date '+%F %T') G6 done, G5 gate done (ledger $(ledger)); inspect results/hier_g5_gate.json before hier_q3.sh"
