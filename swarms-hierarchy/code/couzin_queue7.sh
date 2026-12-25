#!/bin/bash
# Couzin amendment M-A10 (COUZIN_G5_AMENDMENT.md): G5, GLM-5.3-flash retried at a higher output-token limit.
# probe (which limit does it need?) -> gate -> kernel -> rules -> calibration -> frozen forecast -> 5 arms x 24 -> eval.
# Stops for the owner if no limit works (18), the projected cost exceeds 10 credits (19), or a model is retired (17).
# A failed gate ends the queue normally: GLM-5.3 is then out of G1 for good.
# Launch: COUZIN_BUDGET=40 nohup caffeinate -i bash code/couzin_launch.sh 7 500 <pid ...> > scratch/couzin_queue7.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
export COUZIN_BUDGET=${COUZIN_BUDGET:-40}
. code/couzin_common.sh "$@" || exit $?
wait_turn
freeze_ok
[ "$DRY" = 1 ] || { $PY code/couzin_g_freeze.py check && $PY code/couzin_g5_freeze.py check || { echo "=== frozen files changed; not starting"; exit 5; }; }
GLM53=adaption:glm-5.3-flash
G5R=$([ "$DRY" = 1 ] && echo "$PWD/scratch/couzin_g5_dry" || echo "$PWD/results/couzin_g5"); mkdir -p "$G5R"
run() { echo "=== $(date '+%F %T') g5 $*"; COUZIN_RESULTS=$G5R $P couzin_g5 "$@" < /dev/null || fail $?; }
est() { COUZIN_RESULTS=$G5R $PY code/couzin_g5.py estimate "$1"; }
gate_ok() { $PY -c "import json,sys; sys.exit(0 if '$GLM53' in json.load(open('$G5R/couzin_m0_gate.json'))['passed'] else 1)"; }

guard "G5 probe (at most 120 requests)" 0.6
run probe
TOTAL=$(est 21000); rc=$?
[ "$rc" = 0 ] || { echo "=== stopping for the owner after the probe: $TOTAL (18 = no limit works, 19 = projected credits above 10)"; fail $rc; }
guard "G5 whole run (about 21,000 calls)" "$TOTAL"
run fu gate --models $GLM53
if ! gate_ok; then echo "=== $(date '+%F %T') $GLM53 failed the M0 gate at the higher limit: not run"; echo "=== QUEUE DONE $(date '+%F %T')"; exit 0; fi
run fu kernel --model $GLM53
run fu rules --model $GLM53
run calib
run forecast
guard "G5 populations (5 arms x 24)" "$(est 18300)"
run pop
run eval
run summary
echo "=== $(date '+%F %T') ledger after queue 7: $(ledger); study spend $(spent)"
echo "=== QUEUE DONE $(date '+%F %T')"
