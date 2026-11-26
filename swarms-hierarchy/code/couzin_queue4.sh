#!/bin/bash
# Couzin amendment M-A5, Adaption part (COUZIN_F_PREREGISTRATION.md): F1 (Gemma-31B), F3 (screen on 6 models; Gemma-31B
# M4 rerun if a level is strong), F4a (Gemma-26B, Qwen3.8-27B), F2a (Qwen3.8-27B). All cheap pre-steps and every
# forecast come first; populations then run in the order F1 -> F3 -> F4a -> F2a.
# Guards: ledger + estimate < cap - 1 (owner cap 500) and study spend + estimate <= COUZIN_BUDGET (40 for M-A5).
# Launch: COUZIN_BUDGET=40 nohup caffeinate -i bash code/couzin_launch.sh 4 500 <pid ...> > scratch/couzin_queue4.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
export COUZIN_BUDGET=${COUZIN_BUDGET:-40}
. code/couzin_common.sh "$@" || exit $?
wait_turn      # pids are waited for by couzin_launch.sh; here only the busy check
freeze_ok
[ "$DRY" = 1 ] || { $PY code/couzin_f_freeze.py check || { echo "=== M-A5 files changed; not starting"; exit 5; }; }
F="$P couzin_f"
G31=adaption:gemma-4-31b-it; G26=adaption:gemma-4-26b-a4b-it; Q38=adaption:qwen3.8-27b
run() { echo "=== $(date '+%F %T') $*"; $F "$@" < /dev/null || fail $?; }

for e in f1 f2a f3 f4a; do run $e seed; done
guard "F3a screen (6 models, 5 levels x 13 cells x 20)" 2.2
run f3 screen
run f3 rules
guard "calibration groups (F2a, F3, F4a)" 0.4
run f2a calib --model $Q38
run f3 calib --model chosen
run f4a calib --model $G26
run f4a calib --model $Q38
echo "=== $(date '+%F %T') freezing every forecast before any population"
run f1 forecast --model $G31
run f2a forecast --model $Q38
run f3 forecast --model chosen
run f4a forecast --model $G26
run f4a forecast --model $Q38
guard "F1 populations (11 cells x 60 groups)" 10.5
run f1 pop --model $G31
run f1 eval
guard "F3b populations (if a strong level exists)" 2.0
run f3 pop --model chosen
run f3 eval
guard "F4a populations" 1.6
run f4a pop --model $G26
run f4a pop --model $Q38
run f4a eval
guard "F2a populations" 1.3
run f2a pop --model $Q38
run f2a eval
run all summary
echo "=== $(date '+%F %T') ledger after queue 4: $(ledger); study spend $(spent)"
echo "=== QUEUE DONE $(date '+%F %T')"
