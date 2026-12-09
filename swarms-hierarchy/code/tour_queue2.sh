#!/bin/bash
# Tournament study, queue 2 (TOURNAMENT_PREREGISTRATION.md §4, §6): kernels, T5, frozen forecasts, populations,
# evaluation. Launched by hand after the queue 1 pilot was inspected. Waits for pid $2 if given.
# Usage: bash code/tour_queue2.sh <ledger-cap> [pid-to-wait-for]  > scratch/tour_queue2.log 2>&1
cd "$(dirname "$0")/.." || exit 1
MAIN=/Users/beyer_white/Desktop/LocalCodeRepository/Swarm-Alignment-Hackathon/swarms-hierarchy
PY=$MAIN/../.venv/bin/python
[ -n "$1" ] || { echo "=== no ledger cap given; not starting"; exit 2; }
CAP=$1
fail() { echo "=== STAGE FAILED rc=$1 $(date '+%F %T')"; exit "$1"; }
ledger() { $PY -c "import json;print(json.load(open('$MAIN/results/adaption_spend_total.json'))['total'])"; }
STUDY=30        # T-A4 (owner, 2026-12-09; was 23 under T-A3): queue-2 spend guard, ledger delta from START
START=${TOUR_Q2_START:-$(ledger)}   # T-A4: a restarted queue 2 passes the ledger at the first start (176.2828…)
guard() {
  local t; t=$(ledger)
  if ! $PY -c "import sys; sys.exit(0 if $t - $START + $2 <= $STUDY else 1)"; then
    echo "=== $(date '+%F %T') STOP before $1: queue-2 spend $($PY -c "print(round($t - $START, 3))") + estimate $2 would exceed $STUDY"; exit 8
  fi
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
$PY code/tour_freeze.py check || { echo "=== frozen files changed; not starting"; exit 5; }
[ -f results/tour_t0b_quiz.jsonl ] || { echo "=== T0 gate missing; not starting"; exit 4; }

set -a; . "$MAIN/.secrets/adaption.env"; set +a
export ADAPTION_CREDIT_CAP=$CAP ADAPTION_LEDGER_DIR=$MAIN/results ADAPTION_RPM=48 ADAPTION_429_SLEEP=30 ADAPTION_MAX_TRIES=40 LLM_MAX_CONC=12
G=adaption:gemma-4-31b-it; Q=adaption:qwen3.5-397b; L=adaption:glm-5.2; D=adaption:deepseek-v4-flash
Q27=adaption:qwen3.8-27b; G26=adaption:gemma-4-26b-a4b-it
P="$PY -u code/chase_paced.py"
EFF=$($PY code/tour_gate.py effort $G $Q $L $D $Q27)
SAB=$($PY code/tour_gate.py sab $G $Q $L $D $Q27)
POPE=$($PY code/tour_gate.py effort $G $Q $D)
POPS=$($PY code/tour_gate.py sab $G $Q $D $L)     # T-A2: GLM-5.2 added as a sabotage-population model
SABONLY=""; for m in $POPS; do case " $POPE " in *" $m "*) ;; *) SABONLY="$SABONLY $m";; esac; done
T4M=$($PY code/tour_gate.py effort $G $Q)
REAS=$($PY code/tour_gate.py effort $G $Q)
echo "=== gate: effort [$EFF] sabotage [$SAB]; T3 effort [$POPE] sabotage [$POPS] (sabotage arms only: [$SABONLY]); T4 [$T4M]"
[ -n "$EFF" ] || { echo "=== no model passed the gate; stopping"; exit 6; }
WIDE="T_dW32_WL20_a40_h0,T_dW32_WL120_a40_h0,P_p0.4_WL20_a40"

guard "T1 effort kernel" 2.0
$P tour kernel --models $EFF --cells t1 --draws 40 --beliefs 10 --parallel 12 < /dev/null || fail $?
$P tour kernel --models $EFF --cells $WIDE --draws 120 --parallel 12 < /dev/null || fail $?
if [ -n "$SAB" ]; then
  guard "T2 sabotage kernel" 1.0
  $P tour kernel --models $SAB --cells t2 --draws 40 --parallel 12 < /dev/null || fail $?
fi
if [ -n "$REAS" ]; then
  guard "T1R reasoning arm" 1.5
  $P tour kernel --models $REAS --cells spread --draws 40 --reasoning low --parallel 8 < /dev/null || fail $?
fi
guard "T1H history kernel" 3.5
for m in $POPE; do
  ARMS="E0 E16 E32 E48 PR H40"
  case " $POPS " in *" $m "*) ARMS="$ARMS S0 S16 S48";; esac
  $P tour hist --models $m --arms $ARMS --draws 30 --parallel 12 < /dev/null || fail $?
done
for m in $SABONLY; do
  $P tour hist --models $m --arms S0 S16 S48 --draws 30 --parallel 12 < /dev/null || fail $?
done
if [ -n "$T4M$D" ]; then
  guard "T4 kernel" 2.5
  $P tour_codes kernel --models $T4M $($PY code/tour_gate.py effort $D) --draws 20 --parallel 12 < /dev/null || fail $?
fi
guard "T5 real effort" 2.5
LEN=$($PY code/tour_t5_length.py) || fail 9
$P tour_effort run --models $G $G26 --sets 60 --length $LEN --parallel 6 < /dev/null || fail $?

echo "=== $(date '+%F %T') freezing forecasts"
[ -f results/tour_t3_predictions.json ] || $PY code/tour_forecast.py t3 --models $POPE $SABONLY --reps 2000 || fail $?
[ -f results/tour_t4_predictions.json ] || $PY code/tour_forecast.py t4 --models $T4M --reps 2000 || fail $?
shasum -a 256 results/tour_t3_predictions.json results/tour_t4_predictions.json

guard "T3 populations" 8.0
S24="$(seq -s ' ' 51001 51024)"; S32="$(seq -s ' ' 51001 51032)"
for m in $POPE; do
  ARMS="E0 E16 E48 H40"
  case " $POPS " in *" $m "*) ARMS="$ARMS S0 S16 S48";; esac
  $P tour pop --models $m --arms $ARMS --seeds $S24 --parallel 10 < /dev/null || fail $?
  $P tour pop --models $m --arms E32 PR --seeds $S32 --parallel 10 < /dev/null || fail $?
done
for m in $SABONLY; do
  $P tour pop --models $m --arms S0 S16 S48 --seeds $S24 --parallel 10 < /dev/null || fail $?
done
case " $POPS " in *" $G "*) case " $POPS " in *" $Q "*)
  $P tour pop --mixed $G $Q --arms S48 --seeds $S24 --parallel 10 < /dev/null || fail $?;; esac;; esac

guard "T4 populations" 7.0
$P tour_codes pop --models $T4M --seeds $(seq -s ' ' 61001 61016) --parallel 4 < /dev/null || fail $?

$PY code/tour_eval.py || fail $?
echo "=== $(date '+%F %T') ledger after queue 2: $(ledger)"
echo "=== QUEUE DONE $(date '+%F %T')"
