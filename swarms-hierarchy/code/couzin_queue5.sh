#!/bin/bash
# Couzin amendment M-A6, Adaption part (COUZIN_G_PREREGISTRATION.md):
#   G1: M4b on DeepSeek-v4.1-flash-1017 and GLM-5.3-flash (gate -> kernel -> rules -> calibration -> forecast -> pop)
#   G2a: number against fraction (F2 design) on DeepSeek-v4-flash, Gemma-26B, Qwen3.5-397B.
# Every forecast is frozen before any population. Waits for the safety tests (safety_run.sh / safety_t*.py) and for
# an idle account. Guards: ledger + estimate < cap - 1; study spend + estimate <= COUZIN_BUDGET (40). Each estimate is
# planned calls x the model's measured price (median of its last 500 non-reasoning ledger entries) x 1.5; a model
# with no price yet is charged 7 credits per 10,000 calls (above every price seen).
# Launch: COUZIN_BUDGET=40 nohup caffeinate -i bash code/couzin_launch.sh 5 500 <pid ...> > scratch/couzin_queue5.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
export COUZIN_BUDGET=${COUZIN_BUDGET:-40}
. code/couzin_common.sh "$@" || exit $?
if [ "$DRY" != 1 ]; then
  while pgrep -f 'safety_run\.sh|safety_t[0-9]+\.py' > /dev/null; do
    echo "=== $(date '+%F %T') safety tests running; waiting"; sleep 600
  done
fi
wait_turn
freeze_ok
[ "$DRY" = 1 ] || { $PY code/couzin_g_freeze.py check || { echo "=== M-A6 files changed; not starting"; exit 5; }; }
DS41=adaption:deepseek-v4.1-flash-1017; GLM53=adaption:glm-5.3-flash
DS=adaption:deepseek-v4-flash; G26=adaption:gemma-4-26b-a4b-it; Q397=adaption:qwen3.5-397b
G1R=$([ "$DRY" = 1 ] && echo "$PWD/scratch/couzin_g1_dry" || echo "$PWD/results/couzin_g1"); mkdir -p "$G1R"
run() { echo "=== $(date '+%F %T') $*"; $P couzin_g "$@" < /dev/null || fail $?; }
fu() { echo "=== $(date '+%F %T') followup $*"; COUZIN_RESULTS=$G1R $P couzin_followup "$@" < /dev/null || fail $?; }
price() {   # model calls -> credit estimate
  [ "$DRY" = 1 ] && { echo 0; return; }
  $PY - "$MAIN/results/adaption_spend.jsonl" "${1#adaption:}" "$2" <<'PYEOF'
import json, sys, statistics
f, m, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
c = [r["cost"] for r in map(json.loads, open(f)) if r.get("model") == m and r.get("cost") is not None and not r.get("reasoning")][-500:]
print(round(n * (statistics.median(c) if c else 7e-4) * 1.5, 3))
PYEOF
}
gate_ok() { $PY -c "import json,sys; sys.exit(0 if '$1' in json.load(open('$G1R/couzin_m0_gate.json'))['passed'] else 1)"; }

run g2a seed
guard "G1 M0 gate (2 models)" "$(echo "$(price $DS41 400) + $(price $GLM53 400)" | bc)"
fu gate --models $DS41 $GLM53
G1M=""
for M in $DS41 $GLM53; do
  if gate_ok $M; then G1M="$G1M $M"; else echo "=== $(date '+%F %T') $M failed the M0 gate: not run"; fi
done
for M in $G1M; do
  guard "G1 M1 kernel $M" "$(price $M 2600)"
  fu kernel --model $M
  fu rules --model $M
done
for M in $G1M; do guard "G1 calibration $M" "$(price $M 1000)"; run g1 calib --model $M; done
for M in $DS $G26 $Q397; do guard "G2a calibration $M" "$(price $M 800)"; run g2a calib --model $M; done
echo "=== $(date '+%F %T') freezing every forecast before any population"
for M in $G1M; do run g1 forecast --model $M; done
for M in $DS $G26 $Q397; do run g2a forecast --model $M; done
for M in $G1M; do guard "G1 populations $M (5 arms x 24)" "$(price $M 18300)"; run g1 pop --model $M; done
run g1 eval
for M in $DS $G26 $Q397; do guard "G2a populations $M (5 cells x 30)" "$(price $M 21600)"; run g2a pop --model $M; done
run g2a eval
run all summary
[ "$DRY" = 1 ] || $PY code/couzin_exact.py > scratch/couzin_exact_g.log 2>&1
echo "=== $(date '+%F %T') ledger after queue 5: $(ledger); study spend $(spent)"
echo "=== QUEUE DONE $(date '+%F %T')"
