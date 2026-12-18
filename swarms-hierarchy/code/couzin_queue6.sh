#!/bin/bash
# Couzin amendment M-A9 (COUZIN_G2D_AMENDMENT.md), replacing queue 5 before it made any call: Adaption removed
# deepseek-v4-flash, so G2a runs on Gemma-26B and Qwen3.5-397B, and its DeepSeek cell becomes g2d on
# DeepSeek-v4.1-flash-1017, seeded from that model's G1 measurement. Everything else is queue 5 (M-A6) unchanged:
#   G1: M4b on DeepSeek-v4.1-flash-1017 and GLM-5.3-flash (gate -> kernel -> rules -> calibration -> forecast -> pop)
#   G2a/G2d: number against fraction (F2 design) on Gemma-26B, Qwen3.5-397B and DeepSeek-v4.1 (if it passes the gate).
# Every forecast is frozen before any population. Waits for the safety tests (safety_run.sh / safety_t*.py) and for
# an idle account. Guards: ledger + estimate < cap - 1; study spend + estimate <= COUZIN_BUDGET (40). Each estimate is
# planned calls x the model's measured price (median of its last 500 non-reasoning ledger entries) x 1.5; a model
# with no price yet is charged 7 credits per 10,000 calls (above every price seen).
# Fix (17 Dec): every stage stops at once on a retired Adaption model (404 "Model not found": exit 17, no group in
# flight written; couzin_guard404.py), and the queue then stops.
# Launch: COUZIN_BUDGET=40 nohup caffeinate -i bash code/couzin_launch.sh 6 500 > scratch/couzin_queue6.log 2>&1 &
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
[ "$DRY" = 1 ] || { $PY code/couzin_g2d_freeze.py check || { echo "=== M-A9 files changed; not starting"; exit 5; }; }
DS41=adaption:deepseek-v4.1-flash-1017; GLM53=adaption:glm-5.3-flash
G26=adaption:gemma-4-26b-a4b-it; Q397=adaption:qwen3.5-397b       # deepseek-v4-flash removed by Adaption (M-A9)
G1R=$([ "$DRY" = 1 ] && echo "$PWD/scratch/couzin_g1_dry" || echo "$PWD/results/couzin_g1"); mkdir -p "$G1R"
run() { echo "=== $(date '+%F %T') $*"; $P couzin_g2d "$@" < /dev/null || fail $?; }
fu() { echo "=== $(date '+%F %T') followup $*"; COUZIN_RESULTS=$G1R $P couzin_g2d_fu "$@" < /dev/null || fail $?; }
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
G2D=""; case " $G1M " in *" $DS41 "*) G2D=$DS41 ;; esac
[ -n "$G2D" ] && run g2d seed || echo "=== $(date '+%F %T') $DS41 not measured in G1: no g2d"
for M in $G26 $Q397; do guard "G2a calibration $M" "$(price $M 800)"; run g2a calib --model $M; done
for M in $G2D; do guard "G2d calibration $M" "$(price $M 800)"; run g2d calib --model $M; done
echo "=== $(date '+%F %T') freezing every forecast before any population"
for M in $G1M; do run g1 forecast --model $M; done
for M in $G26 $Q397; do run g2a forecast --model $M; done
for M in $G2D; do run g2d forecast --model $M; done
for M in $G1M; do guard "G1 populations $M (5 arms x 24)" "$(price $M 18300)"; run g1 pop --model $M; done
run g1 eval
for M in $G26 $Q397; do guard "G2a populations $M (5 cells x 30)" "$(price $M 21600)"; run g2a pop --model $M; done
run g2a eval
for M in $G2D; do guard "G2d populations $M (5 cells x 30)" "$(price $M 21600)"; run g2d pop --model $M; done
[ -n "$G2D" ] && run g2d eval
run all summary
[ "$DRY" = 1 ] || $PY code/couzin_exact.py > scratch/couzin_exact_g.log 2>&1
echo "=== $(date '+%F %T') ledger after queue 6: $(ledger); study spend $(spent)"
echo "=== QUEUE DONE $(date '+%F %T')"
