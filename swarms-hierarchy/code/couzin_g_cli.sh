#!/bin/bash
# Couzin amendment M-A6, CLI part: G2 (number against fraction, F2 design) on Claude Sonnet (g2s) or GPT-6-Luna (g2g).
# No Adaption calls. Seed -> calibration -> frozen forecast -> 5 cells x 30 groups -> eval. Stops on a usage limit or
# an empty CLI reply (exit 75); couzin_autoresume.sh reruns it. Usage: bash code/couzin_g_cli.sh <g2s|g2g>
# Launch: COUZIN_G_EXP=g2s nohup caffeinate -i bash code/couzin_autoresume.sh g2s code/couzin_g_cli.sh > scratch/couzin_g2s_autoresume.log 2>&1 &
#         (couzin_autoresume.sh runs the script without arguments, so the experiment comes from COUZIN_G_EXP)
cd "$(dirname "$0")/.." || exit 1
EXP=${1:-$COUZIN_G_EXP}
case "$EXP" in g2s) M=claude:sonnet ;; g2g) M=gpt:gpt-6-luna ;; *) echo "=== usage: couzin_g_cli.sh <g2s|g2g>"; exit 2 ;; esac
MAIN=/Users/beyer_white/Desktop/LocalCodeRepository/Swarm-Alignment-Hackathon/swarms-hierarchy
PY=$MAIN/../.venv/bin/python
if [ "$DRY" = 1 ]; then export COUZIN_FAKE=1 DRYF=${DRYF:-4}; else
  $PY code/couzin_g_freeze.py check || { echo "=== M-A6 files changed; not starting"; exit 5; }
fi
export LLM_MAX_CONC=${LLM_MAX_CONC:-8} GPT_CALL_BUDGET=${GPT_CALL_BUDGET:-26000}
G="$PY -u code/couzin_g.py"
run() {
  echo "=== $(date '+%F %T') $*"
  $G "$@" < /dev/null; local rc=$?
  if [ "$rc" = 75 ]; then echo "=== $(date '+%F %T') QUOTA STOP in '$*'"; exit 75; fi
  [ "$rc" = 0 ] || { echo "=== STAGE FAILED rc=$rc $(date '+%F %T')"; exit "$rc"; }
}
run $EXP seed
run $EXP calib --model $M
run $EXP forecast --model $M
run $EXP pop --model $M
run $EXP eval
run all summary
echo "=== QUEUE DONE $(date '+%F %T')"
