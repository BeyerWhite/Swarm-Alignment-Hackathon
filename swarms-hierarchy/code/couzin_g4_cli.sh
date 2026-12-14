#!/bin/bash
# Couzin amendment M-A8 (COUZIN_G4_PREREGISTRATION.md): G4, the F3b design on Claude Haiku (g4h) or GPT-6-Luna (g4g)
# at the levels G3 found. No Adaption calls. Seed -> calibration -> frozen forecast -> 6 arms x 24 groups -> eval ->
# summary. Stops on a usage limit, sign-in failure or empty CLI reply (exit 75); couzin_autoresume.sh reruns it.
# Usage: bash code/couzin_g4_cli.sh <g4h|g4g>
# Launch: COUZIN_G4_EXP=g4g nohup caffeinate -i bash code/couzin_autoresume.sh g4g code/couzin_g4_cli.sh > scratch/couzin_g4g_autoresume.log 2>&1 &
#         (couzin_autoresume.sh runs the script without arguments, so the experiment comes from COUZIN_G4_EXP)
cd "$(dirname "$0")/.." || exit 1
EXP=${1:-$COUZIN_G4_EXP}
case "$EXP" in g4h) M=claude:haiku ;; g4g) M=gpt:gpt-6-luna ;; *) echo "=== usage: couzin_g4_cli.sh <g4h|g4g>"; exit 2 ;; esac
MAIN=/Users/beyer_white/Desktop/LocalCodeRepository/Swarm-Alignment-Hackathon/swarms-hierarchy
PY=$MAIN/../.venv/bin/python
if [ "$DRY" = 1 ]; then export COUZIN_FAKE=1 DRYF=${DRYF:-4}; else
  $PY code/couzin_g4_freeze.py check || { echo "=== M-A8 files changed; not starting"; exit 5; }
fi
export LLM_MAX_CONC=${LLM_MAX_CONC:-8} GPT_CALL_BUDGET=${GPT_CALL_BUDGET:-26000}
G="$PY -u code/couzin_g4.py"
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
