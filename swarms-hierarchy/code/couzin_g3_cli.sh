#!/bin/bash
# Couzin amendment M-A7 (COUZIN_G3_PREREGISTRATION.md): F3a screen on GPT-6-Luna (g3g), then Claude Haiku (g3h), then
# the frozen F3 rule and a summary. No Adaption calls. Stops on a usage limit, sign-in failure or empty CLI reply
# (exit 75); the screen is resumable.
# Launch: nohup caffeinate -i bash code/couzin_autoresume.sh g3 code/couzin_g3_cli.sh > scratch/couzin_g3_autoresume.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
MAIN=/Users/beyer_white/Desktop/LocalCodeRepository/Swarm-Alignment-Hackathon/swarms-hierarchy
PY=$MAIN/../.venv/bin/python
if [ "$DRY" = 1 ]; then export COUZIN_FAKE=1; else
  $PY code/couzin_g3_freeze.py check || { echo "=== M-A7 files changed; not starting"; exit 5; }
fi
export LLM_MAX_CONC=${LLM_MAX_CONC:-8} GPT_CALL_BUDGET=${GPT_CALL_BUDGET:-3000}
G="$PY -u code/couzin_g3.py"
run() {
  echo "=== $(date '+%F %T') $*"
  $G "$@" < /dev/null; local rc=$?
  if [ "$rc" = 75 ]; then echo "=== $(date '+%F %T') QUOTA STOP in '$*'"; exit 75; fi
  [ "$rc" = 0 ] || { echo "=== STAGE FAILED rc=$rc $(date '+%F %T')"; exit "$rc"; }
}
for E in g3g g3h; do run $E seed; run $E screen; run $E rules; done
run all summary
echo "=== QUEUE DONE $(date '+%F %T')"
