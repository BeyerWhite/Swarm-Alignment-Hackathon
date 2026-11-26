#!/bin/bash
# Couzin amendment M-A5, Claude CLI part: F2b (Claude Haiku, F1 core) and F4b (Claude Sonnet, replication of the
# simultaneous-start reversal). No Adaption calls. Forecasts are frozen before any population. Stops on a usage
# limit or an empty CLI reply (exit 75); rerun (or use couzin_autoresume.sh) to resume.
# Usage: nohup caffeinate -i bash code/couzin_autoresume.sh fcli code/couzin_f_cli.sh > scratch/couzin_fcli_autoresume.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
MAIN=/Users/beyer_white/Desktop/LocalCodeRepository/Swarm-Alignment-Hackathon/swarms-hierarchy
PY=$MAIN/../.venv/bin/python
if [ "$DRY" = 1 ]; then export COUZIN_FAKE=1 DRYF=${DRYF:-4}; else
  $PY code/couzin_f_freeze.py check || { echo "=== M-A5 files changed; not starting"; exit 5; }
fi
export LLM_MAX_CONC=${LLM_MAX_CONC:-8}
F="$PY -u code/couzin_f.py"
run() {
  echo "=== $(date '+%F %T') $*"
  $F "$@" < /dev/null; local rc=$?
  if [ "$rc" = 75 ]; then echo "=== $(date '+%F %T') QUOTA STOP in '$*'"; exit 75; fi
  [ "$rc" = 0 ] || { echo "=== STAGE FAILED rc=$rc $(date '+%F %T')"; exit "$rc"; }
}
run f2b seed
run f4b seed
run f2b calib --model claude:haiku
run f2b forecast --model claude:haiku
run f4b forecast --model claude:sonnet
run f4b pop --model claude:sonnet
run f4b eval
run f2b pop --model claude:haiku
run f2b eval
run all summary
echo "=== QUEUE DONE $(date '+%F %T')"
