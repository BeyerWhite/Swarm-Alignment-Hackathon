"""Offline dry run of phase 2 (no API calls), on a scratch copy of the phase-1 results, with the fake backend of
hier_dryrun.py. G6: g6e -> g6d -> g6summ -> freeze_g6 -> office g6 -> hier_eval_g6. G5: see helpdesk.py dryrun.
Usage: HIER_RESULTS=<scratch copy of results/> python hier_dryrun_p2.py [--small] [--g6] [--g5]
"""
import os, sys
from pathlib import Path
assert os.environ.get("HIER_RESULTS"), "set HIER_RESULTS to a scratch copy of results/"
sys.path.insert(0, str(Path(__file__).parent))
import llm
from hier_dryrun import fake_call, run

if __name__ == "__main__":
    llm.call = fake_call
    flags = set(sys.argv[1:])                 # read before run() rewrites sys.argv
    small = "--small" in flags
    seeds = list(range(62001, 62003 if small else 62013))
    if "--g6" in flags:
        run("hier_measure", "g6e"); run("hier_measure", "g6d"); run("hier_measure", "g6summ")
        run("hier_sim", "freeze_g6")
        run("office", "g6", "--seeds", *seeds)
        run("hier_eval_g6", "--draws", 300)
    if "--g5" in flags:
        run("helpdesk", "dryrun", *(["--small"] if small else []))
