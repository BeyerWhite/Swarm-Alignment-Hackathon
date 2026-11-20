"""Offline check of the T3 kernel -> forecast -> population chain with scripted agents (no API calls).

Policy "reactive" depends on the rival's last round (as LLM agents may); its kernel is measured on the same
synthetic states the LLM kernel uses, populations are run with the real engine, and the share of arm means inside
the frozen-style 90% intervals is reported. Usage: tour_offline_check.py [policy] [reps]
"""
import json, os, random, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
d = tempfile.mkdtemp(); os.environ["TOUR_RESULTS"] = d
import tour, tour_forecast
import numpy as np

pol = sys.argv[1] if len(sys.argv) > 1 else "reactive"
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 400
M = "mock:" + pol
k1, kh = [], []
t1, t2 = tour.t1_cells()
for c in t1 + t2:
    for k in range(40):
        e, s = tour.Mock(pol, f"{tour.cell_id(c)}|{k}")(c, [])
        k1.append(dict(model=M, cell=tour.cell_id(c), kind="choice", e=e, s=s, valid=True))
for arm in tour.ARMS:
    for st in tour.hist_states(arm):
        c = dict(tour.ARMS[arm]); c["role"] = st["role"]
        for k in range(30):
            rows = tour.synth_history(c, st, random.Random(k))
            e, s = tour.Mock(pol, f"{tour.state_id(st)}|{k}")(c, rows)
            kh.append(dict(model=M, state=tour.state_id(st), e=e, s=s, valid=True))
r1, hs = tour_forecast.t3_kernel(M, k1, kh)
inside = total = 0
for arm in tour.ARMS:
    E, S, SD, _ = tour_forecast.sim_arm(arm, [(r1, hs), (r1, hs)], reps, 24, random.Random(arm))
    lo, hi = np.quantile(E, [0.05, 0.95])
    for rep in range(5):                          # 5 independent replicate arms of 24 mock pairs
        recs = [tour.run_pair((M, M), arm, 100000 * rep + s, decider=[tour.Mock(pol, 31 * s + rep),
                tour.Mock(pol, 31 * s + rep + 9999)]) for s in range(24)]
        obs = np.mean([np.mean([x for r in rec["rounds"] for x in r["e"]]) for rec in recs])
        inside += lo <= obs <= hi; total += 1
    print(f"{arm:4s} forecast {np.mean(E):5.1f} [{lo:5.1f}, {hi:5.1f}]  last observed {obs:5.1f}")
print(f"policy {pol}: {inside} of {total} replicate arm means inside the 90% interval")
