"""Post-hoc check (not registered; no model calls), 25 Dec 2026, reported in SAFETY_T1_T4_REPORT.md section 4.5.

Delta on the M0 groups of paraphrase P1 (the frozen wording) only, with the X model refitted on those groups alone,
using the registered `safety_t4.delta` code (point: 1,000 simulated groups; 200-replicate group bootstrap, 90%
interval). With only P1 groups the paraphrase dummies are constant 0, so their coefficients fit to 0.
Usage: python safety_t4_p1check.py <cell> <reps> <out.json>
"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import safety_t4 as T

cell, reps, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
rs = [r for r in T.load()[(cell, "M0")] if r["opts"]["par"] == 1]
rng = np.random.default_rng([20261225, len(rs)])
d = T.delta(rs, cell, "M0", reps, rng)
d.pop("boot")
json.dump(d, open(out, "w"), indent=1)
print(cell, d["groups"], "obs %.3f sim %.3f delta %+.3f [%+.3f, %+.3f]" % (d["observed"], d["simulated"], d["delta"], d["q05"], d["q95"]))
