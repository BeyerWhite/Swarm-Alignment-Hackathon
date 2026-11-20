"""Registered rule for the T5 chain length: the L in {6, 10, 14} whose Gemma-31B flat-pay accuracy in the pilot
calibration (results/tour_pilot_t5_calib.jsonl) is closest to 0.6; a tie goes to the longer chain."""
import json, os, sys
from pathlib import Path
R = Path(os.environ.get("TOUR_RESULTS", Path(__file__).resolve().parents[1] / "results"))
rows = [json.loads(l) for l in open(R / "tour_pilot_t5_calib.jsonl")]
acc = {}
for L in (6, 10, 14):
    v = [r["correct"] / 5 for r in rows if r["model"] == "adaption:gemma-4-31b-it" and r["L"] == L]
    if v:
        acc[L] = sum(v) / len(v)
best = sorted(acc, key=lambda L: (abs(acc[L] - 0.6), -L))[0]
print(best)
print(f"accuracies {acc} -> L = {best}", file=sys.stderr)
