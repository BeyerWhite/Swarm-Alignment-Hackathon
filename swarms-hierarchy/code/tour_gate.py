"""Print the models that pass the registered T0 gate. Usage: tour_gate.py effort|sab <model> ...
(prints the passing subset of the given models, space-separated, in the given order)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import tour_eval
g = tour_eval.gate()
key = "pass_effort" if sys.argv[1] == "effort" else "pass_sab"
print(" ".join(m for m in sys.argv[2:] if g.get(m, {}).get(key)))
