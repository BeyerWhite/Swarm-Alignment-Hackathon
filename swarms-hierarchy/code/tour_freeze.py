"""Hash stamp of the tournament pre-registration and code (write-once), and a check against it.
Usage: tour_freeze.py stamp | check
Version 4 (amendment T-A3, 2026-12-02); earlier stamps kept as results/tour_prereg_freeze_v1.json, _v2, _v3."""
import hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
FILES = ["refine-logs/TOURNAMENT_PREREGISTRATION.md", "refine-logs/TOURNAMENT_PROPOSAL.md", "code/tour.py",
         "code/tour_codes.py", "code/tour_effort.py", "code/tour_forecast.py", "code/tour_eval.py",
         "code/tour_offline_check.py", "code/tour_queue1.sh", "code/tour_queue2.sh", "code/tour_queue3.sh", "code/tour_queue4.sh", "code/tour_launch.sh", "code/tour_gate.py",
         "code/tour_t5_length.py", "code/tour_freeze.py", "code/llm.py", "code/chase_paced.py"]
OUT = ROOT / "results" / "tour_prereg_freeze.json"
sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
if sys.argv[1] == "stamp":
    if OUT.exists():
        sys.exit(f"{OUT} exists (write-once)")
    OUT.write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "sha256": {f: sha(f) for f in FILES}}, indent=1))
    print(OUT.read_text())
else:
    d = json.loads(OUT.read_text())["sha256"]
    bad = [f for f, h in d.items() if sha(f) != h]
    print("frozen files unchanged" if not bad else f"CHANGED: {bad}")
    sys.exit(1 if bad else 0)
