"""Hash stamp of amendment M-A5 (follow-ups F0-F4) and its code (write-once), and a check. Usage: stamp | check"""
import hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
FILES = ["refine-logs/COUZIN_F_PREREGISTRATION.md", "refine-logs/COUZIN_FOLLOWUP3_PROPOSAL.md", "code/couzin_f.py",
         "code/couzin_f0.py", "results/couzin_f0_method.json", "results/couzin_f0_retro.json", "code/couzin_queue4.sh",
         "code/couzin_f_cli.sh", "code/couzin_autoresume.sh", "code/couzin_f_freeze.py", "code/couzin.py",
         "code/couzin_kernel.py", "code/couzin_forecast.py", "code/couzin_followup.py", "code/couzin_eval.py",
         "code/couzin_common.sh", "code/couzin_launch.sh", "code/llm.py", "code/chase_paced.py"]
OUT = ROOT / "results" / "couzin_f_freeze.json"
sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
if sys.argv[1] == "stamp":
    if OUT.exists():
        sys.exit(f"{OUT} exists (write-once)")
    OUT.write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "sha256": {f: sha(f) for f in FILES}}, indent=1))
    print(OUT.read_text())
else:
    d = json.loads(OUT.read_text())["sha256"]
    bad = [f for f, h in d.items() if sha(f) != h]
    print("M-A5 files unchanged" if not bad else f"CHANGED: {bad}")
    sys.exit(1 if bad else 0)
