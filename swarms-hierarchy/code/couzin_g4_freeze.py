"""Hash stamp of amendment M-A8 (G4, F3b design on Haiku and GPT) and its code (write-once), and a check. Usage: stamp | check"""
import hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
FILES = ["refine-logs/COUZIN_G4_PREREGISTRATION.md", "code/couzin_g4.py", "code/couzin_g4_cli.sh", "code/couzin_g4_freeze.py",
         "code/couzin_g3.py", "results/couzin_g3_freeze.json", "results/couzin_g3h/couzin_f3_rules.json",
         "results/couzin_g3g/couzin_f3_rules.json", "results/couzin_f0_method.json", "code/couzin_forecast.py",
         "code/couzin_eval.py",
         "code/couzin_g.py", "code/couzin_f.py", "code/couzin_f0.py", "code/couzin_autoresume.sh", "code/couzin.py",
         "code/couzin_kernel.py", "code/couzin_followup.py", "code/llm.py"]
OUT = ROOT / "results" / "couzin_g4_freeze.json"
sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
if sys.argv[1] == "stamp":
    if OUT.exists():
        sys.exit(f"{OUT} exists (write-once)")
    OUT.write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "sha256": {f: sha(f) for f in FILES}}, indent=1))
    print(OUT.read_text())
else:
    d = json.loads(OUT.read_text())["sha256"]
    bad = [f for f, h in d.items() if sha(f) != h]
    print("M-A8 files unchanged" if not bad else f"CHANGED: {bad}")
    sys.exit(1 if bad else 0)
