"""Hash stamp of amendment M-A9 (G2a DeepSeek-v4-flash replaced by g2d on DeepSeek-v4.1) and its code (write-once), and a check. Usage: stamp | check"""
import hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
FILES = ["refine-logs/COUZIN_G2D_AMENDMENT.md", "code/couzin_g2d.py", "code/couzin_queue6.sh", "code/couzin_g2d_freeze.py",
         "code/couzin_guard404.py", "code/couzin_g2d_fu.py", "results/couzin_g2d_freeze_v1.json",
         "results/couzin_g_freeze.json", "refine-logs/COUZIN_G_PREREGISTRATION.md", "code/couzin_g_freeze.py",
         "results/couzin_f0_method.json", "code/couzin_forecast.py", "code/couzin_eval.py", "code/couzin_common.sh",
         "code/couzin_launch.sh", "code/couzin_exact.py", "code/chase_paced.py",
         "code/couzin_g.py", "code/couzin_f.py", "code/couzin_f0.py", "code/couzin_autoresume.sh", "code/couzin.py",
         "code/couzin_kernel.py", "code/couzin_followup.py", "code/llm.py"]
OUT = ROOT / "results" / "couzin_g2d_freeze.json"
sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
if sys.argv[1] == "stamp":
    if OUT.exists():
        sys.exit(f"{OUT} exists (write-once)")
    OUT.write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "sha256": {f: sha(f) for f in FILES}}, indent=1))
    print(OUT.read_text())
else:
    d = json.loads(OUT.read_text())["sha256"]
    bad = [f for f, h in d.items() if sha(f) != h]
    print("M-A9 files unchanged" if not bad else f"CHANGED: {bad}")
    sys.exit(1 if bad else 0)
