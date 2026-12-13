"""Couzin study, amendment M-A7 (refine-logs/COUZIN_G3_PREREGISTRATION.md): G3, the F3a screen on Claude Haiku and
GPT-6-Luna (the two CLI models whose F3 eligibility was open).

Reuses couzin_f.py (M-A5) unchanged for the screen and the frozen F3 rule, and couzin_g.py (M-A6) unchanged for the
sign-in stop. Experiments:
  g3h  results/couzin_g3h   Claude Haiku   seeded from the Claude follow-up (gate MAPLE/CEDAR, M1 rows, rules)
  g3g  results/couzin_g3g   GPT-6-Luna     seeded from M-A4 (results/couzin_gpt)
Stages: seed | screen | rules   (python couzin_g3.py <exp> <stage>);   all summary -> results/couzin_g3_summary.json
"""
import argparse, json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import couzin_g as G            # applies the M-A6 sign-in stop and registers the G experiments
import couzin_f as F
import couzin_followup as fu
import couzin as cz

G3 = {
    "g3h": dict(dir="couzin_g3h", models=[F.HAIKU], src=F.SRC_CLAUDE, arms=[], calib=[], key="majA"),
    "g3g": dict(dir="couzin_g3g", models=[G.GPT], src=F.RES / "couzin_gpt", arms=[], calib=[], key="majA"),
}
F.EXPS.update(G3)


def summary():
    out = {}
    for e, E in G3.items():
        d = (F.ROOT / "scratch" / (E["dir"] + "_dry")) if cz.FAKE else F.RES / E["dir"]
        f = d / "couzin_f3_rules.json"
        if f.exists():
            out.update(json.loads(f.read_text())["models"])
    s = dict(models=out, eligible=[m for m, r in out.items() if r["eligible"]])
    f = (F.ROOT / "scratch" / "couzin_g3_summary_dry.json") if cz.FAKE else F.RES / "couzin_g3_summary.json"
    f.write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=list(G3) + ["all"]); ap.add_argument("stage", choices=["seed", "screen", "rules", "summary"])
    a = ap.parse_args()
    try:
        if a.stage == "seed": F.seed(a.exp)
        elif a.stage == "screen": F.screen(a.exp)
        elif a.stage == "rules": F.rules(a.exp)
        else: summary()
    except fu.QuotaStop as e:
        print(f"=== QUOTA STOP: {e}; no row with an affected decision was written", flush=True)
        os._exit(fu.QUOTA_EXIT)
    if fu.QUOTA.is_set():
        os._exit(fu.QUOTA_EXIT)


if __name__ == "__main__":
    main()
