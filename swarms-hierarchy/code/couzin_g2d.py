"""Couzin study, amendment M-A9 (refine-logs/COUZIN_G2D_AMENDMENT.md): Adaption removed deepseek-v4-flash
(404 "Model not found", 2026-12-15) before queue 5 made any call. G2a's DeepSeek cell is replaced by
DeepSeek-v4.1-flash-1017 (experiment g2d), seeded from its G1 measurement.

Reuses couzin_g.py (M-A6) and couzin_f.py (M-A5) unchanged; changes are made at run time only:
  - g2a runs on Gemma-26B and Qwen3.5-397B (deepseek-v4-flash removed from its model list);
  - g2d  results/couzin_g2d  DeepSeek-v4.1-flash-1017   F2 design: 5 cells x 30 groups (seeds 601-630), seeded from
         results/couzin_g1 (M0 gate, M1 kernel, omega rules and the G1 M2c calibration groups) plus new
         M2_N10_p0.1 calibration groups x 12;
  - summary: family G2 is formed over g2a, g2d, g2s and g2g (five models);
  - fix (17 Dec): a 404 "Model not found" from Adaption ends the process at once (exit 17; couzin_guard404.py).
Stages: seed | calib | forecast | pop | eval   (python couzin_g2d.py <exp> <stage> [--model m]);  all summary
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import couzin_g as G            # sign-in stop, G experiments, G forecast / eval
import couzin_f as F
import couzin_followup as fu
import couzin as cz
import couzin_guard404      # noqa: F401  (M-A9 fix, 17 Dec: stop at once on a retired Adaption model)

RES, ROOT = F.RES, F.ROOT
G.GEXPS["g2a"]["models"] = [F.G26, F.Q397]            # deepseek-v4-flash no longer exists on Adaption
G2D = dict(dir="couzin_g2d", models=[G.DS41], src=RES / "couzin_g1", arms=G.G2, calib=[("M2_N10_p0.1", 12)],
           key="consensusA", seed0=600, design="f2")
G.GEXPS["g2d"] = G2D
F.EXPS["g2d"] = G2D


def seed(exp):
    if exp == "g2d":
        src = (ROOT / "scratch" / "couzin_g1_dry") if cz.FAKE else RES / "couzin_g1"
        gate = json.loads((src / "couzin_m0_gate.json").read_text())
        if G.DS41 not in gate.get("passed", []):
            sys.exit(f"{G.DS41} did not pass the G1 M0 gate: no g2d run")
        G2D["src"] = src
    F.seed(exp)


def summary():
    """As couzin_g.summary, with family G2 over g2a, g2d, g2s and g2g."""
    from couzin_eval import holm
    ev = {}
    for e, E in F.EXPS.items():
        f = (ROOT / "scratch" / (E["dir"] + "_dry") if cz.FAKE else RES / E["dir"]) / "couzin_f_eval.json"
        if f.exists():
            ev[e] = json.loads(f.read_text())
    out = dict(experiments=sorted(e for e in ev if e in G.GEXPS), amendment="M-A9: g2a DeepSeek-v4-flash replaced by g2d")
    for fam, exps, pref in (("G1", ("g1",), "sign_"), ("G2", ("g2a", "g2d", "g2s", "g2g"), "F1a")):
        ps = {f"{e}|{m}|{k}": t["p"] for e in exps if e in ev for m, o in ev[e]["models"].items()
              for k, t in o["tests"].items() if isinstance(t, dict) and k.startswith(pref) and "p" in t}
        adj = holm(ps)
        out[fam] = {k: dict(p=ps[k], p_holm=adj[k]) for k in ps}
        if fam == "G1" and ps:
            ts = [ev["g1"]["models"][k.split("|")[1]]["tests"][k.split("|")[2]] for k in ps]
            right = all(F._observed_sign_matches(t) for t in ts)
            sig = sum(v < .05 for v in adj.values())
            out["G1_claim"] = dict(all_signs_right=bool(right), significant_after_holm=sig, tests=len(ps),
                                   supported=bool(right and sig >= len(ps) / 2))
        if fam == "G2" and ps:
            out["G2_count"] = dict(fraction_rejected_after_holm=sum(v < .05 for v in adj.values()), models=len(ps))
    for name, keep in (("G", lambda e: e in G.GEXPS), ("F_and_G", lambda e: True)):
        ins = [a["inside"] for e, x in ev.items() if keep(e) for o in x["models"].values() for a in o["arms"].values()
               if a["obs"] is not None]
        out[f"F0_out_of_sample_coverage_{name}"] = dict(inside=int(sum(ins)), arms=len(ins),
                                                        rate=float(np.mean(ins)) if ins else None)
    f = (ROOT / "scratch" / "couzin_g_summary_dry.json") if cz.FAKE else RES / "couzin_g_summary.json"
    f.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=list(G.GEXPS) + ["all"])
    ap.add_argument("stage", choices=["seed", "calib", "forecast", "pop", "eval", "summary"])
    ap.add_argument("--model")
    a = ap.parse_args()
    if a.exp == "g1" and a.stage == "seed":
        sys.exit("g1 is not seeded: gate, kernel and rules are measured with couzin_followup.py")
    try:
        if a.stage == "seed": seed(a.exp)
        elif a.stage == "calib": F.calib(a.exp, a.model)
        elif a.stage == "forecast": G.forecast(a.exp, a.model)
        elif a.stage == "pop": F.pop(a.exp, a.model)
        elif a.stage == "summary": summary()
        else: G.evaluate(a.exp)
    except fu.QuotaStop as e:
        print(f"=== QUOTA STOP: {e}; no row with an affected decision was written", flush=True)
        os._exit(fu.QUOTA_EXIT)
    if fu.QUOTA.is_set():
        os._exit(fu.QUOTA_EXIT)


if __name__ == "__main__":
    main()
