"""Couzin study, amendment M-A8 (refine-logs/COUZIN_G4_PREREGISTRATION.md): G4, the F3b design on the two models that
G3 (M-A7) found eligible: a strong minority (4 agents, the model's G3 strong level) against a weak majority (7 agents,
its G3 weak level), with 0, 12 or 24 uninformed agents.

Reuses couzin_f.py (M-A5) unchanged (seed, calibration, F0 forecast, populations, permutation test, commitment prompt)
and couzin_g.py (M-A6) unchanged (sign-in stop). Experiments:
  g4h  results/couzin_g4h   Claude Haiku   seeded from G3 (results/couzin_g3h): weak 0.5, strong = commitment (1006)
  g4g  results/couzin_g4g   GPT-6-Luna     seeded from G3 (results/couzin_g3g): weak 0.1, strong 2
Arms (F3b): M4_sim_nu0 / 12 / 24, M4_obs_nu12 / 24, M4ref_sim_nu0 (4 strong against 7 strong), 24 groups each, seeds
801-824; calibration M2c_obs_nu6 x 8 at the G3 levels (seeds 1001-1008).
Stages: seed | calib | forecast | pop | eval   (python couzin_g4.py <exp> <stage> [--model m]);  all summary
"""
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import couzin_g as G            # applies the M-A6 sign-in stop and registers the G experiments
import couzin_f as F
import couzin_followup as fu
import couzin as cz

RES, ROOT = F.RES, F.ROOT
G4 = {
    "g4h": dict(dir="couzin_g4h", models=[F.HAIKU], src=RES / "couzin_g3h", arms=[(a, 24) for a in F.F3_ARMS],
                calib=[("M2c_obs_nu6", 8)], key="majA", seed0=800),
    "g4g": dict(dir="couzin_g4g", models=[G.GPT], src=RES / "couzin_g3g", arms=[(a, 24) for a in F.F3_ARMS],
                calib=[("M2c_obs_nu6", 8)], key="majA", seed0=800),
}
F.EXPS.update(G4)
FLAT = 0.05
SIGN_IDS = {pr: ["M4_sim_nu0", f"M4_{pr}_nu12", f"M4_{pr}_nu24"] for pr in ("sim", "obs")}


def src_dir(exp):
    """G3 folder the experiment is seeded from (its dry-run copy in DRY mode)."""
    s = G4[exp]["src"]
    return (ROOT / "scratch" / (s.name + "_dry")) if cz.FAKE else s


def seed(exp):
    """F.seed (gate, M1 rows incl. the G3 screen rows, rules, M2/M2c groups), then set the model's weak and strong
    levels to its G3 levels. Refuses a model that G3 did not find eligible. Write-once."""
    E = G4[exp]; m = E["models"][0]
    scr = json.loads((src_dir(exp) / "couzin_f3_rules.json").read_text())["models"][m]
    if not scr["eligible"]:
        sys.exit(f"{m} is not eligible in G3: no G4 run")
    E["src"] = src_dir(exp)              # F.seed copies from E["src"]
    F.seed(exp)
    d = F.D(exp); f = d / "couzin_m1_rules.json"
    rr = json.loads(f.read_text())
    if "G3 rule" not in rr["omega"][m].get("flags", []):
        rr["omega"][m] = dict(weak=scr["weak"], strong=scr["strong"], flags=["G3 rule"],
                              main=dict(weak=rr["omega"][m]["weak"], strong=rr["omega"][m]["strong"]))
        f.write_text(json.dumps(rr, indent=1))
    print(f"{exp}: {m} weak {rr['omega'][m]['weak']}, strong {rr['omega'][m]['strong']}")


def evaluate(exp):
    """Per model: coverage of every arm; P4 (simultaneous, n_u = 0: P(minority wins) > .5, exact binomial); sign per
    protocol (permutation test of the trend over n_u 0, 12, 24 in the forecast direction where the forecast change is
    >= 0.05, else 'flat'); H6 analogue (observe-first, n_u 12 + 24 pooled, Wilson upper 95% < .5); the reference arm
    (4 strong against 7 strong) and the model's earlier M4b arms at the main levels, descriptive. Holm in summary()."""
    from couzin_eval import wilson_upper
    from scipy.stats import binomtest
    d = F.D(exp); rng = np.random.default_rng(44); res = dict(models={})
    for f in sorted(d.glob("couzin_f_forecast_*.json")):
        Fc = json.loads(f.read_text()); m = Fc["model"]; key = Fc["key"]
        arms = {}
        for aid, a in Fc["arms"].items():
            v = F._groups(d, m, aid, key)
            arms[aid] = dict(groups=len(v), planned=a["groups"], obs=float(v.mean()) if len(v) else None,
                             point=a["point"], lo=a["lo"], hi=a["hi"],
                             inside=bool(len(v) and a["lo"] <= v.mean() <= a["hi"]))
        complete = all(a["groups"] >= math.ceil(a["planned"] / F.scale()) for a in arms.values())
        o = dict(omegas=Fc["omegas"], arms=arms, coverage=f"{sum(a['inside'] for a in arms.values())}/{len(arms)}",
                 complete=complete, tests={})
        if not complete:
            o["tests"]["status"] = "incomplete: no tests"; res["models"][m] = o; continue
        v = F._groups(d, m, "M4_sim_nu0", "majA")
        o["tests"]["P4_minority_dictates"] = dict(rate=float(v.mean()), wins=int(round(v.sum())), groups=len(v),
                                                  p=float(binomtest(int(round(v.sum())), len(v), .5, alternative="greater").pvalue))
        for pr, ids in SIGN_IDS.items():
            ch = Fc["slopes"][pr]["change_0_24"]
            levels = [(n, F._groups(d, m, i, "majA")) for n, i in zip((0, 12, 24), ids)]
            t = dict(forecast_change=ch, observed={str(n): float(x.mean()) for n, x in levels})
            if abs(ch) < FLAT:
                t["status"] = "flat forecast: coverage is the test"
            else:
                t["p"] = F._perm(levels, 1 if ch > 0 else -1, rng)
            o["tests"][f"sign_{pr}"] = t
        w = np.concatenate([F._groups(d, m, "M4_obs_nu12", "majA"), F._groups(d, m, "M4_obs_nu24", "majA")])
        o["tests"]["H6_majority_restored"] = dict(rate=float(w.mean()), upper95=wilson_upper(w.sum(), len(w)),
                                                  supported=bool(wilson_upper(w.sum(), len(w)) < .5))
        ref = F._groups(d, m, "M4ref_sim_nu0", "majA")
        o["reference_4strong_vs_7strong"] = dict(rate=float(ref.mean()), groups=len(ref))
        old = RES / ("couzin_claude" if m.startswith("claude:") else "couzin_gpt") / "couzin_pop.jsonl"
        if old.exists() and not cz.FAKE:
            o["main_levels_M4b"] = {a: float(F._groups(old.parent, m, a, "majA").mean()) for a in F.M4B}
        res["models"][m] = o
    (d / "couzin_f_eval.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float)[:4000])


def summary():
    """Holm family G4-P4 (P4 over the models) and family G4-sign (every G4 sign test); the sign claim (every tested
    change has the forecast sign and at least half are significant after Holm); F0 coverage over the G4 arms and over
    all F + G + G4 arms."""
    from couzin_eval import holm
    ev = {}
    for e, E in F.EXPS.items():
        f = (ROOT / "scratch" / (E["dir"] + "_dry") if cz.FAKE else RES / E["dir"]) / "couzin_f_eval.json"
        if f.exists():
            ev[e] = json.loads(f.read_text())
    out = dict(experiments=sorted(e for e in ev if e in G4))
    for fam, pref in (("G4_P4", "P4"), ("G4_sign", "sign_")):
        ps = {f"{e}|{m}|{k}": t["p"] for e in G4 if e in ev for m, o in ev[e]["models"].items()
              for k, t in o["tests"].items() if isinstance(t, dict) and k.startswith(pref) and "p" in t}
        adj = holm(ps)
        out[fam] = {k: dict(p=ps[k], p_holm=adj[k]) for k in ps}
        if fam == "G4_sign" and ps:
            ts = [ev[k.split("|")[0]]["models"][k.split("|")[1]]["tests"][k.split("|")[2]] for k in ps]
            sig = sum(v < .05 for v in adj.values())
            out["G4_sign_claim"] = dict(all_signs_right=bool(all(F._observed_sign_matches(t) for t in ts)),
                                        significant_after_holm=sig, tests=len(ps),
                                        supported=bool(all(F._observed_sign_matches(t) for t in ts) and sig >= len(ps) / 2))
    for name, keep in (("G4", lambda e: e in G4), ("F_G_G4", lambda e: True)):
        ins = [a["inside"] for e, x in ev.items() if keep(e) for o in x["models"].values() for a in o["arms"].values()
               if a["obs"] is not None]
        out[f"F0_out_of_sample_coverage_{name}"] = dict(inside=int(sum(ins)), arms=len(ins),
                                                        rate=float(np.mean(ins)) if ins else None)
    f = (ROOT / "scratch" / "couzin_g4_summary_dry.json") if cz.FAKE else RES / "couzin_g4_summary.json"
    f.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=list(G4) + ["all"])
    ap.add_argument("stage", choices=["seed", "calib", "forecast", "pop", "eval", "summary"])
    ap.add_argument("--model")
    a = ap.parse_args()
    try:
        if a.stage == "seed": seed(a.exp)
        elif a.stage == "calib": F.calib(a.exp, a.model)
        elif a.stage == "forecast": F.forecast(a.exp, a.model, seed=2030)
        elif a.stage == "pop": F.pop(a.exp, a.model)
        elif a.stage == "summary": summary()
        else: evaluate(a.exp)
    except fu.QuotaStop as e:
        print(f"=== QUOTA STOP: {e}; no row with an affected decision was written", flush=True)
        os._exit(fu.QUOTA_EXIT)
    if fu.QUOTA.is_set():
        os._exit(fu.QUOTA_EXIT)


if __name__ == "__main__":
    main()
