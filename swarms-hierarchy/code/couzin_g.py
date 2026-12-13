"""Couzin study, amendment M-A6 (refine-logs/COUZIN_G_PREREGISTRATION.md): G1 and G2.

Reuses couzin_f.py (M-A5) unchanged: its seed/calib/pop stages, the stop-on-quota guard and the F0 forecasting method
(label-unfolded tables, frozen model error tau). This file only adds experiments and the stages whose M-A5 versions
are keyed to M-A5 experiment names (forecast, eval, summary).

Experiments (results folder, models, design):
  g1   results/couzin_g1    DeepSeek-v4.1-flash-1017, GLM-5.3-flash (Adaption; never measured before)
                            M4b design: 5 arms x 24 groups. M0 gate, M1 kernel and omega rule are measured first with
                            couzin_followup.py (COUZIN_RESULTS=results/couzin_g1); calibration M2c_obs_nu6 x 8.
  g2a  results/couzin_g2a   DeepSeek-v4-flash, Gemma-26B, Qwen3.5-397B (Adaption)   F2 design: 5 cells x 30 groups
  g2s  results/couzin_g2s   Claude Sonnet (CLI)                                     F2 design: 5 cells x 30 groups
  g2g  results/couzin_g2g   GPT-6-Luna (CLI)                                        F2 design: 5 cells x 30 groups
       G2 is seeded exactly as F2a/F2b were (frozen gate, M1 rows, omega rules and calibration groups of the study
       where the model was measured) plus new M2_N10_p0.1 calibration groups x 12.
Stages: seed | calib | forecast | pop | eval   (python couzin_g.py <exp> <stage> [--model m]);  all summary
"""
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import couzin_f as F
import couzin_followup as fu
import couzin as cz
import couzin_kernel as ck
import couzin_forecast as cf
import couzin_f0 as f0

RES, ROOT = F.RES, F.ROOT
DS41, GLM53 = "adaption:deepseek-v4.1-flash-1017", "adaption:glm-5.3-flash"
GPT = "gpt:gpt-6-luna"
G2 = [(F.arm_of(n, N), 30) for n, N in F.F2_CELLS]
GEXPS = {
    "g1": dict(dir="couzin_g1", models=[DS41, GLM53], src=None, arms=[(a, 24) for a in F.M4B],
               calib=[("M2c_obs_nu6", 8)], key="majA", seed0=700, design="m4b"),
    "g2a": dict(dir="couzin_g2a", models=[F.DS, F.G26, F.Q397], src=RES, arms=G2, calib=[("M2_N10_p0.1", 12)],
                key="consensusA", seed0=600, design="f2"),
    "g2s": dict(dir="couzin_g2s", models=[F.SONNET], src=F.SRC_CLAUDE, arms=G2, calib=[("M2_N10_p0.1", 12)],
                key="consensusA", seed0=600, design="f2"),
    "g2g": dict(dir="couzin_g2g", models=[GPT], src=RES / "couzin_gpt", arms=G2, calib=[("M2_N10_p0.1", 12)],
                key="consensusA", seed0=600, design="f2"),
}
F.EXPS.update(GEXPS)          # couzin_f's D / seed / calib / pop read their settings from F.EXPS

# M-A6 fix (2026-12-13, before any valid Sonnet row): an expired CLI sign-in returns "Failed to authenticate ... Run
# `claude auth login`", which llm.py's quota check did not recognise. The text was then taken as a (non-parsing)
# answer, every decision was invalid and the agent kept its previous choice. Treat sign-in failures as a stop, like a
# usage limit: the flag is set, the guarded call raises QuotaStop and no row with an affected decision is written.
AUTH = ("failed to authenticate", "auth login", "cannot be renewed", "invalid api key", "authentication_error",
        "oauth token has expired")
_quota_check = fu.llm._is_quota_msg


def _is_quota_or_auth(s):
    if _quota_check(s):
        return True
    if any(a in (s or "").lower() for a in AUTH):
        fu.QUOTA.set()
        return True
    return False


fu.llm._is_quota_msg = _is_quota_or_auth
FLAT = 0.05
cz.FAKE_PARAMS.setdefault("deepseek-v4.1", dict(a=0.6, pers=0.8, lab=0.05))   # scripted stand-ins (offline test only)
cz.FAKE_PARAMS.setdefault("glm-5.3", dict(a=1.0, pers=0.6, lab=0.0))


def forecast(exp, model, draws=100, per=100, seed=2029):
    """The F0 method, as couzin_f.forecast: per-label tables, 100 bootstrap draws x 100 groups, point from 4,000
    groups, 90% interval with the frozen tau at the planned number of groups. Write-once per experiment and model."""
    d = F.D(exp); E = GEXPS[exp]
    out = d / f"couzin_f_forecast_{model.split(':')[1].replace('.', '_')}.json"
    if out.exists():
        print(f"{out} exists (write-once)"); return
    meth = json.loads((RES / "couzin_f0_method.json").read_text())
    tau = meth["tau"] if meth["use_tau"] else 0.0
    if cz.FAKE:
        draws, per = 30, 40
    rng = np.random.default_rng(seed)
    om = {model: F.omegas_of(d, model)}
    oms = sorted(set(F.ALL_OMEGAS) | set(om[model]))
    Tl = f0.tables_l(d, model, oms)
    El = f0.estimates_l(Tl); Ed = [f0.estimates_l(Tl, rng) for _ in range(draws)]
    key = E["key"]; arms = {}
    for aid, g in E["arms"]:
        ag, spec = cf.agents_for(aid, model, None, om)
        kw = dict(protocol=spec["protocol"], start=spec["start"])
        dm = [float(f0.simulate_l(ag, {model: e}, per, rng, **kw)[key].mean()) for e in Ed]
        pt = float(f0.simulate_l(ag, {model: El}, 4000, rng, **kw)[key].mean())
        lo, hi = f0.interval(dm, g, tau, rng)
        arms[aid] = dict(groups=g, point=pt, lo=lo, hi=hi, draws=dm)
        print(f"{exp} {model.split(':')[1]} {aid}: {key} {pt:.3f} [{lo:.2f}, {hi:.2f}]", flush=True)
    slopes = {}
    if E["design"] == "m4b":
        for pr in ("sim", "obs"):
            ids = ["M4b_sim_nu0", f"M4b_{pr}_nu12", f"M4b_{pr}_nu24"]
            slopes[pr] = dict(change_0_24=arms[ids[2]]["point"] - arms[ids[0]]["point"],
                              slope=float(np.polyfit([0, 12, 24], [arms[i]["point"] for i in ids], 1)[0]))
    out.write_text(json.dumps(dict(time=time.strftime("%F %T"), exp=exp, model=model, method=meth["tables"], tau=tau,
                                   omegas=om[model], key=key, arms=arms, slopes=slopes), indent=1))
    print(f"forecast written: {out}")


def evaluate(exp):
    """G1: per model x protocol, permutation test (20,000) of the trend in P(minority wins) in the forecast direction
    where the forecast change n_u 0 -> 24 is >= 0.05, else 'flat' (coverage is the test); H6 analogue (observe-first,
    n_u 12 + 24, Wilson upper < .5). G2: logistic regression of consensus on log2 n, log2 N: F1a (b_n + b_N > 0),
    F1b (b_n > 0), F1c (90% CI of b_N within +-0.25). Only models whose arms are all complete are tested (M-A3).
    Holm families are formed across experiments in summary()."""
    from couzin_eval import wilson_upper
    from couzin_forecast import logit_fit
    from scipy.stats import norm
    d = F.D(exp); rng = np.random.default_rng(43); E = GEXPS[exp]; res = dict(models={})
    for f in sorted(d.glob("couzin_f_forecast_*.json")):
        Fc = json.loads(f.read_text()); m = Fc["model"]; key = Fc["key"]
        arms = {}
        for aid, a in Fc["arms"].items():
            v = F._groups(d, m, aid, key)
            arms[aid] = dict(groups=len(v), planned=a["groups"], obs=float(v.mean()) if len(v) else None,
                             point=a["point"], lo=a["lo"], hi=a["hi"],
                             inside=bool(len(v) and a["lo"] <= v.mean() <= a["hi"]))
        complete = all(a["groups"] >= math.ceil(a["planned"] / F.scale()) for a in arms.values())
        o = dict(arms=arms, coverage=f"{sum(a['inside'] for a in arms.values())}/{len(arms)}", complete=complete, tests={})
        if not complete:
            o["tests"]["status"] = "incomplete: no tests"; res["models"][m] = o; continue
        if E["design"] == "f2":
            X, y = [], []
            for n, N in F.F2_CELLS:
                for v in F._groups(d, m, F.arm_of(n, N), "consensusA"):
                    X.append([math.log2(n), math.log2(N), 1.0]); y.append(v)
            X, y = np.array(X), np.array(y)
            b, se = logit_fit(X, y)
            cov = np.linalg.inv(F._info(X, b))
            zs = (b[0] + b[1]) / math.sqrt(cov[0, 0] + cov[1, 1] + 2 * cov[0, 1])
            o["tests"]["F1a_reject_fraction"] = dict(b_n=float(b[0]), b_N=float(b[1]), z=float(zs), p=float(1 - norm.cdf(zs)))
            o["tests"]["F1b_number"] = dict(b_n=float(b[0]), se=float(se[0]), p=float(1 - norm.cdf(b[0] / se[0])))
            ci = [float(b[1] - 1.645 * se[1]), float(b[1] + 1.645 * se[1])]
            o["tests"]["F1c_no_size_effect"] = dict(b_N=float(b[1]), ci90=ci, supported=bool(ci[0] > -.25 and ci[1] < .25))
            o["tests"]["separated_cells"] = [F.arm_of(n, N) for n, N in F.F2_CELLS
                                             if F._groups(d, m, F.arm_of(n, N), "consensusA").mean() in (0.0, 1.0)]
        else:
            for pr in ("sim", "obs"):
                ids = ["M4b_sim_nu0", f"M4b_{pr}_nu12", f"M4b_{pr}_nu24"]
                ch = Fc["slopes"][pr]["change_0_24"]
                levels = [(n, F._groups(d, m, i, "majA")) for n, i in zip((0, 12, 24), ids)]
                if abs(ch) < FLAT:
                    o["tests"][f"sign_{pr}"] = dict(forecast_change=ch, observed={str(n): float(v.mean()) for n, v in levels},
                                                    status="flat forecast: coverage is the test")
                    continue
                direction = 1 if ch > 0 else -1
                o["tests"][f"sign_{pr}"] = dict(forecast_change=ch, observed={str(n): float(v.mean()) for n, v in levels},
                                                p=F._perm(levels, direction, rng))
            w = np.concatenate([F._groups(d, m, "M4b_obs_nu12", "majA"), F._groups(d, m, "M4b_obs_nu24", "majA")])
            o["tests"]["H6_majority_restored"] = dict(rate=float(w.mean()), upper95=wilson_upper(w.sum(), len(w)),
                                                      supported=bool(wilson_upper(w.sum(), len(w)) < .5))
        res["models"][m] = o
    (d / "couzin_f_eval.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float)[:4000])


def summary():
    """Holm family G1 (every G1 sign test) and family G2 (F1a over the five G2 models); the G1 claim (every tested
    change has the forecast sign and at least half are significant after Holm); out-of-sample coverage of the F0
    intervals over the G arms, and over all F + G arms."""
    from couzin_eval import holm
    ev = {}
    for e, E in F.EXPS.items():
        f = (ROOT / "scratch" / (E["dir"] + "_dry") if cz.FAKE else RES / E["dir"]) / "couzin_f_eval.json"
        if f.exists():
            ev[e] = json.loads(f.read_text())
    out = dict(experiments=sorted(e for e in ev if e in GEXPS))
    for fam, exps, pref in (("G1", ("g1",), "sign_"), ("G2", ("g2a", "g2s", "g2g"), "F1a")):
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
    for name, keep in (("G", lambda e: e in GEXPS), ("F_and_G", lambda e: True)):
        ins = [a["inside"] for e, x in ev.items() if keep(e) for o in x["models"].values() for a in o["arms"].values()
               if a["obs"] is not None]
        out[f"F0_out_of_sample_coverage_{name}"] = dict(inside=int(sum(ins)), arms=len(ins),
                                                        rate=float(np.mean(ins)) if ins else None)
    f = (ROOT / "scratch" / "couzin_g_summary_dry.json") if cz.FAKE else RES / "couzin_g_summary.json"
    f.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=list(GEXPS) + ["all"])
    ap.add_argument("stage", choices=["seed", "calib", "forecast", "pop", "eval", "summary"])
    ap.add_argument("--model")
    a = ap.parse_args()
    if a.exp == "g1" and a.stage == "seed":
        sys.exit("g1 is not seeded: gate, kernel and rules are measured with couzin_followup.py")
    try:
        if a.stage == "seed": F.seed(a.exp)
        elif a.stage == "calib": F.calib(a.exp, a.model)
        elif a.stage == "forecast": forecast(a.exp, a.model)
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
