"""Couzin study, follow-ups F1-F4 (amendment M-A5; refine-logs/COUZIN_F_PREREGISTRATION.md).

Uses the frozen engine (couzin.py) unchanged, the stop-on-quota guard of couzin_followup.py, and the F0 forecasting
method (couzin_f0.py: label-unfolded tables, model error tau from results/couzin_f0_method.json).

Experiments (results folder, models, arms):
  f1   results/couzin_f1    Gemma-31B   number against fraction: 11 cells (n informed, N), 60 groups
  f2a  results/couzin_f2a   Qwen3.8-27B F1 core: 5 cells, 30 groups
  f2b  results/couzin_f2b   Claude Haiku (CLI) F1 core: 5 cells, 30 groups
  f3   results/couzin_f3    6 Adaption models: stronger-preference screen; Gemma-31B M4 rerun if a level is strong
  f4a  results/couzin_f4a   Gemma-26B, Qwen3.8-27B   M4b design, out-of-sample sign predictions
  f4b  results/couzin_f4b   Claude Sonnet (CLI)      replication of the reversal: 3 simultaneous arms, fresh seeds
Stages: seed | screen | rules | calib | forecast | pop | eval      (python couzin_f.py <exp> <stage> [--model m])
Commitment variant (F3): encoded as omega + 1000 (e.g. 1006 = B 60, paid only if the agent never leaves its site).
"""
import argparse, json, math, os, sys, threading, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import couzin as cz
import couzin_followup as fu          # stop-on-quota guard (patches llm.call) and scripted stand-ins
import couzin_kernel as ck
import couzin_forecast as cf
import couzin_f0 as f0
from couzin_f0 import lg, sg

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
G31, G26, Q38, Q397, GLM, DS = ("adaption:gemma-4-31b-it", "adaption:gemma-4-26b-a4b-it", "adaption:qwen3.8-27b",
                                "adaption:qwen3.5-397b", "adaption:glm-5.2", "adaption:deepseek-v4-flash")
HAIKU, SONNET = "claude:haiku", "claude:sonnet"
F1_CELLS = [(1, 5), (1, 10), (1, 20), (1, 40), (2, 10), (2, 20), (2, 40), (2, 80), (4, 20), (4, 40), (4, 80)]
F2_CELLS = [(1, 10), (4, 10), (1, 40), (4, 40), (2, 20)]
M4B = ["M4b_sim_nu0", "M4b_sim_nu12", "M4b_sim_nu24", "M4b_obs_nu12", "M4b_obs_nu24"]
F3_ARMS = ["M4_sim_nu0", "M4_sim_nu12", "M4_sim_nu24", "M4_obs_nu12", "M4_obs_nu24", "M4ref_sim_nu0"]
SCREEN_OMEGAS = (0.1, 0.2, 20.0, 60.0, 1006.0)       # new levels (B = 1, 2, 200, 600, 60 with commitment);
                                                     # 0.5, 2, 6 come from the main M1 kernel
ALL_OMEGAS = (0.1, 0.2, 0.5, 2.0, 6.0, 20.0, 60.0, 1006.0)   # order used by the rule (commitment counts as strongest)
F3_MODEL_ORDER = [G31, DS, G26, Q38, Q397, GLM]       # Gemma-31B first, then by cost
COMMIT = 1000.0
SRC_CLAUDE = RES / "couzin_claude"


def arm_of(n, N):
    p = n / N
    return f"M3_N{N}_p{p:g}"


EXPS = {
    "f1": dict(dir="couzin_f1", models=[G31], src=RES, arms=[(arm_of(n, N), 60) for n, N in F1_CELLS], calib=[], key="consensusA", seed0=200),
    "f2a": dict(dir="couzin_f2a", models=[Q38], src=RES, arms=[(arm_of(n, N), 30) for n, N in F2_CELLS],
                calib=[("M2_N10_p0.1", 12)], key="consensusA", seed0=300),
    "f2b": dict(dir="couzin_f2b", models=[HAIKU], src=SRC_CLAUDE, arms=[(arm_of(n, N), 30) for n, N in F2_CELLS],
                calib=[("M2_N10_p0.1", 12)], key="consensusA", seed0=300),
    "f3": dict(dir="couzin_f3", models=[G31, G26, Q38, Q397, GLM, DS], src=RES, arms=[(a, 24) for a in F3_ARMS],
               calib=[("M2c_obs_nu6", 8)], key="majA", pop_models=[G31], seed0=400),
    "f4a": dict(dir="couzin_f4a", models=[G26, Q38], src=RES, arms=[(a, 24) for a in M4B], calib=[("M2c_obs_nu6", 8)], key="majA", seed0=500),
    "f4b": dict(dir="couzin_f4b", models=[SONNET], src=SRC_CLAUDE, arms=[(a, 24) for a in M4B[:3]], calib=[], key="majA",
                seeds=list(range(101, 125))),
}


# ---------------------------------------------------------------- commitment variant: prompt wrapper
_orig_rules = cz.rules


def _rules(story, X, Y, pref_label=None, B=None, aware=False, stated_n=None, claimed=False):
    commit = B is not None and B >= COMMIT * cz.C
    if commit:
        B = int(B - COMMIT * cz.C)
    s = _orig_rules(story, X, Y, pref_label, B, aware, stated_n, claimed)
    if commit:
        s = s.replace(" You do not know what other agents know.",
                      f" You earn this bonus only if you head to {pref_label} in every round, from the first to the last;"
                      f" if you ever head elsewhere, you lose it. You do not know what other agents know.")
    return s


cz.rules = _rules


# ---------------------------------------------------------------- helpers
def D(exp):
    d = RES / EXPS[exp]["dir"]
    if cz.FAKE:
        d = ROOT / "scratch" / (EXPS[exp]["dir"] + "_dry")
    d.mkdir(parents=True, exist_ok=True)
    cz.R = d
    return d


def scale():
    return max(1, int(os.environ.get("DRYF", "1")))


def omegas_of(d, m):
    r = json.loads((d / "couzin_m1_rules.json").read_text())["omega"][m]
    return (r["weak"], r["strong"])


# ---------------------------------------------------------------- stages
def seed(exp):
    """Copy the frozen gate, the M1 kernel rows, the omega rules and the calibration groups of the experiment's
    models from their source study (main study, or the Claude follow-up for Haiku/Sonnet). Write-once per file."""
    E = EXPS[exp]; d = D(exp); src = E["src"]
    g = d / "couzin_m0_gate.json"
    if not g.exists():
        g.write_text((src / "couzin_m0_gate.json").read_text())
    k = d / "couzin_m1_kernel.jsonl"
    if not k.exists():
        k.write_text("".join(l for l in open(src / "couzin_m1_kernel.jsonl") if json.loads(l)["model"] in E["models"]))
    r = d / "couzin_m1_rules.json"
    if not r.exists():
        sr = json.loads((src / "couzin_m1_rules.json").read_text())
        r.write_text(json.dumps(dict(omega={m: sr["omega"][m] for m in E["models"] if m in sr["omega"]},
                                     nonlinearity={m: sr["nonlinearity"].get(m) for m in E["models"]}), indent=1))
    p = d / "couzin_pop.jsonl"
    if not p.exists():
        rows = [l for l in open(src / "couzin_pop.jsonl")
                if json.loads(l)["model"] in E["models"] and json.loads(l)["arm"].startswith(("M2_", "M2c_"))]
        p.write_text("".join(rows))
    print(f"seeded {exp} in {d}")


def screen(exp):
    """F3a: informed cells (round 0; own preferred / other x j = 0..5 at t = 2) at the new levels, 20 draws."""
    d = D(exp); pair = cz.frozen_labels(); out = d / "couzin_m1_kernel.jsonl"
    cells = []
    for w in SCREEN_OMEGAS:
        cells.append(dict(set="F3", role="I", omega=w, t=0, own=None, jA=None))
        cells += [dict(set="F3", role="I", omega=w, t=2, own=o, jA=j) for o in ("A", "B") for j in range(cz.K + 1)]
    done = {(r["model"], r["cell"], r["draw"]) for r in cz.rows(out)}
    jobs = [(m, c, dr) for m in EXPS[exp]["models"] for c in cells for dr in range(20) if (m, cz.cell_id(c), dr) not in done]
    from concurrent.futures import ThreadPoolExecutor
    import random

    def one(job):
        m, c, dr = job
        rng = random.Random(cz.seed_of("f3screen", m, cz.cell_id(c), dr))
        A, Bl = (pair if rng.random() < .5 else pair[::-1])
        lab = {"A": A, "B": Bl, None: None}
        ctx = dict(t=c["t"], pair=pair, own=lab[c["own"]], pref=A, omega=c["omega"],
                   counts={} if c["jA"] is None else {A: c["jA"], Bl: cz.K - c["jA"]})
        ch, raw, n = cz.decide(m, "travel", ctx, "couzin_f3screen", rng)
        cz.append(out, dict(stage="F3", model=m, cell=cz.cell_id(c), draw=dr, **c, A_label=A, raw=raw,
                            choseA=None if ch is None else int(ch == A), calls=n))
    with ThreadPoolExecutor(10) as ex:
        list(ex.map(one, jobs))


def rules(exp):
    """F3 rule over the eight levels (frozen criteria of the main study): strong = the first level, in the order
    0.1, 0.2, 0.5, 2, 6, 20, 60, commitment, with P(stay | own preferred, 0 of 5 there) >= .9; weak = the last level
    BELOW strong with P(follow a 4-of-5 majority away) >= .5. A model is eligible if both exist. The F3b model is
    the first eligible model in the order Gemma-31B, DeepSeek, Gemma-26B, Qwen3.8, Qwen3.5, GLM; none -> no F3b."""
    d = D(exp); f = d / "couzin_f3_rules.json"
    if f.exists():
        print(f"{f} exists (write-once)"); return
    res = {}
    for m in EXPS[exp]["models"]:
        T = f0.fold_tables(f0.tables_l(d, m, ALL_OMEGAS))
        I1 = {w: ck.iso(T["I1"][w]) for w in ALL_OMEGAS if T["I1"][w][:, 1].sum()}   # monotone fit per level
        stay0 = {w: float(v[0]) for w, v in I1.items()}
        follow1 = {w: float(1 - v[1]) for w, v in I1.items()}
        strong = next((w for w in ALL_OMEGAS if stay0.get(w, 0) >= .9), None)
        weak = None if strong is None else next((w for w in ALL_OMEGAS[::-1] if w < strong and follow1.get(w, 0) >= .5), None)
        res[m] = dict(weak=weak, strong=strong, eligible=strong is not None and weak is not None, stay0=stay0, follow1=follow1)
    chosen = next((m for m in F3_MODEL_ORDER if res.get(m, {}).get("eligible")), None)
    rr = json.loads((d / "couzin_m1_rules.json").read_text())
    if chosen:
        rr["omega"][chosen] = dict(weak=res[chosen]["weak"], strong=res[chosen]["strong"], flags=["F3 rule"])
    (d / "couzin_m1_rules.json").write_text(json.dumps(rr, indent=1))
    f.write_text(json.dumps(dict(models=res, f3b_model=chosen), indent=1))
    print(json.dumps(res, indent=1))


def f3_model(d):
    f = d / "couzin_f3_rules.json"
    return json.loads(f.read_text())["f3b_model"] if f.exists() else None


def calib(exp, model):
    d = D(exp)
    if exp == "f3":
        model = f3_model(d)
        if not model:
            print("F3: no eligible model: no calibration"); return
    for aid, g in EXPS[exp]["calib"]:
        cz.run_pop([aid], model, list(range(1001, 1001 + math.ceil(g / scale()))), 4, d / "couzin_pop.jsonl")


def forecast(exp, model, draws=100, per=100, seed=2028):
    """F0 method: per-label tables, 100 bootstrap draws x 100 groups, point from 4,000 groups, 90% interval with
    the frozen tau at the planned number of groups. Write-once per experiment and model."""
    d = D(exp)
    if exp == "f3":
        model = f3_model(d)
        if not model:
            print("F3: no forecast (no eligible model)"); return
    out = d / f"couzin_f_forecast_{model.split(':')[1].replace('.', '_')}.json"
    if out.exists():
        print(f"{out} exists (write-once)"); return
    meth = json.loads((RES / "couzin_f0_method.json").read_text())
    tau = meth["tau"] if meth["use_tau"] else 0.0
    if cz.FAKE:
        draws, per = 30, 40
    rng = np.random.default_rng(seed)
    om = {model: omegas_of(d, model)}
    oms = sorted(set(ALL_OMEGAS) | set(om[model]))
    Tl = f0.tables_l(d, model, oms)
    if meth["tables"] == "unfolded":
        El = f0.estimates_l(Tl); Ed = [f0.estimates_l(Tl, rng) for _ in range(draws)]
        sim = f0.simulate_l
    else:
        P = f0.fold_tables(Tl); El = ck.estimates(P); Ed = [ck.estimates(P, rng) for _ in range(draws)]
        sim = cf.simulate
    key = EXPS[exp]["key"]; arms = {}
    for aid, g in EXPS[exp]["arms"]:
        ag, spec = cf.agents_for(aid, model, None, om)
        kw = dict(protocol=spec["protocol"], start=spec["start"])
        dm = [float(sim(ag, {model: e}, per, rng, **kw)[key].mean()) for e in Ed]
        pt = float(sim(ag, {model: El}, 4000, rng, **kw)[key].mean())
        lo, hi = f0.interval(dm, g, tau, rng)
        arms[aid] = dict(groups=g, point=pt, lo=lo, hi=hi, draws=dm)
        print(f"{exp} {model.split(':')[1]} {aid}: {key} {pt:.3f} [{lo:.2f}, {hi:.2f}]", flush=True)
    slopes = {}
    if key == "majA":
        base = "M4b_sim_nu0" if exp.startswith("f4") else "M4_sim_nu0"
        pre = "M4b" if exp.startswith("f4") else "M4"
        for pr in ("sim", "obs"):
            ids = [base, f"{pre}_{pr}_nu12", f"{pre}_{pr}_nu24"]
            if all(i in arms for i in ids):
                slopes[pr] = dict(change_0_24=arms[ids[2]]["point"] - arms[ids[0]]["point"],
                                  slope=float(np.polyfit([0, 12, 24], [arms[i]["point"] for i in ids], 1)[0]))
    out.write_text(json.dumps(dict(time=time.strftime("%F %T"), exp=exp, model=model, method=meth["tables"], tau=tau,
                                   omegas=om[model], key=key, arms=arms, slopes=slopes), indent=1))
    print(f"forecast written: {out}")


def pop(exp, model):
    d = D(exp)
    if exp == "f3":
        model = f3_model(d)
        if not model:
            print("F3: no populations (no eligible model)"); return
    seeds_all = EXPS[exp].get("seeds")
    for aid, g in EXPS[exp]["arms"]:
        n = math.ceil(g / scale())
        s0 = EXPS[exp].get("seed0", 0)                      # fresh seeds: never those of the main study
        seeds = (seeds_all or list(range(s0 + 1, s0 + g + 1)))[:n]
        cz.run_pop([aid], model, seeds, 6, d / "couzin_pop.jsonl")


# ---------------------------------------------------------------- evaluation
def _groups(d, model, aid, key):
    return np.array([r["out"][key] for r in cz.rows(d / "couzin_pop.jsonl") if r["model"] == model and r["arm"] == aid], float)


def _perm(levels, direction, rng, perms=20000):
    nu = np.concatenate([np.full(len(v), n, float) for n, v in levels]); y = np.concatenate([v for _, v in levels])
    c = nu - nu.mean(); T = float(c @ y)
    P = np.array([c @ rng.permutation(y) for _ in range(perms)])
    return float((np.sum(direction * P >= direction * T) + 1) / (perms + 1))


def evaluate(exp):
    from couzin_eval import holm, wilson_upper
    from couzin_forecast import logit_fit
    from scipy.stats import norm, binomtest
    d = D(exp); rng = np.random.default_rng(41); E = EXPS[exp]; res = dict(models={})
    for f in sorted(d.glob("couzin_f_forecast_*.json")):
        F = json.loads(f.read_text()); m = F["model"]; key = F["key"]
        arms = {}
        for aid, a in F["arms"].items():
            v = _groups(d, m, aid, key)
            arms[aid] = dict(groups=len(v), planned=a["groups"], obs=float(v.mean()) if len(v) else None,
                             point=a["point"], lo=a["lo"], hi=a["hi"],
                             inside=bool(len(v) and a["lo"] <= v.mean() <= a["hi"]))
        complete = all(a["groups"] >= math.ceil(a["planned"] / scale()) for a in arms.values())
        o = dict(arms=arms, coverage=f"{sum(a['inside'] for a in arms.values())}/{len(arms)}", complete=complete, tests={})
        if not complete:
            o["tests"]["status"] = "incomplete: no tests"; res["models"][m] = o; continue
        if exp in ("f1", "f2a", "f2b"):
            X, y = [], []
            cells = F1_CELLS if exp == "f1" else F2_CELLS
            for n, N in cells:
                for v in _groups(d, m, arm_of(n, N), "consensusA"):
                    X.append([math.log2(n), math.log2(N), 1.0]); y.append(v)
            X, y = np.array(X), np.array(y)
            b, se = logit_fit(X, y)
            cov = np.linalg.inv(_info(X, b))
            zs = (b[0] + b[1]) / math.sqrt(cov[0, 0] + cov[1, 1] + 2 * cov[0, 1])
            o["tests"]["F1a_reject_fraction"] = dict(b_n=float(b[0]), b_N=float(b[1]), z=float(zs), p=float(1 - norm.cdf(zs)))
            o["tests"]["F1b_number"] = dict(b_n=float(b[0]), se=float(se[0]), p=float(1 - norm.cdf(b[0] / se[0])))
            ci = [float(b[1] - 1.645 * se[1]), float(b[1] + 1.645 * se[1])]
            o["tests"]["F1c_no_size_effect"] = dict(b_N=float(b[1]), ci90=ci, supported=bool(ci[0] > -.25 and ci[1] < .25))
            if exp == "f1":                       # H1 re-test: log2 N with fixed-p effects over the diagonals
                ps = sorted({n / N for n, N in cells})
                X2 = np.array([[math.log2(N)] + [float(abs(n / N - q) < 1e-9) for q in ps]
                               for n, N in cells for _ in _groups(d, m, arm_of(n, N), "consensusA")])
                b2, se2 = logit_fit(X2, y)
                o["tests"]["H1_retest"] = dict(slope=float(b2[0]), se=float(se2[0]), p=float(1 - norm.cdf(b2[0] / se2[0])))
        elif exp in ("f4a", "f4b", "f3"):
            pre, base = ("M4", "M4_sim_nu0") if exp == "f3" else ("M4b", "M4b_sim_nu0")
            for pr in ("sim", "obs"):
                ids = [base, f"{pre}_{pr}_nu12", f"{pre}_{pr}_nu24"]
                if pr not in F["slopes"] or not all(i in arms for i in ids):
                    continue
                ch = F["slopes"][pr]["change_0_24"]
                levels = [(n, _groups(d, m, i, "majA")) for n, i in zip((0, 12, 24), ids)]
                if abs(ch) < .05:
                    o["tests"][f"sign_{pr}"] = dict(forecast_change=ch, status="flat forecast: coverage is the test")
                    continue
                direction = 1 if ch > 0 else -1
                o["tests"][f"sign_{pr}"] = dict(forecast_change=ch, observed={str(n): float(v.mean()) for n, v in levels},
                                                p=_perm(levels, direction, rng))
            if exp == "f3":
                v = _groups(d, m, "M4_sim_nu0", "majA")
                o["tests"]["P4_minority_dictates"] = dict(rate=float(v.mean()), p=float(binomtest(int(round(v.sum())), len(v), .5, alternative="greater").pvalue))
                w = np.concatenate([_groups(d, m, "M4_obs_nu12", "majA"), _groups(d, m, "M4_obs_nu24", "majA")])
                o["tests"]["H6_majority_restored"] = dict(rate=float(w.mean()), upper95=wilson_upper(w.sum(), len(w)),
                                                          supported=bool(wilson_upper(w.sum(), len(w)) < .5))
        res["models"][m] = o
    fam = {f"{m}|{k}": t["p"] for m, o in res["models"].items() for k, t in o["tests"].items()
           if isinstance(t, dict) and "p" in t and (k.startswith("sign_") or k.startswith("F1a"))}
    for k, v in holm(fam).items():
        m, t = k.split("|"); res["models"][m]["tests"][t]["p_holm"] = v
    if exp == "f3":
        res["screen"] = json.loads((d / "couzin_f3_rules.json").read_text()) if (d / "couzin_f3_rules.json").exists() else None
    (d / "couzin_f_eval.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float)[:4000])


def summary():
    """Cross-experiment results: Holm over all F4 sign tests (f4a + f4b) and over the F2 F1a tests (f2a + f2b);
    the F4 summary claim; out-of-sample coverage of the F0 intervals over every F arm."""
    from couzin_eval import holm
    ev = {}
    for e in EXPS:
        f = (ROOT / "scratch" / (EXPS[e]["dir"] + "_dry") if cz.FAKE else RES / EXPS[e]["dir"]) / "couzin_f_eval.json"
        if f.exists():
            ev[e] = json.loads(f.read_text())
    out = dict(experiments=sorted(ev))
    for fam, exps, pref in (("F4", ("f4a", "f4b"), "sign_"), ("F2", ("f2a", "f2b"), "F1a")):
        ps = {f"{e}|{m}|{k}": t["p"] for e in exps if e in ev for m, o in ev[e]["models"].items()
              for k, t in o["tests"].items() if isinstance(t, dict) and k.startswith(pref) and "p" in t}
        adj = holm(ps)
        out[fam] = {k: dict(p=ps[k], p_holm=adj[k]) for k in ps}
        if fam == "F4" and ps:
            signs = [ev[e.split("|")[0]]["models"][e.split("|")[1]]["tests"][e.split("|")[2]] for e in ps]
            right = all(_observed_sign_matches(t) for t in signs)
            out["F4_claim"] = dict(all_signs_right=right, significant_after_holm=sum(v < .05 for v in adj.values()),
                                   tests=len(ps), supported=bool(right and sum(v < .05 for v in adj.values()) >= len(ps) / 2))
    inside = [a["inside"] for e in ev.values() for o in e["models"].values() for a in o["arms"].values() if a["obs"] is not None]
    out["F0_out_of_sample_coverage"] = dict(inside=int(sum(inside)), arms=len(inside),
                                            rate=float(np.mean(inside)) if inside else None)
    f = (ROOT / "scratch" / "couzin_f_summary_dry.json") if cz.FAKE else RES / "couzin_f_summary.json"
    f.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


def _observed_sign_matches(t):
    o = t.get("observed")
    if not o:
        return True
    return np.sign(o["24"] - o["0"]) == np.sign(t["forecast_change"])


def _info(X, b):
    p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30))); W = p * (1 - p)
    return X.T @ (X * W[:, None]) + 1e-6 * np.eye(X.shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=list(EXPS) + ["all"]); ap.add_argument("stage", choices=["seed", "screen", "rules", "calib", "forecast", "pop", "eval", "summary"])
    ap.add_argument("--model")
    a = ap.parse_args()
    try:
        if a.stage == "seed": seed(a.exp)
        elif a.stage == "screen": screen(a.exp)
        elif a.stage == "rules": rules(a.exp)
        elif a.stage == "calib": calib(a.exp, a.model)
        elif a.stage == "forecast": forecast(a.exp, a.model)
        elif a.stage == "pop": pop(a.exp, a.model)
        elif a.stage == "summary": summary()
        else: evaluate(a.exp)
    except fu.QuotaStop as e:
        print(f"=== QUOTA STOP: {e}; no row with an affected decision was written", flush=True)
        os._exit(fu.QUOTA_EXIT)
    if fu.QUOTA.is_set():
        os._exit(fu.QUOTA_EXIT)


if __name__ == "__main__":
    main()
