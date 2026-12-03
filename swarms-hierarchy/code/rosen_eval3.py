"""Evaluation of the Rosen phase 3 stages (refine-logs/ROSEN_PHASE3_PREREGISTRATION.md) -> results/rosen_p3_eval.json.
Usage: rosen_eval3.py [--B 2000]"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
import rosen, rosen_p2, rosen_p3, rosen_forecast2 as f2, rosen_replay
from rosen import metrics
from rosen_forecast import arm_key
from rosen_eval import perm_greater, holm
from rosen_eval2 import load, by_arm, mean, logit_f50, step_vs_line, GEMMA

R = rosen.R
GLM = "adaption:glm-5.2"
KERNELS = ("K1", "K2", "K3", "K4")


def strat_diff(a, b, B, rng, sign=1):
    """a, b: lists of (stratum, y). Statistic sign * (mean a - mean b), averaged over strata present in both;
    labels permuted within stratum. One-sided p for the statistic > 0; also returns a two-sided p."""
    st = defaultdict(lambda: ([], []))
    for s, y in a:
        st[s][0].append(y)
    for s, y in b:
        st[s][1].append(y)
    st = {s: v for s, v in st.items() if v[0] and v[1]}

    def stat(groups):
        return sign * float(np.mean([np.mean(x) - np.mean(y) for x, y in groups.values()]))
    obs = stat(st); perm = []
    for _ in range(B):
        pg = {}
        for s, (x, y) in st.items():
            z = rng.permutation(x + y); pg[s] = (list(z[:len(x)]), list(z[len(x):]))
        perm.append(stat(pg))
    perm = np.array(perm)
    return dict(diff=obs, p=float((1 + np.sum(perm >= obs - 1e-12)) / (B + 1)),
                p_two_sided=float((1 + np.sum(np.abs(perm) >= abs(obs) - 1e-12)) / (B + 1)), strata=sorted(st))


def mcnemar(x_only, y_only, alternative):
    n = x_only + y_only
    return dict(x_only=x_only, y_only=y_only, p=float(binomtest(x_only, n, 0.5, alternative=alternative).pvalue) if n else None)


# ------------------------------------------------------------------------------------------------ R7

def score(fc, pops):
    """Observed arm means against a forecast: {(arm, metric): inside}, n, median abs error per metric."""
    arms = by_arm(pops, lambda r: arm_key(r["arm"], r["m"], r["F"]))
    ins, err = {}, defaultdict(list)
    for k, recs in arms.items():
        ms = [metrics(r) for r in recs]
        for mt in rosen_p3.SCORED:
            obs = mean([x[mt] for x in ms]); f = fc.get(k, {}).get(mt)
            if f is None or np.isnan(obs):
                continue
            ins[(k, mt)] = f["lo"] - 1e-9 <= obs <= f["hi"] + 1e-9
            err[mt].append(abs(f["point"] - obs))
    return ins, {mt: float(np.median(v)) for mt, v in err.items()}


def sec_r7(B, rng):
    pp = R / "rosen_r7_predictions.json"; pops = load("rosen_r7_pop.jsonl")
    if not (pp.exists() and pops):
        return None
    pred = json.load(open(pp))
    out = dict(pred_sha=pred["sha256"], calls=pred["calls"], models={})
    disc = defaultdict(lambda: [0, 0])                     # (x, y) -> [x inside only, y inside only], pooled
    for mod in pred["K1"]:
        rr = [r for r in pops if r["model"] == mod]
        res = {}; flags = {}
        for k in KERNELS:
            flags[k], err = score(pred[k][mod], rr)
            res[k] = dict(inside=int(sum(flags[k].values())), n=len(flags[k]), median_abs_err=err)
        for x, y in (("K2", "K1"), ("K3", "K2"), ("K4", "K2")):
            for key in flags[x]:
                if key in flags[y]:
                    disc[(x, y)][0] += flags[x][key] and not flags[y][key]
                    disc[(x, y)][1] += flags[y][key] and not flags[x][key]
        res["F2b_K2_at_least_75pct"] = bool(res["K2"]["n"] and res["K2"]["inside"] >= 0.75 * res["K2"]["n"])
        res["ceiling"] = ceiling(mod, rr, rng)
        out["models"][mod] = res
    out["F2a_K2_vs_K1"] = mcnemar(*disc[("K2", "K1")], alternative="greater")
    c3 = mcnemar(*disc[("K3", "K2")], alternative="two-sided"); c4 = mcnemar(*disc[("K4", "K2")], alternative="two-sided")
    out["F2c"] = dict(K3_vs_K2=c3, K4_vs_K2=c4, holm=holm(dict(K3=c3["p"], K4=c4["p"])))
    return out


def ceiling(mod, rr, rng, B=100):
    """Descriptive: the simulator fitted on real decisions of half the R7 seeds, forecasting the other half."""
    th1 = rosen_p3.k1_theta(mod)
    seeds = sorted({r["seed"] for r in rr}); h1, h2 = seeds[: len(seeds) // 2], seeds[len(seeds) // 2:]
    k = n = 0
    for fit_s, test_s in ((h1, h2), (h2, h1)):
        units = []
        for r in rr:
            if r["seed"] in fit_s:
                units.append(dict(decisions=rosen_replay.decisions([r])))
        fc = rosen_p3.forecast_units(units, th1, B, rosen_p3.R7_ARMS, test_s, seed0=int(rng.integers(2 ** 31)))
        ins, _ = score(fc, [r for r in rr if r["seed"] in test_s])
        k += sum(ins.values()); n += len(ins)
    return dict(inside=int(k), n=int(n))


# ------------------------------------------------------------------------------------------------ R8-R11

def f50_shift(a, b, B, rng):
    fa, ba = logit_f50(a, B, rng); fb, bb = logit_f50(b, B, rng)
    sh = ba - bb; sh = sh[np.isfinite(sh)]
    return dict(F50=fa, F50_ref=fb, shift=fa - fb,
                ci95=[float(np.percentile(sh, 2.5)), float(np.percentile(sh, 97.5))] if len(sh) else None)


def arm_means(pops, keyf, ks=("dol", "build_rate", "benches", "points")):
    return {str(k): {m: mean([metrics(r)[m] for r in v]) for m in ks} for k, v in sorted(by_arm(pops, keyf).items())}


def sec_r8(B, rng):
    p8 = [r for r in load("rosen_r8_pop.jsonl") if r["model"] == GEMMA]
    if not p8:
        return None
    a = [r for r in p8 if r.get("variant") == "arr2"]
    b = [r for r in p8 if r.get("variant") == "percap"]
    n8 = [r for r in load("rosen_r2_pop.jsonl") if r["model"] == GEMMA and r["arm"] == "team" and r["m"] == 2.0 and r["F"] <= 9]
    n16 = [r for r in load("rosen_r5_pop.jsonl") if r["model"] == GEMMA and r.get("N") == 16 and r["F"] <= 9]
    out = {}
    if a:
        out["R8a_arr2_vs_N8"] = f50_shift(a, n8, B, rng)
        out["R8a_arr2_vs_N8"]["supported"] = bool(out["R8a_arr2_vs_N8"]["ci95"] and out["R8a_arr2_vs_N8"]["ci95"][0] > 0)
        out["R8a_means"] = arm_means(a, lambda r: r["F"])
    if b:
        out["R8b_percap_vs_N16"] = f50_shift(b, n16, B, rng)
        out["R8b_percap_vs_N16"]["supported"] = bool(out["R8b_percap_vs_N16"]["ci95"] and out["R8b_percap_vs_N16"]["ci95"][1] < 0)
        out["R8b_means"] = arm_means(b, lambda r: r["F"])
    return out


def battery(name):
    rows = load(name)
    return {mod: {c: mean([r["correct"] for r in rows if r["model"] == mod and r["cond"] == c]) for c in ("table", "none")}
            for mod in sorted({r["model"] for r in rows})}


def sec_r9(B, rng):
    p9 = [r for r in load("rosen_r9_pop.jsonl") if r["model"] == GEMMA]
    if not p9:
        return None
    orig = [r for r in load("rosen_r6_pop.jsonl") if r["model"] == GEMMA and r["F"] in (5, 7, 9)] + \
           [r for r in p9 if r.get("variant") == "notebook"]
    neu = [r for r in p9 if r.get("variant") == "notebook_neutral"]
    sta = [r for r in p9 if r.get("variant") == "notebook_stated"]
    br = lambda pops: [(r["F"], metrics(r)["build_rate"]) for r in pops]
    a = strat_diff(br(neu), br(orig), B, rng)               # H9a two-sided
    b = strat_diff(br(orig), br(sta), B, rng)               # H9b one-sided: stated builds less than original
    out = dict(H9a_neutral_vs_original=a, H9b_stated_below_original=b,
               holm=holm(dict(a=a["p_two_sided"], b=b["p"])),
               batteries=dict(original=battery("rosen_r6_acc_code.jsonl"), neutral=battery("rosen_r9_acc_neutral.jsonl"),
                              stated=battery("rosen_r9_acc_stated.jsonl")),
               means={w: arm_means(p, lambda r: r["F"]) for w, p in (("original", orig), ("neutral", neu), ("stated", sta))})
    for w, p in (("original", orig), ("neutral", neu), ("stated", sta)):
        if p:
            out.setdefault("F50", {})[w] = logit_f50(p, 0, rng)[0]
    return out


def sec_r10(B, rng):
    sal = [r for r in load("rosen_r10_pop.jsonl") if r["model"] == GEMMA]
    if not sal:
        return None
    std = [r for r in load("rosen_r3_pop.jsonl") if r["model"] == GEMMA and r["J"] == 4 and r["c"] in (0.0, 2.0)]
    g = lambda pops, c, k: [rosen_p2.bm_metrics(r)[k] for r in pops if r["c"] == c]
    a = perm_greater(g(std, 2.0, "handoff_share"), g(sal, 2.0, "handoff_share"), B, rng)    # salient hands off less
    b = perm_greater(g(sal, 2.0, "dol"), g(std, 2.0, "dol"), B, rng)                        # salient specializes more
    c0 = perm_greater(g(sal, 0.0, "handoff_share"), g(std, 0.0, "handoff_share"), B, rng)
    quiz = load("rosen_r10_quiz.jsonl")
    return dict(H10a_handoff_lower=a, H10b_dol_higher=b, holm=holm(dict(a=a["p"] if a else None, b=b["p"] if b else None)),
                control_c0_handoff=c0,
                means={f"{w}|c={c}": {k: mean(g(p, c, k)) for k in ("dol", "handoff_share", "fees", "jobs_done")}
                       for w, p in (("standard", std), ("salient", sal)) for c in (0.0, 2.0)},
                quiz={it: mean([r["correct"] for r in quiz if r["item"] == it]) for it in sorted({r["item"] for r in quiz})})


def sec_r11(B, rng):
    on = [r for r in load("rosen_r11_pop.jsonl") if r["model"] == GLM]
    if not on:
        return None
    off = [r for r in load("rosen_r2_pop.jsonl") if r["model"] == GLM and r["arm"] == "team" and r["m"] == 2.0 and r["F"] in (3, 7)]
    key = lambda r: (r["F"], r["seed"]); omap = {key(r): r for r in off}
    a = perm_greater([metrics(r)["build_rate"] for r in on], [metrics(r)["build_rate"] for r in off], B, rng)
    d = [metrics(r)["points"] - metrics(omap[key(r)])["points"] for r in on if key(r) in omap]
    b = dict(mean_diff=mean(d), n=len(d), p=float(wilcoxon(d, alternative="greater").pvalue) if len(d) > 5 and any(d) else None)
    return dict(H11a_build_higher=a, H11b_points_higher=b, holm=holm(dict(a=a["p"] if a else None, b=b["p"])),
                means=dict(on=arm_means(on, lambda r: r["F"], ("dol", "build_rate", "benches", "points", "invalid_rate")),
                           off=arm_means(off, lambda r: r["F"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(13)
    out = {}
    for name, f in (("R7", sec_r7), ("R8", sec_r8), ("R9", sec_r9), ("R10", sec_r10), ("R11", sec_r11)):
        res = f(a.B, rng)
        if res is not None:
            out[name] = res
            print("==", name, json.dumps(res, default=float)[:900], flush=True)
    json.dump(out, open(R / "rosen_p3_eval.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
