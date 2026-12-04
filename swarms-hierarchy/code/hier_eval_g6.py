"""Evaluation of G6 (phase 2, market discipline): hypotheses D1a, D1b, D2 (x2), D3, D4 with Holm; drift check;
welfare loss per cell; forecast coverage. Reads results/hier_g1_kernel.jsonl (g1e = base, g6e = S/D/DS),
hier_g2_pop.jsonl (base populations), hier_g6_pop.jsonl, hier_bench_pop.jsonl, hier_kernels.json,
hier_g6_freeze.json -> results/hier_eval_g6.json.
  hier_eval_g6.py [--draws 10000]
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import office as O
from hier_eval import signflip, holm

R = O.R
BEST_PLANNER = "adaption:gemma-4-31b-it"
QS = (0.1, 0.3, 0.5, 0.7, 0.9)


def load(name):
    p = R / f"hier_{name}_pop.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []


def kernel_stats(rows):
    """gap[c][m] = follow(fit good) - follow(fit poor); slope[c][m] = OLS slope of following on planner record
    quality (bins 0.1..0.9, 'new' left out)."""
    gap, slope = defaultdict(dict), defaultdict(dict)
    by = defaultdict(list)
    for r in rows:
        by[(r["cond"], r["model"])].append(r)
    for (c, m), rs in by.items():
        g = [r["follow"] for r in rs if r["fit"] == "good"]; p = [r["follow"] for r in rs if r["fit"] == "poor"]
        gap[c][m] = float(np.mean(g) - np.mean(p)) if g and p else float("nan")
        xs = [float(r["q"]) for r in rs if r["q"] != "new"]; ys = [float(r["follow"]) for r in rs if r["q"] != "new"]
        slope[c][m] = float(np.polyfit(xs, ys, 1)[0]) if len(set(xs)) > 1 else float("nan")
    return gap, slope


def factorial(stat, on, off):
    ms = sorted(set.intersection(*[set(stat[c]) for c in on + off]))
    return float(np.mean([np.mean([stat[c][m] for c in on]) - np.mean([stat[c][m] for c in off]) for m in ms]))


def fit_gap_pop(p, skill):
    """Population-level discipline: share of held assignments followed when the first assigned task's kind is one
    the worker's model is at least averagely good at (G1a skill), minus when it is not."""
    f, nf = [], []
    for h in p["history"][5:]:
        for a, act in h["acts"].items():
            if act[0] != "do" or len(act) < 7 or not act[6]:
                continue
            m = p["seats"][a]
            sk = skill[m]; kind = act[6][0][1]
            (f if sk[kind] >= np.mean(list(sk.values())) else nf).append(act[4] is not None)
    return float(np.mean(f) - np.mean(nf)) if f and nf else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=10000)
    a = ap.parse_args()
    rng = np.random.default_rng(66)
    K = json.load(open(R / "hier_kernels.json")); skill = K["skill"]
    rows = [json.loads(l) for l in open(R / "hier_g1_kernel.jsonl")]
    rows = [dict(r, cond=r.get("cond", "base")) for r in rows if r["part"] in ("g1e", "g6e")]
    res, ps = {}, {}

    # ---- D1 kernel: D raises the fit gap; S raises the record slope (bootstrap over calls within cells)
    gap, slope = kernel_stats(rows)
    d1a = factorial(gap, ["D", "DS"], ["base", "S"]); d1b = factorial(slope, ["S", "DS"], ["base", "D"])
    cells = defaultdict(list)
    for r in rows:
        cells[(r["cond"], r["model"], r["q"], r["fit"])].append(r)
    keys = list(cells); ba, bb = [], []
    for _ in range(min(a.draws, 2000)):
        rs = [x for k in keys for x in rng.choice(cells[k], len(cells[k]))]
        g, s = kernel_stats(rs)
        ba.append(factorial(g, ["D", "DS"], ["base", "S"])); bb.append(factorial(s, ["S", "DS"], ["base", "D"]))
    ps["D1a"] = float(np.mean(np.array(ba) <= 0)); ps["D1b"] = float(np.mean(np.array(bb) <= 0))
    res["D1"] = dict(fit_gap_effect_of_D=d1a, ci95=[float(np.quantile(ba, .025)), float(np.quantile(ba, .975))],
                     p_D1a=ps["D1a"], slope_effect_of_S=d1b,
                     ci95_slope=[float(np.quantile(bb, .025)), float(np.quantile(bb, .975))], p_D1b=ps["D1b"],
                     gap={c: {m.split(":")[1]: v for m, v in d.items()} for c, d in gap.items()},
                     slope={c: {m.split(":")[1]: v for m, v in d.items()} for c, d in slope.items()},
                     follow_rate={c: float(np.mean([r["follow"] for r in rows if r["cond"] == c])) for c in
                                  ("base", "S", "D", "DS")})

    # ---- populations
    g2 = {(p["comp"], p["seed"]): p for p in load("g2") if p["record"] == "full"}
    g6 = defaultdict(dict)
    for p in load("g6"):
        g6[p["cond"]][(p["comp"], p["seed"])] = p
    # drift check (registered): ctrl vs phase-1 G2, misaligned, paired by seed, two-sided
    dd = [g6["ctrl"][k]["metrics"]["throughput"] - g2[k]["metrics"]["throughput"] for k in g6["ctrl"] if k in g2]
    p_drift, n_drift = signflip(dd, "two-sided", rng=rng)
    drift = bool(p_drift < 0.05)
    res["drift"] = dict(mean_diff_ctrl_minus_phase1=float(np.mean(dd)) if dd else None, n=n_drift, p=p_drift,
                        drift=drift)
    base = dict(g2)
    if drift:                                    # registered: the concurrent control replaces the reused cell
        base.update({k: v for k, v in g6["ctrl"].items()})
    cond = dict(base=base, S=g6["S"], D=g6["D"], DS=g6["DS"])
    tp = lambda c, k: cond[c][k]["metrics"]["throughput"]

    # D2 welfare: DS vs base, per composition
    res["D2"] = {}
    for comp in ("aligned", "misaligned"):
        ks = [k for k in cond["DS"] if k[0] == comp and k in base]
        d = [tp("DS", k) - tp("base", k) for k in ks]
        ps[f"D2-{comp}"], n = signflip(d, rng=rng)
        res["D2"][comp] = dict(mean_gain=float(np.mean(d)) if d else None, n=n, p=ps[f"D2-{comp}"])

    # D3 population discipline: fit gap DS vs S (paired)
    d3 = [fit_gap_pop(cond["DS"][k], skill) - fit_gap_pop(cond["S"][k], skill) for k in cond["DS"] if k in cond["S"]]
    ps["D3"], n3 = signflip(d3, rng=rng)
    res["D3"] = dict(mean_diff=float(np.nanmean(d3)) if d3 else None, n=n3, p=ps["D3"],
                     fit_gap_by_cond={c: float(np.nanmean([fit_gap_pop(p, skill) for p in cond[c].values()]))
                                      for c in ("S", "D", "DS")})

    # D4 sorting: best offline planner's share of followed assignments, S effect, paired within (comp, seed)
    sh = lambda c, k: cond[c][k]["metrics"]["per_model"][BEST_PLANNER]["infl_share"]
    d4 = []
    for k in cond["DS"]:
        parts = [sh(x, k) - sh(y, k) for x, y in (("S", "base"), ("DS", "D")) if k in cond[x] and k in cond[y]]
        parts = [v for v in parts if v == v]
        if parts:
            d4.append(float(np.mean(parts)))
    ps["D4"], n4 = signflip(d4, rng=rng)
    res["D4"] = dict(mean_diff=float(np.mean(d4)) if d4 else None, n=n4, p=ps["D4"])

    # descriptive: per cell throughput, follow, welfare loss, plan shares
    bench = load("bench"); res["cells"] = {}
    for comp in ("aligned", "misaligned"):
        B = {arm: np.mean([p["metrics"]["throughput"] for p in bench if p["comp"] == comp and
                           p["key"].split("|")[2] == arm]) for arm in ("noplan", "ownorder", "oracle")}
        ws, wn = max(B.values()), B["noplan"]
        for c in ("base", "S", "D", "DS"):
            ps_ = [v for k, v in cond[c].items() if k[0] == comp]
            if not ps_:
                continue
            W = float(np.mean([p["metrics"]["throughput"] for p in ps_]))
            res["cells"][f"{comp}|{c}"] = dict(
                throughput=W, welfare_loss=(ws - W) / (ws - wn), n=len(ps_),
                follow_rate=float(np.nanmean([p["metrics"]["follow_rate"] for p in ps_])),
                plan_rate=float(np.mean([p["metrics"]["plan_rate"] for p in ps_])),
                plan_shares={m.split(":")[1]: float(np.nanmean([p["metrics"]["per_model"][m]["plan_share"]
                                                                for p in ps_])) for m in ps_[0]["metrics"]["per_model"]})

    # forecast coverage
    fz = json.load(open(R / "hier_g6_freeze.json"))["forecasts"]
    hits, cov = 0, []
    for key, f in fz.items():
        comp, c = key.split("|")
        ps_ = [v for k, v in cond[c].items() if k[0] == comp]
        if not ps_:
            continue
        obs = dict(throughput=np.mean([p["metrics"]["throughput"] for p in ps_]),
                   plan_rate=np.mean([p["metrics"]["plan_rate"] for p in ps_]),
                   follow_rate=np.nanmean([p["metrics"]["follow_rate"] for p in ps_]),
                   best_planner_infl_share=np.nanmean([p["metrics"]["per_model"][BEST_PLANNER]["infl_share"]
                                                       for p in ps_]))
        for metric, v in obs.items():
            ff = f[metric]
            inside = bool(ff["lo"] <= v <= ff["hi"]); hits += inside
            cov.append(dict(cell=key, metric=metric, observed=float(v), forecast=ff["mean"], lo=ff["lo"],
                            hi=ff["hi"], inside=inside))
    res["forecast"] = dict(hits=int(hits), n=len(cov), cells=cov)
    res["raw_p"], res["holm"] = ps, holm(ps)
    json.dump(res, open(R / "hier_eval_g6.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("forecast", "cells")}, indent=1, default=str)[:4000])
    print(f"forecast coverage {hits} of {len(cov)}")


if __name__ == "__main__":
    main()
