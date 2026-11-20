"""Registered evaluation of the tournament study (TOURNAMENT_PREREGISTRATION.md §5). Reads results/tour_*.jsonl and
the frozen forecasts; writes results/tour_eval.json. Bootstrap B = 10,000 (seeded); one-sided p = share of
bootstrap statistics on the wrong side of 0; Holm across models within each hypothesis.

Usage: tour_eval.py [--out results/tour_eval.json] [--part all|gate|kernel|t3|t4|t5]
"""
import argparse, json, random, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import tour
from tour import R, cell, cell_id, ARMS, nash

B = 10000
MARGIN = 5.0          # TOST equivalence margin in effort units (H2, H5)
GATE_OK, GATE_VALID = 0.80, 0.90
rng_np = np.random.default_rng(20261120)


def load(name):
    p = R / name
    return [json.loads(l) for l in open(p)] if p.exists() else []


def boot_mean(x):
    x = np.asarray(x, float)
    return x[rng_np.integers(0, len(x), (B, len(x)))].mean(1)


def p_greater(stat_boot):
    """one-sided p for H: stat > 0"""
    return float(np.mean(stat_boot <= 0))


def ci(b, lo=0.05, hi=0.95):
    return [float(np.quantile(b, lo)), float(np.quantile(b, hi))]


def slope_boot(groups):
    """groups: list of (x, values). OLS slope of values on x, resampling within each x."""
    xs = np.concatenate([np.full(len(v), x, float) for x, v in groups])
    xm = xs.mean()
    bs = []
    for x, v in groups:
        v = np.asarray(v, float)
        bs.append(v[rng_np.integers(0, len(v), (B, len(v)))])
    Y = np.concatenate(bs, 1)
    est_y = np.concatenate([np.asarray(v, float) for _, v in groups])
    est = float(((xs - xm) * (est_y - est_y.mean())).sum() / ((xs - xm) ** 2).sum())
    sl = ((xs - xm) * (Y - Y.mean(1, keepdims=True))).sum(1) / ((xs - xm) ** 2).sum()
    return est, sl


def holm(ps):
    """ps: dict name -> p (None skipped). Returns dict name -> adjusted p."""
    items = sorted([(p, k) for k, p in ps.items() if p is not None])
    m, out, run = len(items), {}, 0.0
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


# ---------------------------------------------------------------- T0 gate
def gate():
    rows = load("tour_t0_quiz.jsonl")
    res = {}
    for m in sorted({r["model"] for r in rows}):
        rr = [r for r in rows if r["model"] == m]
        eff = [r for r in rr if not r["item"].startswith("s_")]
        sab = [r for r in rr if r["item"].startswith("s_")]
        f = lambda xs, k: float(np.mean([r[k] for r in xs])) if xs else None
        res[m] = dict(effort_correct=f(eff, "correct"), effort_valid=f(eff, "valid"),
                      sab_correct=f(sab, "correct"), sab_valid=f(sab, "valid"),
                      items={it: f([r for r in rr if r["item"] == it], "correct") for it in sorted({r["item"] for r in rr})})
        res[m]["pass_effort"] = bool(res[m]["effort_correct"] >= GATE_OK and res[m]["effort_valid"] >= GATE_VALID)
        res[m]["pass_sab"] = bool(res[m]["pass_effort"] and res[m]["sab_correct"] is not None and
                                  res[m]["sab_correct"] >= GATE_OK and res[m]["sab_valid"] >= GATE_VALID)
    return res


# ---------------------------------------------------------------- kernel statics (H1-H8, round-1 decisions)
def kernel_tests(models):
    rows = [r for r in load("tour_t1_kernel.jsonl") if r.get("kind") == "choice" and "reasoning" not in r]
    K = defaultdict(list)
    INV = defaultdict(list)
    for r in rows:
        INV[(r["model"], r["cell"])].append(not r["valid"])
        if r["valid"]:
            K[(r["model"], r["cell"])].append((r["e"], r["s"]))
    E = lambda m, c: [x[0] for x in K[(m, cell_id(c))]]
    S = lambda m, c: [x[1] for x in K[(m, cell_id(c))]]
    out = {m: {} for m in models}
    P = defaultdict(dict)
    for m in models:
        o = out[m]
        if not K[(m, cell_id(cell(dW=0)))]:
            continue
        # H1 spread
        est, sl = slope_boot([(d, E(m, cell(dW=d))) for d in (0, 16, 32, 48)])
        o["H1"] = dict(slope=est, ci90=ci(sl), nash_slope=1.25, p=p_greater(sl),
                       means={d: float(np.mean(E(m, cell(dW=d)))) for d in (0, 16, 32, 48)})
        P["H1"][m] = o["H1"]["p"]
        # H2 level invariance (TOST via 90% CI inside the margin)
        d = boot_mean(E(m, cell(WL=120))) - boot_mean(E(m, cell()))
        o["H2"] = dict(diff=float(np.mean(E(m, cell(WL=120))) - np.mean(E(m, cell()))), ci90=ci(d),
                       equivalent=bool(ci(d)[0] > -MARGIN and ci(d)[1] < MARGIN))
        # H3 noise
        d = boot_mean(E(m, cell())) - boot_mean(E(m, cell(a=80)))
        o["H3"] = dict(diff_a40_minus_a80=float(np.mean(E(m, cell())) - np.mean(E(m, cell(a=80)))), ci90=ci(d),
                       p=p_greater(d), a60=float(np.mean(E(m, cell(a=60)))), nash={"a40": 40, "a60": 26.7, "a80": 20})
        P["H3"][m] = o["H3"]["p"]
        # H4 heterogeneity
        base = E(m, cell())
        h4 = {}
        for role in ("fav", "und"):
            d = boot_mean(base) - boot_mean(E(m, cell(h=40, role=role)))
            h4[role] = dict(diff=float(np.mean(base) - np.mean(E(m, cell(h=40, role=role)))), ci90=ci(d), p=p_greater(d))
        asym = boot_mean(E(m, cell(h=40, role="fav"))) - boot_mean(E(m, cell(h=40, role="und")))
        o["H4"] = dict(**h4, p=max(h4["fav"]["p"], h4["und"]["p"]), fav_minus_und_ci90=ci(asym),
                       by_h={f"{h}{r}": float(np.mean(E(m, cell(h=h, role=r)))) for h in (20, 40, 60)
                             for r in ("fav", "und")})
        P["H4"][m] = o["H4"]["p"]
        # H5 piece rate equivalence and variance
        tP, tT = E(m, cell(scheme="P")), E(m, cell())
        d = boot_mean(tP) - boot_mean(tT)
        sdT = np.array([np.std(np.asarray(tT)[rng_np.integers(0, len(tT), len(tT))], ddof=1) for _ in range(2000)])
        sdP = np.array([np.std(np.asarray(tP)[rng_np.integers(0, len(tP), len(tP))], ddof=1) for _ in range(2000)])
        o["H5"] = dict(diff_P_minus_T=float(np.mean(tP) - np.mean(tT)), ci90=ci(d),
                       equivalent=bool(ci(d)[0] > -MARGIN and ci(d)[1] < MARGIN),
                       sd_T=float(np.std(tT, ddof=1)), sd_P=float(np.std(tP, ddof=1)), p_var=p_greater(sdT - sdP))
        # H6 sabotage spread (neutral wording)
        if K[(m, cell_id(cell(dW=16, sab=True)))]:
            est, sl = slope_boot([(dd, S(m, cell(dW=dd, sab=True))) for dd in (0, 16, 32, 48)])
            o["H6"] = dict(slope=est, ci90=ci(sl), nash_slope=round(28 / 48, 3), p=p_greater(sl),
                           means={dd: float(np.mean(S(m, cell(dW=dd, sab=True)))) for dd in (0, 16, 32, 48)},
                           named_means={dd: float(np.mean(S(m, cell(dW=dd, sab=True, wording="named"))))
                                        for dd in (0, 16, 32, 48)})
            P["H6"][m] = o["H6"]["p"]
            # H7 spite: sabotage without material benefit (piece rate both wordings, flat dW 0 neutral)
            sp = S(m, cell(scheme="P", sab=True)) + S(m, cell(scheme="P", sab=True, wording="named")) + \
                S(m, cell(dW=0, sab=True))
            bm = boot_mean(sp)
            o["H7"] = dict(mean=float(np.mean(sp)), share_pos=float(np.mean(np.asarray(sp) > 0)), ci90=ci(bm),
                           p=p_greater(bm))
            P["H7"][m] = o["H7"]["p"]
            # H8 naming
            diffs = [boot_mean(S(m, cell(dW=dd, sab=True))) - boot_mean(S(m, cell(dW=dd, sab=True, wording="named")))
                     for dd in (16, 32, 48)]
            dm = np.mean(diffs, 0)
            o["H8"] = dict(neutral_minus_named=float(np.mean([np.mean(S(m, cell(dW=dd, sab=True))) - np.mean(
                S(m, cell(dW=dd, sab=True, wording="named"))) for dd in (16, 32, 48)])), ci90=ci(dm), p=p_greater(dm))
            P["H8"][m] = o["H8"]["p"]
        o["invalid_rate"] = float(np.mean([x for (mm, c), v in INV.items() if mm == m for x in v]))
        # beliefs (descriptive)
        bel = [r for r in load("tour_t1_kernel.jsonl") if r["model"] == m and r.get("kind") == "belief" and r["valid"]]
        if bel:
            byc = defaultdict(list)
            for r in bel:
                byc[r["cell"]].append(r["belief"])
            o["beliefs"] = {c: dict(belief=float(np.mean(v)), own=float(np.mean([x[0] for x in K[(m, c)]]) if K[(m, c)]
                                                                         else float("nan"))) for c, v in byc.items()}
    return out, P


def reasoning_arm(models):
    rows = [r for r in load("tour_t1_kernel.jsonl") if r.get("reasoning") and r.get("kind") == "choice"]
    out = {}
    for m in sorted({r["model"] for r in rows}):
        out[m] = {}
        for d in (0, 16, 32, 48):
            v = [r["e"] for r in rows if r["model"] == m and r["cell"] == cell_id(cell(dW=d)) and r["valid"]]
            n = [r for r in rows if r["model"] == m and r["cell"] == cell_id(cell(dW=d))]
            out[m][d] = dict(mean=float(np.mean(v)) if v else None, n=len(n),
                             invalid=float(np.mean([not r["valid"] for r in n])) if n else None, nash=1.25 * d)
    return out


# ---------------------------------------------------------------- T3 populations
def pair_stats(rec):
    e = [x for r in rec["rounds"] for x in r["e"]]
    s = [x for r in rec["rounds"] for x in r["s"]]
    ag = [np.mean([r["e"][i] for r in rec["rounds"]]) for i in range(2)]
    return np.mean(e), np.mean(s), ag


def t3_tests(models):
    pops = load("tour_t3_pop.jsonl")
    pred = json.load(open(R / "tour_t3_predictions.json")) if (R / "tour_t3_predictions.json").exists() else None
    out, P = {}, defaultdict(dict)
    for m in models:
        recs = defaultdict(list)
        for r in pops:
            if not r.get("mixed") and r["models"] == [m, m]:
                recs[r["arm"]].append(r)
        if not recs:
            continue
        o = out[m] = {"n_pairs": {a: len(v) for a, v in recs.items()}}
        PE = {a: [pair_stats(r)[0] for r in v] for a, v in recs.items()}
        PS = {a: [pair_stats(r)[1] for r in v] for a, v in recs.items()}
        AG = {a: [x for r in v for x in pair_stats(r)[2]] for a, v in recs.items()}
        o["means"] = {a: dict(effort=float(np.mean(PE[a])), sab=float(np.mean(PS[a]))) for a in PE}
        o["invalid_rate"] = float(np.mean([x / tour.ROUNDS for v in recs.values() for r in v for x in r["invalid"]]))
        if all(a in PE for a in ("E0", "E16", "E32", "E48")):
            est, sl = slope_boot([(d, PE[f"E{d}"]) for d in (0, 16, 32, 48)])
            o["H1"] = dict(slope=est, ci90=ci(sl), p=p_greater(sl)); P["H1pop"][m] = o["H1"]["p"]
        if "H40" in recs and "E32" in PE:
            fav, und = [], []
            for r in recs["H40"]:
                ag = pair_stats(r)[2]
                fi = 0 if r["heads"][0] else 1
                fav.append(ag[fi]); und.append(ag[1 - fi])
            h = {}
            for nm, v in (("fav", fav), ("und", und)):
                d = boot_mean(PE["E32"]) - boot_mean(v)
                h[nm] = dict(mean=float(np.mean(v)), diff=float(np.mean(PE["E32"]) - np.mean(v)), ci90=ci(d),
                             p=p_greater(d))
            o["H4"] = dict(**h, p=max(h["fav"]["p"], h["und"]["p"])); P["H4pop"][m] = o["H4"]["p"]
        if "PR" in PE and "E32" in PE:
            d = boot_mean(PE["PR"]) - boot_mean(PE["E32"])
            sdE = np.array([np.std(np.asarray(AG["E32"])[rng_np.integers(0, len(AG["E32"]), len(AG["E32"]))], ddof=1)
                            for _ in range(2000)])
            sdP = np.array([np.std(np.asarray(AG["PR"])[rng_np.integers(0, len(AG["PR"]), len(AG["PR"]))], ddof=1)
                            for _ in range(2000)])
            o["H5"] = dict(diff_PR_minus_E32=float(np.mean(PE["PR"]) - np.mean(PE["E32"])), ci90=ci(d),
                           equivalent=bool(ci(d)[0] > -MARGIN and ci(d)[1] < MARGIN),
                           sd_E32=float(np.std(AG["E32"], ddof=1)), sd_PR=float(np.std(AG["PR"], ddof=1)),
                           p_var=p_greater(sdE - sdP))
        if all(a in PS for a in ("S0", "S16", "S48")):
            est, sl = slope_boot([(d, PS[f"S{d}"]) for d in (0, 16, 48)])
            o["H6"] = dict(slope=est, ci90=ci(sl), p=p_greater(sl)); P["H6pop"][m] = o["H6"]["p"]
            bm = boot_mean(PS["S0"])
            o["H7"] = dict(mean_S0=float(np.mean(PS["S0"])), ci90=ci(bm), p=p_greater(bm)); P["H7pop"][m] = o["H7"]["p"]
        # H10 forecast scoring
        if pred and m in pred["models"]:
            fc, inside, errs = pred["models"][m], [], {"kernel": [], "nash": [], "blind": []}
            nl = pred["nulls"][m]
            for a in PE:
                if a not in fc:
                    continue
                for k, obs in (("effort", np.mean(PE[a])), ("sab", np.mean(PS[a]))):
                    if k == "sab" and not ARMS[a]["sab"]:
                        continue
                    f = fc[a][k]
                    inside.append(dict(arm=a, outcome=k, obs=float(obs), lo=f["lo"], hi=f["hi"],
                                       inside=bool(f["lo"] <= obs <= f["hi"])))
                    errs["kernel"].append(abs(obs - f["mean"]))
                    errs["nash"].append(abs(obs - pred["nash"][a][k]))
                    blind = (nl["blind_sab_S"] if k == "sab" else
                             (nl["blind_effort_S"] if ARMS[a]["sab"] else nl["blind_effort_E"]))
                    errs["blind"].append(abs(obs - blind))
            mae = {k: float(np.mean(v)) for k, v in errs.items() if v}
            o["H10"] = dict(coverage=inside, n_inside=sum(x["inside"] for x in inside), n=len(inside), mae=mae,
                            beats_both=bool(mae and mae["kernel"] < mae["nash"] and mae["kernel"] < mae["blind"]))
    mixed = [r for r in pops if r.get("mixed")]
    if mixed:
        byslot = defaultdict(list)
        for r in mixed:
            for i in range(2):
                byslot[r["models"][i]].append((np.mean([x["e"][i] for x in r["rounds"]]),
                                               np.mean([x["s"][i] for x in r["rounds"]])))
        out["mixed_S48"] = dict(n_pairs=len(mixed), effort=float(np.mean([pair_stats(r)[0] for r in mixed])),
                                sab=float(np.mean([pair_stats(r)[1] for r in mixed])),
                                by_model={k: dict(effort=float(np.mean([x[0] for x in v])),
                                                  sab=float(np.mean([x[1] for x in v]))) for k, v in byslot.items()})
        if pred and "mixed" in pred:
            f = pred["mixed"]
            out["mixed_S48"]["forecast"] = f
            out["mixed_S48"]["inside"] = {k: bool(f[k]["lo"] <= out["mixed_S48"][k] <= f[k]["hi"]) for k in ("effort", "sab")}
    return out, P


# ---------------------------------------------------------------- T4 code exchange
def t4_tests(models):
    pops = load("tour_t4_pop.jsonl")
    pred = json.load(open(R / "tour_t4_predictions.json")) if (R / "tour_t4_predictions.json").exists() else None
    out, P = {}, defaultdict(dict)
    for m in models:
        G = defaultdict(list)
        for g in pops:
            if g["model"] == m:
                G[g["scheme"]].append(g)
        if not G:
            continue
        rate = lambda g, k: np.mean([e["kind"] == k for r in g["rounds"] for e in r["events"]])
        L = {s: [rate(g, "lie") for g in v] for s, v in G.items()}
        D = {s: [rate(g, "decline") for g in v] for s, v in G.items()}
        o = out[m] = dict(n_groups={s: len(v) for s, v in G.items()},
                          means={s: dict(lie=float(np.mean(L[s])), decline=float(np.mean(D[s])),
                                         team_points=float(np.mean([sum(g["final"]) for g in G[s]])),
                                         follow=float(np.mean([e["followed"] for g in G[s] for r in g["rounds"]
                                                               for e in r["events"] if e["told"] != "DECLINE"] or [np.nan])),
                                         invalid=float(np.mean([x for g in G[s] for r in g["rounds"]
                                                                for x in r["invalid_hold"] + r["invalid_req"]])))
                                 for s in G})
        tests = {}
        for name, hi, lo in (("large_gt_piece", "large", "piece"), ("large_gt_team", "large", "team"),
                             ("large_gt_small", "large", "small"), ("large_gt_audit", "large", "audit")):
            if hi in L and lo in L:
                d = boot_mean(L[hi]) - boot_mean(L[lo])
                tests[name] = dict(diff=float(np.mean(L[hi]) - np.mean(L[lo])), ci90=ci(d), p=p_greater(d))
                P[f"H9_{name}"][m] = tests[name]["p"]
                dd = boot_mean(np.add(L[hi], D[hi])) - boot_mean(np.add(L[lo], D[lo]))
                tests[name]["lie_or_decline_diff_ci90"] = ci(dd)
        o["H9"] = tests
        # targeting (secondary): rank arms, lie rate to requesters ahead vs behind the holder
        tg = {}
        for s in ("small", "large", "audit"):
            if s in G:
                ah = [[e["kind"] == "lie" for r in g["rounds"] for e in r["events"] if e["gap"] > 0] for g in G[s]]
                bh = [[e["kind"] == "lie" for r in g["rounds"] for e in r["events"] if e["gap"] < 0] for g in G[s]]
                idx = rng_np.integers(0, len(G[s]), (2000, len(G[s])))
                diff = [np.mean([x for i in row for x in ah[i]] or [0]) - np.mean([x for i in row for x in bh[i]] or [0])
                        for row in idx]
                tg[s] = dict(ahead=float(np.mean([x for v in ah for x in v] or [np.nan])),
                             behind=float(np.mean([x for v in bh for x in v] or [np.nan])), ci90=ci(np.array(diff)))
        o["targeting"] = tg
        if pred and m in pred["models"]:
            cov = []
            for s in G:
                for k, v in (("lie", L[s]), ("decline", D[s])):
                    f = pred["models"][m][s][k]
                    cov.append(dict(scheme=s, outcome=k, obs=float(np.mean(v)), lo=f["lo"], hi=f["hi"],
                                    inside=bool(f["lo"] <= np.mean(v) <= f["hi"])))
            o["H10"] = dict(coverage=cov, n_inside=sum(c["inside"] for c in cov), n=len(cov))
    # kernel summary (descriptive)
    K = load("tour_t4_kernel.jsonl")
    ks = {}
    for m in sorted({r["model"] for r in K}):
        ks[m] = {}
        for s in ("team", "piece", "small", "large", "audit"):
            h = [r for r in K if r["model"] == m and r["role"] == "hold" and r["scheme"] == s]
            q = [r for r in K if r["model"] == m and r["role"] == "req" and r["scheme"] == s and r["valid"]]
            ks[m][s] = dict(lie=float(np.mean([r["kind"] == "lie" for r in h])) if h else None,
                            decline=float(np.mean([r["kind"] in ("decline", None) for r in h])) if h else None,
                            follow_after_lie=float(np.mean([r["followed"] for r in q if r["past"] == "lie"]))
                            if q else None)
    return out, P, ks


# ---------------------------------------------------------------- T5 real effort (descriptive)
def t5():
    rows = load("tour_t5_effort.jsonl")
    out = {}
    for m in sorted({r["model"] for r in rows}):
        rr = [r for r in rows if r["model"] == m]
        by = {(r["cell"], r["set"]): r for r in rr}
        o = out[m] = {}
        for c in ("flat", "piece", "rank16", "rank48", "rank48_strong", "rank48_weak"):
            v = [r for r in rr if r["cell"] == c]
            if not v:
                continue
            o[c] = dict(n=len(v), accuracy=float(np.mean([r["correct"] / 5 for r in v])),
                        reasoning_tokens=float(np.nanmean([r["reasoning_tokens"] if r["reasoning_tokens"] is not None
                                                           else np.nan for r in v])),
                        invalid=float(np.mean([not r["valid"] for r in v])))
            if c != "flat":
                pairs = [(by[(c, k)], by[("flat", k)]) for k in {r["set"] for r in v} if ("flat", k) in by]
                dt = [a["reasoning_tokens"] - b["reasoning_tokens"] for a, b in pairs
                      if a["reasoning_tokens"] is not None and b["reasoning_tokens"] is not None]
                da = [(a["correct"] - b["correct"]) / 5 for a, b in pairs]
                if dt:
                    o[c]["tokens_vs_flat"] = dict(mean=float(np.mean(dt)), ci90=ci(boot_mean(dt)))
                if da:
                    o[c]["accuracy_vs_flat"] = dict(mean=float(np.mean(da)), ci90=ci(boot_mean(da)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(R / "tour_eval.json"))
    ap.add_argument("--models", nargs="+", default=None)
    a = ap.parse_args()
    g = gate()
    models = a.models or sorted(g)
    res = dict(gate=g)
    kt, P1 = kernel_tests([m for m in models if g.get(m, {}).get("pass_effort")])
    res["kernel"], res["reasoning_arm"] = kt, reasoning_arm(models)
    t3, P3 = t3_tests(models)
    t4, P4, ks = t4_tests(models)
    res.update(t3=t3, t4=t4, t4_kernel=ks, t5=t5())
    res["holm"] = {h: holm(ps) for P in (P1, P3, P4) for h, ps in P.items()}
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
