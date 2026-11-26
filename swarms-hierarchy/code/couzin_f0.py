"""Couzin study, follow-up F0 (amendment M-A5): recalibrated forecasting method, chosen on the data already collected.

Two changes to the frozen forecast (couzin_forecast.py), each adopted only if it passes the rule in
COUZIN_F_PREREGISTRATION.md §2:

1. Label-unfolded tables. The frozen kernel folds the two site labels after round 0 (own B, j -> own A, 5 - j),
   so the simulator cannot represent a label preference (ORION won 64% of M3 consensus outcomes). Here every table
   is fitted per label of the counted option, and each simulated group uses the tables of its own label assignment.
2. Arm-level model error tau. On the logit scale, the arm mean is shifted by e ~ N(0, tau^2) on top of kernel
   uncertainty and group sampling. tau is the maximum-likelihood estimate over arms (binomial predictive per arm,
   grid 0-2), computed leave-one-out for the adoption check.

Usage:
  couzin_f0.py retro     re-forecast every existing arm with each variant; coverage and Brier -> results/couzin_f0_retro.json
  couzin_f0.py adopt     apply the adoption rule -> results/couzin_f0_method.json (write-once)
Library: tables_l(dir, model), estimates_l(T, draw), simulate_l(agents, E, G, rng, ...), interval(...)
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import couzin as cz
import couzin_kernel as ck
import couzin_forecast as cf

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
K = cz.K


# ---------------------------------------------------------------- label-unfolded tables
def _pairs(d):
    return tuple(json.loads((d / "couzin_m0_gate.json").read_text())["label_pair"])


def decisions_l(d, model, oms):
    """Like couzin_kernel.decisions, plus 'lab' = index (0/1) in the frozen pair of the counted option."""
    pair = _pairs(d)
    li = {pair[0]: 0, pair[1]: 1}
    for r in cz.rows(d / "couzin_m1_kernel.jsonl"):
        if r["model"] != model or r["choseA"] is None:
            continue
        chose = r["A_label"] if r["choseA"] else pair[1 - li[r["A_label"]]]
        yield dict(role=r["role"], omega=r.get("omega"), t=r["t"], own=r["own"], j=r["jA"], a=r["choseA"],
                   lab=li[r["A_label"]], lab0=int(chose == pair[0]))
    for rec in cz.rows(d / "couzin_pop.jsonl"):
        if rec["model"] != model or not rec["arm"].startswith(("M2_", "M2c_")):
            continue
        A = rec["A_label"]
        for u in range(len(rec["traj"])):
            for i in range(rec["N"]):
                v = rec["traj"][u][i]
                if v < 0 or (u == 0 and rec.get("start") == "convention"):
                    continue
                prev = rec["traj"][u - 1][i] if u > 0 else -1
                own = None if prev < 0 else ("A" if prev == 1 else "B")
                pref = rec["pref"][i]
                dd = dict(role=rec["roles"][i], omega=rec["omega"][i], t=u, own=own, j=None, a=v, lab=li[A])
                if u == 0:
                    dd["lab0"] = int((v == 1) == (A == pair[0]))
                else:
                    jA, k = rec["seen"][u][i]
                    if k != K:
                        continue
                    dd["j"] = jA
                if pref == "B":
                    dd.update(a=1 - v, own={None: None, "A": "B", "B": "A"}[own], lab=1 - li[A],
                              j=None if dd["j"] is None else K - dd["j"])
                yield dd


def tables_l(d, model, oms):
    """Per-label count tables: T[l] in the couzin_kernel.tables format, for l = label index of the counted option."""
    z = lambda *s: np.zeros(s + (2,))
    T = {l: dict(U0=np.zeros(2), Uph=z(2, 6), Uent=z(6), I0={w: np.zeros(2) for w in oms},
                 I1={w: z(6) for w in oms}, I2={w: z(6) for w in oms}, CL=z(2, 6)) for l in (0, 1)}

    def add(arr, ok):
        arr[0] += ok; arr[1] += 1
    for x in decisions_l(d, model, oms):
        l = x["lab"]
        if x["role"] == "U":
            if x["t"] == 0:
                add(T[0]["U0"], x["lab0"]); add(T[1]["U0"], x["lab0"])
            elif x["own"] is None:
                add(T[l]["Uent"][x["j"]], x["a"]); add(T[1 - l]["Uent"][K - x["j"]], 1 - x["a"])
            else:
                ph = 0 if x["t"] <= 2 else 1
                if x["own"] == "A":
                    add(T[l]["Uph"][ph][x["j"]], x["a"])
                else:                                   # fold changes the counted label as well
                    add(T[1 - l]["Uph"][ph][K - x["j"]], 1 - x["a"])
        else:
            w = x["omega"]
            if w not in T[l]["I0"]:
                continue
            if x["t"] == 0:
                add(T[l]["I0"][w], x["a"])
            elif x["own"] == "A":
                add(T[l]["I1"][w][x["j"]], x["a"])
            elif x["own"] == "B":
                add(T[l]["I2"][w][x["j"]], x["a"])
    for l in (0, 1):
        T[l]["Uent"] = T[l]["Uent"] / 1.0
    return T


def estimates_l(T, draw=None, oms=None):
    """Per-label probability tables. A label cell with no data borrows the folded (pooled) estimate."""
    out = {}
    pooled = {k: (v if not isinstance(v, dict) else {w: x for w, x in v.items()}) for k, v in T[0].items()}
    for l in (0, 1):
        E = dict(U0=ck.point(T[l]["U0"], draw), Uph=np.stack([_iso_fill(T[l]["Uph"][p], T[1 - l]["Uph"][p], draw) for p in (0, 1)]),
                 Uent=_iso_fill(T[l]["Uent"], T[1 - l]["Uent"], draw), I0={}, I1={}, I2={}, CL=None)
        for w in T[l]["I0"]:
            E["I0"][w] = ck.point(T[l]["I0"][w] + (T[1 - l]["I0"][w] if T[l]["I0"][w][1] == 0 else 0), draw)
            E["I1"][w] = _iso_fill(T[l]["I1"][w], T[1 - l]["I1"][w], draw)
            E["I2"][w] = _iso_fill(T[l]["I2"][w], T[1 - l]["I2"][w], draw)
        out[l] = E
    return out


def _iso_fill(c, other, draw):
    c = c.copy()
    empty = c[:, 1] == 0
    c[empty] = other[empty]                             # empty label cell: use the other label's counts
    return ck.iso(c, draw)


def fold_tables(T):
    """Pooled (folded) tables in the frozen format, from the per-label counts (for the baseline variant)."""
    P = {}
    for k in ("U0",):
        P[k] = T[0][k]
    P["Uph"] = T[0]["Uph"] + T[1]["Uph"]; P["Uent"] = (T[0]["Uent"] + T[1]["Uent"]) / 2
    P["I0"] = {w: T[0]["I0"][w] + T[1]["I0"][w] for w in T[0]["I0"]}
    P["I1"] = {w: T[0]["I1"][w] + T[1]["I1"][w] for w in T[0]["I1"]}
    P["I2"] = {w: T[0]["I2"][w] + T[1]["I2"][w] for w in T[0]["I2"]}
    P["CL"] = T[0]["CL"]
    return P


# ---------------------------------------------------------------- simulator with per-group labels
def simulate_l(agents, E_by_model, G, rng, protocol="sim", start="fresh", T=cz.T, k=cz.K):
    """As couzin_forecast.simulate (no claims arms), but E_by_model[m] = {0: E_label0, 1: E_label1} and each group
    uses the tables of its own label assignment (A = label 0 in half the groups)."""
    N = len(agents)
    pref = np.array([0 if p is None else (1 if p == "A" else -1) for _, p, _ in agents])
    lA = (rng.random(G) >= .5).astype(int)           # label index of A per group
    lB = 1 - lA
    s = np.full((G, N), -1, np.int8)
    sel = lambda f0, f1, lab: np.where(lab == 0, f0, f1)

    def p_round0(i):
        m, p, w = agents[i]; E = E_by_model[m]
        q = E[0]["U0"]                                # P(choose label 0)
        if p is None:
            return np.where(lA == 0, q, 1 - q)
        qa = sel(E[0]["I0"][w], E[1]["I0"][w], lA)   # P(choose pref | pref has label lA)
        qb = sel(E[0]["I0"][w], E[1]["I0"][w], lB)
        return qa if p == "A" else 1 - qb
    if start == "convention":
        s[:] = 0; t0 = 1
    else:
        t0 = 0
        for i in range(N):
            if protocol == "obs" and pref[i] == 0:
                continue
            s[:, i] = rng.random(G) < p_round0(i)
    first = s.copy()
    for t in range(max(t0, 1), T + 1):
        nA = (s == 1).sum(1); nB = (s == 0).sum(1)
        new = s.copy()
        for i in range(N):
            m, p, w = agents[i]; E = E_by_model[m]
            own = s[:, i]
            nAo = nA - (own == 1); nBo = nB - (own == 0)
            kk = np.minimum(k, nAo + nBo); ok = kk > 0
            j = np.zeros(G, int)
            if ok.any():
                j[ok] = rng.hypergeometric(nAo[ok], nBo[ok], kk[ok])
            kt = len(E[0]["Uph"][0]) - 1
            x = np.where(ok, j * kt / np.maximum(kk, 1), kt / 2)
            I = cf.interp
            if p is None:
                ph = 0 if t <= 2 else 1
                fA = sel(I(E[0]["Uph"][ph], x), I(E[1]["Uph"][ph], x), lA)            # P(stay A | own A, j_A), A's label
                fB = sel(I(E[0]["Uph"][ph], kt - x), I(E[1]["Uph"][ph], kt - x), lB)   # P(stay B | own B, j_B)
                fe = sel(I(E[0]["Uent"], x), I(E[1]["Uent"], x), lA)
                pr = np.where(own == 1, fA, np.where(own == 0, 1 - fB, fe))
            else:
                labp = lA if p == "A" else lB
                xr = x if p == "A" else kt - x
                ownr = own if p == "A" else np.where(own >= 0, 1 - own, -1)
                i1 = sel(I(E[0]["I1"][w], xr), I(E[1]["I1"][w], xr), labp)
                i2 = sel(I(E[0]["I2"][w], xr), I(E[1]["I2"][w], xr), labp)
                q = np.where(ownr == 1, i1, i2)
                pr = q if p == "A" else 1 - q
            new[:, i] = rng.random(G) < pr
        s = new
    shareA = (s == 1).mean(1)
    act0 = (first >= 0).sum(1)
    s0 = np.where(act0 > 0, (first == 1).sum(1) / np.maximum(act0, 1), .5)
    maj = lambda v: np.where(v > .5, 1.0, np.where(v == .5, .5, 0.0))
    out = dict(consensusA=(shareA >= .8).astype(float), majA=maj(shareA), cohesion=np.maximum(shareA, 1 - shareA),
               amp=maj(shareA) - maj(s0))
    if len({a[0] for a in agents}) > 1:
        fm = maj(shareA)
        out["follow_extra"] = np.where(fm == .5, .5, (fm == first[:, 0]).astype(float))
    return out


# ---------------------------------------------------------------- intervals with model error
lg = lambda p: np.log(p / (1 - p))
sg = lambda z: 1 / (1 + np.exp(-z))


def interval(draw_means, groups, tau, rng, n=4000, level=.90):
    """Predictive interval for an arm mean over `groups` groups: kernel draw -> logit shift e ~ N(0, tau^2) ->
    binomial sampling of the groups."""
    q = np.clip(np.asarray(draw_means)[rng.integers(0, len(draw_means), n)], 1e-4, 1 - 1e-4)
    q = sg(lg(q) + rng.normal(0, tau, n)) if tau > 0 else q
    sims = rng.binomial(groups, q) / groups
    a = (1 - level) / 2
    return float(np.quantile(sims, a)), float(np.quantile(sims, 1 - a))


_GH = np.polynomial.hermite_e.hermegauss(24)        # nodes/weights for E over N(0, 1)
TAU_GRID = np.round(np.arange(0, 2.01, 0.05), 2)


def _arm_loglik(a, tau):
    from scipy.stats import binom
    G = a["groups"]; k = int(round(a["obs"] * G))
    q = np.clip(np.asarray(a["draws"]), 1e-4, 1 - 1e-4)
    x, w = _GH
    p = sg(lg(q)[:, None] + tau * x[None, :])                     # draws x nodes
    lik = (binom.pmf(k, G, p) * (w / w.sum())[None, :]).sum(1).mean()
    return math.log(max(lik, 1e-300))


def tau_moment(arms):
    """Maximum-likelihood tau on a grid (0 to 2 by 0.05): arm count k ~ Binomial(G, sigmoid(logit q_b + tau z)),
    q_b over the kernel draws, z ~ N(0, 1). (Name kept for the callers.)"""
    if not arms:
        return 0.0
    ll = [sum(_arm_loglik(a, t) for a in arms) for t in TAU_GRID]
    return float(TAU_GRID[int(np.argmax(ll))])


# ---------------------------------------------------------------- retro re-forecast of existing arms
def existing_sets():
    """(name, dir, model, extra, arms, omegas) for the data already collected."""
    out = []
    F = json.loads((RES / "couzin_forecast.json").read_text())
    om_main = {m: tuple(v) for m, v in F["omegas"].items()}
    for aid, a in F["arms"].items():
        if aid.startswith("M6") or aid.startswith("M3_N10_p0") and aid.endswith("p0") or aid.endswith("_p0"):
            continue                                   # claims arms: not simulated by simulate_l
        out.append(("main", RES, a["model"], "adaption:deepseek-v4-flash" if aid.startswith("M7") else None, aid, om_main))
    for d in sorted(RES.glob("couzin_*/")):
        for f in sorted(d.glob("couzin_forecast_*.json")):
            Fm = json.loads(f.read_text()); m = Fm["model"]
            om = {m: tuple(Fm["omegas"])}
            n = {}
            for l in open(d / "couzin_pop.jsonl"):
                r = json.loads(l)
                if r["model"] == m:
                    n[r["arm"]] = n.get(r["arm"], 0) + 1
            for aid, a in Fm["arms"].items():
                if n.get(aid, 0) >= a["groups"]:          # complete arms only
                    out.append((d.name, d, m, None, aid, om))
    return out


def observed(d, model, aid, key):
    v = [r["out"][key] for r in cz.rows(d / "couzin_pop.jsonl") if r["arm"] == aid and r["model"] == model]
    return (float(np.mean(v)), len(v)) if v else (None, 0)


def retro(draws=60, per=100, seed=11):
    rng = np.random.default_rng(seed)
    sets = existing_sets()
    cache = {}
    rows = []
    t0 = time.time()
    for name, d, m, extra, aid, om in sets:
        okey = "follow_extra" if aid.startswith("M7") else ("majA" if aid.startswith("M4") else "consensusA")
        obs, G = observed(d, m, aid, okey)
        if obs is None:
            continue
        models = [x for x in (m, extra) if x]
        for mm in models:
            if (str(d), mm) not in cache:
                oms = sorted({w for v in om.values() for w in v} | set(cz.OMEGAS))
                Tl = tables_l(d, mm, oms)
                cache[(str(d), mm)] = dict(Tl=Tl, El=estimates_l(Tl), Ed=[estimates_l(Tl, rng) for _ in range(draws)],
                                           Ef=ck.estimates(fold_tables(Tl)), Efd=[ck.estimates(fold_tables(Tl), rng) for _ in range(draws)])
        om_all = dict(om); om_all.update({mm: om.get(mm, (0.5, 6.0)) for mm in models})
        ag, spec = cf.agents_for(aid, m, extra, om_all)
        kw = dict(protocol=spec["protocol"], start=spec["start"])
        res = dict(set=name, model=m, arm=aid, key=okey, obs=obs, groups=G)
        for var in ("folded", "unfolded"):
            if var == "folded":
                dm = [float(cf.simulate(ag, {mm: cache[(str(d), mm)]["Efd"][b] for mm in models}, per, rng, **kw)[okey].mean()) for b in range(draws)]
                pt = float(cf.simulate(ag, {mm: cache[(str(d), mm)]["Ef"] for mm in models}, 4000, rng, **kw)[okey].mean())
            else:
                dm = [float(simulate_l(ag, {mm: cache[(str(d), mm)]["Ed"][b] for mm in models}, per, rng, **kw)[okey].mean()) for b in range(draws)]
                pt = float(simulate_l(ag, {mm: cache[(str(d), mm)]["El"] for mm in models}, 4000, rng, **kw)[okey].mean())
            res[var] = dict(point=pt, draws=dm)
        rows.append(res)
        print(f"{name:14s} {aid:16s} {m.split(':')[1][:14]:14s} obs {obs:.2f} | folded {res['folded']['point']:.2f} | unfolded {res['unfolded']['point']:.2f} ({time.time() - t0:.0f}s)", flush=True)
    # coverage and Brier, with tau = 0 and leave-one-out tau
    summ = {}
    for var in ("folded", "unfolded"):
        for use_tau in (False, True):
            cov = []; br = []
            for i, r in enumerate(rows):
                tau = 0.0
                if use_tau:
                    tau = tau_moment([dict(obs=x["obs"], groups=x["groups"], draws=x[var]["draws"]) for jj, x in enumerate(rows) if jj != i])
                lo, hi = interval(r[var]["draws"], r["groups"], tau, rng)
                cov.append(lo <= r["obs"] <= hi)
                br.append((r["obs"] - r[var]["point"]) ** 2)
            summ[f"{var}{'+tau' if use_tau else ''}"] = dict(coverage=float(np.mean(cov)), n=len(cov), inside=int(sum(cov)),
                                                            brier_armmean=float(np.mean(br)))
    tau_all = {var: tau_moment([dict(obs=x["obs"], groups=x["groups"], draws=x[var]["draws"]) for x in rows]) for var in ("folded", "unfolded")}
    out = dict(time=time.strftime("%F %T"), draws=draws, per=per, summary=summ, tau_full=tau_all,
               arms=[{k: v for k, v in r.items() if k not in ("folded", "unfolded")} | {v: dict(point=r[v]["point"]) for v in ("folded", "unfolded")} for r in rows])
    (RES / "couzin_f0_retro.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(summary=summ, tau_full=tau_all), indent=1))
    return out


def adopt():
    """Rule (pre-registered, COUZIN_F_PREREGISTRATION.md §2): a change is adopted if it moves leave-one-out coverage
    closer to 0.90 than the frozen method (folded, tau = 0) and does not raise the arm-mean Brier score by more than
    5%. Changes are assessed in order: (1) unfolding, (2) tau on top of the chosen tables."""
    f = RES / "couzin_f0_method.json"
    if f.exists():
        sys.exit(f"{f} exists (write-once)")
    R = json.loads((RES / "couzin_f0_retro.json").read_text())
    S = R["summary"]
    close = lambda c: abs(c - .90)
    base = "folded"
    unfold = close(S["unfolded"]["coverage"]) < close(S["folded"]["coverage"]) and S["unfolded"]["brier_armmean"] <= 1.05 * S["folded"]["brier_armmean"]
    tabs = "unfolded" if unfold else "folded"
    use_tau = close(S[tabs + "+tau"]["coverage"]) < close(S[tabs]["coverage"])
    d = dict(time=time.strftime("%F %T"), tables=tabs, tau=R["tau_full"][tabs] if use_tau else 0.0, use_tau=use_tau,
             evidence={k: S[k] for k in S}, rule=adopt.__doc__)
    f.write_text(json.dumps(d, indent=1))
    print(json.dumps(d, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["retro", "adopt"])
    ap.add_argument("--draws", type=int, default=60)
    a = ap.parse_args()
    retro(a.draws) if a.what == "retro" else adopt()
