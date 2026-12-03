"""Offline Phase 3 diagnostic (no API calls; written 2026-11-21 to design phase 3). Usage: rosen_p3_diag.py [B=100]
A. On-path calibration: at the states R2x populations actually visited, how well does the frozen v2 kernel predict
   what the agents did (start a workbench, continue one, use one)?
B. Upper bound: refit the v2 simulator's components on real decisions from the phase 1 populations (R2 seeds) and
   forecast the fresh R2x seeds. If this covers most R2x means, the simulator's structure is adequate and the gap is
   kernel measurement off the visited states; if it still misses, the structure itself is missing something."""
import json, sys
from collections import defaultdict
import numpy as np
from pathlib import Path
CODE = str(Path(__file__).parent)
sys.path.insert(0, CODE)
import rosen, rosen_forecast2 as f2, rosen_eval2 as ev, rosen_replay
from rosen import TYPES, metrics
from rosen_forecast import ridge_logit, sig, arm_key

POPS_X = [json.loads(l) for l in open(rosen.R / "rosen_r2x_pop.jsonl")]
D2 = rosen_replay.decisions([json.loads(l) for l in open(rosen.R / "rosen_r2_pop.jsonl")])   # replay checks identity
D2X = rosen_replay.decisions(POPS_X)
PRED = json.load(open(rosen.R / "rosen_r2x_predictions.json"))
MODELS = ["adaption:gemma-4-31b-it", "adaption:qwen3.8-27b", "adaption:glm-5.2"]
B = int(sys.argv[1]) if len(sys.argv) > 1 else 60


def start_feats(d):
    return [1, d["F"] / 16, d["H"] / 16, d["kb"] / 7, d["kr"] / 7, (d["pos"] - 1) / 7 if d["t"] == 1 else 0.0]


def v2_p(th, d, comp):
    """v2's probability of the observed decision class at an on-path state (invalid draw included)."""
    q = 1 - th["invalid"]
    F, H, m = d["F"], d["H"], d["m"]
    if comp == "start":
        if d["arm"] == "autarky":
            b = th.get(f"aut_m{m:g}", th[f"start2_m{m:g}"]); z = b[0] + b[1] * F / 16 + b[2] * H / 16
        else:
            b, sh = th[f"start2_m{m:g}"], th["shift"]
            x = start_feats(d); z = b[0] + b[1] * x[1] + b[2] * x[2] + sh["kb"] * x[3] + sh["kr"] * x[4] + sh["pos"] * x[5]
        return q * sig(z)
    if comp == "cont":
        c = th["cont_m1"] if m == 1.0 else th["cont_m2"]
        return q * sig(c[0] + c[1] * F / 16 + c[2] * d["bench"] / 16 + c[3] * H / 16)


def part_a(th, dx):
    out = {}
    for comp, state, hit in (("start", "none", lambda d: d["kind"] == "build"), ("cont", "prog", lambda d: d["kind"] == "build")):
        g = defaultdict(lambda: [0.0, 0.0, 0])
        for d in dx:
            if d["state"] != state or d["arm"] != "team" or d["m"] != 2.0:
                continue
            band = "t1-2" if d["t"] <= 2 else ("t3-6" if d["t"] <= 6 else "t7+")
            for key in (f"F={d['F']}", band):
                g[key][0] += v2_p(th, d, comp); g[key][1] += hit(d); g[key][2] += 1
        out[comp] = {k: dict(pred=round(v[0] / v[2], 3), obs=round(v[1] / v[2], 3), n=v[2]) for k, v in sorted(g.items())}
    return out


def fit_onpath(ds, th_v2):
    """Same parameter set as v2, estimated from real population decisions."""
    th = dict(th_v2)
    valid = [d for d in ds if d["kind"] != "invalid"]
    th["invalid"] = float(np.mean([d["kind"] == "invalid" for d in ds]))
    dos = [d for d in valid if d["kind"] == "do"]
    th["accuracy"] = float(np.mean([d["ok"] for d in dos])) if dos else th["accuracy"]
    dn = [d for d in dos if d["state"] == "none"]
    th["oldest"] = float(np.mean([d["idx"] == 0 for d in dn])) if dn else th["oldest"]
    rd = [d for d in valid if d["state"] == "ready" and d["arm"] == "team"]
    ru = [d for d in rd if any(t in d["ready"] for t in d["open_types"]) and d["kind"] in ("do", "build", "redundant")]
    th["use"] = float(np.mean([d["kind"] == "do" and d["dtype"] in d["ready"] for d in ru])) if ru else th["use"]
    Fs = sorted({d["F"] for d in rd})
    th["second"] = [Fs, [float(np.mean([d["kind"] == "build" and d["btype"] not in d["ready"] for d in rd if d["F"] == F]))
                         for F in Fs]] if Fs else th["second"]
    for m in (1.0, 2.0):
        pr = [d for d in valid if d["state"] == "prog" and d["m"] == m]
        if len(pr) > 20 and len({d["kind"] == "build" for d in pr}) == 2:
            th[f"cont_m{m:g}"] = ridge_logit([[1, d["F"] / 16, d["bench"] / 16, d["H"] / 16] for d in pr],
                                             [d["kind"] == "build" for d in pr]).tolist()
    tm = [d for d in valid if d["state"] == "none" and d["arm"] == "team"]
    t2 = [d for d in tm if d["m"] == 2.0]
    b2 = ridge_logit([start_feats(d) for d in t2], [d["kind"] == "build" for d in t2])
    th["start2_m2"] = b2.tolist(); th["shift"] = dict(kb=float(b2[3]), kr=float(b2[4]), pos=float(b2[5]))
    t1 = [d for d in tm if d["m"] == 1.0]
    if t1:
        th["start2_m1"] = ridge_logit([start_feats(d)[:3] for d in t1], [d["kind"] == "build" for d in t1]).tolist()
    for m in (2.0, 3.0):
        au = [d for d in valid if d["state"] == "none" and d["arm"] == "autarky" and d["m"] == m]
        if au and len({d["kind"] == "build" for d in au}) == 2:
            th[f"aut_m{m:g}"] = ridge_logit([[1, d["F"] / 16, d["H"] / 16] for d in au], [d["kind"] == "build" for d in au]).tolist()
    ab = [d["btype"] for d in valid if d["arm"] == "autarky" and d["state"] == "none" and d["kind"] == "build"]
    if ab:
        c = np.array([ab.count(j) + 1.0 for j in TYPES]); th["aut_type"] = (c / c.sum()).tolist()
    starts = [d for d in tm if d["kind"] == "build"]
    zero = [d["btype"] for d in starts if sum(d["nj"].values()) == 0]
    base = np.array([zero.count(j) + 1.0 for j in TYPES]); base /= base.sum(); th["type_base"] = base.tolist()
    best, bg = None, 0.0
    for g in np.arange(-5, 10.001, 0.05):
        ll = 0.0
        for d in starts:
            w = base * np.exp(-g * np.array([d["nj"][j] / rosen.ARRIVE[j] for j in TYPES]))
            ll += np.log(w[TYPES.index(d["btype"])] / w.sum())
        if best is None or ll > best:
            best, bg = ll, float(g)
    th["gamma2"] = th["gamma"] = bg
    # persistence: P(most-done type | >= 2 done, no workbench) against the no-persistence baseline
    obs, base_q = [], []
    for d in dn:
        if sum(d["done"].values()) < 2 or not d["open_types"]:
            continue
        fav = max(TYPES, key=lambda j: (d["done"][j], -TYPES.index(j)))
        if fav not in d["open_types"]:
            continue
        obs.append(d["dtype"] == fav)
        base_q.append(th["oldest"] * (d["open_types"][0] == fav) + (1 - th["oldest"]) * d["open_types"].count(fav) / len(d["open_types"]))
    if obs:
        q = float(np.mean(base_q)); th["rho"] = float(np.clip((np.mean(obs) - q) / (1 - q), 0, 1))
    return th


def coverage(model, fc):
    rr = [r for r in POPS_X if r["model"] == model]
    arms = ev.by_arm(rr, lambda r: arm_key(r["arm"], r["m"], r["F"]))
    k = n = 0; err = defaultdict(list); rows = {}
    for key, recs in arms.items():
        ms = [metrics(r) for r in recs]
        for mt in ev.SCORED:
            obs = ev.mean([x[mt] for x in ms]); f = fc.get(key, {}).get(mt)
            if f is None or np.isnan(obs):
                continue
            ins = f["lo"] - 1e-9 <= obs <= f["hi"] + 1e-9; k += ins; n += 1
            err[mt].append(abs(f["point"] - obs)); rows[(key, mt)] = (round(obs, 3), round(f["point"], 3), ins)
    return k, n, {mt: round(float(np.median(v)), 3) for mt, v in err.items()}, rows


def main():
    rng = np.random.default_rng(7)
    out = {}
    for model in MODELS:
        th_v2 = f2.fit2(f2.load_all([model]))
        dx = [d for d in D2X if d["model"] == model]
        res = dict(on_path_calibration_v2=part_a(th_v2, dx))
        d2 = [d for d in D2 if d["model"] == model]
        pops = defaultdict(list)
        for d in d2:
            pops[(d["arm"], d["F"], d["m"], d["seed"])].append(d)
        by_arm_keys = defaultdict(list)
        for k in pops:
            by_arm_keys[k[:3]].append(k)
        th0 = fit_onpath(d2, th_v2)
        draws = []
        for b in range(B):
            if b == 0:
                th = th0
            else:
                ds = []
                for a, ks in by_arm_keys.items():
                    for i in rng.integers(len(ks), size=len(ks)):
                        ds.extend(pops[ks[i]])
                th = fit_onpath(ds, th_v2)
            draws.append({arm_key(*a): f2.simulate(th, *a, draw=b, seeds=f2.SEEDS2, policy=f2.make_policy2) for a in f2.ARMS2})
        fc = {}
        for a in f2.ARMS2:
            key = arm_key(*a); fc[key] = {}
            for mt in ev.SCORED:
                v = np.array([d[key][mt] for d in draws], float); v = v[~np.isnan(v)]
                fc[key][mt] = dict(point=float(np.median(v)), lo=float(np.percentile(v, 5)), hi=float(np.percentile(v, 95))) if len(v) else None
        kp, n, errp, rowsp = coverage(model, fc)
        kv, n2, errv, rowsv = coverage(model, PRED["v2"][model])
        res.update(onpath=dict(inside=kp, n=n, median_abs_err=errp), v2=dict(inside=kv, n=n2, median_abs_err=errv),
                   onpath_rho=th0["rho"], v2_rho=th_v2["rho"],
                   misses_onpath=[f"{k[0]} {k[1]}: obs {v[0]} pred {v[1]}" for k, v in rowsp.items() if not v[2]])
        out[model] = res
        print(model.split(":")[1], "| v2", kv, "/", n2, errv, "| on-path", kp, "/", n, errp, flush=True)
    json.dump(out, open(rosen.R / "rosen_p3_diag.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
