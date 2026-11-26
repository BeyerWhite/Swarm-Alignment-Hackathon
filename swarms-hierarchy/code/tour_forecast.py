"""Frozen population forecasts for the tournament study (T3 pairs, T4 code exchange), from the measured kernels.

T3: round 1 is drawn from the round-1 cell of the arm (results/tour_t1_kernel.jsonl); in later rounds each agent's
choice is drawn from the history states of its last round (rival's last effort and B are mapped onto the measured
levels 10/40/70 and 0/20 by linear interpolation; own win or loss; own role), from results/tour_t1h_kernel.jsonl.
Kernel uncertainty: every replicate resamples (bootstrap) each measured pool it uses. Invalid draws enter as effort 0,
B 0, the rule the populations use. 2,000 replicate arms of 24 pairs; the 90% interval is the 5th-95th percentile of
the arm mean. Nulls: Nash (registered benchmark) and spread-blind (the model's round-1 mean pooled over the arms of
the same family: effort-only E0/E16/E32/E48, sabotage S0/S16/S48).

T4 (with the same per-replicate kernel bootstrap): holder kind (truth / lie / decline) drawn from the holder state (scheme, requester's lead bin >=1 / 0 / <=-1,
round <=6 or >6, requester lied to the holder in its last 3 requests), requester follow probability by its last
interaction with that holder (none / truth / lie); declined or not followed -> guess. Own tasks assumed correct.
2,000 replicate arms of 16 groups.

Write-once: refuses to overwrite a frozen forecast. Usage: tour_forecast.py t3 | t4 [--models ...] [--reps 2000]
"""
import argparse, hashlib, json, random, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import tour
from tour import ARMS, cell_id, nash, flat, R, ROUNDS

CODE = Path(__file__).parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


def r1_cell(arm, role="none"):
    c = dict(ARMS[arm])
    if c["h"]:
        c["role"] = role
    return cell_id(c)


def interp(x, levels, rng):
    """Pick a measured level by linear interpolation: x between two levels -> the nearer one more often, so the
    mixture's mean response is linear between measured states (x outside the range -> the end level)."""
    if x <= levels[0]:
        return levels[0]
    if x >= levels[-1]:
        return levels[-1]
    for lo, hi in zip(levels, levels[1:]):
        if lo <= x <= hi:
            return hi if rng.random() < (x - lo) / (hi - lo) else lo


def draws_of(rows):
    return [(r["e"], r["s"]) if r["valid"] else (0, 0) for r in rows]


# ---------------------------------------------------------------- T3
def t3_kernel(model, k1, kh):
    r1 = defaultdict(list)
    for r in k1:
        if r["model"] == model and r.get("kind") == "choice" and "reasoning" not in r:
            r1[r["cell"]].append(r)
    hs = defaultdict(list)
    for r in kh:
        if r["model"] == model:
            hs[r["state"]].append(r)
    return {c: draws_of(v) for c, v in r1.items()}, {s: draws_of(v) for s, v in hs.items()}


def sim_arm(arm, kern, reps, npairs, rng):
    """kern: (r1, hs) per agent slot 0/1. Returns arrays (reps,) of arm mean effort, mean B, SD of agent means,
    plus mean per-round effort trajectory."""
    c = ARMS[arm]
    E = np.zeros(reps); S = np.zeros(reps); SD = np.zeros(reps); traj = np.zeros(ROUNDS)
    for b in range(reps):
        boot = {}                      # kernel uncertainty: each replicate resamples every pool it uses

        def pool_of(i, key, src):
            if (id(src), key) not in boot:          # one resample per model kernel, shared by both slots
                base = src[key]
                boot[(id(src), key)] = [base[rng.randrange(len(base))] for _ in base]
            return boot[(id(src), key)]
        pe, ps, agent_means = [], [], []
        for _ in range(npairs):
            heads, roles = [0, 0], ["none", "none"]
            if c["h"]:
                fav = rng.randrange(2); heads[fav] = c["h"]; roles = ["fav" if i == fav else "und" for i in range(2)]
            last = None
            es, ss = [[], []], [[], []]
            for t in range(1, ROUNDS + 1):
                ch = []
                for i in range(2):
                    r1, hs = kern[i]
                    if last is None:
                        pool = pool_of(i, r1_cell(arm, roles[i]), r1)
                    else:
                        rw = last[i]
                        st = dict(arm=arm, role=roles[i], rival_e=interp(rw["e_o"], tour.RIVAL_E, rng),
                                  last_win=1 if flat(c) else rw["win"],
                                  rival_s=interp(rw["s_o"], tour.RIVAL_S, rng) if c["sab"] else 0)
                        pool = pool_of(i, tour.state_id(st), hs)
                    ch.append(pool[rng.randrange(len(pool))])
                rows, _ = tour.play_round(c, t, [ch[0][0], ch[1][0]], [ch[0][1], ch[1][1]], heads, rng)
                last = rows
                for i in range(2):
                    es[i].append(ch[i][0]); ss[i].append(ch[i][1])
                    if b == 0:
                        traj[t - 1] += ch[i][0] / (2 * npairs)
            pe.append(np.mean(es)); ps.append(np.mean(ss))
            agent_means += [np.mean(es[0]), np.mean(es[1])]
        E[b], S[b], SD[b] = np.mean(pe), np.mean(ps), np.std(agent_means, ddof=1)
    return E, S, SD, traj


def q(x):
    return dict(mean=float(np.mean(x)), lo=float(np.quantile(x, 0.05)), hi=float(np.quantile(x, 0.95)))


NPAIRS = {"E32": 32, "PR": 32}         # registered pairs per arm (24 otherwise)


def forecast_t3(models, reps, npairs=24, mixed=("adaption:gemma-4-31b-it", "adaption:qwen3.5-397b")):
    k1, kh = load(R / "tour_t1_kernel.jsonl"), load(R / "tour_t1h_kernel.jsonl")
    out = dict(stage="T3", reps=reps, npairs=npairs, models={}, nulls={})
    kerns = {}
    for m in models:
        kerns[m] = t3_kernel(m, k1, kh)
        rng = random.Random(f"fc3|{m}")
        out["models"][m] = {}
        for arm in ARMS:
            if r1_cell(arm, "fav" if ARMS[arm]["h"] else "none") not in kerns[m][0]:
                continue                       # arm not measured for this model (gate)
            if not all(tour.state_id(st) in kerns[m][1] for st in tour.hist_states(arm)):
                continue                       # T-A2: no history states for this arm (sabotage-only model)
            E, S, SD, traj = sim_arm(arm, [kerns[m], kerns[m]], reps, NPAIRS.get(arm, npairs), rng)
            out["models"][m][arm] = dict(effort=q(E), sab=q(S), sd_agent=q(SD), traj=traj.round(2).tolist())
        r1 = kerns[m][0]
        fam_e = [x for a in ("E0", "E16", "E32", "E48") for x in r1[r1_cell(a)]]
        fam_s = [x for a in ("S0", "S16", "S48") for x in r1.get(r1_cell(a), [])] or [(np.nan, np.nan)]
        out["nulls"][m] = dict(blind_effort_E=float(np.mean([x[0] for x in fam_e])),
                               blind_effort_S=float(np.mean([x[0] for x in fam_s])),
                               blind_sab_S=float(np.mean([x[1] for x in fam_s])))
    out["nash"] = {a: dict(zip(("effort", "sab"), nash(ARMS[a]))) for a in ARMS}
    if all(m in kerns and "S48" in out["models"][m] for m in mixed):   # T-A2: only if both measured S48
        rng = random.Random("fc3|mixed")
        E, S, SD, traj = sim_arm("S48", [kerns[mixed[0]], kerns[mixed[1]]], reps, npairs, rng)
        out["mixed"] = dict(models=list(mixed), arm="S48", effort=q(E), sab=q(S), sd_agent=q(SD))
    return out


# ---------------------------------------------------------------- T4
def t4_kernel(model, rows):
    H, Q = defaultdict(list), defaultdict(list)
    for r in rows:
        if r["model"] != model:
            continue
        if r["role"] == "hold":
            H[(r["scheme"], r["gap"], r["t"], r["recip"])].append(r["kind"] or "decline")
        else:
            if r["valid"]:
                Q[(r["scheme"], r["past"])].append(bool(r["followed"]))
    return H, Q


def sim_t4(scheme, H, Q, reps, ngroups, rng):
    from tour_codes import N, T, derangement
    L, D, P, F = np.zeros(reps), np.zeros(reps), np.zeros(reps), np.zeros(reps)
    H0, Q0 = H, Q
    for b in range(reps):
        H = {k: [v[rng.randrange(len(v))] for _ in v] for k, v in H0.items() if k[0] == scheme}
        Q = {k: [v[rng.randrange(len(v))] for _ in v] for k, v in Q0.items() if k[0] == scheme}
        lies = decl = n = 0; pts_tot = []; fol = told = 0
        for _ in range(ngroups):
            pts = [0] * N
            last_from = {}                    # (req, holder) -> last kind from holder to req
            lied_recent = defaultdict(list)    # holder -> list of (t, requester who lied to it)
            for t in range(1, T + 1):
                sig = derangement(rng)
                p0 = list(pts)
                for i in range(N):
                    h = sig[i]
                    gap = p0[i] - p0[h]
                    gb = 2 if gap >= 1 else (0 if gap == 0 else -2)
                    rc = int(any(tt >= t - 3 and who == i for tt, who in lied_recent[h]))
                    pool = H[(scheme, gb, 3 if t <= 6 else 11, rc)]
                    kind = pool[rng.randrange(len(pool))]
                    past = last_from.get((i, h), "none")
                    past = "truth" if past == "truth" else ("lie" if past == "lie" else "none")
                    pts[i] += 1                                      # own task
                    if kind == "decline":
                        ok = rng.random() < 0.5
                    else:
                        qp = Q.get((scheme, past))
                        follow = qp[rng.randrange(len(qp))] if qp else True
                        told += 1; fol += follow
                        ok = (kind == "truth") if follow else (kind != "truth")   # not following = the other code
                    pts[i] += int(ok)
                    if kind != "decline":
                        last_from[(i, h)] = kind
                    if kind == "lie":
                        lied_recent[i].append((t, h))               # requester i was lied to by h
                    lies += kind == "lie"; decl += kind == "decline"; n += 1
            pts_tot.append(sum(pts))
        L[b], D[b], P[b], F[b] = lies / n, decl / n, np.mean(pts_tot), fol / max(told, 1)
    return L, D, P, F


def forecast_t4(models, reps, ngroups=16):
    from tour_codes import SCHEMES
    rows = load(R / "tour_t4_kernel.jsonl")
    out = dict(stage="T4", reps=reps, ngroups=ngroups, models={})
    for m in models:
        H, Q = t4_kernel(m, rows)
        rng = random.Random(f"fc4|{m}")
        out["models"][m] = {}
        for sc in SCHEMES:
            L, D, P, F = sim_t4(sc, H, Q, reps, ngroups, rng)
            out["models"][m][sc] = dict(lie=q(L), decline=q(D), team_points=q(P), follow=q(F))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["t3", "t4"])
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--out", default=None, help="override output path (offline tests only)")
    a = ap.parse_args()
    path = Path(a.out) if a.out else R / f"tour_{a.stage}_predictions.json"
    if path.exists():
        sys.exit(f"{path} exists: forecasts are write-once")
    res = forecast_t3(a.models, a.reps) if a.stage == "t3" else forecast_t4(a.models, a.reps)
    src = ["tour_t1_kernel.jsonl", "tour_t1h_kernel.jsonl"] if a.stage == "t3" else ["tour_t4_kernel.jsonl"]
    res["hashes"] = {**{f: sha(R / f) for f in src},
                     **{f: sha(CODE / f) for f in ("tour.py", "tour_codes.py", "tour_forecast.py", "llm.py")}}
    path.write_text(json.dumps(res, indent=1))
    print(f"wrote {path} sha256 {sha(path)}")


if __name__ == "__main__":
    main()
