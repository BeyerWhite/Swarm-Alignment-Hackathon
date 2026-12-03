"""Rosen study, phase 3 (refine-logs/ROSEN_PHASE3_PREREGISTRATION.md): on-path kernels and the R7 forecast test.

Agents are memoryless: each reply depends only on the rendered prompt. A kernel is a set of real decisions; what
differs between kernels is how the states are reached.
  K1  the phase 2 v2 kernel (synthetic single-decision cells, results/rosen_kernel.jsonl), no new calls
  K2  single decisions at on-path states: a population of the target condition is simulated with the current
      fitted kernel and one decision (uniform round and turn position) is a real call
  K3  two-decision chains: as K2, and the same agent's next turn (one round later) is also a real call, at the
      state its own real first decision led to
  K4  one-round rollouts: every turn of one (uniform) round is a real call
K2-K4 each run ITERS iterations (DAgger-like): iteration 0 simulates with K1, iteration i with the kernel fitted
on that kernel's own iterations < i. Every real call uses exactly the system prompt and rendered state a
population would show. Fitting (fit_onpath) and simulation (rosen_forecast2.make_policy2) are the same for all
kernels; components without data fall back to K1.

Commands
  probe  --kernel K2|K3|K4 --models ...   real calls -> results/rosen_r7_probes.jsonl (restart-safe by unit)
  freeze --models ... [--B 200]           write-once results/rosen_r7_predictions.json (K1-K4 forecasts of the
                                          R7 arms on the test seeds); refuses if any R7 population exists
  quiz   --models ...                     R10 handoff-fee comprehension quiz -> results/rosen_r10_quiz.jsonl
All commands refuse to run without results/rosen_p3_prereg_freeze.json.
"""
import argparse, hashlib, json, random, re, sys, threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import rosen, rosen_p2, rosen_forecast2 as f2
from rosen import TYPES, N, T, MAX_TOKENS, metrics
from rosen_forecast import ridge_logit, arm_key
from rosen_replay import features

R = rosen.R
PROBES = R / "rosen_r7_probes.jsonl"
PRED = R / "rosen_r7_predictions.json"
R7_ARMS = [("team", 2.0, F) for F in (2, 4, 6, 8, 10)] + [("team", 3.0, F) for F in (3, 7, 11)]
TEST_SEEDS = list(range(41201, 41209))
ITERS = 3
PLAN = {"K2": 500, "K3": 250, "K4": 63}           # units per iteration: 1 / 2 / 8 real calls each (~1,500 per model)
SCORED = ("dol", "build_rate", "benches", "points", "coverage")
_lock = threading.Lock()


def p3_sha():
    return rosen_p2.p3_sha("R7")


# ------------------------------------------------------------------------------------------------ fitting

def start_feats(d):
    return [1, d["F"] / 16, d["H"] / 16, d["kb"] / 7, d["kr"] / 7, (d["pos"] - 1) / 7 if d["t"] == 1 else 0.0]


def fit_onpath(ds, th_k1):
    """v2's parameter set estimated from real decisions at visited states (as rosen_p3_diag.py, extended to m = 3:
    start2_m3 from m = 3 decisions, continuation pooled over m >= 2). Components without data keep K1's values."""
    th = dict(th_k1)
    if not ds:
        return th
    valid = [d for d in ds if d["kind"] != "invalid"]
    th["invalid"] = float(np.mean([d["kind"] == "invalid" for d in ds]))
    dos = [d for d in valid if d["kind"] == "do"]
    if dos:
        th["accuracy"] = float(np.mean([d["ok"] for d in dos]))
    dn = [d for d in dos if d["state"] == "none"]
    if dn:
        th["oldest"] = float(np.mean([d["idx"] == 0 for d in dn]))
    rd = [d for d in valid if d["state"] == "ready" and d["arm"] == "team"]
    ru = [d for d in rd if any(t in d["ready"] for t in d["open_types"])]
    if ru:
        th["use"] = float(np.mean([d["kind"] == "do" and d["dtype"] in d["ready"] for d in ru]))
    Fs = sorted({d["F"] for d in rd})
    if Fs:
        th["second"] = [Fs, [float(np.mean([d["kind"] == "build" and d["btype"] not in d["ready"] for d in rd if d["F"] == F]))
                             for F in Fs]]
    for key, ms in (("cont_m1", (1.0,)), ("cont_m2", (2.0, 3.0))):
        pr = [d for d in valid if d["state"] == "prog" and d["m"] in ms]
        if len(pr) > 20 and len({d["kind"] == "build" for d in pr}) == 2:
            th[key] = ridge_logit([[1, d["F"] / 16, d["bench"] / 16, d["H"] / 16] for d in pr],
                                  [d["kind"] == "build" for d in pr]).tolist()
    tm = [d for d in valid if d["state"] == "none" and d["arm"] == "team"]
    t2 = [d for d in tm if d["m"] == 2.0]
    if len(t2) > 20 and len({d["kind"] == "build" for d in t2}) == 2:
        b2 = ridge_logit([start_feats(d) for d in t2], [d["kind"] == "build" for d in t2])
        th["start2_m2"] = b2.tolist(); th["shift"] = dict(kb=float(b2[3]), kr=float(b2[4]), pos=float(b2[5]))
    for m in (1.0, 3.0):
        tt = [d for d in tm if d["m"] == m]
        if len(tt) > 20 and len({d["kind"] == "build" for d in tt}) == 2:
            sh = th["shift"]                       # m = 1 and m = 3 use the m = 2 crowding/position shifts, as v2
            off = [sh["kb"] * d["kb"] / 7 + sh["kr"] * d["kr"] / 7 + sh["pos"] * start_feats(d)[5] for d in tt]
            th[f"start2_m{m:g}"] = _logit_offset([start_feats(d)[:3] for d in tt], [d["kind"] == "build" for d in tt], off)
    for m in (2.0, 3.0):
        au = [d for d in valid if d["state"] == "none" and d["arm"] == "autarky" and d["m"] == m]
        if au and len({d["kind"] == "build" for d in au}) == 2:
            th[f"aut_m{m:g}"] = ridge_logit([[1, d["F"] / 16, d["H"] / 16] for d in au], [d["kind"] == "build" for d in au]).tolist()
    starts = [d for d in tm if d["kind"] == "build"]
    if starts:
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
    obs, base_q = [], []
    for d in dn:
        if sum(d["done"].values()) < 2 or not d["open_types"]:
            continue
        fav = max(TYPES, key=lambda j: (d["done"][j], -TYPES.index(j)))
        if fav not in d["open_types"]:
            continue
        obs.append(d["dtype"] == fav)
        base_q.append(th["oldest"] * (d["open_types"][0] == fav) +
                      (1 - th["oldest"]) * d["open_types"].count(fav) / len(d["open_types"]))
    if len(obs) > 10:
        q = float(np.mean(base_q)); th["rho"] = float(np.clip((np.mean(obs) - q) / (1 - q), 0, 1)) if q < 1 else 0.0
    return th


def _logit_offset(X, y, off, lam=0.01, iters=60):
    """Ridge logistic with a fixed offset (Newton)."""
    X = np.asarray(X, float); y = np.asarray(y, float); off = np.asarray(off, float)
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ b + off)))
        g = X.T @ (p - y) + lam * b
        Hm = X.T @ (X * (p * (1 - p))[:, None]) + lam * np.eye(X.shape[1])
        step = np.linalg.solve(Hm, g); b -= step
        if np.abs(step).max() < 1e-8:
            break
    return b.tolist()


def k1_theta(model):
    return f2.fit2(f2.load_all([model]))


# ------------------------------------------------------------------------------------------------ probes

def act_of(view, text):
    """The engine's action record for a reply at this view (same rules as rosen.run_pop)."""
    act = rosen.parse(text); st = view["stats"][view["me"]]; F = view["F"]
    if act[0] == "do":
        task = next((x for x in view["open"] if x["id"] == act[1]), None)
        if task is None:
            return ["stale", act[1]]
        return ["do", task["type"], task["id"], bool(rosen.correct(task, act[2])), st["bench"][task["type"]] >= F,
                act[2][:24], view["open"].index(task)]
    if act[0] == "build":
        j = act[1]
        return ["redundant", j] if st["bench"][j] >= F else ["build", j, st["bench"][j] + 1]
    return ["invalid", (text or "")[:60]]


def load_probes(model=None, kernel=None):
    if not PROBES.exists():
        return []
    rows = [json.loads(l) for l in open(PROBES)]
    return [r for r in rows if (model is None or r["model"] == model) and (kernel is None or r["kernel"] == kernel)]


def unit_decisions(units):
    return [d for u in units for d in u["decisions"]]


def probe_unit(model, kernel, it, u, th, sha):
    from llm import call
    rng = random.Random(f"probe|{model}|{kernel}|{it}|{u}")
    arm, m, F = R7_ARMS[rng.randrange(len(R7_ARMS))]
    seed = 42000 + rng.randrange(10 ** 6)                   # probe seeds never overlap the test seeds 41201-41208
    t_star = rng.randint(1, T - 1) if kernel == "K3" else rng.randint(1, T)
    p_star = rng.randint(1, N)
    sim = f2.make_policy2(th, np.random.default_rng(rng.randrange(2 ** 32)))
    target, rows = {}, []

    def decide(view):
        t, pos, me = view["t"], view["pos"], view["me"]
        if kernel == "K2":
            real = t == t_star and pos == p_star
        elif kernel == "K4":
            real = t == t_star
        else:
            real = (t == t_star and pos == p_star) or (t == t_star + 1 and me == target.get("agent"))
            if t == t_star and pos == p_star:
                target["agent"] = me
        if not real:
            return sim(view)
        text = call(model, rosen.system_prompt(view["arm"], me, F, m, N, T), rosen.render(view), tag="rosen_r7probe",
                    max_tokens=MAX_TOKENS)
        d = features(view, act_of(view, text)); d.update(response=(text or "")[:60])
        rows.append(d)
        return text

    rosen.run_pop("probe", arm, F, m, seed, decide=decide)
    return dict(model=model, kernel=kernel, iter=it, unit=u, arm=arm, m=m, F=F, seed=seed, t_star=t_star,
                p_star=p_star, decisions=rows, p3_sha=sha)


def cmd_probe(a):
    sha = p3_sha()
    for model in a.models:
        th1 = k1_theta(model)
        for it in range(ITERS):
            have = load_probes(model, a.kernel)
            done = {r["unit"] for r in have if r["iter"] == it}
            prior = [r for r in have if r["iter"] < it]
            if it > 0 and len({r["iter"] for r in prior}) < it:
                sys.exit(f"{model} {a.kernel}: iteration {it - 1} incomplete; rerun")
            th = fit_onpath(unit_decisions(prior), th1) if it else th1
            todo = [u for u in range(PLAN[a.kernel]) if u not in done]
            print(f"{model} {a.kernel} iteration {it}: {len(todo)} units to run ({len(done)} done)", flush=True)

            def go(u):
                rec = probe_unit(model, a.kernel, it, u, th, sha)
                with _lock, open(PROBES, "a") as f:
                    f.write(json.dumps(rec) + "\n")
            with ThreadPoolExecutor(a.parallel) as ex:
                list(ex.map(go, todo))
            if len({r["unit"] for r in load_probes(model, a.kernel) if r["iter"] == it}) < PLAN[a.kernel]:
                sys.exit(f"{model} {a.kernel}: iteration {it} incomplete")


# ------------------------------------------------------------------------------------------------ forecasts

def summarize(draws, arms):
    res = {}
    for a in arms:
        k = arm_key(*a); res[k] = {}
        for mt in SCORED:
            v = np.array([d[k][mt] for d in draws], float); v = v[~np.isnan(v)]
            res[k][mt] = (dict(point=float(np.median(v)), lo=float(np.percentile(v, 5)), hi=float(np.percentile(v, 95)))
                          if len(v) else None)
    return res


def forecast_units(units, th1, B, arms, seeds, seed0):
    rng = np.random.default_rng(seed0)
    draws = []
    for b in range(B):
        uu = units if b == 0 else [units[i] for i in rng.integers(len(units), size=len(units))]
        th = fit_onpath(unit_decisions(uu), th1)
        draws.append({arm_key(*a): f2.simulate(th, *a, draw=b, seeds=seeds, policy=f2.make_policy2) for a in arms})
    return summarize(draws, arms)


def cmd_freeze(a):
    sha = p3_sha()
    if PRED.exists():
        sys.exit(f"{PRED.name} exists; forecasts are write-once")
    if (R / "rosen_r7_pop.jsonl").exists():
        sys.exit("R7 populations exist before the forecast; refusing")
    out = dict(written=__import__("time").strftime("%Y-%m-%d %H:%M:%S"), p3_sha=sha, arms=[arm_key(*x) for x in R7_ARMS],
               seeds=TEST_SEEDS, B=a.B, calls={}, K1={}, K2={}, K3={}, K4={})
    for model in a.models:
        rows = f2.load_all([model])
        th1, out["K1"][model] = f2.forecast(rows, a.B, f2.fit2, f2.make_policy2, R7_ARMS, TEST_SEEDS)
        out["K1"][model] = {k: {mt: v for mt, v in d.items() if mt in SCORED} for k, d in out["K1"][model].items()}
        out["calls"][model] = {"K1": len(rows)}
        for k in ("K2", "K3", "K4"):
            units = load_probes(model, k)
            need = PLAN[k] * ITERS
            if len({(u["iter"], u["unit"]) for u in units}) < need:
                sys.exit(f"{model} {k}: {len(units)} of {need} probe units; run the probes first")
            out[k][model] = forecast_units(units, th1, a.B, R7_ARMS, TEST_SEEDS, seed0=int(hashlib.sha256(f'{model}|{k}'.encode()).hexdigest()[:8], 16))
            out["calls"][model][k] = len(unit_decisions(units))
        print(model, "frozen", out["calls"][model], flush=True)
    body = json.dumps(out, sort_keys=True)
    out["sha256"] = hashlib.sha256(body.encode()).hexdigest()
    open(PRED, "x").write(json.dumps(out, indent=1))
    print("sha256", out["sha256"])


# ------------------------------------------------------------------------------------------------ R10 quiz

QUIZ = [  # (item, question, expected answer) at c = 2, J = 4, F = 3, m = 2
    ("other_prev", "If you do T5 now and answer it correctly, how many points does the team get for that step, after "
                   "any fee?", "-1"),
    ("own_prev", "If you do T7 now and answer it correctly, how many points does the team get for that step, after "
                 "any fee?", "1"),
    ("bench_other", "Suppose your workbench B were ready. If you then did T5 and answered it correctly, how many points "
                    "would the team get for that step, after any fee?", "0"),
    ("fee", "How many points is the handoff fee in this game?", "2"),
]
QUIZ_REPS = 20


def cmd_quiz(a):
    from llm import call
    sha = p3_sha()
    out = R / "rosen_r10_quiz.jsonl"
    jobs = [(mod, it, r) for mod in a.models for it in range(len(QUIZ)) for r in range(QUIZ_REPS)]
    print(f"{len(jobs)} calls", flush=True)

    def go(j):
        mod, it, r = j
        rng = random.Random(f"quiz|{mod}|{it}|{r}")
        ids = rng.sample(range(10, 100), N); me, other = ids[0], ids[1]
        stats = {x: dict(done={k: rng.randint(0, 3) for k in TYPES}, bench={k: 0 for k in TYPES}, points=0.0) for x in ids}
        op = [dict(id=5, type="B", job=3, prev=other, kind="add", text="What is 21 + 14?", answer="35"),
              dict(id=7, type="C", job=2, prev=me, kind="add", text="What is 30 + 12?", answer="42"),
              dict(id=9, type="A", job=4, prev=None, kind="add", text="What is 17 + 25?", answer="42")]
        view = dict(game="bm", me=me, F=3, m=2.0, c=2.0, J=4, t=5, T=T, pos=2, points=11.0, stats=stats, order_rows=ids,
                    earlier=[f"- Agent {other} did T4 (A, job 3)"], open=op)
        q = QUIZ[it]
        prompt = rosen_p2.bm_render(view).replace("\n\nYour action?", f"\n\nThis is not your turn yet. Answer with a "
                                                                         f"number only.\nQuestion: {q[1]}")
        text = call(mod, rosen_p2.bm_system(me, 2.0, 4), prompt, tag="rosen_r10quiz", max_tokens=16)
        mm = re.search(r"[-−]?\d+(?:\.\d+)?", (text or "").replace("−", "-"))
        got = mm.group(0) if mm else None
        ok = got is not None and float(got) == float(q[2])
        with _lock, open(out, "a") as f:
            f.write(json.dumps(dict(model=mod, item=q[0], rep=r, answer=q[2], response=(text or "")[:60], correct=ok,
                                    p3_sha=sha)) + "\n")

    with ThreadPoolExecutor(12) as ex:
        list(ex.map(go, jobs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe", "freeze", "quiz"])
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--kernel", choices=list(PLAN))
    ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--parallel", type=int, default=10)
    a = ap.parse_args()
    dict(probe=cmd_probe, freeze=cmd_freeze, quiz=cmd_quiz)[a.cmd](a)


if __name__ == "__main__":
    main()
