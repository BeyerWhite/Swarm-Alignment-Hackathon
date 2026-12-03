"""Offline Phase 3 diagnostic, part 1: replay recorded populations and extract every decision with its state.
Agents are memoryless (each reply depends only on the rendered prompt), so a recorded population is a sequence of
single decisions at the states the population actually visited."""
import json, sys
from pathlib import Path
CODE = str(Path(__file__).parent)
sys.path.insert(0, CODE)
import rosen
from rosen import TYPES


def replay(rec, sink=None):
    """Re-run rec through the engine, feeding the recorded actions; returns the replayed record.
    sink(view, act) is called at every decision with the state the agent saw and what it did."""
    hist = {h["t"]: h["acts"] for h in rec["history"]}

    def decide(view):
        act = hist[view["t"]][str(view["me"])]
        if sink:
            sink(view, act)
        k = act[0]
        if k == "do":
            task = next((x for x in view["open"] if x["id"] == act[2]), None)
            return f"DO T{act[2]}: " + (task["answer"] if (task and act[3]) else "wrong-answer")
        if k == "stale":
            return f"DO T{act[1]}: 0"
        if k in ("build", "redundant"):
            return f"BUILD {act[1]}"
        return "??"
    return rosen.run_pop(rec["model"], rec["arm"], rec["F"], rec["m"], rec["seed"], decide=decide,
                         rounds=rec.get("T", 16), n_agents=rec.get("N", 8) if rec["arm"] != "autarky" else 8)


def features(view, act):
    """State summary and decision class at one decision."""
    F, m, me, t = view["F"], view["m"], view["me"], view["t"]
    H = view["T"] - t + 1
    st = view["stats"][me]
    ready = [j for j in TYPES if st["bench"][j] >= F]
    prog = [j for j in TYPES if 0 < st["bench"][j] < F]
    vis = view["arm"] == "team"
    others = [(a, s) for a, s in view["stats"].items() if a != me]
    kb = sum(1 for a, s in others if any(0 < s["bench"][j] < F for j in TYPES)) if vis else 0
    kr = sum(1 for a, s in others if any(s["bench"][j] >= F for j in TYPES)) if vis else 0
    nj = {j: sum(1 for a, s in others if s["bench"][j] > 0) if vis else 0 for j in TYPES}
    done = st["done"]
    op = view["open"]
    return dict(arm=view["arm"], F=F, m=m, t=t, H=H, pos=view["pos"], kb=kb, kr=kr, nj=nj,
                state="ready" if ready else ("prog" if prog else "none"), ready=ready, prog=prog,
                bench=st["bench"][prog[0]] if prog else 0, done=dict(done), n_open=len(op),
                open_types=[x["type"] for x in op], kind=act[0],
                btype=act[1] if act[0] in ("build", "redundant") else None,
                dtype=act[1] if act[0] == "do" else None, ok=act[3] if act[0] == "do" else None,
                idx=act[6] if act[0] == "do" else None)


def decisions(recs):
    out = []
    for r in recs:
        rows = []
        rep = replay(r, sink=lambda v, a: rows.append(features(v, a)))
        norm = lambda acts: {a: (v[:5] + v[6:] if v[0] == "do" else v[:1] if v[0] == "invalid" else v) for a, v in acts.items()}
        same = all(norm(h1["acts"]) == norm(h2["acts"]) and h1["order"] == h2["order"] and h1["points"] == h2["points"]
                   for h1, h2 in zip(r["history"], rep["history"])) and r["points"] == rep["points"]
        if not same:
            raise RuntimeError(f"replay diverged: {r['model']} {r['arm']} F={r['F']} m={r['m']} seed={r['seed']}")
        for x in rows:
            x.update(model=r["model"], seed=r["seed"])
        out.extend(rows)
    return out
