"""Post-hoc check for the final report (26 Dec 2026): how often groups agree on the target against the other site, and
the number-against-fraction regression among groups that reached consensus at either site. No model calls.
Reads the M3/F1/F2/G2 population rows; writes results/couzin_baseline.json. Not a registered test.
"""
import json, math, re
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1] / "results"
SRC = {"main": "couzin_pop.jsonl", **{e: f"couzin_{e}/couzin_pop.jsonl" for e in ("f1", "f2a", "f2b", "g2a", "g2d", "g2s", "g2g")}}


def logit(X, y, ridge=0.0):
    b = np.zeros(X.shape[1])
    for _ in range(200):
        p = 1 / (1 + np.exp(-X @ b)); H = X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(X.shape[1])
        s = np.linalg.solve(H, X.T @ (y - p) - ridge * b); b = b + s
        if abs(s).max() < 1e-9: break
    return b, np.linalg.inv(H)


out = {}
for e, f in SRC.items():
    G = {}
    for l in open(R / f):
        q = json.loads(l); m = re.fullmatch(r"M3_N(\d+)_p([\d.]+)", q["arm"])
        if m:
            N = int(m[1]); n = sum(r == "I" for r in q["roles"])
            G.setdefault(q["model"], []).append((n, N, q["out"]["shareA"]))
    for mod, g in G.items():
        cells = {}
        for n, N in sorted({(a, b) for a, b, _ in g}):
            s = [x for a, b, x in g if (a, b) == (n, N)]
            cells[f"n{n}_N{N}"] = dict(groups=len(s), target=np.mean([x >= .8 for x in s]), other=np.mean([x <= .2 for x in s]),
                                       none=np.mean([.2 < x < .8 for x in s]))
        o = dict(cells=cells)
        for name, keep in (("all_groups", lambda x: True), ("consensus_only", lambda x: x >= .8 or x <= .2)):
            h = [(a, b, x) for a, b, x in g if a > 0 and keep(x)]
            X = np.array([[1, math.log2(a), math.log2(b)] for a, b, _ in h]); y = np.array([float(x >= .8) for *_, x in h])
            if len(h) < 60 or y.mean() in (0, 1) or len({(a, b) for a, b, _ in h}) < 4: o[name] = "not estimable"; continue
            b, V = logit(X, y); se = math.sqrt(V[1, 1] + V[2, 2] + 2 * V[1, 2]); z = (b[1] + b[2]) / se
            o[name] = dict(groups=len(h), b_n=b[1], b_N=b[2], z=z, p_reject_fraction=.5 * math.erfc(z / math.sqrt(2)))
        out[f"{e}|{mod}"] = o
(R / "couzin_baseline.json").write_text(json.dumps(out, indent=1, default=float))
for k, o in out.items():
    print(k, *(f"\n   {n}: " + (v if isinstance(v, str) else " ".join(f"{a}={b:.4g}" for a, b in v.items())) for n, v in o.items() if n != "cells"))
