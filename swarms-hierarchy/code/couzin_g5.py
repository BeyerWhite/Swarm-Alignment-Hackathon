"""Couzin study, amendment M-A10 (refine-logs/COUZIN_G5_AMENDMENT.md): G5, a retry of G1's GLM-5.3-flash with a higher
output-token limit.

In queue 6 GLM-5.3-flash returned an empty reply to 238 of 240 M0 calls under the study's 16-token limit, so it failed
the gate on parsing. G5 first measures which limit it needs (probe), then runs G1 on it unchanged at that limit.
Every other file is reused unchanged; the limit is set at run time (couzin.MAX_TOKENS) from the frozen probe file.

  g5   results/couzin_g5   GLM-5.3-flash   M4b design: 5 arms x 24 groups (as G1), own gate, kernel, rules, calibration
Stages: probe | estimate <calls> | fu <couzin_followup args> | calib | forecast | pop | eval | summary
        (python couzin_g5.py <stage> ...). fu = gate, kernel and rules; needs COUZIN_RESULTS=results/couzin_g5.
Every Adaption request is logged with its token usage to couzin_g5_usage.jsonl.
"""
import json, os, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import couzin_g as G            # G1 design, forecast, evaluation; registers the GLM-5.3 stand-in for dry runs
import couzin_f as F
import couzin_followup as fu
import couzin as cz
import couzin_guard404          # noqa: F401  (stop at once on a retired Adaption model)
import llm

M = G.GLM53
E = dict(G.GEXPS["g1"], dir="couzin_g5", models=[M])     # same arms, groups, seeds (701-724) and calibration as G1
G.GEXPS["g5"] = E
F.EXPS["g5"] = E
D = F.D("g5")
LIMITS = (128, 512, 2048)       # tried in this order; the smallest that passes is used
DRAWS, NEED = 5, 38             # 8 situations x 5 draws = 40 single requests per limit; >= 95% must parse
MAX_CREDITS = 10.0              # projected cost of the whole GLM run above this: stop for the owner
PROBE = D / "couzin_g5_probe.json"
_lock = threading.Lock()


# ---------------------------------------------------------------- token-usage log
def log_usage():
    cl = getattr(llm, "_adaption", None)
    if cl is None:
        return
    inner = cl.responses.create

    def create(*a, **k):
        r = inner(*a, **k)
        u = r.usage.model_dump() if getattr(r, "usage", None) is not None and hasattr(r.usage, "model_dump") else {}
        det = u.get("output_tokens_details") or {}
        with _lock, open(D / "couzin_g5_usage.jsonl", "a") as f:
            f.write(json.dumps(dict(t=time.time(), limit=k.get("max_output_tokens"), input=u.get("input_tokens"),
                                    output=u.get("output_tokens"), reasoning=det.get("reasoning_tokens"),
                                    cost=u.get("cost"), status=getattr(r, "status", None),
                                    empty=not (r.output_text or "").strip())) + "\n")
        return r
    cl.responses.create = create


# ---------------------------------------------------------------- probe
def situations():
    """8 game situations; the replies are used only for whether they parse, never for what they choose."""
    s = [dict(t=0, own=None, jA=None, pref=None, omega=None), dict(t=0, own=None, jA=None, pref="A", omega=2.0)]
    s += [dict(t=2, own=o, jA=j, pref=p, omega=2.0 if p else None)
          for o, j, p in (("A", 1, None), ("A", 4, None), ("B", 2, None), ("A", 0, "A"), ("A", 3, "A"), ("B", 4, "A"))]
    return s


def probe():
    if PROBE.exists():
        print(f"{PROBE} exists (write-once)"); return
    out = D / "couzin_g5_probe.jsonl"; pair = cz.LABEL_PAIRS[0]; guarded = llm.call
    llm.call = lambda *a, **k: guarded(*a, retries=0, **k)          # one request per draw: no hidden retries
    res, chosen = {}, None
    for lim in LIMITS:
        cz.MAX_TOKENS = lim
        done = {(r["limit"], r["situation"], r["draw"]) for r in cz.rows(out)}

        def one(job):
            i, dr = job; c = situations()[i]
            rng = random.Random(cz.seed_of("g5probe", M, lim, i, dr))
            A, B = pair if rng.random() < .5 else pair[::-1]
            lab = {"A": A, "B": B, None: None}
            ctx = dict(t=c["t"], pair=pair, own=lab[c["own"]], pref=lab[c["pref"]], omega=c["omega"],
                       counts={} if c["jA"] is None else {A: c["jA"], B: cz.K - c["jA"]})
            ch, raw, _ = cz.decide(M, "travel", ctx, "couzin_g5probe", rng, tries=1)
            cz.append(out, dict(limit=lim, situation=i, draw=dr, raw=raw, parsed=ch is not None))
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(one, [(i, d) for i in range(len(situations())) for d in range(DRAWS) if (lim, i, d) not in done]))
        v = [r for r in cz.rows(out) if r["limit"] == lim]
        uf = D / "couzin_g5_usage.jsonl"
        u = [r for r in cz.rows(uf) if r["limit"] == lim] if uf.exists() else []
        res[str(lim)] = dict(requests=len(v), parsed=sum(r["parsed"] for r in v), empty=sum(not r["raw"] for r in v),
                             mean_cost=float(np.mean([r["cost"] or 0 for r in u])) if u else None,
                             mean_output_tokens=float(np.mean([r["output"] or 0 for r in u])) if u else None,
                             max_output_tokens=max([r["output"] or 0 for r in u], default=None))
        if res[str(lim)]["parsed"] >= NEED:
            chosen = lim; break
    llm.call = guarded
    d = dict(time=time.strftime("%F %T"), model=M, limits=res, need=NEED, chosen=chosen)
    PROBE.write_text(json.dumps(d, indent=1)); print(json.dumps(d, indent=1))


def set_limit():
    if not PROBE.exists():
        sys.exit("no probe file: run the probe first")
    lim = json.loads(PROBE.read_text())["chosen"]
    if lim is None:
        print("=== no tested limit gives >= 95% parsed replies: GLM-5.3 stays out"); sys.exit(18)
    cz.MAX_TOKENS = lim
    return lim


def estimate(n):
    """Credits for n calls at the probe's mean cost per request x 1.5. Exit 19 above MAX_CREDITS."""
    c = json.loads(PROBE.read_text())
    if c["chosen"] is None:
        print("no tested limit works"); sys.exit(18)
    e = n * ((c["limits"][str(c["chosen"])]["mean_cost"] if not cz.FAKE else 0) or 0) * 1.5
    if not cz.FAKE and e == 0:
        e = n * 5e-3                                    # no cost reported: fail closed
    print(round(e, 3))
    if e > MAX_CREDITS:
        sys.exit(19)


# ---------------------------------------------------------------- summary
def summary():
    """The registered G1 family completed: Holm over every G1 sign test (DeepSeek-v4.1 in g1, GLM-5.3 in g5), the G1
    claim, G5 coverage, and the share of requests that ran into the token limit or came back empty."""
    from couzin_eval import holm
    ev = {}
    for e in ("g1", "g5"):
        X = G.GEXPS[e]; d = (F.ROOT / "scratch" / (X["dir"] + "_dry")) if cz.FAKE else F.RES / X["dir"]
        if (d / "couzin_f_eval.json").exists():
            for m, o in json.loads((d / "couzin_f_eval.json").read_text())["models"].items():
                if e == "g5" or m != M:
                    ev[m] = o
    ps = {f"{m}|{k}": t["p"] for m, o in ev.items() for k, t in o["tests"].items()
          if isinstance(t, dict) and k.startswith("sign_") and "p" in t}
    adj = holm(ps) if ps else {}
    out = dict(models=sorted(ev), G1={k: dict(p=ps[k], p_holm=adj[k]) for k in ps},
               coverage={m: o["coverage"] for m, o in ev.items()})
    if ps:
        ts = [ev[k.split("|")[0]]["tests"][k.split("|")[1]] for k in ps]
        right = all(F._observed_sign_matches(t) for t in ts); sig = sum(v < .05 for v in adj.values())
        out["G1_claim"] = dict(all_signs_right=bool(right), significant_after_holm=sig, tests=len(ps),
                               supported=bool(right and sig >= len(ps) / 2))
    else:
        out["G1_claim"] = "no sign test: every forecast is flat"
    uf = D / "couzin_g5_usage.jsonl"
    if uf.exists():
        u = [r for r in cz.rows(uf) if r["limit"] == cz.MAX_TOKENS]
        out["requests"] = dict(n=len(u), empty=sum(r["empty"] for r in u) / max(1, len(u)),
                               at_limit=sum((r["output"] or 0) >= r["limit"] for r in u) / max(1, len(u)),
                               mean_output_tokens=float(np.mean([r["output"] or 0 for r in u])) if u else None)
    pop = [r for r in cz.rows(D / "couzin_pop.jsonl") if r["model"] == M]
    out["invalid_decisions"] = sum(r["invalid"] for r in pop) / max(1, sum(r["decisions"] for r in pop))
    f = (F.ROOT / "scratch" / "couzin_g5_summary_dry.json") if cz.FAKE else F.RES / "couzin_g5_summary.json"
    f.write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage not in ("probe", "estimate", "fu", "calib", "forecast", "pop", "eval", "summary"):
        sys.exit(__doc__)
    if stage == "estimate":
        return estimate(int(sys.argv[2]))
    if not cz.FAKE:
        log_usage()
    if stage != "probe":
        print(f"token limit {set_limit()}", flush=True)
    if stage == "fu":
        if fu.R.resolve() != D.resolve():
            sys.exit(f"COUZIN_RESULTS must be {D}")
        sys.argv = ["couzin_followup.py"] + sys.argv[2:]
        return fu.main()
    try:
        if stage == "probe": probe()
        elif stage == "calib": F.calib("g5", M)
        elif stage == "forecast": G.forecast("g5", M)
        elif stage == "pop": F.pop("g5", M)
        elif stage == "eval": G.evaluate("g5")
        else: summary()
    except fu.QuotaStop as e:
        print(f"=== QUOTA STOP: {e}; no row with an affected decision was written", flush=True)
        os._exit(fu.QUOTA_EXIT)
    if fu.QUOTA.is_set():
        os._exit(fu.QUOTA_EXIT)


if __name__ == "__main__":
    main()
