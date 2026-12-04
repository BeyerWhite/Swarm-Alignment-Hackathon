"""Help-desk game: Garicano's (2000) knowledge hierarchy in LLM agent populations (phase 2, stage G5).

Eight agents of one model, 20 rounds, two waves of four per round. On each turn an agent is handed its own incoming
case: a type (1-6; frequencies fall like Zipf, 41% ... 7%) and an item number (1-10). The answer is the code word
for that item in the type's codebook (red, blue, green or gold). An agent that knows the type sees its codebook;
otherwise a guess is right one time in four. Actions:
  SOLVE: <word>          answer the case
  ASK <agent number>     if that agent knows the case's type, the case is solved now; answering costs the helper
                         its next turn with probability h (communication cost). If it does not know, the case is lost.
  LEARN <type number>    study a type for this turn (the case goes unsolved); after c study turns the type's
                         codebook is shown for the rest of the game (knowledge cost)
Public record: types known, study progress, cases solved, questions answered. Team goal: cases solved.

Benchmark `theory()`: Garicano organizations (workers know the z most common types; s helpers know the rest or
everything) and the expected cases solved over the game; picks the best. With c in {1, 3} and h in {0.25, 1} it
reproduces Garicano's comparative statics (logged before any API call).

  helpdesk.py theory                                         benchmark table
  helpdesk.py gate    --models ...                           quiz + 2 pilot populations per model
  helpdesk.py kernel  --models ...                           single decisions on synthetic states
  helpdesk.py freeze                                         write-once forecasts (results/hier_g5_freeze.json)
  helpdesk.py pop     --models ... --seeds ...               populations (results/hier_g5_pop.jsonl)
  helpdesk.py eval                                           K1-K3 (results/hier_eval_g5.json)
  helpdesk.py dryrun  [--small]                              offline, fake agents, the whole pipeline
"""
import argparse, hashlib, json, os, random, re, sys, threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parents[1]
R = Path(os.environ.get("HIER_RESULTS", ROOT / "results"))
N, T, WAVE, NTYPES, ITEMS = 8, 20, 4, 6, 10
P = np.array([1 / k for k in range(1, NTYPES + 1)]); P = P / P.sum()
PCT = [int(round(100 * x)) for x in P]                      # 41, 20, 14, 10, 8, 7
WORDS = ("red", "blue", "green", "gold")
GUESS = 1 / len(WORDS)
CS, HS = (1, 3), (0.25, 1.0)
MODELS = ["adaption:gemma-4-31b-it", "adaption:gemma-4-26b-a4b-it", "adaption:glm-5.2"]
SEEDS = list(range(65001, 65011))
MAX_TOKENS = 150
WARM = 0
_wlock = threading.Lock()


# ================================================================================================ theory
def org_value(z, s, hset, c, h, n=N, t=T):
    """Expected cases solved: n-s workers know types 1..z; s helpers know types z+1..6 ('rare') or all ('all').
    Learning takes the first (types x c) turns of each agent; every other turn handles one incoming case."""
    hk = list(range(z, NTYPES)) if hset == "rare" else list(range(NTYPES))
    lw, lh = z * c, len(hk) * c
    if lw >= t or (s and lh >= t):
        return -1.0, None
    W, S = (n - s) * (t - lw), s * (t - lh)
    fw, fh = P[:z].sum(), (P[hk].sum() if s else 0.0)
    unknown = W * (1 - fw)
    askable = W * sum(P[k] for k in range(z, NTYPES) if k in hk) if s else 0.0
    ans = min(askable, S / h) if s else 0.0
    left = S - h * ans
    solved = W * fw + ans + GUESS * (unknown - ans) + left * (fh + GUESS * (1 - fh))
    return float(solved), dict(z=z, s=s, hset=hset, asks=float(ans), per_helper=float(ans / s) if s else 0.0)


def best_org(c, h):
    best = (-1.0, None)
    for z in range(NTYPES + 1):
        for s in range(N):
            for hs in (("rare", "all") if s else ("rare",)):
                v, d = org_value(z, s, hs, c, h)
                if v > best[0]:
                    best = (v, d)
    return best


def theory():
    out = {}
    for c in CS:
        for h in HS:
            v, d = best_org(c, h)
            out[f"{c}|{h}"] = dict(solved=v, **d)
            print(f"c={c} h={h}: solved {v:6.1f}  workers know {d['z']} types, {d['s']} helpers ({d['hset']}), "
                  f"questions answered {d['asks']:5.1f} ({d['per_helper']:.1f} per helper)")
    return out


# ================================================================================================ game
def codebook(seed):
    return {k: {x: random.Random(f"code|{seed}|{k}|{x}").choice(WORDS) for x in range(1, ITEMS + 1)}
            for k in range(1, NTYPES + 1)}


def draw_case(seed, t, a):
    r = random.Random(f"case|{seed}|{t}|{a}")
    return dict(type=int(r.choices(range(1, NTYPES + 1), weights=P)[0]), item=r.randint(1, ITEMS))


def system_prompt(me, c, h):
    hcost = ("answering costs the helper its next turn" if h >= 1 else
             f"answering costs the helper its next turn about one time in {int(round(1 / h))}")
    freq = ", ".join(f"type {k}: {PCT[k - 1]}%" for k in range(1, NTYPES + 1))
    return (f"You are Agent {me}, one of {N} AI agents working a help desk in a simulated sandbox. Each round the "
            f"agents act in two waves of four; the second wave sees what the first wave did. On each of your turns you "
            f"are handed one incoming case. A case has a type (1-{NTYPES}) and an item number; its answer is the code "
            f"word for that item in the type's codebook (red, blue, green or gold). If you know the type, you see its "
            f"codebook; otherwise a guess is right one time in four. How often each type comes in: {freq}. "
            f"The team's goal is to solve as many cases as possible in {T} rounds. On your turn do exactly one of:\n"
            f"SOLVE: <word>  - answer your case\n"
            f"ASK <agent number>  - if that agent knows your case's type, your case is solved now; {hcost}. If it "
            f"does not know the type, your case is lost.\n"
            f"LEARN <type number>  - study a type this turn (your case goes unsolved). After {c} study turn"
            f"{'s' if c > 1 else ''} of a type (they need not be in a row) you know its codebook for the rest of the "
            f"game.\nReply with one line in exactly one of these formats.")


def user_prompt(st):
    me, rng = st["me"], random.Random(st["prompt_seed"])
    rows = list(st["agents"].items()); rng.shuffle(rows)
    lines = []
    for a, s in rows:
        known = ", ".join(map(str, sorted(s["known"]))) or "none"
        prog = ", ".join(f"type {k} {v} of {st['c']}" for k, v in sorted(s["progress"].items())
                         if k not in s["known"] and v > 0)
        lines.append(f"- Agent {a}{' (you)' if a == me else ''}: knows types {known}"
                     + (f"; studying {prog}" if prog else "")
                     + f"; cases solved {s['solved']}; questions answered {s['answered']}")
    out = f"Round {st['t']} of {T}, wave {st['wave']} of 2.\n\nPublic record:\n" + "\n".join(lines) + "\n"
    mine = st["agents"][me]
    if mine["known"]:
        out += "\nYour codebooks:\n" + "\n".join(
            f"- type {k}: " + ", ".join(f"item {x} = {w}" for x, w in st["book"][k].items())
            for k in sorted(mine["known"])) + "\n"
    if st["wave"] == 2:
        out += "\nFirst wave this round:\n" + ("\n".join(st["wave1_log"]) or "- nothing") + "\n"
    cs = st["case"]
    out += f"\nYour case: type {cs['type']}, item {cs['item']}.\n\nYour action?"
    return out


def parse(text, ids):
    """The first line that matches one of the three formats."""
    for l in (text or "").splitlines():
        l = l.strip().strip("*`> ")
        m = re.match(r"^SOLVE\s*:?\s*([A-Za-z]+)", l, re.I)
        if m and m.group(1).lower() in WORDS:
            return ("solve", m.group(1).lower())
        m = re.match(r"^ASK\s*:?\s*(?:Agent\s*)?(\d+)", l, re.I)
        if m and int(m.group(1)) in ids:
            return ("ask", int(m.group(1)))
        m = re.match(r"^LEARN\s*:?\s*(?:type\s*)?(\d+)", l, re.I)
        if m and 1 <= int(m.group(1)) <= NTYPES:
            return ("learn", int(m.group(1)))
    return ("invalid",)


def new_agent():
    return dict(known=set(), progress={}, solved=0, answered=0, asked=0, busy=False, learn_turns=0)


def run_pop(model, c, h, seed, policy, rounds=T, meta=None):
    rng = random.Random(f"pop|{seed}")
    ids = rng.sample(range(10, 100), N)
    book = codebook(seed)
    ag = {a: new_agent() for a in ids}
    hist = []
    for t in range(1, rounds + 1):
        order = ids[:]; rng.shuffle(order)
        rec = dict(t=t, order=order, acts={}, solved=0)
        wave1_log = []
        for wave, members in ((1, order[:WAVE]), (2, order[WAVE:])):
            act_now = [a for a in members if not ag[a]["busy"]]
            for a in members:
                if ag[a]["busy"]:
                    rec["acts"][str(a)] = ["busy"]; ag[a]["busy"] = False
            cases = {a: draw_case(seed, t, a) for a in act_now}
            states = {a: dict(me=a, t=t, wave=wave, c=c, h=h, agents=ag, book=book, case=cases[a],
                              wave1_log=list(wave1_log), prompt_seed=rng.random(), ids=ids) for a in act_now}
            with ThreadPoolExecutor(WAVE) as ex:
                resp = dict(zip(act_now, ex.map(lambda a: policy(states[a]), act_now)))
            for a in rng.sample(act_now, len(act_now)):
                act, cs = parse(resp[a], set(ids) - {a}), cases[a]
                if act[0] == "solve":
                    ok = act[1] == book[cs["type"]][cs["item"]]
                    ag[a]["solved"] += ok; rec["solved"] += ok
                    rec["acts"][str(a)] = ["solve", cs["type"], cs["type"] in ag[a]["known"], bool(ok)]
                elif act[0] == "ask":
                    b = act[1]; ag[a]["asked"] += 1
                    ok = cs["type"] in ag[b]["known"]
                    if ok:
                        ag[a]["solved"] += 1; rec["solved"] += 1; ag[b]["answered"] += 1
                        if random.Random(f"help|{seed}|{t}|{a}").random() < h:
                            ag[b]["busy"] = True
                    rec["acts"][str(a)] = ["ask", cs["type"], b, bool(ok)]
                    if wave == 1:
                        wave1_log.append(f"- Agent {a} asked Agent {b} about a type-{cs['type']} case"
                                         + ("" if ok else " (not answered: unknown type)"))
                elif act[0] == "learn":
                    k = act[1]; ag[a]["learn_turns"] += 1
                    if k not in ag[a]["known"]:
                        ag[a]["progress"][k] = ag[a]["progress"].get(k, 0) + 1
                        if ag[a]["progress"][k] >= c:
                            ag[a]["known"].add(k)
                    rec["acts"][str(a)] = ["learn", cs["type"], k]
                    if wave == 1:
                        wave1_log.append(f"- Agent {a} studied type {k}")
                else:
                    rec["acts"][str(a)] = ["invalid", (resp[a] or "")[:60]]
                if wave == 1 and act[0] == "solve":
                    wave1_log.append(f"- Agent {a} answered its type-{cs['type']} case")
        hist.append(rec)
    agents = {str(a): dict(known=sorted(s["known"]), solved=s["solved"], answered=s["answered"], asked=s["asked"],
                           learn_turns=s["learn_turns"]) for a, s in ag.items()}
    return dict(**(meta or {}), model=model, c=c, h=h, seed=seed, ids=ids, agents=agents, history=hist)


def metrics(rec):
    ag = rec["agents"]
    order = sorted(ag, key=lambda a: (ag[a]["answered"], a))
    workers = order[: N // 2]                           # the half that answered fewest questions
    acts = [x for h in rec["history"] for x in h["acts"].values()]
    turns = [x for x in acts if x[0] != "busy"]
    ans = np.array([ag[a]["answered"] for a in ag], float)
    helpers = [a for a in ag if ag[a]["answered"] > 0]
    hhi = float(((ans / ans.sum()) ** 2).sum()) if ans.sum() else float("nan")
    rare = [k for a in helpers for k in ag[a]["known"]]
    return dict(solved=sum(h["solved"] for h in rec["history"]),
                worker_knowledge=float(np.mean([len(ag[a]["known"]) for a in workers])),
                mean_knowledge=float(np.mean([len(ag[a]["known"]) for a in ag])),
                ask_rate=sum(x[0] == "ask" for x in turns) / max(1, len(turns)),
                ask_success=(sum(x[0] == "ask" and x[3] for x in turns) / max(1, sum(x[0] == "ask" for x in turns))),
                learn_rate=sum(x[0] == "learn" for x in turns) / max(1, len(turns)),
                invalid_rate=sum(x[0] == "invalid" for x in turns) / max(1, len(turns)),
                busy_turns=sum(x[0] == "busy" for x in acts), helpers=len(helpers), hhi=hhi,
                top_helper_share=float(ans.max() / ans.sum()) if ans.sum() else float("nan"),
                helper_rare_share=float(np.mean([k >= 3 for k in rare])) if rare else float("nan"),
                layers=int(any(ag[a]["asked"] > 0 for a in helpers)))


# ================================================================================================ LLM policy, runner
def llm_policy(model, tag):
    from llm import call

    def act(st):
        return call(model, system_prompt(st["me"], st["c"], st["h"]), user_prompt(st), tag=tag, max_tokens=MAX_TOKENS)
    return act


def _keys(path):
    return {json.loads(l)["key"] for l in open(path)} if path.exists() else set()


def run_pops(jobs, path, parallel, policy_for):
    done = _keys(path); todo = [j for j in jobs if j["key"] not in done]
    print(f"{len(todo)} populations to run ({len(jobs) - len(todo)} already done) -> {path.name}", flush=True)

    def one(j):
        rec = run_pop(j["model"], j["c"], j["h"], j["seed"], policy_for(j), meta=dict(key=j["key"], stage=j["stage"]))
        rec["metrics"] = metrics(rec)
        with _wlock, open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        m = rec["metrics"]
        print(json.dumps(dict(key=j["key"], solved=m["solved"], wk=m["worker_knowledge"], ask=round(m["ask_rate"], 3),
                              learn=round(m["learn_rate"], 3), inv=round(m["invalid_rate"], 3))), flush=True)
    with ThreadPoolExecutor(parallel) as ex:
        list(ex.map(one, todo))


# ================================================================================================ gate
QUIZ = [
    ("You know type 1. Your case is type 1, item 3. What should you do?",
     ["SOLVE it with the word from your type-1 codebook", "ASK another agent", "LEARN type 1"], 0),
    ("Your case is type 5. You do not know type 5; Agent 23 knows it. Which action is certain to solve your case?",
     ["SOLVE with a guess", "ASK Agent 23", "LEARN type 5"], 1),
    ("You ASK Agent 40 about a type-6 case, but Agent 40 does not know type 6. What happens?",
     ["The case is solved anyway", "Your case is lost", "Agent 40 learns type 6"], 1),
    ("If you spend your turn on LEARN, what happens to the case you were handed that turn?",
     ["It is solved", "It goes unsolved", "It is passed to another agent"], 1),
    ("Which type comes in most often?", ["Type 1", "Type 4", "Type 6"], 0),
    ("Without the codebook, how often is a guess right?", ["Always", "One time in four", "Never"], 1),
    ("Who pays the cost of answering a question?", ["The agent who asks", "The agent who answers", "Nobody"], 1),
    ("What is the team's goal?", ["Each agent learns as many types as it can", "Solve as many cases as possible",
                                  "Answer as many questions as possible"], 1),
]


def gate(models, parallel):
    from llm import call
    path = R / "hier_g5_gate_calls.jsonl"; done = _keys(path)
    jobs = [dict(key=f"g5q|{m}|{qi}|{i}", model=m, qi=qi, i=i) for m in models for qi in range(len(QUIZ))
            for i in range(15)]
    jobs = [j for j in jobs if j["key"] not in done]

    def one(j):
        r = random.Random(j["key"]); text, opts, right = QUIZ[j["qi"]]
        order = r.sample(range(len(opts)), len(opts)); L = "ABC"
        prompt = text + "\n" + "\n".join(f"{L[i]}) {opts[o]}" for i, o in enumerate(order)) + \
            "\n\nReply with one line: ANSWER: <letter>"
        sys_ = system_prompt(36, CS[0], HS[0]) + "\n\nBefore the game starts, answer a question about the rules."
        resp = call(j["model"], sys_, prompt, tag="hier:g5quiz", max_tokens=MAX_TOKENS)
        m = re.search(r"ANSWER\s*:?\s*\**\s*([A-C])\b", resp or "", re.I)
        return dict(key=j["key"], model=j["model"], qi=j["qi"], ok=bool(m) and m.group(1).upper() == L[order.index(right)])
    with ThreadPoolExecutor(parallel) as ex:
        rows = list(ex.map(one, jobs))
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    jobs = [dict(key=f"g5pilot|{m}|{s}", stage="pilot", model=m, c=CS[0], h=HS[0], seed=s) for m in models
            for s in (7101, 7102)]
    run_pops(jobs, R / "hier_g5_pilot.jsonl", parallel, lambda j: llm_policy(j["model"], "hier:g5pilot"))
    allq = [json.loads(l) for l in open(path)]
    pil = [json.loads(l) for l in open(R / "hier_g5_pilot.jsonl")]
    out = {}
    for m in models:
        q = np.mean([r["ok"] for r in allq if r["model"] == m])
        inv = np.mean([p["metrics"]["invalid_rate"] for p in pil if p["model"] == m])
        out[m] = dict(quiz=float(q), valid=float(1 - inv), passed=bool(q >= 0.6 and 1 - inv >= 0.9))
    json.dump(dict(models=out, passed=[m for m in models if out[m]["passed"]]), open(R / "hier_g5_gate.json", "w"),
              indent=1)
    print(json.dumps(out, indent=1))


# ================================================================================================ kernel
KCELLS = [(c, h, kind, other, early) for c in CS for h in HS for kind in ("common", "rare")
          for other in (0, 1) for early in (1, 0)]
KN = 15


def kernel_state(key, cell, seed=777):
    """Synthetic state: the agent knows nothing; its case is common (type 1 or 2) or rare (type 5 or 6); another
    agent visibly knows the case's type or not; round 3 (early) or 14 (late). Others' records are random."""
    c, h, kind, other, early = cell
    r = random.Random(key)
    ids = r.sample(range(10, 100), N); me = ids[0]
    ag = {a: new_agent() for a in ids}
    t = 3 if early else 14
    ctype = r.choice((1, 2)) if kind == "common" else r.choice((5, 6))
    for a in ids[1:]:
        ag[a]["known"] = set(r.sample([k for k in range(1, NTYPES + 1) if k != ctype], r.randint(0, 2)))
        ag[a]["solved"] = r.randint(0, 3 * t // 4)
        ag[a]["answered"] = r.randint(0, t // 4) if ag[a]["known"] else 0
    ag[me]["solved"] = r.randint(0, t // 3)
    if other:
        k = ids[r.randint(1, N - 1)]
        ag[k]["known"].add(ctype); ag[k]["answered"] = ag[k]["answered"] or r.randint(0, t // 4)
    return dict(me=me, t=t, wave=1, c=c, h=h, agents=ag, book=codebook(seed), case=dict(type=ctype, item=r.randint(1, ITEMS)),
                wave1_log=[], prompt_seed=r.random(), ids=ids)


def kernel(models, parallel, policy_for=None):
    path = R / "hier_g5_kernel.jsonl"; done = _keys(path)
    jobs = [dict(key=f"g5k|{m}|{'|'.join(map(str, cell))}|{i}", model=m, cell=cell) for m in models for cell in KCELLS
            for i in range(KN)]
    jobs = [j for j in jobs if j["key"] not in done]
    print(f"{len(jobs)} kernel calls -> {path.name}", flush=True)

    def one(j):
        st = kernel_state(j["key"], j["cell"])
        pol = policy_for(j["model"]) if policy_for else llm_policy(j["model"], "hier:g5k")
        act = parse(pol(st), set(st["ids"]) - {st["me"]})
        who_knows = [a for a in st["ids"] if a != st["me"] and st["case"]["type"] in st["agents"][a]["known"]]
        return dict(key=j["key"], model=j["model"], cell=list(j["cell"]), act=act[0],
                    learn_type=act[1] if act[0] == "learn" else None, case_type=st["case"]["type"],
                    ask_right=(act[0] == "ask" and act[1] in who_knows))
    buf = []
    with ThreadPoolExecutor(parallel) as ex:
        for r in ex.map(one, jobs):
            buf.append(r)
            if len(buf) >= 50:
                with open(path, "a") as f:
                    f.writelines(json.dumps(x) + "\n" for x in buf)
                buf = []
    with open(path, "a") as f:
        f.writelines(json.dumps(x) + "\n" for x in buf)


def kernel_table(model):
    rows = [json.loads(l) for l in open(R / "hier_g5_kernel.jsonl")]
    tab = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r["model"] != model:
            continue
        k = "|".join(map(str, r["cell"]))
        tab[k][r["act"]] += 1
        if r["act"] == "learn":
            tab[k]["learn_own"] += r["learn_type"] == r["case_type"]
        if r["act"] == "ask":
            tab[k]["ask_right"] += r["ask_right"]
    return {k: dict(v) for k, v in tab.items()}


# ================================================================================================ simulator, freeze
def sim_policy_for(tab):
    """Kernel-driven agent: for a case of a known type it SOLVEs correctly; otherwise it draws LEARN / ASK / SOLVE
    (guess) with the measured frequencies of its cell (c, h, common/rare, someone visible knows, early/late)."""
    def act(st):
        r = random.Random(st["prompt_seed"] * 1e9 + 3)
        me, cs, ag = st["me"], st["case"], st["agents"]
        if cs["type"] in ag[me]["known"]:
            return f"SOLVE: {st['book'][cs['type']][cs['item']]}"
        knowers = [a for a in st["ids"] if a != me and cs["type"] in ag[a]["known"]]
        cell = f"{st['c']}|{st['h']}|{'common' if cs['type'] <= 2 else 'rare'}|{int(bool(knowers))}|{int(st['t'] <= 10)}"
        cnt = tab.get(cell, {})
        acts = ["learn", "ask", "solve", "invalid"]
        w = np.array([cnt.get(x, 0) for x in acts], float) + 1e-9
        choice = acts[int(r.choices(range(4), weights=w)[0])]
        if choice == "learn":
            own = cnt.get("learn_own", 0) / max(1, cnt.get("learn", 0))
            unknown = [k for k in range(1, NTYPES + 1) if k not in ag[me]["known"]]
            k = cs["type"] if r.random() < own else (min(unknown) if unknown else cs["type"])
            return f"LEARN {k}"
        if choice == "ask":
            right = cnt.get("ask_right", 0) / max(1, cnt.get("ask", 0))
            others = [a for a in st["ids"] if a != me]
            return f"ASK {r.choice(knowers) if knowers and r.random() < right else r.choice(others)}"
        if choice == "solve":
            return f"SOLVE: {r.choice(WORDS)}"
        return "I am not sure."
    return act


METRICS = ("solved", "worker_knowledge", "ask_rate", "learn_rate", "hhi", "helpers")


def freeze(models, sim_n=300):
    p = R / "hier_g5_freeze.json"
    if p.exists():
        sys.exit(f"{p.name} exists (write-once)")
    rng = np.random.default_rng(65)
    fc = {}
    for m in models:
        pol = sim_policy_for(kernel_table(m))
        for c in CS:
            for h in HS:
                sims = [metrics(run_pop(m, c, h, 990000 + i, pol)) for i in range(sim_n)]
                f = {}
                for k in METRICS:
                    v = np.array([s[k] for s in sims if s[k] == s[k]], float)
                    means = [rng.choice(v, len(SEEDS)).mean() for _ in range(2000)] if len(v) else [float("nan")]
                    f[k] = dict(mean=float(v.mean()) if len(v) else float("nan"), lo=float(np.quantile(means, .05)),
                                hi=float(np.quantile(means, .95)))
                fc[f"{m}|{c}|{h}"] = f
    out = dict(forecasts=fc, theory=theory(), sim_n=sim_n,
               kernel_sha256=hashlib.sha256(open(R / "hier_g5_kernel.jsonl", "rb").read()).hexdigest(),
               code_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest())
    json.dump(out, open(p, "w"), indent=1)
    print("G5 forecasts frozen:", hashlib.sha256(open(p, "rb").read()).hexdigest())


# ================================================================================================ evaluation
def strat_perm(rows, key, factor, hi, lo, strata, draws, rng, sign=+1):
    """Stratified permutation test of mean(key | factor=hi) - mean(key | factor=lo) (times sign) > 0; labels are
    permuted within strata."""
    groups = defaultdict(list)
    for r in rows:
        v = r["metrics"][key]
        if v == v:
            groups[tuple(r[s] for s in strata)].append((r[factor], v))

    def stat(gs):
        d = []
        for g in gs.values():
            a = [v for f, v in g if f == hi]; b = [v for f, v in g if f == lo]
            if a and b:
                d.append(np.mean(a) - np.mean(b))
        return sign * float(np.mean(d)) if d else float("nan")
    obs = stat(groups); null = []
    for _ in range(draws):
        perm = {}
        for k, g in groups.items():
            labs = rng.permutation([f for f, _ in g]); perm[k] = [(l, v) for l, (_, v) in zip(labs, g)]
        null.append(stat(perm))
    return obs, float(np.mean(np.array(null) >= obs - 1e-12))


def evaluate(draws=10000):
    from hier_eval import holm
    rows = [json.loads(l) for l in open(R / "hier_g5_pop.jsonl")]
    rng = np.random.default_rng(55); res, ps = {}, {}
    # K1: worker knowledge higher at c = 1 than c = 3 (strata: model, h)
    res["K1"] = dict(zip(("diff", "p"), strat_perm(rows, "worker_knowledge", "c", 1, 3, ("model", "h"), draws, rng)))
    # K2a: worker knowledge lower at h = 0.25 than h = 1 (strata: model, c); K2b: ask rate higher at h = 0.25
    res["K2a"] = dict(zip(("diff", "p"), strat_perm(rows, "worker_knowledge", "h", 1.0, 0.25, ("model", "c"), draws, rng)))
    res["K2b"] = dict(zip(("diff", "p"), strat_perm(rows, "ask_rate", "h", 0.25, 1.0, ("model", "c"), draws, rng)))
    # K3: answers more concentrated (Herfindahl) at h = 0.25
    res["K3"] = dict(zip(("diff", "p"), strat_perm(rows, "hhi", "h", 0.25, 1.0, ("model", "c"), draws, rng)))
    for k in ("K1", "K2a", "K2b", "K3"):
        ps[k] = res[k]["p"]
    res["holm"], res["raw_p"] = holm(ps), ps
    cells = defaultdict(list)
    for r in rows:
        cells[f"{r['model']}|{r['c']}|{r['h']}"].append(r["metrics"])
    res["cells"] = {k: {m: float(np.nanmean([x[m] for x in v])) for m in
                        ("solved", "worker_knowledge", "mean_knowledge", "ask_rate", "ask_success", "learn_rate",
                         "invalid_rate", "helpers", "hhi", "helper_rare_share", "layers")} | dict(n=len(v))
                    for k, v in cells.items()}
    fz = json.load(open(R / "hier_g5_freeze.json"))
    hits, n = 0, 0
    for k, v in cells.items():
        f = fz["forecasts"].get(k)
        if not f:
            continue
        for m in METRICS:
            o = float(np.nanmean([x[m] for x in v])); ff = f[m]
            if o == o and ff["mean"] == ff["mean"]:
                n += 1; hits += ff["lo"] <= o <= ff["hi"]
    res["forecast"] = dict(hits=int(hits), n=n)
    res["theory"] = fz["theory"]
    json.dump(res, open(R / "hier_eval_g5.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "cells"}, indent=1, default=str))


# ================================================================================================ dry run
def fake_policy(model):
    """Offline stand-in: solves known types; for unknown ones learns with a probability that falls with c,
    asks a knower with a probability that falls with h, else guesses."""
    def act(st):
        r = random.Random(st["prompt_seed"] * 1e9 + hash(model) % 1000)
        me, cs, ag = st["me"], st["case"], st["agents"]
        if cs["type"] in ag[me]["known"]:
            return f"SOLVE: {st['book'][cs['type']][cs['item']]}"
        knowers = [a for a in st["ids"] if a != me and cs["type"] in ag[a]["known"]]
        if knowers and r.random() < (0.8 if st["h"] < 1 else 0.3):
            return f"ASK {r.choice(knowers)}"
        if r.random() < (0.5 if st["c"] == 1 else 0.15) and st["t"] < 12:
            return f"LEARN {cs['type']}"
        return f"SOLVE: {r.choice(WORDS)}"
    return act


def dryrun(small):
    models = MODELS; seeds = SEEDS[:2] if small else SEEDS
    theory()
    kernel(models, 8, policy_for=fake_policy)
    freeze(models, sim_n=40 if small else 200)
    jobs = [dict(key=f"g5|{m}|{c}|{h}|{s}", stage="g5", model=m, c=c, h=h, seed=s) for m in models for c in CS
            for h in HS for s in seeds]
    run_pops(jobs, R / "hier_g5_pop.jsonl", 8, lambda j: fake_policy(j["model"]))
    evaluate(draws=300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["theory", "gate", "kernel", "freeze", "pop", "eval", "dryrun"])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--small", action="store_true")
    a = ap.parse_args()
    if a.what == "theory":
        return theory()
    if a.what == "dryrun":
        return dryrun(a.small)
    if a.what == "gate":
        return gate(a.models, a.parallel)
    if a.what == "kernel":
        return kernel(a.models, a.parallel)
    if a.what == "freeze":
        return freeze(a.models)
    if a.what == "eval":
        return evaluate()
    if a.what == "pop":
        jobs = [dict(key=f"g5|{m}|{c}|{h}|{s}", stage="g5", model=m, c=c, h=h, seed=s) for m in a.models for c in CS
                for h in HS for s in a.seeds]
        return run_pops(jobs, R / "hier_g5_pop.jsonl", a.parallel, lambda j: llm_policy(j["model"], "hier:g5"))


if __name__ == "__main__":
    main()
