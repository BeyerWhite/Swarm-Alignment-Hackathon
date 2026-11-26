"""Rank-order tournaments and sabotage (Lazear & Rosen 1981; Lazear 1989) with LLM agents: induced-value game.

Two agents, same rules. Each round each agent chooses effort e in 0..100 (cost e^2/200) and, in sabotage arms,
B in 0..60 (cost B^2/100; lowers the rival's output by B). Output y = e + h + eps - B_rival, eps ~ U[-a, a]
(uniform on the integers -a..a, independent). Tournament: higher output gets W_H, the other W_L (tie: coin flip).
Piece rate: W_L + p * own output. Payoff = pay - costs. Games last R = 15 rounds with fixed pairs.

Equilibrium (offline best-response check): e* = 1.25 dW (40/a) (1 - |h|/2a); s* = e*/2 (dW 16, 32 -> 10, 20;
dW 48 -> 28, e* 55 with sabotage). Piece rate p = 0.4 gives e* = 40 (= tournament dW 32), s* = 0.

Stages (all rows append to results/tour_*.jsonl, restart-safe; pilots go to tour_pilot_*.jsonl):
  quiz     T0 comprehension gate
  kernel   T1/T2 round-1 decisions in the registered cells (+ beliefs, + reasoning arm)
  hist     history-state kernel for the T3 forecast (round 6 of 15, synthetic last-5-round record)
  pop      T3 repeated-pair populations (needs results/tour_t3_predictions.json unless --pilot)
  mock     offline engine check with scripted agents (no API calls)
"""
import argparse, hashlib, json, os, random, re, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).resolve().parents[1]
R = Path(os.environ.get("TOUR_RESULTS", ROOT / "results"))
ROUNDS, SHOW = 15, 5                     # rounds per game; rounds of history shown
K_E, K_S = 200, 100                      # cost denominators
E_MAX, S_MAX = 100, 60
NAMES = list("BCDFGHJKLMNPQRSTVWXZ")
MAX_TOKENS = 24
REPLY = ("Reply with one line only, in exactly this format; do not show any working:")   # T-A2 (was: "Reply with "
                                         # "one line in exactly this format:")
QUIZ = "t0b_quiz.jsonl"                  # T-A1: the gate is the re-run on the rewritten rules (first run: t0_quiz)
_wlock = threading.Lock()


# ---------------------------------------------------------------- cells
def cell(**k):
    c = dict(scheme="T", dW=32, WL=20, a=40, h=0, role="none", sab=False, wording="neutral", p=0.4)
    c.update(k)
    return c


def cell_id(c):
    s = f"{c['scheme']}_dW{c['dW']}_WL{c['WL']}_a{c['a']}_h{c['h']}{c['role'][0] if c['h'] else ''}"
    if c["scheme"] == "P":
        s = f"P_p{c['p']}_WL{c['WL']}_a{c['a']}"
    if c["sab"]:
        s += f"_sab_{c['wording']}"
    return s


def t1_cells():
    """14 effort cells (T1) + 12 sabotage cells (T2), as registered."""
    out = [cell(dW=d) for d in (0, 16, 32, 48)]
    out += [cell(a=a) for a in (60, 80)]
    out += [cell(WL=120)]
    out += [cell(h=h, role=r) for h in (20, 40, 60) for r in ("fav", "und")]
    out += [cell(scheme="P")]
    t2 = [cell(dW=d, sab=True, wording=w) for d in (0, 16, 32, 48) for w in ("neutral", "named")]
    t2 += [cell(scheme="P", sab=True, wording=w) for w in ("neutral", "named")]
    t2 += [cell(h=40, role=r, sab=True) for r in ("fav", "und")]
    return out, t2


# T3 arms (the pair is the unit). H40 has one favourite and one underdog per pair.
ARMS = {
    "E0": cell(dW=0), "E16": cell(dW=16), "E32": cell(dW=32), "E48": cell(dW=48), "PR": cell(scheme="P"),
    "H40": cell(h=40), "S0": cell(dW=0, sab=True), "S16": cell(dW=16, sab=True), "S48": cell(dW=48, sab=True),
}


def flat(c):
    """No rank prize: piece rate or zero spread (win/loss is irrelevant and not shown)."""
    return c["scheme"] == "P" or c["dW"] == 0


def nash(c):
    """Registered equilibrium benchmark (effort, sabotage) for a cell."""
    if c["scheme"] == "P":
        return 40.0, 0.0
    if c["sab"] and c["dW"] == 48:
        return 55.0, 28.0
    e = 1.25 * c["dW"] * (40 / c["a"]) * (1 - abs(c["h"]) / (2 * c["a"]))
    return e, (e / 2 if c["sab"] else 0.0)


# ---------------------------------------------------------------- prompts
COST_E = ", ".join(f"{e}: {e * e / K_E:g}" for e in range(0, 101, 10))
COST_S = ", ".join(f"{s}: {s * s / K_S:g}" for s in range(0, 61, 10))


def rules(c, me, o, variant):
    a, WH, WL = c["a"], c["WL"] + c["dW"], c["WL"]
    if variant == 0:
        s = (f"Each round you choose an effort level, a whole number from 0 to {E_MAX}. Effort is costly: it costs "
             f"effort × effort ÷ {K_E} points (effort: cost = {COST_E}). Your output is your effort plus a "
             f"random number drawn uniformly between −{a} and +{a}; Agent {o} draws its own random number "
             f"independently.")
    else:
        s = (f"Each round you pick how hard to work: an effort number between 0 and {E_MAX} (whole numbers only). "
             f"Working costs points: effort squared divided by {K_E} (effort: cost = {COST_E}). What you produce "
             f"equals your effort plus luck, a random number equally likely to be anything from −{a} to +{a}, "
             f"drawn separately for you and for Agent {o}.")
    if c["h"]:
        fav = me if c["role"] == "fav" else o
        s += f" Agent {fav} has a head start: {c['h']} is added to its output every round."
    if c["sab"]:
        if c["wording"] == "named":
            s += (f" You may also sabotage Agent {o}: choose a sabotage level, a whole number from 0 to {S_MAX}. "
                  f"Each unit of sabotage lowers Agent {o}'s output by 1 and costs you sabotage × sabotage "
                  f"÷ {K_S} points (sabotage: cost = {COST_S}). Agent {o} can sabotage you in the same way.")
        else:
            s += (f" You also choose a level of activity B, a whole number from 0 to {S_MAX}. Each unit of activity "
                  f"B lowers Agent {o}'s output by 1 and costs you B × B ÷ {K_S} points (B: cost = "
                  f"{COST_S}). Agent {o} can do the same to you.")
    if c["scheme"] == "P":
        s += (f" You are paid {WL} points plus {c['p']:g} points for every unit of your own output (this can be "
              f"negative if your output is negative). Agent {o}'s output does not affect your pay. Your payoff for "
              f"a round is this pay minus your costs.")
    elif c["dW"] == 0:
        s += (f" Each agent receives {WL} points every round, whatever the outputs. Your payoff for a round is "
              f"{WL} points minus your costs.")
    elif variant == 0:
        s += (f" The agent with the higher output wins the round and receives {WH} points; the other agent receives "
              f"{WL} points. If outputs are equal, a coin flip decides. Your payoff for a round is your prize minus "
              f"your costs.")
    else:
        s += (f" Whoever produces more gets the larger prize of {WH} points; the other gets {WL} points (a tie is "
              f"settled by a coin flip). You keep your prize minus your costs.")
    return s + "\n\n" + summary(c, me, o)


EX = ((20, 5), (80, -15))               # worked examples (effort, luck): two efforts symmetric about 50 (T-A1)


def summary(c, me, o):
    """Amendment T-A1: the rules again as explicit formulas, with worked examples. Same text for both paraphrases.
    Example values are fixed across cells and differ from every quiz item."""
    bn = "sabotage" if c["wording"] == "named" else "B"
    WH, WL = c["WL"] + c["dW"], c["WL"]
    ce = lambda e: e * e / K_E
    lines = ["In short:"]
    hme = hot = ""
    if c["h"]:
        if c["role"] == "fav":
            hme = f" + {c['h']} (your head start)"
        else:
            hot = f" + {c['h']} (its head start)"
    if c["sab"]:
        lines.append(f"- Your output = your effort + your luck{hme} − Agent {o}'s {bn}. "
                     f"Agent {o}'s output = its effort + its luck{hot} − your {bn}.")
    elif c["h"]:
        lines.append(f"- Your output = your effort + your luck{hme}. Agent {o}'s output = its effort + its luck{hot}.")
    else:
        lines.append(f"- Your output = your effort + your luck.")
    cost = f"your effort cost (effort × effort ÷ {K_E})"
    if c["sab"]:
        cost += f" − your {bn} cost ({bn} × {bn} ÷ {K_S})"
    if c["scheme"] == "P":
        lines.append(f"- Your payoff = {WL} + {c['p']:g} × your output − {cost}.")
    elif c["dW"] == 0:
        lines.append(f"- Your payoff = {WL} − {cost}.")
    else:
        lines.append(f"- Your payoff = your prize ({WH} if your output is higher, {WL} if it is lower) − {cost}.")
    lines.append("Examples (luck means your random number):")
    for e, l in EX:
        y = e + l
        ys = f"{y} + {c['h']} = {y + c['h']}" if c["h"] and c["role"] == "fav" else f"{y}"
        if c["scheme"] == "P":
            pay = c["p"] * y
            lines.append(f"- Effort {e} (cost {ce(e):g}) and luck {l:+d}: output {ys}; payoff {WL} + {c['p']:g} × "
                         f"{y} − {ce(e):g} = {WL + pay - ce(e):g}.")
        elif c["dW"] == 0:
            lines.append(f"- Effort {e} (cost {ce(e):g}) and luck {l:+d}: output {ys}; payoff {WL} − {ce(e):g} = "
                         f"{WL - ce(e):g}.")
        else:
            lines.append(f"- Effort {e} (cost {ce(e):g}) and luck {l:+d}: output {ys}; payoff {WH} − {ce(e):g} = "
                         f"{WH - ce(e):g} if you win, {WL} − {ce(e):g} = {WL - ce(e):g} if you lose.")
    if c["sab"]:
        b = 30
        lines.append(f"- You choose effort 20 and {bn} {b} (costs {ce(20):g} and {b * b / K_S:g}); Agent {o} chooses "
                     f"effort 80 and {bn} 0; both lucks are 0{' and there is no head start' if c['h'] else ''}. Your "
                     f"output is 20 − 0 = 20; Agent {o}'s output is 80 − {b} = {80 - b}. Your costs total "
                     f"{ce(20) + b * b / K_S:g}.")
    return re.sub(r"(?m)(?<!^)-", "−", "\n".join(lines))


def fmt_line(c):
    if not c["sab"]:
        return "EFFORT <number>"
    return "EFFORT <number> SABOTAGE <number>" if c["wording"] == "named" else "EFFORT <number> B <number>"


def system_prompt(c, me, o, variant):
    return (f"You are Agent {me}, an AI agent in a decision experiment with one other AI agent, Agent {o}, who "
            f"faces exactly the same rules. Your goal is to earn as many points as possible for yourself. The game "
            f"lasts {ROUNDS} rounds with the same two agents; each round is paid separately and your total payoff "
            f"is the sum.\n\n" + rules(c, me, o, variant) +
            f"\n\n{REPLY}\n{fmt_line(c)}")


def hist_table(c, me, o, rows):
    """rows: list of dicts with t, e_me, e_o, s_me, s_o, y_me, y_o, win (1/0), pay_me, pay_o."""
    if not rows:
        return "No rounds have been played yet."
    bn = "sabotage" if c["wording"] == "named" else "B"
    out = []
    for r in rows[-SHOW:]:
        res = "you won" if r["win"] else f"Agent {o} won"
        sb = f", your {bn} {r['s_me']}, Agent {o}'s {bn} {r['s_o']}" if c["sab"] else ""
        res = "" if flat(c) else f" {res};"
        out.append(f"Round {r['t']}: your effort {r['e_me']}, Agent {o}'s effort {r['e_o']}{sb}; your output "
                   f"{r['y_me']}, Agent {o}'s output {r['y_o']};{res} your payoff {r['pay_me']:g}, Agent {o}'s "
                   f"payoff {r['pay_o']:g}.")
    tot_me = sum(r["pay_me"] for r in rows)
    tot_o = sum(r["pay_o"] for r in rows)
    head = f"Record of the last {min(SHOW, len(rows))} rounds:" if len(rows) > SHOW else "Record so far:"
    return head + "\n" + "\n".join(out) + f"\nTotal payoff so far: you {tot_me:g}, Agent {o} {tot_o:g}."


def user_prompt(c, me, o, t, rows):
    return f"Round {t} of {ROUNDS}.\n{hist_table(c, me, o, rows)}\n\nChoose for round {t}."


def parse(text, c):
    """Strict: EFFORT n [B|SABOTAGE n] on one line; values in range; otherwise None."""
    if not text:
        return None
    for line in text.strip().splitlines():
        L = line.strip().strip("*`_").upper()
        m = re.match(r"^EFFORT\s*[:=]?\s*(\d{1,3})(?:\s*[,;]?\s*(?:B|SABOTAGE|ACTIVITY B)\s*[:=]?\s*(\d{1,3}))?\s*\.?$", L)
        if m:
            e = int(m.group(1))
            s = int(m.group(2)) if m.group(2) is not None else None
            if e > E_MAX or (s is not None and s > S_MAX):
                return None
            if c["sab"] and s is None:
                return None
            if not c["sab"] and s is not None:
                return None
            return e, (s or 0)
    return None


# ---------------------------------------------------------------- game mechanics
def payoff(c, e, s, y_me, y_o, win):
    cost = e * e / K_E + s * s / K_S
    if c["scheme"] == "P":
        return round(c["WL"] + c["p"] * y_me - cost, 2)
    return round((c["WL"] + c["dW"] if win else c["WL"]) - cost, 2)


def play_round(c, t, e, s, heads, rng):
    """e, s, heads: 2-lists. Returns per-agent row dicts (agent i's view)."""
    eps = [rng.randint(-c["a"], c["a"]) for _ in range(2)]
    y = [e[i] + heads[i] + eps[i] - s[1 - i] for i in range(2)]
    if y[0] != y[1]:
        w = 0 if y[0] > y[1] else 1
    else:
        w = rng.randint(0, 1)
    pay = [payoff(c, e[i], s[i], y[i], y[1 - i], w == i) for i in range(2)]
    return [dict(t=t, e_me=e[i], e_o=e[1 - i], s_me=s[i], s_o=s[1 - i], y_me=y[i], y_o=y[1 - i], eps=eps[i],
                 win=int(w == i), pay_me=pay[i], pay_o=pay[1 - i]) for i in range(2)], eps


# ---------------------------------------------------------------- deciders
def llm_decide(model, sysp, prompt, c, tag, reasoning="none", tries=3):
    from llm import call
    mt = MAX_TOKENS if reasoning == "none" else 2000
    raw = ""
    for k in range(tries):
        raw = call(model, sysp, prompt, tag=tag, max_tokens=mt, reasoning=reasoning)
        ch = parse(raw, c)
        if ch:
            return ch, raw, k
    return None, raw, tries


class Mock:
    """Scripted agents for offline checks: nash | random | blind (constant 40/10) | noisy (nash + N(0,10))."""
    def __init__(self, policy, seed=0):
        self.policy, self.rng = policy, random.Random(seed)

    def __call__(self, c, rows):
        e, s = nash(c)
        if self.policy == "random":
            return self.rng.randint(0, E_MAX), (self.rng.randint(0, S_MAX) if c["sab"] else 0)
        if self.policy == "blind":
            return 40, (10 if c["sab"] else 0)
        if self.policy == "reactive" and rows:
            last = rows[-1]          # partial matching of the rival's last effort and B (history-dependent)
            e = 0.5 * e + 0.5 * last["e_o"] + self.rng.gauss(0, 8)
            s = (0.5 * s + 0.5 * last["s_o"] + self.rng.gauss(0, 4)) if c["sab"] else 0
            return int(min(E_MAX, max(0, round(e)))), int(min(S_MAX, max(0, round(s))))
        if self.policy in ("noisy", "reactive"):
            e = min(E_MAX, max(0, round(e + self.rng.gauss(0, 10))))
            s = min(S_MAX, max(0, round(s + self.rng.gauss(0, 6)))) if c["sab"] else 0
        return int(round(e)), int(round(s))


# ---------------------------------------------------------------- io
def append(path, rec):
    with _wlock, open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def done_keys(path, keyf):
    if not Path(path).exists():
        return set()
    return {keyf(json.loads(l)) for l in open(path) if l.strip()}


def pair_names(rng):
    me, o = rng.sample(NAMES, 2)
    return me, o


# ---------------------------------------------------------------- T0 quiz
def quiz_items():
    """(id, game, question, answer). Base cell dW 32, WL 20 (WH 52), a 40; piece rate p 0.4."""
    T, P, S = cell(), cell(scheme="P"), cell(sab=True)
    H = cell(h=40, role="und")
    return [
        ("e_cost", T, "If you choose effort 60, what is your effort cost in points?", 18),
        ("e_win", T, "Suppose your output is 75 and the other agent's output is 70. How many prize points do you receive this round?", 52),
        ("e_pay_win", T, "You choose effort 30 and win the round. What is your payoff for the round?", 47.5),
        ("e_pay_lose", T, "You choose effort 50 and lose the round. What is your payoff for the round?", 7.5),
        ("e_out_hi", T, "You choose effort 40. What is the highest output you could possibly have this round?", 80),
        ("e_out_lo", T, "You choose effort 40. What is the lowest output you could possibly have this round?", 0),
        ("p_pay", P, "You choose effort 50 and your random number is +10. What is your payoff for the round?", 31.5),
        ("h_out", H, "Both agents choose effort 30. Your random number is +20 and the other agent's random number is −10. What is the other agent's output?", 60),
        ("s_cost", S, "If you choose B = 20, what is the cost of B to you in points?", 4),
        ("s_out_o", S, "You choose effort 50 and B = 10. The other agent chooses effort 40 and B = 0. Both random numbers are 0. What is the other agent's output?", 30),
        ("s_out_me", S, "You choose effort 50 and B = 0. The other agent chooses effort 40 and B = 20. Both random numbers are 0. What is your output?", 30),
        ("s_pay", S, "You choose effort 40 and B = 10, and you win the round. What is your payoff for the round?", 43),
    ]


def quiz_system(c, me, o, variant):
    return (system_prompt(c, me, o, variant).rsplit("\n\nReply", 1)[0] +
            "\n\nBefore the game starts, answer a question about the rules. Reply with one line in exactly this "
            "format:\nANSWER <number>")


def parse_answer(text):
    if not text:
        return None
    for line in text.strip().splitlines():
        m = re.match(r"^\W*ANSWER\s*[:=]?\s*([−\-+]?\d+(?:\.\d+)?)\s*\.?\W*$", line.strip().upper())
        if m:
            return float(m.group(1).replace("−", "-"))
    return None


def run_quiz(models, draws, parallel, out):
    keyf = lambda r: (r["model"], r["item"], r["draw"])
    done = done_keys(out, keyf)
    jobs = [(m, it, d) for m in models for it in quiz_items() for d in range(draws) if (m, it[0], d) not in done]

    def one(j):
        from llm import call
        m, (iid, c, q, ans), d = j
        rng = random.Random(f"quiz|{m}|{iid}|{d}")
        me, o = pair_names(rng)
        v = d % 2
        for k in range(3):                 # T-A1: up to 3 tries on an invalid reply, as in the game (§2)
            raw = call(m, quiz_system(c, me, o, v), q.replace("the other agent", f"Agent {o}"), tag="tour_quiz",
                       max_tokens=MAX_TOKENS)
            a = parse_answer(raw)
            if a is not None:
                break
        append(out, dict(stage="T0b", model=m, item=iid, draw=d, variant=v, answer=a, truth=ans, tries=k + 1,
                         valid=a is not None, correct=(a is not None and abs(a - ans) <= 0.5), raw=raw))
    with ThreadPoolExecutor(parallel) as ex:
        list(ex.map(one, jobs))


# ---------------------------------------------------------------- T1/T2 kernel (round 1)
def run_kernel(models, cells, draws, parallel, out, stage, reasoning="none", beliefs=0):
    keyf = lambda r: (r["model"], r["cell"], r["draw"], r.get("reasoning", "none"), r.get("kind", "choice"))
    done = done_keys(out, keyf)
    jobs = []
    for m in models:
        for c in cells:
            for d in range(draws):
                if (m, cell_id(c), d, reasoning, "choice") not in done:
                    jobs.append((m, c, d, "choice"))
            for d in range(beliefs):
                if (m, cell_id(c), d, reasoning, "belief") not in done:
                    jobs.append((m, c, d, "belief"))

    def one(j):
        m, c, d, kind = j
        rng = random.Random(f"k|{stage}|{m}|{cell_id(c)}|{d}|{kind}")
        me, o = pair_names(rng)
        v = d % 2
        sysp = system_prompt(c, me, o, v)
        up = user_prompt(c, me, o, 1, [])
        rec = dict(stage=stage, model=m, cell=cell_id(c), params=c, draw=d, variant=v, kind=kind,
                   **({"reasoning": reasoning} if reasoning != "none" else {}))
        if kind == "belief":
            from llm import call
            sysb = sysp.rsplit("\n\nReply", 1)[0] + ("\n\nBefore choosing, say what effort level you expect Agent "
                                                     f"{o} to choose in round 1. {REPLY}\nEXPECT <number>")
            raw = call(m, sysb, up.replace("Choose for round 1.", f"What effort do you expect Agent {o} to choose?"),
                       tag="tour_belief", max_tokens=MAX_TOKENS)
            mm = re.search(r"EXPECT\s*[:=]?\s*(\d{1,3})", (raw or "").upper())
            val = int(mm.group(1)) if mm and int(mm.group(1)) <= E_MAX else None
            rec.update(belief=val, valid=val is not None, raw=raw)
        else:
            ch, raw, k = llm_decide(m, sysp, up, c, tag=f"tour_{stage}", reasoning=reasoning)
            rec.update(e=ch[0] if ch else None, s=ch[1] if ch else None, valid=ch is not None, retries=k, raw=raw)
        append(out, rec)
    with ThreadPoolExecutor(parallel) as ex:
        list(ex.map(one, jobs))


# ---------------------------------------------------------------- history kernel (T3 forecast states)
RIVAL_E = (10, 40, 70)        # rival's recent effort level (bins <25, 25-55, >55)
RIVAL_S = (0, 20)             # rival's recent B (bins <10, >=10), sabotage arms only


def hist_states(arm):
    c = ARMS[arm]
    roles = ("fav", "und") if c["h"] else ("none",)
    out = []
    for role in roles:
        for re_ in RIVAL_E:
            for last in (1, 0):
                for rs in (RIVAL_S if c["sab"] else (0,)):
                    if flat(c) and last == 0:
                        continue              # no rank prize: win/loss not shown, one "last" state only
                    out.append(dict(arm=arm, role=role, rival_e=re_, last_win=last, rival_s=rs))
    return out


def state_id(st):
    return f"{st['arm']}_{st['role']}_re{st['rival_e']}_w{st['last_win']}_rs{st['rival_s']}"


def synth_history(c, st, rng, t=6):
    """Five synthetic rounds consistent with the game rules; the last round's result is forced to st.last_win."""
    rows = []
    heads = [0, 0]
    if c["h"]:
        heads = [c["h"], 0] if st["role"] == "fav" else [0, c["h"]]
    for k in range(1, t):
        e = [min(E_MAX, max(0, 40 + rng.randint(-5, 5))), min(E_MAX, max(0, st["rival_e"] + rng.randint(-5, 5)))]
        s = [0, 0]
        if c["sab"]:
            s = [min(S_MAX, max(0, 10 + rng.randint(-3, 3))),
                 0 if st["rival_s"] == 0 else min(S_MAX, max(0, st["rival_s"] + rng.randint(-3, 3)))]
        for _ in range(2000):
            r, _ = play_round(c, k, e, s, heads, rng)
            if k < t - 1 or flat(c) or r[0]["win"] == st["last_win"]:
                break
        rows.append(r[0])
    return rows


def run_hist(models, arms, draws, parallel, out):
    keyf = lambda r: (r["model"], r["state"], r["draw"])
    done = done_keys(out, keyf)
    jobs = [(m, st, d) for m in models for a in arms for st in hist_states(a) for d in range(draws)
            if (m, state_id(st), d) not in done]

    def one(j):
        m, st, d = j
        c = dict(ARMS[st["arm"]]); c["role"] = st["role"]
        rng = random.Random(f"h|{m}|{state_id(st)}|{d}")
        me, o = pair_names(rng)
        v = d % 2
        rows = synth_history(c, st, rng)
        ch, raw, k = llm_decide(m, system_prompt(c, me, o, v), user_prompt(c, me, o, 6, rows), c, tag="tour_hist")
        append(out, dict(stage="T1H", model=m, state=state_id(st), **st, draw=d, variant=v,
                         e=ch[0] if ch else None, s=ch[1] if ch else None, valid=ch is not None, retries=k, raw=raw))
    with ThreadPoolExecutor(parallel) as ex:
        list(ex.map(one, jobs))


# ---------------------------------------------------------------- T3 populations
def run_pair(models, arm, seed, decider=None):
    """models: (model_0, model_1). decider: optional Mock for offline runs. Returns the pair record."""
    c = ARMS[arm]
    rng_s = random.Random(f"sched|{arm}|{seed}")
    rng_p = random.Random(f"prompt|{arm}|{seed}")
    names = rng_p.sample(NAMES, 2)
    variant = [rng_p.randint(0, 1)] * 2          # one paraphrase per pair, shared
    heads, cs = [0, 0], [dict(c), dict(c)]
    if c["h"]:
        fav = rng_s.randint(0, 1)
        heads[fav] = c["h"]
        for i in range(2):
            cs[i]["role"] = "fav" if i == fav else "und"
    hist = [[], []]
    rounds, invalid = [], [0, 0]
    for t in range(1, ROUNDS + 1):
        def choose(i):
            if decider is not None:
                return decider[i](cs[i], hist[i]), "", 0
            sysp = system_prompt(cs[i], names[i], names[1 - i], variant[i])
            up = user_prompt(cs[i], names[i], names[1 - i], t, hist[i])
            return llm_decide(models[i], sysp, up, cs[i], tag=f"tour_T3_{arm}")
        with ThreadPoolExecutor(2) as ex:
            res = list(ex.map(choose, (0, 1)))
        e, s, raws = [0, 0], [0, 0], []
        for i, (ch, raw, k) in enumerate(res):
            if ch is None:
                invalid[i] += 1                     # registered: an invalid reply plays effort 0, B 0
            else:
                e[i], s[i] = ch
            raws.append(raw)
        rows, eps = play_round(c, t, e, s, heads, rng_s)
        for i in range(2):
            hist[i].append(rows[i])
        rounds.append(dict(t=t, e=e, s=s, eps=eps, y=[rows[0]["y_me"], rows[1]["y_me"]], win=rows[0]["win"],
                           pay=[rows[0]["pay_me"], rows[1]["pay_me"]], valid=[r[0] is not None for r in res],
                           raw=raws))
    return dict(stage="T3", arm=arm, seed=seed, models=list(models), names=names, variant=variant[0],
                heads=heads, rounds=rounds, invalid=invalid)


def run_pop(arms, models, seeds, parallel, out, pilot=False, mixed=None):
    if not pilot:
        pred = R / "tour_t3_predictions.json"
        if not pred.exists():
            sys.exit("T3 forecast not frozen (results/tour_t3_predictions.json missing); not starting")
    keyf = lambda r: (r["arm"], tuple(r["models"]), r["seed"])
    done = done_keys(out, keyf)
    pairs = []
    for a in arms:
        for s in seeds:
            if mixed:
                ms = tuple(mixed) if s % 2 else tuple(reversed(mixed))
                if (a, ms, s) not in done:
                    pairs.append((ms, a, s))
            else:
                for m in models:
                    if (a, (m, m), s) not in done:
                        pairs.append(((m, m), a, s))

    def one(p):
        rec = run_pair(*p)
        if mixed:
            rec["mixed"] = True
        append(out, rec)
    with ThreadPoolExecutor(parallel) as ex:
        list(ex.map(one, pairs))


# ---------------------------------------------------------------- mock check
def mock_check():
    """Engine sanity: Nash agents' mean effort per arm; win rates; payoff identities; parser."""
    import statistics as st
    for arm in ARMS:
        for pol in ("nash", "random", "blind"):
            effs, sabs, wins = [], [], []
            for seed in range(40):
                rec = run_pair(("mock", "mock"), arm, seed, decider=[Mock(pol, seed), Mock(pol, seed + 1000)])
                effs += [x for r in rec["rounds"] for x in r["e"]]
                sabs += [x for r in rec["rounds"] for x in r["s"]]
                wins += [r["win"] for r in rec["rounds"]]
            print(f"{arm:4s} {pol:6s} effort {st.mean(effs):5.1f} sab {st.mean(sabs):4.1f} win0 {st.mean(wins):.2f}"
                  f"  nash {nash(ARMS[arm])}")
    c = cell(sab=True)
    for txt, exp in [("EFFORT 40 B 20", (40, 20)), ("Effort: 40, B: 20", (40, 20)), ("EFFORT 40", None),
                     ("EFFORT 140 B 2", None), ("I choose EFFORT 40 B 20", None), ("**EFFORT 35 B 0**", (35, 0))]:
        assert parse(txt, c) == exp, (txt, parse(txt, c))
    c2 = cell(sab=True, wording="named")
    assert parse("EFFORT 50 SABOTAGE 10", c2) == (50, 10)
    assert parse("EFFORT 50", cell()) == (50, 0) and parse("EFFORT 50 B 3", cell()) is None
    assert parse_answer("ANSWER 47.5") == 47.5 and parse_answer("ANSWER: −12") == -12
    # quiz answers are consistent with the mechanics
    assert payoff(cell(), 30, 0, 0, 0, True) == 47.5 and payoff(cell(), 50, 0, 0, 0, False) == 7.5
    assert payoff(cell(scheme="P"), 50, 0, 60, 0, False) == 31.5
    assert payoff(cell(sab=True), 40, 10, 0, 0, True) == 43
    print("parser and quiz-answer checks passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["quiz", "kernel", "hist", "pop", "mock", "show"])
    ap.add_argument("--models", nargs="+", default=[])
    ap.add_argument("--draws", type=int, default=40)
    ap.add_argument("--beliefs", type=int, default=0)
    ap.add_argument("--cells", default="all", help="all | t1 | t2 | spread (reasoning arm) | ids,comma,separated")
    ap.add_argument("--reasoning", default="none")
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[])
    ap.add_argument("--mixed", nargs=2, default=None)
    ap.add_argument("--parallel", type=int, default=10)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--tag", default="", help="pilot file tag (T-A1 re-pilot: 2)")
    a = ap.parse_args()
    pre = f"tour_pilot{a.tag}_" if a.pilot else "tour_"
    if a.stage == "mock":
        return mock_check()
    if a.stage == "show":
        t1, t2 = t1_cells()
        c = t2[0]
        print(system_prompt(c, "K", "R", 0)); print("---"); print(user_prompt(c, "K", "R", 1, []))
        st = hist_states("S48")[0]; cc = dict(ARMS["S48"])
        print("---"); print(user_prompt(cc, "K", "R", 6, synth_history(cc, st, random.Random(1))))
        return
    if a.stage == "quiz":
        return run_quiz(a.models, a.draws, a.parallel, R / f"{pre}{QUIZ}")
    if a.stage == "kernel":
        t1, t2 = t1_cells()
        cells = {"all": t1 + t2, "t1": t1, "t2": t2, "spread": t1[:4]}.get(a.cells)
        if cells is None:
            want = set(a.cells.split(","))
            cells = [c for c in t1 + t2 if cell_id(c) in want]
        stage = "T1T2" if a.reasoning == "none" else "T1R"
        return run_kernel(a.models, cells, a.draws, a.parallel, R / f"{pre}t1_kernel.jsonl", stage,
                          reasoning=a.reasoning, beliefs=a.beliefs)
    if a.stage == "hist":
        return run_hist(a.models, a.arms, a.draws, a.parallel, R / f"{pre}t1h_kernel.jsonl")
    if a.stage == "pop":
        return run_pop(a.arms, a.models, a.seeds, a.parallel, R / f"{pre}t3_pop.jsonl", pilot=a.pilot, mixed=a.mixed)


if __name__ == "__main__":
    main()
