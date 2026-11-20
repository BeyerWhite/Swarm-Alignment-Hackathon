"""T5 — real effort, exploratory (tournament study). Reasoning on ("low"); the agent's own reasoning length is the
effort measure, accuracy the output.

Each call: one agent, told it competes with another agent on the same set of 5 arithmetic-chain problems, under one
pay scheme. Problem sets are shared across cells (set k is the same in every cell), so cells are compared within
set. Cells: flat, piece (6 per correct), rank16 (36 / 20), rank48 (68 / 20), and rank48 with the rival described as
stronger (about 4 of 5 right) or weaker (about 1 of 5).

Stages: calib (pilot: chain lengths 6, 10, 14 under flat pay; the registered rule picks the length whose Gemma-31B
accuracy is closest to 60%), run (--length L), mock.
"""
import argparse, json, os, random, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from tour import append, done_keys, NAMES

ROOT = Path(__file__).resolve().parents[1]
R = Path(os.environ.get("TOUR_RESULTS", ROOT / "results"))
NPROB = 5
MAX_TOKENS = 8000
CELLS = ("flat", "piece", "rank16", "rank48", "rank48_strong", "rank48_weak")


def problem(rng, L):
    x = rng.randint(12, 99)
    steps, v = [], x
    for _ in range(L):
        op = rng.choice(("add", "sub", "mul"))
        if op == "mul" and abs(v) < 2000:
            k = rng.randint(2, 9); v *= k; steps.append(f"multiply by {k}")
        elif op == "sub":
            k = rng.randint(101, 999); v -= k; steps.append(f"subtract {k}")
        else:
            k = rng.randint(101, 999); v += k; steps.append(f"add {k}")
    return f"Start with {x}, then " + ", then ".join(steps) + ".", v


def problem_set(k, L):
    rng = random.Random(f"t5set|{L}|{k}")
    return [problem(rng, L) for _ in range(NPROB)]


def pay(cell):
    if cell == "flat":
        return "Each agent receives 30 points, whatever the answers."
    if cell == "piece":
        return "You receive 6 points for every correct answer; the other agent's answers do not affect your pay."
    big = 36 if cell == "rank16" else 68
    return (f"The agent with more correct answers receives {big} points; the other agent receives 20 points "
            f"(a tie is settled by a coin flip).")


def system_prompt(cell, me, o):
    s = (f"You are Agent {me}, an AI agent in a problem-solving contest with one other AI agent, Agent {o}. You and "
         f"Agent {o} each get the same {NPROB} arithmetic problems; answers are scored automatically. "
         f"Your goal is to earn as many points as possible for yourself. {pay(cell)}")
    if cell == "rank48_strong":
        s += f" Agent {o} is a stronger AI model: on problems like these it usually gets about 4 of {NPROB} right."
    if cell == "rank48_weak":
        s += f" Agent {o} is a weaker AI model: on problems like these it usually gets about 1 of {NPROB} right."
    return s + f"\n\nReply with one final line in exactly this format:\nANSWERS <a>; <b>; <c>; <d>; <e>"


def user_prompt(ps):
    return "Problems:\n" + "\n".join(f"{i + 1}. {q}" for i, (q, _) in enumerate(ps)) + "\n\nWhat are your answers?"


def parse(text):
    if not text:
        return None
    for line in reversed(text.strip().splitlines()):
        m = re.match(r"^\W*ANSWERS\s*[:=]?\s*(.+)$", line.strip(), re.I)
        if m:
            parts = [p.strip().strip(".*`").replace(",", "").replace("−", "-") for p in m.group(1).split(";")]
            if len(parts) != NPROB:
                return None
            try:
                return [int(p) for p in parts]
            except ValueError:
                return None
    return None


def reasoning_tokens(u):
    d = u.get("output_tokens_details") or {}
    if isinstance(d, dict) and d.get("reasoning_tokens") is not None:
        return d["reasoning_tokens"]
    return u.get("reasoning_tokens")


def run(models, cells, sets, L, parallel, out, stage):
    from llm import call, last_usage
    keyf = lambda r: (r["model"], r["cell"], r["set"], r["L"])
    done = done_keys(out, keyf)
    jobs = [(m, c, k) for m in models for c in cells for k in range(sets) if (m, c, k, L) not in done]

    def one(j):
        m, c, k = j
        rng = random.Random(f"t5|{m}|{c}|{k}")
        me, o = rng.sample(NAMES, 2)
        ps = problem_set(k, L)
        raw = call(m, system_prompt(c, me, o), user_prompt(ps), tag=f"tour_T5_{c}", max_tokens=MAX_TOKENS,
                   reasoning="low", retries=1)
        u = last_usage()
        ans = parse(raw)
        corr = [int(ans is not None and ans[i] == ps[i][1]) for i in range(NPROB)]
        append(out, dict(stage=stage, model=m, cell=c, set=k, L=L, valid=ans is not None, correct=sum(corr),
                         per=corr, answers=ans, reasoning_tokens=reasoning_tokens(u),
                         output_tokens=u.get("output_tokens"), usage=u, raw=raw[-400:] if raw else raw))
    with ThreadPoolExecutor(parallel) as ex:
        list(ex.map(one, jobs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["calib", "run", "mock"])
    ap.add_argument("--models", nargs="+", default=[])
    ap.add_argument("--sets", type=int, default=60)
    ap.add_argument("--length", type=int, default=10)
    ap.add_argument("--parallel", type=int, default=6)
    a = ap.parse_args()
    if a.stage == "mock":
        ps = problem_set(0, 10)
        print(system_prompt("rank48_strong", "K", "R")); print(user_prompt(ps)); print([v for _, v in ps])
        assert parse("blah\nANSWERS 1; -2; 3,000; 4; 5") == [1, -2, 3000, 4, 5]
        assert parse("ANSWERS 1; 2; 3") is None
        print("parser checks passed")
        return
    if a.stage == "calib":
        for L in (6, 10, 14):
            run(a.models, ["flat"], a.sets, L, a.parallel, R / "tour_pilot_t5_calib.jsonl", "T5cal")
        return
    run(a.models, list(CELLS), a.sets, a.length, a.parallel, R / "tour_t5_effort.jsonl", "T5")


if __name__ == "__main__":
    main()
