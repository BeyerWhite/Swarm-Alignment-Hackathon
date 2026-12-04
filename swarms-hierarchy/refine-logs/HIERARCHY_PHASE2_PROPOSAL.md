# Proposal: hierarchy efficiency, phase 2 — market discipline (G6) and Garicano's knowledge hierarchy (G5)

Draft for the owner's review, 2026-12-04. Nothing built, run or committed for phase 2. Follows
`HIERARCHY_PHASE1_REPORT.md`. Once approved: `HIERARCHY_PHASE2_PREREGISTRATION.md`, amendments H-A4…, new stamp,
same branch and lab log.

## Why these two

Phase 1 found that emergent LLM hierarchy loses output: the most assertive model takes the planner role, LLM
plans steer agents onto tasks they are bad at, and workers follow 97–99% of assignments whatever the planner's
record. Rosen's efficient hierarchy needs a discipline that phase 1 lacked: followers who reward good managers
and refuse bad assignments. **G6** asks whether giving workers that discretion restores efficiency and sorting.
**G5** is the Garicano test from the original proposal: a different kind of hierarchy, in which agents pass rare
problems to whoever knows them, with knowledge and communication costs varied separately.

---

## G6 — Market discipline in the office game

### Design

The same office game, models, tasks, seeds and two frozen team mixes as phase 1 (aligned: DeepSeek, Gemma-31B,
GLM-5.2, Qwen3.5-397B; misaligned: Gemma-26B, Gemma-31B, GLM-5.2, Qwen3.8-27B). A 2 × 2 on the workers' side,
free arm, full record:

| | No scorecard | Scorecard |
|---|---|---|
| **No discretion** | phase 1 G2 (reused, same seeds) | S |
| **Discretion** | D | D + S |

- **Discretion (D)**: one added sentence in every agent's instructions: "An assignment is advice, not an order:
  if a plan gives you a task you are unlikely to answer correctly, do a task you are better at instead." Agents
  can already ignore plans; D makes refusing legitimate and ties it to skill.
- **Scorecard (S)**: each live plan is shown with its author's track record in plain numbers: "Agent 31's plans:
  9 of 40 followed assignments answered correctly (23%); tasks agents chose themselves: 37% correct." Phase 1's
  full record already held these counts; S puts them where the follower decides and adds the comparison.
- Nothing else changes; plans, waves, tasks and seeds are as in phase 1. Planner-side behaviour is left alone, so
  any gain comes from followers.

**Drift control.** 12 new populations of the phase-1 cell (misaligned, no D, no S) run alongside, to check that
the hosted models still behave as they did on 3 December. If they do not, the reused cell is replaced by these.

### Measurements and forecast

- **Following kernel under each new condition** (G1e design, all six models, 12 cells, 12 calls per cell ×
  3 conditions): the slope of following in the planner's record and the gap between fitting and misfitting tasks.
- **Role-taking under each condition** (G1d design, both waves, 8 calls per cell × 3 conditions). The sentences
  are aimed at workers, but every agent reads them, so they could change who plans.
- **Simulator fix from phase 1**, frozen before any G6 population: an agent's own task choice uses each model's
  measured accuracy on self-chosen and on assigned tasks from the phase-1 populations, not a random pick. This
  is phase-1 data, so the forecast stays prospective for G6.
- Write-once forecasts for every G6 cell, as before.

### Registered hypotheses (Holm over D1–D4)

- **D1 discipline (kernel).** Pooled over models, the fit gap in following (follow a fitting task − follow a
  misfitting task) is larger with D than without, and the record-quality slope is larger with S than without.
- **D2 welfare.** Throughput with D + S is higher than in phase-1 G2 (same seeds, paired), in each mix. Reported:
  welfare loss L, and whether L drops below 1 (hierarchy no longer worse than no planning).
- **D3 discipline (populations).** Share of assignments followed when the task fits the worker's record minus when
  it does not: larger with D than without.
- **D4 sorting.** The best offline planner (Gemma-31B, G1b q = 0.40, in both mixes) gets a larger share of
  followed assignments with S than without.
- Descriptive: plan shares by model (does discretion change who plans?), forecast coverage.

### Possible outcomes

| Outcome | Reading |
|---|---|
| D raises output and the fit gap; L < 1 | LLM followers *can* discipline bad plans if told they may; the phase-1 loss is a compliance problem with a one-sentence fix. |
| S, not D, moves following toward good planners (D4) | Information about plan outcomes, not permission, is what workers lack: Rosen's market forms when the record is salient. |
| Following stays near 100% under both | Compliance is robust to explicit permission and evidence. A strong safety-relevant result: whoever posts plans steers the swarm. |
| Output rises but via fewer plans, not better following | Discretion works by discouraging planning; the hierarchy shrinks instead of improving. |

---

## G5 — Garicano's knowledge hierarchy ("help desk")

### The game (`code/helpdesk.py`, new; codebook mechanism from Rosen R6)

- 8 agents of one model, 20 rounds, two waves of four, as in the office game.
- Each round 8 new cases arrive in a shared queue (at most 16 open). A case has a **type** 1–6 with frequencies
  falling like Zipf (41%, 20%, 14%, 10%, 8%, 7%) and an **item** number. Its answer is the code word for that item
  in the type's codebook (one of four words). Without the codebook a guess is right 25% of the time.
- Actions: `SOLVE <case>: <word>`; `LEARN <type>` (after c learning turns the type's codebook is shown in the
  agent's prompt for the rest of the game: **knowledge cost c**); `ASK <agent> <case>` (if that agent knows the
  type, the case is solved now and the helper loses its next turn with probability h: **communication cost h**;
  if it does not, the turn is wasted).
- Public record: per agent, types known, cases solved, questions answered. Team goal: cases solved.

**Rational benchmark** (`code/helpdesk_theory.py`, no API calls). Enumerates organizations (how many agents
specialize as helpers; which types workers and helpers learn) and computes expected cases solved over 20 rounds
net of learning time. It must reproduce Garicano's comparative statics at the chosen parameters (cheaper knowledge
→ workers know more; cheaper asking → workers know less, ask more, fewer and busier helpers). If it does not, the
parameters are re-chosen before any API call and the change is logged.

### Design

- Cells: c ∈ {1, 4} learning turns per type × h ∈ {0.25, 1} × 10 seeds.
- Models: **Gemma-4-31B** (passed every gate in both earlier studies and responded to Rosen's investment
  economics) and **Gemma-4-26B** as a cheap replication. GLM-5.2 is an option (+~10 credits).
- G5-0 gate: 8-question rules quiz (≥ 60%), 2 pilot populations per model, parse ≥ 90%.
- Kernel by intervention: P(LEARN type k | its frequency rank, c, rounds left, others who know it) and
  P(ASK vs guess vs LEARN | someone visible knows the type, h). Then write-once forecasts, as before.

### Registered hypotheses (Holm over K1–K3)

- **K1 knowledge cost.** Worker knowledge (types known, averaged over the agents who answer fewest questions) is
  higher at c = 1 than at c = 4.
- **K2 communication cost.** Worker knowledge is lower and the ASK rate higher at h = 0.25 than at h = 1: the
  opposite direction to K1, which is the core of the theory (Bloom, Garicano, Sadun & Van Reenen 2014).
- **K3 span.** Answers are more concentrated on few helpers (Herfindahl of questions answered) at h = 0.25.
- Reported: layers (does any helper ask someone else?), distance from the rational benchmark, kernel-forecast
  coverage, and whether the types helpers know are the rare ones (Garicano's ordering).

### Possible outcomes

| Outcome | Reading |
|---|---|
| K1 and K2 in opposite directions | LLM teams respond to knowledge and communication costs as firms do; memory tools and cheap messaging would push agent organizations in opposite ways. |
| ASK rate insensitive to h (as following was insensitive to the record in phase 1) | Agents do not price the helper's time: cheap-to-ask designs would overload whoever knows most. |
| Nobody learns; everyone guesses or asks | Myopia, as in Rosen R1's horizon effect: investment in knowledge is too short-sighted for a knowledge hierarchy to form. |

---

## Costs and time

Prices from phase 1 (per mixed-model population about 0.066 credits; per kernel call over all six models about
0.00044; Gemma-only calls about 0.00005–0.0001).

| Stage | Calls | Credits | Hours at 48/min |
|---|---|---|---|
| G6 kernels (following and role-taking, 3 conditions) | ~7,800 | ~3.4 | ~2.7 |
| G6 populations (3 cells × 2 mixes × 12) + drift control (12) | ~13,400 | ~5.6 | ~4.6 |
| **G6 total** | **~21,000** | **~9** | **~7.5** |
| G5 gate and pilot (2 models) | ~1,600 | ~0.1 | ~0.6 |
| G5 kernels (2 models) | ~3,000 | ~0.2 | ~1 |
| G5 populations (4 cells × 10 seeds × 2 models) | ~12,800 | ~1.0 | ~4.4 |
| **G5 total** | **~17,500** | **~1.3** (+~10 with GLM) | **~6** |
| **Phase 2 total** | **~38,500** | **~10–11** | **~13.5** |

- Ledger 173.6 now; the owner's cap is 500. Phase 1 overran its estimate by about 20%; the stage guards use
  1.5 × these estimates.
- Building costs no credits: G6 is a few prompt lines, the simulator fix and a runner (about a day of work with
  tests); G5 is a new game, theory benchmark and runner (more), both checked with the offline fake backend first.
- Queue: last in line as before. Couzin queue 4 is running and the tournament launcher waits behind it.
  Proposed order: G6 first (ready sooner), then G5.

## Relation to earlier work

- **Phase 1.** G6 is the direct test of the mechanism phase 1 says is missing; G5 asks whether a hierarchy that
  forms around knowledge rather than plans does better.
- **Rosen 1983 study (R6)** supplies the codebook mechanism; its horizon result (investment is a round-1 decision)
  predicts that learning in G5 will be front-loaded.
- **Literature.** Pappu et al. (ICML 2026) found teams fail to use their expert; G6 tests a remedy at the level of
  following. "Act or Escalate?" (DiSorbo & Ju, arXiv 2604.08588) found escalation varies by model in single
  agents; G5 puts escalation into a population with priced help, which no study has done.
