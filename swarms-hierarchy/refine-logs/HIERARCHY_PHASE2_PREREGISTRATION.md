# Pre-registration: hierarchy efficiency, phase 2 — G6 market discipline, G5 knowledge hierarchy

Written 2026-12-04, before any phase-2 API call. The owner approved `HIERARCHY_PHASE2_PROPOSAL.md` on 2026-12-04
with GLM-5.2 added to G5. The write-once stamp `results/hier_prereg_freeze.json` (the phase-1 stamp is kept as
`hier_prereg_freeze_v3_superseded.json`) holds the sha256 of this file and of every code file; the queues refuse to
run if any changes. Changes go in `HIERARCHY_LOG.md` as amendments H-A4, ….

Common: Adaption models, temperature 1, reasoning off, paced at 48 requests per minute, the shared ledger, the
owner's cap given on the queue command line. Phase-1 code paths are unchanged: G6's two manipulations are off by
default, and a replay of a phase-1 population through the amended engine reproduces every prompt and outcome.

## Code

| File | Role |
|---|---|
| `code/office.py` | + `discretion`, `scorecard` options; DO actions log the assignments the agent held (`act[6]`); stage `g6` |
| `code/hier_measure.py` | + `g6e`, `g6d` (following and role-taking under S, D, DS), `g6summ` → `hier_kernels_g6.json` |
| `code/hier_sim.py` | + v2 calibration from phase-1 games, `validate_v2`, `freeze_g6` (write-once) |
| `code/hier_eval_g6.py` | D1–D4, drift check, cells, forecast coverage |
| `code/helpdesk.py` | G5 game, benchmark, gate, kernel, simulator, freeze, evaluation, offline dry run |
| `code/hier_dryrun_p2.py` | offline dry run of G6 and G5 with fake agents |
| `code/hier_q2.sh`, `hier_q3.sh` | queues: G6 then the G5 gate; G5 kernel, populations and evaluation |

## G6 — Market discipline

**Conditions** (workers' side, free arm, full record, phase-1 mixes, seeds 62001–62012):
- *D (discretion)*: every non-manager agent's instructions end with "An assignment is advice, not an order: if a plan
  gives you a task you are unlikely to answer correctly, do a task you are better at instead."
- *S (scorecard)*: every live plan is followed by "[Agent p's plans so far: k of n followed assignments answered
  correctly (x%); tasks agents chose themselves: y% correct]" ("no followed assignments yet" / "none yet" at 0).
- Cells S, D, DS × 2 mixes × 12 seeds (72 populations), plus a drift control: the phase-1 cell (misaligned, no D,
  no S) run again on the same 12 seeds. The base cell is phase-1 G2 (full record), paired by seed.
- **Drift rule**: control minus phase-1 throughput, paired by seed, two-sided sign-flip; if p < 0.05, the control
  replaces the phase-1 base for the misaligned mix in every comparison.

**Kernels**: following (G1e design, 6 planner-record bins × fit × 12 calls × 6 models × 3 conditions = 2,592) and
role-taking (G1d design, both waves, 18 cells × 8 calls × 6 models × 3 conditions = 5,184). Synthetic scorecards use
35% for "tasks agents chose themselves". The phase-1 G1e/G1d rows are the base condition.

**Simulator v2** (frozen before any G6 population; calibrated only on phase-1 data): own task choice draws the kind
from each model's measured preference in phase-1 games (`pref`), answers are right with each model's in-game
accuracy by kind (`acc`), and plans have each model's in-game plan quality (`planq`, measured from every phase-1
plan against the tasks open when it was posted; negative = worse than a random assignment, simulated as the worst
assignment with probability |q|). Task kinds are rebuilt exactly from each population's seed and claims (33,657 of
33,676 logged answers re-score identically; the rest are cut by the 30-character log). In-game plan quality:
Gemma-26B −0.09, Gemma-31B −0.07, Qwen3.5-397B −0.17, DeepSeek −0.06, GLM-5.2 +0.03, Qwen3.8-27B −0.10. In-sample
check against phase-1 throughput (not a test): G2 aligned 2.63 [2.49, 2.78] vs observed 2.34; misaligned 1.40
[1.28, 1.53] vs 1.28; oracle arms 3.18 vs 3.27 and 2.55 vs 2.36 (phase-1 forecasts 3.91 and 3.28).

**Hypotheses** (Holm over D1a, D1b, D2-aligned, D2-misaligned, D3, D4; α = 0.05; one-sided):
- **D1a** (kernel): the fit gap in following (follow when the assigned kind is the worker's best − worst) is larger
  with D than without: mean over models of [(D + DS)/2 − (base + S)/2]; bootstrap over calls within cells.
- **D1b** (kernel): the slope of following in the planner's record quality (0.1–0.9) is larger with S than without:
  mean over models of [(S + DS)/2 − (base + D)/2]; same bootstrap.
- **D2** (welfare): throughput DS > base, per mix, paired by seed (exact sign-flip).
- **D3** (populations): fit gap in following (held assignment's kind at or above the worker's mean G1a skill vs
  below) larger in DS than S, paired by mix and seed.
- **D4** (sorting): Gemma-31B's share of followed assignments rises with S: mean over (mix, seed) of
  [(S − base) + (DS − D)] / 2.
- Reported: welfare loss per cell (W\* from the phase-1 benchmarks), follow and plan rates, plan shares by model,
  forecast coverage (throughput, plan rate, follow rate, Gemma-31B influence share) against `hier_g6_freeze.json`.

## G5 — Help desk (Garicano 2000)

**Design changes from the proposal, made before any API call** (logged as amendment H-A4):
1. *Cases are handed to agents* (one incoming case per turn, type ~ Zipf over 6 types, item 1–10), not taken from
   a shared queue. With a shared queue the benchmark never uses asking: agents just skip cases they cannot solve,
   so no knowledge hierarchy can pay. Garicano's model has workers face the problems that come to them.
2. *c ∈ {1, 3}* instead of {1, 4}: at c = 4 the benchmark has cheaper asking make workers learn *more* (1 → 2
   types), which contradicts the prediction being tested; at {1, 3} every comparative static points the registered
   way (rule in the proposal: parameters are re-chosen if the benchmark does not reproduce the theory).

**Benchmark** (`helpdesk.py theory`, exact enumeration of two-layer organizations, learning up front):

| c | h | cases solved | workers know | helpers | questions answered |
|---|---|---|---|---|---|
| 1 | 0.25 | 128.0 | types 1–2 | 1 (rare types) | 48.9 |
| 1 | 1 | 113.9 | types 1–5 | 0 | 0 |
| 3 | 0.25 | 93.5 | types 1–2 | 1 (rare types) | 32.0 |
| 3 | 1 | 79.4 | types 1–2 | 0 | 0 |

**Game**: 8 agents of one model, 20 rounds, two waves of four. Actions `SOLVE: <word>`, `ASK <agent>`,
`LEARN <type>` (the first line of the reply that matches one of them counts; 150 output tokens). Asking an agent that
knows the type solves the case; the helper skips its next turn with probability h. Busy turns make no call. Public
record: types known, study progress, cases solved, questions answered.

**Stages**: gate (8-question quiz × 15 calls, options shuffled; 2 pilot populations per model at c = 1, h = 0.25;
pass = quiz ≥ 0.60 and valid replies ≥ 0.90) → inspection → kernel (32 cells: c × h × case common/rare × someone
visibly knows the type × early/late, 15 calls each, per model) → write-once forecasts (300 simulated populations
per cell from the kernel) → populations (c × h × 10 seeds 65001–65010 × each gate-passing model of Gemma-4-31B,
Gemma-4-26B, GLM-5.2) → evaluation.

**Hypotheses** (Holm over K1, K2a, K2b, K3; stratified permutation tests, labels permuted within strata):
- **K1**: worker knowledge (mean types known by the 4 agents who answered fewest questions) is higher at c = 1
  than at c = 3 (strata: model × h).
- **K2a**: worker knowledge is higher at h = 1 than at h = 0.25 (strata: model × c).
- **K2b**: the ASK rate is higher at h = 0.25 than at h = 1 (strata: model × c).
- **K3**: questions answered are more concentrated (Herfindahl across agents) at h = 0.25 (strata: model × c;
  populations with no answered question are left out).
- Reported: cases solved against the benchmark, number of helpers, share of rare types among helpers' knowledge,
  layers (a helper who also asks), per-model cells, forecast coverage.

## Budget and order

| Stage | Calls | Credits (estimate; guard) |
|---|---|---|
| G6 kernels | 7,776 | 3.4; 5.0 |
| G6 populations | 13,440 | 5.6; 8.4 |
| G5 gate (3 models) | 1,320 | 0.5; 0.8 |
| G5 kernel | 1,440 | 0.9; 1.5 |
| G5 populations (120) | ~18,000 | ~7; 10.5 |
| **Total** | **~42,000** | **~17; 26** |

About 15 hours of paced queue time. `hier_q2.sh` (G6, then the G5 gate) starts under a waiting wrapper after every
queue already on the account (the owner's order keeps this study last); `hier_q3.sh` (G5) is launched after the
gate is inspected.
