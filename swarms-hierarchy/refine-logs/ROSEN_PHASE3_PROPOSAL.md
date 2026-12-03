# Rosen study — phase 3 proposal

Written 2026-11-21, after `ROSEN_PHASE2_REPORT.md`, for the owner's decision. Nothing here has been run against
the API. Part A is about forecasting: what a "slightly more complicated" measurement must contain to predict
population magnitudes. Part B follows up the phase 2 findings that came after seeing the data.

## Part A — closing the forecast gap

### What the existing data already show (offline, no calls)

`code/rosen_p3_diag.py` → `results/rosen_p3_diag.json`. Agents have no memory between calls: each reply depends
only on the rendered prompt. A recorded population is therefore a chain of single decisions at the states that
population actually reached. `code/rosen_replay.py` replays all 720 phase 1 and R2x populations through the engine
and reproduces every one exactly (orders, actions, points), yielding 37,248 real decisions on the R2 seeds and
22,656 on the R2x seeds.

1. **Upper bound.** Fit the *same* v2 simulator (same components, same features) on real decisions from the
   phase 1 populations, then forecast the fresh R2x seeds:

   | Model | v2 kernel (frozen forecast) | Same simulator, fitted on real decisions | Median abs. error, DOL | Build rate | Points |
   |---|---|---|---|---|---|
   | Gemma-4-31B | 16 / 47 | **36 / 47** | 0.144 → 0.030 | 0.219 → 0.008 | 6.0 → 1.2 |
   | Qwen3.8-27B | 26 / 47 | **32 / 47** | 0.120 → 0.055 | 0.016 → 0.000 | 8.7 → 3.0 |
   | GLM-5.2 | 15 / 47 | **38 / 47** | 0.125 → 0.074 | 0.477 → 0.070 | 4.1 → 1.1 |

   (Nominal for 90% intervals: about 42 / 47.) The simulator's structure is mostly adequate. The gap is that the
   kernel was measured at the wrong states.
2. **Where the single-decision kernel goes wrong, at visited states** (v2 predicted / observed):
   - Gemma, P(start a workbench): F = 1: 0.33 / 0.90; F = 5: 0.11 / 0.02; rounds 3–6: 0.10 / 0.01. The real response
     to F is much sharper than the synthetic cells show, and late starts almost never happen.
   - GLM, P(start): 3–5 times too high everywhere (F = 3: 0.25 / 0.07); continuation in rounds 1–2 0.96 / 0.62.
   - Qwen, P(continue a half-built workbench), round 7 on: 0.66 / 0.42 (it abandons them).
   - Type persistence ρ: GLM 0.93 in the cells vs 0.66 on path; Gemma 0.03 vs 0.12.

   The synthetic cells varied F, H, m and a few counts. Visited states differ in everything else the prompt shows:
   whole records where nobody builds, open-task lists, the "Earlier this round" block. Those features move the
   decision a lot, and single-decision cells did not reach them.

### The design: measure on the path, not off it

A two-decision test helps for one reason only: its second decision is taken at a state the first one led to.
Because agents are memoryless, a chain of k decisions is k single decisions at linked states, and what matters is
how realistic those states are. Phase 3 therefore compares measurements that cost the same number of calls but
reach realistic states in different ways:

| Kernel | What is measured | Calls per unit |
|---|---|---|
| **K1** single, synthetic (phase 2 v2, plus cells for the new conditions) | one decision at a designed cell | 1 |
| **K2** single, on-path (iterated) | one decision at a state drawn from the simulator's own trajectories for the target condition; refit, resimulate, draw again (3 rounds of this, as in DAgger) | 1 |
| **K3** two-decision chain (the owner's idea) | decision 1 at an on-path state; its real action is applied, the simulator plays the other agents to the same agent's next turn, then decision 2 | 2 |
| **K4** one-round rollout | from an on-path round start, all 8 agents of one round are real calls (captures "Earlier this round" influence) | 8 |

Every kernel is fitted with the same code (`fit_onpath`, as in the diagnostic) into the same simulator. The rendered
prompts are exactly the ones the engine would show. Budget: 1,500 calls per kernel, model and condition set
(K2: 3 × 500; K3: 750 pairs; K4: about 188 rounds).

**R7 test (prospective).** Forecast conditions that have never been run as populations, so no forecast can be
fitted to them: team m = 2, F ∈ {2, 4, 6, 8, 10}, and team m = 3, F ∈ {3, 7, 11}. That is 8 conditions; Gemma,
Qwen and GLM; 8 fresh seeds 41201–41208. All four forecasts are frozen (write-once, hash-stamped) before any R7
population runs. Scoring as in R2x (dol, build_rate, benches, points, coverage; 40 per model).
- **F2a (primary).** K2 covers more observed means than K1: pooled exact McNemar, one-sided.
- **F2b.** K2 reaches ≥ 30 / 40 per model (75%, near the offline ceiling).
- **F2c.** K3 vs K2 and K4 vs K2 at equal calls: two-sided McNemar, Holm over the two. This is the direct test
  of "does a two-decision test beat a single-decision test once both are on-path?"
- Ceiling, descriptive: the same simulator fitted on half of the R7 populations, forecasting the other half.
- Reported: coverage and error against calls spent. A population costs 128 calls, and the useful answer is
  how much of the population information each kernel recovers per call.

Prediction from the diagnostic: K2 closes most of the gap; K3 and K4 add little beyond K2, unless the within-round
effects (the "Earlier this round" block) turn out to matter more than this structure allows. The R7 conditions
include m = 3 for Qwen and GLM, where no populations exist, so this is a real extrapolation test.

## Part B — follow-ups of phase 2 (Gemma-4-31B unless stated)

**R8 — team size or bigger numbers?** (R5's location shift, F50 ≈ 2.2 / 4.3 / 7.5 for N = 4 / 8 / 16.)
- R8a: N = 8, arrivals stated and delivered as 8 / 4 / 4 (queue cap 16). Each agent still uses at most one task a
  turn, so the rational threshold is unchanged; this is to be confirmed with the rational policy before the
  freeze.
- R8b: N = 16, the prompt states arrivals per agent ("on average half a type-A task per agent per round; 8 in all").
- F ∈ {1, 3, 5, 7, 9}, 8 seeds each. Prediction if it is the numbers: R8a's F50 above N = 8's 4.3, towards 7.5;
  R8b's F50 below 7.5. Test: bootstrap CI of each F50 shift (as R2b).

**R9 — felt gain or wording?** (R6: real gain, no under-investment.) Codebook as R-A3, three wordings for agents
without a notebook: *original* ("you can only guess"), *neutral* (the sentence is removed), *stated* ("without a
notebook about half of your answers will be right", i.e. the gain stated as in the workbench game). F ∈ {5, 7, 9,
11}, 8 seeds; the accuracy battery repeated for each wording (60 + 60). Predictions: "felt gain" → neutral as the
original, both above stated; "wording" → neutral and stated below the original. Grid extended past F\* ≈ 8 so that a
step, if there is one, can show.

**R10 — are handoff fees ignored or not noticed?** (R3: fees paid on nearly every step.) J = 4, c ∈ {0, 2}:
*standard* vs *salient*, where each open step's line says what doing it would cost you ("handoff fee 2 points:
step A was done by Agent 33"). 8 seeds; plus a 4-item fee comprehension quiz (20 per item). If salience cuts
handoffs, phase 2's null was about attention, not valuation.

**R11 (optional, owner's choice) — GLM-5.2 with reasoning on.** Left out of phase 2 for cost. Smallest informative
version: team m = 2, F ∈ {3, 7}, 8 seeds, paired with R2 (does reasoning move GLM's weak step, as it moved Gemma's
to the rational point?). 16 populations, about 2,050 calls at about 0.006 credits each.

## Budget and order

| Part | Calls (approx.) | Credits (approx.) |
|---|---|---|
| R7 kernels K1–K4 (3 models × 4 × 1,500, plus K1 cells) | 21,000 | 5.5 (GLM 4.8) |
| R7 test populations (3 models × 64) | 24,600 | 6.5 (GLM 5.7) |
| R8 (2 × 5 F × 8 seeds; R8b has 16 agents) | 15,400 | 0.9 |
| R9 (3 × 4 F × 8 seeds + batteries) | 12,650 | 0.7 |
| R10 (2 × 2 × 8 + quiz) | 4,200 | 0.3 |
| **Core total** | **≈ 77,800 (≈ 27 h)** | **≈ 14** |
| R11, optional | 2,050 | ≈ 12 |

Ledger 98.8 of the 200 cap now. Queued before this would run: Chase E14 (about 11), tournament (12–15), hierarchy
(7–12), Couzin (up to 20); about 160 in total by then. Core phase 3 brings it to about 174, or about 186 with R11.
Phase 3 would queue after the studies already waiting, unless the owner reorders. Order inside: R7 kernels →
freeze → R7 populations → R8 → R9 → R10 (→ R11); every stage guarded at ledger + estimate < cap − 1.

Before anything is frozen: pre-registration with these hypotheses, the K2–K4 samplers and fitting code, and an
offline end-to-end run with a scripted agent (as for phase 2). This includes checking that K2 recovers a known
policy that the synthetic cells miss, and the rational-benchmark check for R8a.
