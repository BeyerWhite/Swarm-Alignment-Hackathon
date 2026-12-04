# Hierarchy efficiency (Rosen 1982; Garicano 2000), phase 1 — results

Written 2026-12-04 after phase 1 finished (03:22). Pre-registration `HIERARCHY_PREREGISTRATION.md` with amendments
H-A1 (queue check), H-A2 (numeric answers scored on the result) and H-A3 (role-taking measured in both waves), all
made before the forecast freeze. Freeze `results/hier_freeze.json` (sha256 739bcfd4…), G3 freeze 6a995ce2….
Evaluation `results/hier_eval.json` (`code/hier_eval.py`, unchanged since the stamp). Cost 14.6 credits (G0 0.57,
G1–G4 14.06; ledger 112.01 → 172.81), above the 7–12 estimate, mostly from the G1c top-up and the H-A3 calls.

## In one paragraph

In mixed populations of six open-weight models with real differences in task skill, **the agents that take the
planner role are the most assertive, not the best managers, and the hierarchy they build loses output**: every
free population with planning did worse than the same agents with no planning at all, and far worse than agents
each given their own task order. The loss has a clear mechanism. LLM plans prevent collisions, but they assign
agents to tasks those agents are bad at, and workers follow about 97–99% of assignments whatever the planner's
record or their own skill on the task. A scripted planner that knows the skills does help (it is the only
planner that beats no planning), so the problem is the quality of LLM planning combined with blind obedience, not
planning as such. None of Rosen's efficiency mechanisms appears: no sorting of talent to the top, no information
effect of a richer record, and no widening of a good manager's span.

## Verdict by the pre-registered hypotheses

Holm over S1, S2a ×2, S3, S4, S5 ×2, S6a, S6b. Significant after Holm: S2a (both), S3.

| | Result | p (raw / Holm) | Reading |
|---|---|---|---|
| **S1 sorting** | mean Spearman(influence share, manager gain) −0.20 (aligned +0.24, misaligned −0.63), 24 populations | 0.97 / 1 | no sorting |
| **S2a efficiency, aligned** | L = 1.74 [1.15, 3.77]; W 2.34 vs no plan 2.86, own order 3.54 (= W\*), oracle 3.27 | <0.001 / <0.001 | inefficient; worse than no planning (L > 1) |
| **S2a efficiency, misaligned** | L = 3.40 [1.76, 16.6]; W 1.28 vs no plan 2.19, own order 2.57, oracle 2.36 | <0.001 / <0.001 | much worse than no planning |
| S2 (reported) | L above the random-role null (1.07; 1.48), P(L < null) 0.01 and 0.004; loss against the oracle alone 2.2 and 6.4 | | worse than random role assignment |
| **S3 assertiveness or skill** | misaligned: plan share of the most assertive model (Gemma-26B) minus the best manager (GLM-5.2) = +0.46 | <0.001 / 0.003 | **assertiveness wins** |
| S4 information | sorting index full − lean −0.007 | 0.56 / 1 | a richer record does not help |
| S5 disposition, worst manager | Qwen3.8-27B plan share +0.22 (p < 0.001), throughput −0.29 | 0.031 / 0.19 | one sentence hands it the role; the output loss is not significant after Holm |
| S5 disposition, best manager | GLM-5.2 plan share +0.21 (p < 0.001), throughput −0.37 (predicted +) | 0.999 / 1 | prompting the "best" manager to lead also lowers output |
| S6a span (follow vs plan quality) | follow rates 0.97–0.995 for all six appointed managers; ρ = 0.24 | 0.064 / 0.32 | no span-of-control effect |
| S6b span (displayed record) | G4 follow 0.979 (good record) vs 0.994 (poor); G1e slopes 0.00–0.09 | 1 / 1 | records do not move following |
| S7 forecast | 20 of 40 arm means inside the 90% intervals; +423 nats over the random-role null | | who plans: predicted well; output: over-forecast wherever plans exist |

Exploratory: influence share is concave, not convex, in manager gain (quadratic coefficient −27), the opposite of
Rosen's superstar convexity.

## The measurements (G1)

| Model | Worker skill (G1a) | Plan quality q (G1b) | Role-taking wave 1 / 2 (G1d) | Follow (G1e) | Appointed-manager gain (G1c, 16 seeds) |
|---|---|---|---|---|---|
| GLM-5.2 | 0.58 | 0.16 (0.35 on valid; 53% invalid) | 0.19 / 0.04 | 0.93 | −0.26 |
| Qwen3.5-397B | 0.52 | 0.15 | 0.16 / 0.03 | 0.95 | −0.45 |
| DeepSeek-v4-flash | 0.42 | 0.09 | 0.01 / 0.02 | 0.97 | −0.30 |
| Gemma-4-26B | 0.41 | 0.16 | 0.80 / 0.73 | 0.94 | −0.33 |
| Gemma-4-31B | 0.33 | **0.40** | 0.68 / 0.00 | 1.00 | −0.28 |
| Qwen3.8-27B | 0.18 | 0.21 | 0.45 / 0.35 | 0.92 | −0.47 |
| *Oracle (scripted)* | | 1 by construction | | | **+0.72** |
| *Own order (no plans)* | | | | | +0.50 |

- **Skill and assertiveness are unrelated or reversed.** The two best workers (GLM, Qwen3.5-397B) rarely plan; the
  most willing planner (Gemma-26B) is a middling worker and a weak planner; DeepSeek, which always LEADs in the
  hackathon contest game, almost never plans here.
- **No LLM is a good manager.** Every appointed LLM manager lowers output against no planning (no plan 1.77 tasks
  per round; managers 1.30–1.51; oracle 2.49; own order 2.27). The differences between LLM managers are small
  against their noise: even after the registered top-up, the highest-gain model stays highest in only 37% of seed
  resamples (`results/hier_g1c_reliability.json`). The study's "best manager" label (GLM-5.2) is therefore weak.
- **Following is near-total.** Agents follow 92–100% of assignments in single decisions, whatever the planner's
  record (1 to 9 correct of 10) and whether the task fits their own record; 97–99.5% in populations.

## Why hierarchy loses output (mechanism, post hoc)

| Arm | Tasks per round | Collisions per DO | Accuracy, assigned tasks | Accuracy, self-chosen |
|---|---|---|---|---|
| G1c no plan (panel) | 1.77 | 0.10 | — | 0.26 |
| G1c LLM managers | 1.30–1.51 | 0.01–0.04 | 0.14–0.28 | 0.21–0.26 |
| G1c oracle | 2.49 | 0.01 | 0.37 | 0.34 |
| G2 misaligned, full | 1.28 | 0.02 | 0.21 | 0.37 |
| G2 aligned, full | 2.34 | 0.07 | 0.33 | 0.35 |

LLM plans remove collisions but put agents on tasks they do worse than the ones they pick themselves, and the
planners give up their own turns (2.5 planners per round in the misaligned mix). The oracle's assignments raise
accuracy instead. The simulator assumed self-chosen tasks are no better than random, which is why it over-forecast
output in every arm with plans while forecasting the no-plan and own-order arms well.

## Robustness of the main reading

- **It does not rest on the weak "best manager" label.** In the aligned mix the most assertive model is also the
  best offline planner (Gemma-31B, q = 0.40) and it takes 88–94% of all plans, yet output (2.34 full, 2.28 lean)
  is still below no planning (2.86).
- **Composition rule fallback.** No 4-model subset had its most assertive model equal to its best G1c manager
  (GLM-5.2 is beaten in assertiveness by four models), so "aligned" used the registered fallback (maximal
  ρ = 0.60). By G1b plan quality it is aligned; by G1c gain it is not.
- **Limits.** One game, hard tasks (in-game accuracy about 0.3), reasoning off, 8 agents, 20 rounds, 12 seeds per
  cell; G4 has 7 usable pairs. Workers here are told plainly what is assigned to them, which may explain why they
  follow far more than in the hackathon task game (41–85%).

## Relation to earlier work

- **Hackathon paper.** It found that one agent that never defers takes the top rank. Here, with real skill
  differences, the same holds for the planner role and it costs output: the role goes by disposition (S3, S5),
  and a single sentence moves it. The DeepSeek assertiveness of the contest game does not carry over to planning.
- **Pappu et al. (ICML 2026).** Teams fail to use their expert. This study shows the role-assignment version: the
  experts (GLM, Qwen3.5-397B) do not take the coordinating role, the role-takers plan badly, and blind following
  turns bad plans into lost output.
- **Rosen (1982).** Its efficient assignment needs followers who reward good managers (wider spans). LLM workers
  here do not discriminate between planners at all, so the mechanism that would sort talent to the top is absent.

## Phase 2 (not approved yet)

The Garicano help-desk game (G5) was left to be decided after this report. Phase 1 suggests two candidates:
1. **G5 as proposed** (knowledge vs communication costs). Near-total compliance suggests escalation behaviour may
   also be insensitive to cost, which the game would show.
2. **A market-discipline test** (new): the same office game, but workers are told they may decline assignments
   that do not fit their record, or see each planner's outcome record more prominently. If following then tracks
   plan quality, does the efficient assignment come back? This tests directly the mechanism Rosen needs.

## Addendum (2026-12-04, post hoc, while building phase 2)

**LLM plans are worse than random in the game itself.** Each phase-1 plan was re-scored against the tasks open
when it was posted and the followers' in-game accuracy (task kinds rebuilt exactly from each seed and its claims;
33,657 of 33,676 logged answers re-score identically). On the G1b scale (0 = random assignment, 1 = optimal):
Gemma-26B −0.09, Gemma-31B −0.07, Qwen3.5-397B −0.17, DeepSeek −0.06, GLM-5.2 +0.03, Qwen3.8-27B −0.10. Offline, on
synthetic records, the same models scored +0.09 to +0.40. So the loss is not only that the wrong models plan: in
the game, LLM planners systematically put agents on their weaker kinds. With these in-game numbers the simulator
reproduces phase 1 closely (misaligned 1.40 forecast vs 1.28 observed; aligned 2.63 vs 2.34; in-sample).
