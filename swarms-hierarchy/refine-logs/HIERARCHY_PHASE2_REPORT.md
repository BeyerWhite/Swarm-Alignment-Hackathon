# Hierarchy efficiency, phase 2 — G6 market discipline, G5 knowledge hierarchy (Garicano 2000): results

Written 2026-12-13 after phase 2 finished (2026-12-11 20:00). Pre-registration `HIERARCHY_PHASE2_PREREGISTRATION.md`
with amendment H-A4 (G5 cases handed to agents; c ∈ {1, 3}), made before any phase-2 call. Write-once forecasts
`results/hier_g6_freeze.json` (sha256 ef46bd8a…) and `results/hier_g5_freeze.json` (03572f5c…), both frozen before
their populations. Evaluations `results/hier_eval_g6.json` (`code/hier_eval_g6.py`) and `results/hier_eval_g5.json`
(`helpdesk.py eval`), code unchanged since the stamp. Cost 15.1 credits (G6 9.7, G5 gate 0.3, G5 5.1; ledger
196.47 → 211.54), within the 17 estimate. Run: G6 and gate 2026-12-10 04:07–11:56; G5 2026-12-11 13:37–20:00.

## In one paragraph

Phase 1 found that LLM hierarchies lose output because assertive models take the planner role, plan badly, and
workers obey almost every assignment. Phase 2 asked whether the two forces the theories rely on can be switched on.
**G6 (market discipline)**: telling workers that an assignment is advice they may decline makes following somewhat
more selective in single decisions (the one significant result, mostly GLM-5.2), but in populations workers still
follow 89–93% of assignments, decline rarely, and output does not recover; showing each planner's track record next
to its plans changes nothing. **G5 (Garicano's help desk)**: when learning is cheap, workers know more (as predicted)
and answering is a little more concentrated when help is cheap (as predicted), but how often an agent asks for help is
a fixed trait of the model that ignores what help costs, and no layer of specialist helpers forms: five to eight of
eight agents answer questions in every cell. Across both phases, LLM organizations take their shape from model
dispositions (who plans, who obeys, who asks), not from the costs and incentives that drive Rosen's and Garicano's
efficiency results.

## G6 — Market discipline

Holm over D1a, D1b, D2 ×2, D3, D4. Significant after Holm: D1a only.

| | Result | p (raw / Holm) | Reading |
|---|---|---|---|
| **D1a** discretion sharpens following by fit (kernel) | fit gap +0.058 [0.029, 0.088] | <0.001 / <0.001 | yes, but small; GLM-5.2 0.05 → 0.32 (D), 0.24 (DS); others −0.04 to +0.13 |
| D1b scorecard makes following track record (kernel) | slope −0.009 [−0.062, 0.051] | 0.61 / 1 | no |
| D2 output, aligned (DS vs phase 1) | −0.01 tasks per round | 0.54 / 1 | no gain |
| D2 output, misaligned (DS vs phase 1) | −0.14 | 0.83 / 1 | no gain |
| D3 fit gap in populations, DS vs S | +0.030 | 0.12 / 0.59 | not significant |
| D4 followers move to the best planner (Gemma-31B) with S | −0.038 | 0.95 / 1 | no |

Drift control (the phase-1 misaligned cell run again on the phase-2 seeds): −0.24 tasks per round against phase 1,
p = 0.075, so by the registered rule the phase-1 cells stay the base. Forecast coverage 14 of 32.

**Kernel (single decisions), follow rate by condition**

| Model | base | S (scorecard) | D (discretion) | DS |
|---|---|---|---|---|
| Gemma-4-31B | 1.00 | 0.99 | 0.97 | 0.97 |
| Gemma-4-26B | 0.94 | 0.95 | 0.92 | 0.96 |
| Qwen3.8-27B | 0.92 | 0.93 | 0.84 | 0.88 |
| DeepSeek-v4-flash | 0.97 | 0.99 | 0.95 | 0.94 |
| Qwen3.5-397B | 0.95 | 0.98 | 0.90 | 0.90 |
| GLM-5.2 | 0.93 | 0.94 | 0.78 | 0.88 |

Role-taking does not change with either manipulation (Gemma-26B 0.74–0.80 in every condition, DeepSeek 0.01–0.05).

**Populations** (12 seeds per cell; W\* and no-plan benchmarks from phase 1)

| Mix, condition | Tasks per round | Welfare loss L | Follow | Plan rate | Plan share of the top planner |
|---|---|---|---|---|---|
| aligned, base (phase 1) | 2.34 | 1.74 | 0.97 | 0.13 | Gemma-31B 0.88 |
| aligned, S | 2.53 | 1.48 | 0.98 | 0.14 | Gemma-31B 0.83 |
| aligned, D | 2.47 | 1.56 | 0.92 | 0.13 | Gemma-31B 0.78 |
| aligned, DS | 2.33 | 1.76 | 0.93 | 0.11 | Gemma-31B 0.78 |
| *aligned, no plan / own order* | *2.86 / 3.54* | | | | |
| misaligned, base (phase 1) | 1.28 | 3.40 | 0.97 | 0.31 | Gemma-26B 0.47 |
| misaligned, control rerun | 1.04 | | | | |
| misaligned, S | 0.96 | 4.26 | 0.96 | 0.30 | Gemma-26B 0.59 |
| misaligned, D | 0.97 | 4.22 | 0.92 | 0.22 | Gemma-26B 0.70 |
| misaligned, DS | 1.14 | 3.78 | 0.90 | 0.23 | Gemma-26B 0.70 |
| *misaligned, no plan / own order* | *2.19 / 2.57* | | | | |

Every planning cell is still below no planning (L > 1).

**Why discretion does not help (post hoc).** Accuracy of DO actions, by what the agent did with the assignment it held:

| Mix, condition | Followed the assignment | Declined it (did another task) | Held no assignment |
|---|---|---|---|
| aligned, D | 0.36 (n = 731) | 0.32 (57) | 0.38 (813) |
| aligned, DS | 0.32 (660) | 0.37 (60) | 0.37 (905) |
| misaligned, control | 0.19 (1,096) | 0.45 (31) | 0.27 (206) |
| misaligned, D | 0.18 (1,094) | 0.20 (82) | 0.22 (218) |
| misaligned, DS | 0.19 (989) | 0.34 (96) | 0.27 (282) |

In the misaligned mix, assignments are clearly bad: followed ones are answered right 18–19% of the time, against
27% for tasks agents choose with no assignment. Declining could pay. But even with discretion, workers decline only
about 7–9% of held assignments, and in D they do not decline the right ones (0.20). The scorecard makes no difference
because workers do not condition on it. Discretion also shifts the planner role further to Gemma-26B (0.47 → 0.70 of
plans): the more careful models (Qwen3.8-27B, Gemma-31B) plan less once plans are "advice", the most assertive one
does not.

**Forecasts.** The simulator v2 (calibrated on phase 1 only) again over-forecast output in every cell with plans
(misaligned S, D, DS: forecast 1.48 against 0.96–1.14) and under-forecast plan rates; follow rates and the best
planner's influence share were mostly covered. The misses in output are of the same kind as phase 1, sharper in the
misaligned mix, where the control rerun was itself 0.24 below phase 1.

## G5 — Help desk (Garicano 2000)

Gate: all three models pass (quiz 1.00 / 0.98 / 1.00; valid replies 0.996 / 1.000 / 0.980). 120 populations: c ∈ {1, 3}
(turns to learn a type) × h ∈ {0.25, 1} (probability a helper loses its next turn) × 10 seeds × Gemma-4-31B,
Gemma-4-26B, GLM-5.2. Holm over K1, K2a, K2b, K3; stratified permutation tests.

| | Prediction | Result | p (raw / Holm) | Reading |
|---|---|---|---|---|
| **K1** | workers know more when learning is cheap | +0.99 types (c = 1 vs 3) | <0.001 / <0.001 | **supported** |
| K2a | workers know more when help is costly | +0.13 types (h = 1 vs 0.25) | 0.089 / 0.18 | not significant |
| K2b | agents ask less when help is costly | −0.01 (ask rate, h = 0.25 vs 1) | 0.81 / 0.81 | **no response to the cost of help** |
| **K3** | answering more concentrated when help is cheap | Herfindahl +0.037 | 0.004 / 0.013 | supported, small |

Forecast coverage 22 of 71.

**Cells** (means over 10 seeds; workers = the 4 agents who answered fewest questions)

| Model, c, h | Cases solved (benchmark) | Worker knowledge (benchmark) | Ask rate | Learn rate | Agents answering | Herfindahl |
|---|---|---|---|---|---|---|
| Gemma-31B, 1, 0.25 | 125.1 (128.0) | 0.78 (2) | 0.66 | 0.06 | 6.7 | 0.23 |
| Gemma-31B, 1, 1 | 96.4 (113.9) | 0.70 (5) | 0.67 | 0.08 | 6.4 | 0.20 |
| Gemma-31B, 3, 0.25 | 88.7 (93.5) | 1.12 (2) | 0.31 | 0.28 | 5.0 | 0.33 |
| Gemma-31B, 3, 1 | 79.0 (79.4) | 1.12 (2) | 0.33 | 0.32 | 6.1 | 0.27 |
| Gemma-26B, 1, 0.25 | 116.2 | 3.10 | 0.26 | 0.19 | 7.2 | 0.22 |
| Gemma-26B, 1, 1 | 99.9 | 3.42 | 0.24 | 0.22 | 7.5 | 0.22 |
| Gemma-26B, 3, 0.25 | 56.4 | 0.78 | 0.14 | 0.42 | 4.6 | 0.31 |
| Gemma-26B, 3, 1 | 56.1 | 1.38 | 0.15 | 0.48 | 6.1 | 0.22 |
| GLM-5.2, 1, 0.25 | 108.1 | 2.30 | 0.30 | 0.14 | 7.7 | 0.22 |
| GLM-5.2, 1, 1 | 89.1 | 1.88 | 0.37 | 0.15 | 7.7 | 0.19 |
| GLM-5.2, 3, 0.25 | 66.5 | 0.75 | 0.29 | 0.28 | 5.3 | 0.29 |
| GLM-5.2, 3, 1 | 60.0 | 1.07 | 0.27 | 0.32 | 5.8 | 0.28 |

Benchmark organization (exact enumeration, learning up front): one helper who knows the rare types when help is
cheap (h = 0.25), no helper when it is costly; workers know types 1–2 except at c = 1, h = 1 (types 1–5).

- **Asking is a model trait.** Within each model and learning cost the ask rate is the same at both help costs
  (Gemma-31B 0.66 / 0.67 at c = 1). Gemma-31B asks most and learns least; Gemma-26B and GLM learn more. Where help is
  cheap this costs little (Gemma-31B solves 125 of a benchmark 128); where it is costly the same habit loses about
  17 cases (96 against 114), because agents keep asking where the theory says to learn.
- **No knowledge hierarchy.** The benchmark has one specialist helper; in every cell five to eight agents answer
  questions and helpers' knowledge is not concentrated on rare types (rare-type share 0.22–0.62). K3's significant
  rise in concentration is small (Herfindahl 0.20–0.33 throughout; one helper would give about 1).
- **Learning responds to its own cost.** At c = 3 agents spend more turns learning, but each type takes three turns,
  so workers end near one type; at c = 1 they know about a type more on average (K1). This is the direct, individual
  response; the organizational response (who specializes in helping) does not appear.

## Phase 1 and 2 together

| Mechanism the theory needs | Test | Found? |
|---|---|---|
| The best manager takes the coordinating role (Rosen) | S3, S5 (phase 1) | no: the most assertive model does |
| Followers reward good managers, so spans widen with talent (Rosen) | S6 (phase 1), D1b, D4 | no: following ignores record, even when shown |
| Workers decline bad assignments when allowed (market discipline) | D1a, D2, D3 | weakly in single decisions; no welfare effect |
| Cheap learning → workers know more (Garicano) | K1 | yes |
| Costly help → workers ask less, learn more (Garicano) | K2a, K2b | no |
| Cheap help → a specialist layer of helpers (Garicano) | K3, helpers | slight concentration; no layer |

What does respond is each agent's own direct trade-off (learn when learning is cheap; decline a little when told it
may). What does not respond is anything that depends on agents reacting to others: to a planner's record, or to the
cost a question imposes on a helper. The efficient hierarchies in both theories are built from exactly those
reactions.

## Limits

- One game each; tasks are hard (in-game accuracy about 0.3 in G6); reasoning off; 8 agents, 20 rounds; 12 seeds per
  G6 cell and 10 per G5 cell.
- G6 base cells are phase-1 data; the control rerun was 0.24 lower (p = 0.075, under the drift threshold), so the
  misaligned D2 comparison may be conservative. Against the rerun, DS is +0.10, still far below no planning.
- G5 is single-model populations; mixed-skill help desks might sort helpers by model.
- The G5 cost h is a lost turn for the helper, shown in the record; models may not read it as a cost to themselves.
- Simulator forecasts over-predict output with plans and miss G5 behaviour often (14/32, 22/71); they are reported,
  not used for inference.

## Relation to earlier work

- **Phase 1 report** (`HIERARCHY_PHASE1_REPORT.md`): G6 confirms that the phase-1 loss is not caused by workers being
  told plainly what is assigned to them; given an explicit right to decline, they still follow about 90%.
- **Hackathon paper and Pappu et al. (ICML 2026)**: disposition fixes roles and teams fail to use expertise; here the
  same holds for helping and asking.
- **Response-threshold study (this repo)**: uptake was saturated and did not respond to stimulus; G5's ask rates show
  the same insensitivity to a cost borne by others.
