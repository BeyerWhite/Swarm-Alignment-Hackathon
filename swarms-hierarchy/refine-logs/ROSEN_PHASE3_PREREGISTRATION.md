# Pre-registration: Rosen study — phase 3

Written 2026-11-21, after `ROSEN_PHASE2_REPORT.md` and the offline diagnostic in `ROSEN_PHASE3_PROPOSAL.md`, and
before any API call of the stages below. The owner approved "Core plus R11" the same day. This file and the code it
names are hash-stamped in `results/rosen_p3_prereg_freeze.json`; changes go in `ROSEN_LOG.md` as amendments
(R-A4, ...). Every phase 3 run refuses to start without that stamp, and stamps its hash in each record.

Common to all stages, as in phase 2: temperature 1, reasoning off unless stated, 60 output tokens (2,000 with
reasoning), calls paced at 48 per minute through `chase_paced.py`, the shared credit ledger, every population kept.
Tests are at α = 0.05 with Holm correction within the family named.

Changes from the proposal (made while building, before any call): K1 is the phase 2 v2 kernel refitted on the
existing kernel rows (no new cells; v2 already covers m = 3 from R1). R9's original wording reuses the R6
populations at F ∈ {5, 7, 9} (same seeds, same code) and adds F = 11. R10's standard arm is R3 (J = 4,
c ∈ {0, 2}, same seeds), so only the salient arm is run. R8's controls are R2 (N = 8) and R5 (N = 16).

## R7 — on-path kernels and a prospective forecast test

Code: `code/rosen_p3.py` (probes, fitting, forecasts, write-once freeze), `code/rosen_replay.py` (decision features).
Background: agents keep no memory between calls, so a population is a chain of single decisions at the states it
reached. The offline diagnostic showed the v2 simulator, refitted on real phase 1 decisions, covering 36 / 32 / 38
of 47 R2x means (Gemma / Qwen / GLM) against the frozen v2's 16 / 26 / 15.

Kernels (each fitted with `fit_onpath` into the same simulator, `rosen_forecast2.make_policy2`; components
without data keep K1's values):
- **K1**: the phase 2 v2 kernel (synthetic cells).
- **K2**: single on-path decisions. Simulate a population of a target condition with the current kernel; one
  decision at a uniform round and turn position is a real call. 500 per iteration.
- **K3**: two-decision chains. As K2, plus the same agent's turn one round later, at the state its own real
  first decision led to. 250 pairs per iteration.
- **K4**: one-round rollouts. All 8 turns of a uniform round are real calls. 63 rounds per iteration.
- K2–K4: 3 iterations each (iteration 0 simulates with K1, iteration i with that kernel fitted on its iterations
  < i), about 1,500 real calls per kernel and model. Probe seeds are drawn from 42000 + [0, 10⁶).

Target conditions, never run as populations: team m = 2, F ∈ {2, 4, 6, 8, 10}; team m = 3, F ∈ {3, 7, 11}.
Models: Gemma-4-31B, Qwen3.8-27B, GLM-5.2. Test seeds 41201–41208. Forecasts, with 90% intervals from 200
bootstrap draws over probe units (K1: over kernel rows), are frozen in `results/rosen_r7_predictions.json`
(write-once, sha256) before any R7 population runs. Scored metrics: dol, build_rate, benches, points, coverage
(40 per model).
- **F2a (primary).** K2's intervals contain more observed means than K1's: exact one-sided McNemar test on the
  discordant pairs pooled over the three models.
- **F2b.** K2 covers at least 75% of the scored means, per model (reported as met or not).
- **F2c.** K3 vs K2 and K4 vs K2: exact two-sided McNemar tests, pooled, Holm over the two.
- Descriptive: median absolute error per metric and kernel; calls per kernel; the ceiling (the same simulator
  fitted on real decisions of 4 test seeds, forecasting the other 4, both ways).

## R8 — team size or bigger numbers? (Gemma-4-31B)

Team m = 2, F ∈ {1, 3, 5, 7, 9}, seeds 41001–41008.
- **R8a**: N = 8 with arrivals 8 / 4 / 4 and queue cap 16 (variant `arr2`). The rational benchmark is identical to
  the standard game (checked: same build rates and points at every F). Prediction: F50 above N = 8's (R2), with the
  bootstrap 95% CI of the shift above 0.
- **R8b**: N = 16 with arrivals stated per agent only ("half a task of type A and a quarter of a task each of types
  B and C per agent", variant `percap`). Prediction: F50 below R5's N = 16, with the CI of the shift below 0.
- F50 as in R2b (agent-level logistic in F, populations resampled within F); two separate predictions, no Holm.

## R9 — felt gain or wording? (Gemma-4-31B)

The codebook notebook (R-A3), team m = 1, seeds 41001–41008, three wordings for agents without a notebook:
**original** ("you can only guess its code": R6 at F ∈ {5, 7, 9}, new runs at F = 11), **neutral** (sentence
removed) and **stated** ("about half of your answers will be right"), each at F ∈ {5, 7, 9, 11}. The accuracy
battery (60 with, 60 without the table) is repeated for neutral and stated.
- **H9a** (two-sided): build rate differs between neutral and original.
- **H9b** (one-sided): build rate is lower with stated than with original.
- Both tests use the mean difference over F, with labels permuted within F; Holm over the two. Reading:
  "felt gain" predicts H9a null and H9b supported, "wording" predicts neutral below original.
- Descriptive: F50 per wording, points, and accuracy with and without a notebook.

## R10 — are handoff fees noticed? (Gemma-4-31B)

Becker–Murphy chains, J = 4, c ∈ {0, 2}, seeds 41001–41008, **salient**. Each open step's line says "handoff fee
2 points if you do it", or "no handoff fee if you do it" when the agent did the previous step. The standard arm is
R3.
- **H10a**: handoff share at c = 2 lower with salient (permutation test).
- **H10b**: DOL at c = 2 higher with salient.
- Holm over the two. Control (descriptive): no difference at c = 0.
- Fee comprehension quiz, 4 items × 20 per item: the points after the fee for a handed-off step, for one's own
  next step, and for a handed-off step with a ready workbench, plus the fee itself.

## R11 — GLM-5.2 with reasoning on

Reasoning effort "low", team m = 2, F ∈ {3, 7}, seeds 41001–41008, paired with R2's GLM populations.
- **H11a**: build rate higher than in R2 (permutation test).
- **H11b**: team points higher (paired Wilcoxon signed-rank).
- Holm over the two. Descriptive: DOL per F, invalid rate.

## Order, budget and stopping

Queue `code/rosen_p3_queue.sh 200`, started by `code/rosen_p3_wait.sh`. The wait script waits for the queues
already on the account (response-threshold, Chase E14, tournament queue 1, hierarchy G0), then until no other
study's queue script has run for two checks two minutes apart. Order: K2 → K3 → K4 → freeze → R7 populations → R8
→ R9 → R10 → R11 → `rosen_eval3.py`.

Estimate: about 67,000 calls (about 24 hours at 48 per minute) and 24 credits. GLM-5.2 accounts for about 21 of
them: R7 about 9, R11 about 12. Before each stage, ledger + the stage's estimate must stay at least 1 credit below
the cap of 200 (the owner's), and `llm.py` refuses calls beyond it. A stage stopped by the cap is reported as
such.

Offline end-to-end test (scripted agent `scratch/fake_p3.py`, `scratch/p3_offline.sh`, no API calls): every stage
ran and the evaluation read every file. The tests recovered the scripted agent's built-in effects (R9 wording
p = 0.003, R10 salience p = 0.003, R11 reasoning p = 0.017). For that agent K1 was already good, so it is not
evidence about K2 vs K1 for real models. Defaults of the existing code are unchanged: 162 scripted populations,
the codebook notebook, Becker–Murphy and Yang–Borland all match the frozen phase 2 code exactly.
