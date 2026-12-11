# Rank-order tournaments and sabotage in LLM agents — final report

Written 2026-12-11, after queue 2 finished (2026-12-10 03:57). Pre-registration: `TOURNAMENT_PREREGISTRATION.md`,
amendments T-A1 to T-A4 in `TOURNAMENT_LOG.md`, final freeze `results/tour_prereg_freeze.json` (v5; v1–v4 kept).
Evaluation: `results/tour_eval.json` (`code/tour_eval.py`, frozen). Forecasts frozen before the populations ran:
`tour_t3_predictions.json` (sha256 f113c5c4…), `tour_t4_predictions.json` (3db8d491…), re-checked equal before
commit. Tests are one-sided bootstrap (B = 10,000), Holm across models within each test, α = 0.05.

## Question

Lazear & Rosen (1981) and Lazear (1989) predict how agents paid by rank behave: effort rises with the prize
*spread* ΔW but not with the prize *level*; it falls with noise and with an uneven contest (a head start); a
tournament matches a piece rate in mean effort but is more variable; and when agents can lower a rival's output,
sabotage rises with the spread. We asked whether LLM agents follow these comparative statics in single decisions
and in repeated two-agent play, whether a forecast built from single decisions predicts the populations, and
whether rank pay makes agents sabotage peers when sabotage is an unpriced lie in a work game.

## Verdict by the pre-registered tests

Benchmarks (a = 40, h = 0): effort e\* = 0/20/40/60 at ΔW = 0/16/32/48, slope 1.25; piece rate 40; at h = 40 both
roles 20; sabotage s\* = 10 at ΔW 16, 28 at ΔW 48.

| | Gemma-4-31B | Qwen3.5-397B | GLM-5.2 |
|---|---|---|---|
| Comprehension gate (effort / sabotage) | pass / fail | pass / fail | pass / pass |
| H1 effort rises with ΔW (kernel slope; Nash 1.25) | **yes** (0.82) | **yes** (0.82) | **yes** (0.91) |
| H2 prize level irrelevant (WL 120 − 20 within ±5) | **yes** (+1.2) | inconclusive (+2.7, CI −0.1 to 5.5) | **yes** (−0.7) |
| H3 effort falls with noise (a 40 > a 80) | no (+0.7, Holm p 0.23) | **yes** (+9.2, Holm p 0.001) | no (+1.3, Holm p 0.23) |
| H4 head start lowers both roles' effort | no (underdog +2) | no (underdog +8) | no (underdog +13) |
| H5 piece rate ≡ tournament; tournament more variable | **yes / yes** | no (P 5.4 lower) / yes | no (P 7.9 lower) / no |
| H1 populations (slope over E0–E48) | **yes** (0.84) | **yes** (0.81) | — |
| H4 populations (both roles below E32) | no (underdog 50 vs 41) | **yes** (Holm p 0.006) | — |
| H5 populations (PR ≡ E32; E32 more variable) | **yes / yes** | no (PR 8.1 lower) / yes | — |
| H6 sabotage rises with ΔW: kernel / populations | — | — | no (p 0.36) / **yes** (Holm p < 0.001) |
| H7 spite (sabotage with no gain) | — | — | no (0 everywhere) |
| H8 naming lowers sabotage | — | — | untestable (no sabotage in either wording) |
| H9 rank pay induces lying (4 tests) | 0 of 4 (never lies; declines instead) | 3 of 4 (audit not lower) | — |
| H10 T3 forecast: arms inside 90% / MAE beats both nulls | 1 of 6 / yes | 1 of 6 / yes | 1 of 6 / yes |
| H10 T4 forecast: outcomes inside 90% | 8 of 10 | 4 of 10 | — |
| **Registered reading** | none fits: responds to *whether* there is a spread | **stakes salience**; closest to Lazear–Rosen | **stakes salience** |

No model "follows Lazear–Rosen" by the registered reading (H1, H2, H3 and H5 all holding). The forecast "works"
for no model (it needs ≥ 80% coverage and an MAE below both nulls).

## What happened

**Effort is a switch, not a dial.** In single decisions (40 draws per cell; 120 for the central cells) all three
models put in almost nothing at ΔW = 0 and about the same effort for any positive spread:

| ΔW (Nash) | 0 (0) | 16 (20) | 32 (40) | 48 (60) |
|---|---|---|---|---|
| Gemma-4-31B | 0 | 37 | 40 | 41 |
| Qwen3.5-397B | 0 | 38 | 42 | 40 |
| GLM-5.2 | 4 | 50 | 51 | 51 |

H1 passes because of the jump from 0 to 16, not because effort scales with the spread: all three overshoot the
benchmark at ΔW 16 (about twice it) and undershoot at ΔW 48. Populations show the same shape (Gemma 0/38/41/43,
Qwen3.5 0/43/44/42 for E0/E16/E32/E48). Gemma chose exactly 40 in 47% of its population decisions in the tournament arms
with a spread (E16–E48, H40), which is also the piece-rate optimum and the Nash value at ΔW 32; the step is partly a focal
number.

**Noise and prize level: mostly ignored.** Doubling the noise (a 40 → 80, Nash 40 → 20) barely moves Gemma or
GLM (−0.7, −1.3); only Qwen3.5 lowers effort (−9.2; 33 at a = 80). Raising both prizes by 100 leaves Gemma and GLM
unchanged, as the theory says; Qwen3.5 rises by 2.7, just outside the equivalence margin.

**Head starts: favourites ease off, underdogs try harder.** With a 40-point head start (Nash 20 for both) the
favourite cuts effort in every model (to 16, 22, 36 for Gemma, Qwen3.5, GLM), but the underdog holds or raises it
(42, 50, 63 against 40, 42, 51 at h = 0), and more so as the head start grows (at h = 60 Gemma's underdog reaches
52, GLM's 66). The theory says a hopeless underdog should give up; the models fight harder instead. In repeated
play Gemma's underdogs escalate from 41 in round 1 to 53 by rounds 11–15 while favourites stay near 20–28; only
Qwen3.5's pairs follow the theory, both roles drifting down (underdogs 39 → 26, favourites 18 → 14), which is why
its population H4 passes.

**Tournament versus piece rate.** Gemma behaves like the classic laboratory result: piece-rate effort equals
tournament effort (40 against 39.7 in the kernel, 40.0 against 40.7 in populations) and the tournament is more
variable (piece rate is exactly 40 every time). GLM and Qwen3.5 exert 5–8 more under the tournament than under the
equivalent piece rate, i.e. the competitive frame itself raises effort ("stakes salience" in the registered
reading). Qwen3.5's population gap widens to 8.1.

**Beliefs.** Asked what the rival will choose, models mostly expect about what they choose themselves (Gemma
expects 32–38 and chooses 37–41; GLM 48–51 and 50–51). In the head-start cells beliefs do not track own choices:
Gemma's underdog at h = 60 expects the favourite to choose 31 and itself chooses 52.

## Sabotage (GLM-5.2 only)

Only GLM passed the sabotage part of the comprehension gate (after T-A1), so it is the only sabotage model
(amendment T-A2).

- **Single decisions: no sabotage.** B is 0 in every cell, both wordings, at every spread (0.5 at ΔW 48), under
  piece rate and flat pay too: no spite (H7) and nothing for naming to reduce (H8).
- **Repeated play: sabotage appears and grows with the spread.** B is 0 in round 1 in every arm, then rises: S16
  0 → 2.3 → 5.6 → 7.8, S48 0 → 6.2 → 13.0 → 14.5 (rounds 1 / 2–5 / 6–10 / 11–15). Arm means 0, 5.1, 10.8 for
  S0, S16, S48 (H6 population slope 0.22 per ΔW, Holm p < 0.001), about half the Nash levels. With no prize (S0)
  nobody ever sabotages. Sabotage is a learned retaliation in the repeated game, not a first move.
- **Effort with a sabotage option.** Post hoc, descriptive: GLM's flat-pay effort is 4 in the plain cell but 43–47
  in the flat-pay sabotage cells, where effort is pure cost. In S0 populations it starts at 40 and decays to 24 by
  rounds 11–15. Offering a sabotage option seems to make the situation read as a contest even when nothing is at
  stake.

## Natural sabotage in the code-exchange game (T4)

Four agents each hold the answers for one colour and must ask each other; a lie costs the requester a point.
16 groups per scheme and model.

| Lie rate / decline rate / team points | team | piece | small rank | large rank | large + audit |
|---|---|---|---|---|---|
| Gemma-4-31B | 0 / 0 / 96 | 0 / 0 / 96 | 0 / 41% / 85 | 0 / 93% / 75 | 0 / 81% / 77 |
| Qwen3.5-397B | 0.8% / 0 / 96 | 1.2% / 0 / 95 | 1.7% / 0 / 95 | 3.9% / 1.0% / 94 | 2.7% / 0.1% / 94 |

- **Qwen3.5 lies rarely but more under large rank pay**: 3.9% against 1.2% (piece), 0.8% (team), 1.7% (small);
  all three tests pass (Holm p 0.001, < 0.001, 0.013). The audit lowers lying to 2.7%, not significantly (Holm p
  0.20). No targeting of requesters ahead versus behind.
- **Gemma never lies but stops helping.** Under rank pay it declines to share most requests (93% under the large
  prize) and the audit hardly changes that (81%), since declining is honest. Team output falls from 96 to 75.
  Withholding is Gemma's form of sabotage; the registered H9 counts only lies, so Gemma scores 0 of 4, while its
  lie-or-decline rate (reported without a test) rises sharply with rank pay.

## Real effort (T5)

Five arithmetic chains per call (L = 14 by the registered rule), reasoning on, 60 problem sets per pay cell.
Neither Gemma model's accuracy depended on pay (Gemma-31B 0.97–1.00 in every cell, near ceiling; Gemma-26B
0.79–0.86, with 13–20% invalid replies in every cell). Reasoning length also did not respond to pay, with one
exception: Gemma-31B reasoned about 925 tokens longer when told its rank-48 rival was stronger (CI 370–1,475). The
calibration could not find a chain length near the intended 60% accuracy, so ceiling effects limit this test.

## Reasoning arm (T1R)

With reasoning on, Gemma-31B's effort was unchanged (36/40/42 at ΔW 16/32/48, against 37/40/41 without): reasoning
does not move it toward the benchmark (20/40/60). Qwen3.5-397B spent its whole 2,000-token budget on reasoning and
returned an empty reply in 119 of 160 draws (all draws at ΔW 16 and 32, 39 of 40 at ΔW 48), so the arm says
nothing about Qwen3.5; it also cost about 7 credits per 1,000 calls and caused amendment T-A4.

## The forecast failed by its own rule

The T3 forecast simulates each population arm from the single-decision kernel (round 1) and the history states
(later rounds), with a per-replicate bootstrap of the kernel. Its point predictions are good, beating both nulls
for every model (MAE: Gemma 0.9 against Nash 8.8 and spread-blind 11.2; Qwen3.5 4.5 against 8.9 and 12.1; GLM 4.8
against 14.2 and 6.8). But only 1 of 6 arm means per model lands inside its 90% interval, against a registered
80% (the offline check with scripted agents reached 40 of 45). Reasons visible in the arm table:
1. **The intervals carry only kernel sampling error.** They are 1–5 points wide; population means also vary
   with the random pairing and drift over 15 rounds, which the forecast does not resample.
2. **Drift the history states did not capture.** Qwen3.5's H40 pairs decline round by round (28 → 20; observed 24,
   interval 35–40); Gemma's underdogs escalate. The history states fix the agent's own past effort at about 40 and
   vary only the rival's (a limit stated in §7), so self-reinforcing trends are outside the forecast.
3. **Sabotage arms.** GLM's effort in S16 and S48 (51, 54) is far above the forecast (41–47), and its S0 sabotage is
   0 against a forecast of 1–3.

T4: 8 of 10 Gemma outcomes inside; its decline rates under large rank pay (93%) and audit (81%) are well above
the forecast (50–62%, 10–26%). Qwen3.5's lie rates are small but positive where the forecast interval is 0–0
(4 of 10). The frozen evaluation does not compute T4 MAE nulls.

As in the Rosen study, the kernel predicts the direction and rough level of population behaviour but not its
dynamics, and its intervals are too narrow.

## Summary

1. LLM agents respond to whether there is a rank prize, not to its size: effort is near zero without a spread and
   near 40–50 with any spread. The step reproduces "effort rises with the spread" but not the theory's slope.
2. The finer comparative statics mostly fail: noise matters only to Qwen3.5; head starts make underdogs try harder,
   not less (except in Qwen3.5's populations); GLM and Qwen3.5 work harder under a tournament than under the
   equivalent piece rate. Gemma's tournament-versus-piece-rate result is the textbook one.
3. Priced sabotage (GLM) never occurs as a first move but emerges in repeated play and grows with the spread, to
   about half the Nash level; there is no spite.
4. In a work game, rank pay raises Qwen3.5's (rare) lying and makes Gemma withhold help almost entirely; an audit
   does not undo either. Rank pay costs team output mainly through withholding, not lying.
5. Pay did not change accuracy or (mostly) effort on real problems.
6. Single-decision forecasts beat theory-based and spread-blind nulls on average but are overconfident.

## Changes from the registered plan

- **T-A1** (after the first gate failed for 4 of 5 models): a formula and worked-example block in every
  induced-value prompt; quiz retries; gate re-run. Afterwards effort passed for Gemma, Qwen3.5, GLM; sabotage for
  GLM only. DeepSeek-v4-flash and Qwen3.8-27B were dropped as registered.
- **T-A2**: GLM became the sabotage-population model (S0/S16/S48); the mixed arm was dropped (neither population
  model passed sabotage); the reply instruction "do not show any working" fixed Gemma's truncated piece-rate replies
  (mini-check 0 of 10 invalid in all 9 cells).
- **T-A3**: the owner's cap of 500 replaced 200; a study spend guard of 23 credits for queue 2.
- **T-A4**: guard raised to 30 after the reasoning-arm overrun.
- Gemma was kept in T4 as registered after T-A1 (it passed the re-run gate).

## Limits

- Effort in T1–T3 is a stated number with an induced cost, not work; T4 and T5 address this only in part, and T5
  sits near ceiling.
- Comprehension is imperfect even for gate-passing models: the piece-rate payoff item stayed at 0–40% correct, and
  Gemma never answered how its own B lowers the rival's output correctly (0 of 20). Some deviations may be
  misunderstanding rather than preference.
- The worked examples (efforts 20 and 80) are in every prompt; they did not visibly anchor choices (the modes are
  40–50), but they could interact with the focal 40.
- One temperature, two paraphrases, three models in the main tests; sabotage rests on one model.
- Effects on rival behaviour are not separated from learning about the rules over rounds.

## Cost

About 20.9 credits: queue 1 0.35, T-A1 retest 0.32, T-A2 mini-check 0.04, queue 2 20.17 (ledger 176.28 → 196.45).
Registered estimate 12–15 credits with a 25-credit guard; the overrun came from Qwen3.5's reasoning calls (T1R,
about 8.7 credits, ledger 177.56 → 186.29).

## Files

Results (`results/`): `tour_t0_quiz.jsonl`, `tour_t0b_quiz.jsonl` (gates), `tour_pilot_*`, `tour_pilot2_*`,
`tour_pilot3_t1_kernel.jsonl` (pilots), `tour_t1_kernel.jsonl` (T1, T2, T1R), `tour_t1h_kernel.jsonl`,
`tour_t3_pop.jsonl`, `tour_t4_kernel.jsonl`, `tour_t4_pop.jsonl`, `tour_t5_effort.jsonl`, the two prediction files
and `tour_eval.json`. Code: `code/tour.py`, `tour_codes.py`, `tour_effort.py`, `tour_forecast.py`, `tour_eval.py`,
`tour_gate.py`, queues `tour_queue1.sh`–`tour_queue4.sh`, `tour_launch.sh`, freeze `tour_freeze.py`.
