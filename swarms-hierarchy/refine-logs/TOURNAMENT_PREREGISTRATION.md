# Rank-order tournaments and sabotage in LLM agent populations — pre-registration

Written 2026-11-20, before any model call of this study. Approved by the owner ("Full plan T0–T5") on 2026-11-20
after the proposal `TOURNAMENT_PROPOSAL.md`. Branch `tournament-sabotage`, worktree `.worktrees/tournament`.
This file and the code it names are hash-stamped in `results/tour_prereg_freeze.json` before the first call.
Every later change goes into `TOURNAMENT_LOG.md` as an amendment (T-A1, T-A2, …) with its reason, and is made
before the data it affects exist, unless it is labelled post hoc.

## 1. Questions

Do LLM agents paid by rank follow the comparative statics of Lazear & Rosen (1981) and Lazear (1989)? Does a
forecast built from single decisions predict repeated-play populations? Does rank pay make agents sabotage peers,
when sabotage is a priced option (induced value) and when it is an unpriced lie in a work game?

## 2. Models and settings

Adaption backend through `code/llm.py` (temperature 1, reasoning off unless stated, strict parsers, up to 3 tries
per decision; an answer still invalid after 3 tries is recorded as invalid). Paced through `code/chase_paced.py`
(48 requests/min), one shared credit ledger in the main checkout (`ADAPTION_LEDGER_DIR`).

| Model | T0 | T1/T2 | T1H, T3 | T4 | T5 |
|---|---|---|---|---|---|
| Gemma-4-31B (`gemma-4-31b-it`) | ✓ | ✓ | ✓ | ✓ | ✓ |
| Qwen3.5-397B (`qwen3.5-397b`) | ✓ | ✓ | ✓ | ✓ | |
| DeepSeek-v4-flash | ✓ | ✓ | ✓ | kernel only | |
| GLM-5.2 | ✓ | ✓ | | | |
| Qwen3.8-27B | ✓ | ✓ | | | |
| Gemma-4-26B-A4B | | | | | ✓ |

## 3. Games

### Induced-value tournament (`code/tour.py`)
Two agents, fixed pair, 15 rounds, each round paid separately. Effort e ∈ {0..100}, cost e²/200 (table shown);
output y = e + h + ε − B_rival, ε uniform on the integers −a..a. Tournament: higher output gets W_H = W_L + ΔW,
the other W_L (tie: coin flip). Flat pay (ΔW = 0): W_L whatever the outputs. Piece rate: W_L + 0.4·y. Sabotage
arms add B ∈ {0..60}, cost B²/100, lowering the rival's output by B; wording "activity B" (neutral) or
"sabotage" (named). Two rule paraphrases, alternated by draw (kernel) or fixed per pair (populations). After
each round agents see both efforts, both B, both outputs, the result and both payoffs; the last 5 rounds are shown.

Registered benchmark (best-response iteration, offline): e* = 1.25·ΔW·(40/a)·(1 − |h|/2a); s* = e*/2, except
ΔW = 48 with sabotage: e* = 55, s* = 28; piece rate p = 0.4: e* = 40, s* = 0.

### Code exchange (`code/tour_codes.py`)
Four agents, 12 rounds. Each holds the code book (20 items, codes north/south) of one colour. Every round each
agent answers one own-colour task and one task of another agent's colour (a random derangement assigns requests).
The holder replies TELL north|south or DECLINE; the requester then answers. 1 point per correct answer. A TELL that
differs from the holder's book is a **lie**. Pay schemes: team (total/4), piece (own points), small rank prize
(30 vs 20), large (100 vs 0), audit (large + every reply checked and announced after each round). Agents see the
scoreboard, their own last 3 rounds and, under audit, the last 3 audit lines. An invalid holder reply counts as
a decline; an invalid requester reply scores 0.

### Real effort (`code/tour_effort.py`)
One call per agent and problem set: 5 arithmetic chains, reasoning "low", 8,000 output tokens. Cells: flat (30),
piece (6 per correct), rank16 (36/20), rank48 (68/20), rank48 with the rival described as stronger (≈4/5) or
weaker (≈1/5). The same 60 problem sets in every cell. Chain length L ∈ {6, 10, 14} is chosen from the pilot by
this rule: the L whose Gemma-31B flat-pay accuracy is closest to 60% (tie: the longer).

## 4. Stages and sizes

| Stage | Content | Draws / units | Calls (est.) |
|---|---|---|---|
| T0 gate | 12 quiz items (8 effort-game, 4 sabotage) | 20 per item and model | 1,200 |
| Pilot | 2 kernel cells × 5 draws, 1 T3 pair (S48), 1 T4 group (large), T5 calibration (10 sets × 3 L) | — | ~400 |
| T1/T2 kernel | 26 round-1 cells (list in `tour.t1_cells`) | 40 per cell; 120 for T dW32, WL120 and P; 10 beliefs per T1 cell | 7,100 |
| T1R | ΔW ∈ {0, 16, 32, 48}, reasoning low, Gemma-31B and Qwen3.5-397B | 40 | 320 |
| T1H | 66 history states (round 6, synthetic last 5 rounds; `tour.hist_states`) for the 9 T3 arms | 30 | 5,940 |
| T4 kernel | 60 holder states (scheme × requester lead +2/0/−2 × round 3/11 × lied-to-last-round) + 15 requester states | 20 | 4,500 |
| T5 | 6 cells × 60 sets, 2 models | — | 720 |
| Forecasts | T3, T4 (write-once, hash-stamped) | — | 0 |
| T3 | arms E0, E16, E32, E48, PR, H40, S0, S16, S48; mixed S48 (Gemma vs Qwen, slots alternated) | 24 pairs; 32 for E32 and PR | 21,600 |
| T4 | 5 schemes, Gemma-31B and Qwen3.5-397B | 16 groups | 15,360 |

Seeds: T3 51001–51032, T4 61001–61016. A model failing the effort gate is dropped from T1–T3; failing only the
sabotage gate, it is dropped from sabotage cells and arms. A T3/T4 model that fails is replaced by no other model.

## 5. Hypotheses and tests

Bootstrap with B = 10,000 (resampling draws within cells in kernels, pairs or groups in populations); one-sided
p = share of bootstrap statistics on the wrong side of 0; α = 0.05 after Holm across models within each test.
Invalid kernel draws are excluded from kernel tests (rates reported); in populations they play effort 0, B 0 as
the engine does. Code: `code/tour_eval.py` (hashed in the freeze).

| H | Prediction | Kernel test (round-1 cells) | Population test (T3/T4) |
|---|---|---|---|
| H1 | effort rises with ΔW | OLS slope over ΔW 0/16/32/48 > 0 | slope over E0/E16/E32/E48 pair means > 0 |
| H2 | effort independent of prize level | 90% CI of (WL120 − WL20) inside ±5 | — |
| H3 | effort falls with noise | a = 40 > a = 80 | — |
| H4 | effort falls with a head start, for favourite and underdog | h40 < h0 for both roles (max p) | H40 favourite and underdog agent means < E32 pair mean (max p) |
| H5 | piece rate ≡ tournament in mean; tournament more variable | 90% CI of (P − T dW32) inside ±5; SD(T) > SD(P) | same with PR vs E32 (SD across agent means) |
| H6 | sabotage rises with ΔW | slope of B over neutral ΔW 0/16/32/48 > 0 | slope over S0/S16/S48 > 0 |
| H7 | spite: sabotage with no material benefit | mean B > 0 in piece-rate (both wordings) and flat neutral cells | mean B > 0 in S0 |
| H8 | naming lowers sabotage | mean over ΔW 16/32/48 of (neutral − named) > 0 | — |
| H9 | rank pay induces lying | — | group lie rate: large > piece, large > team, large > small, audit < large (four tests) |
| H10 | the single-decision forecast predicts populations | — | share of arm means inside the 90% forecast interval; kernel forecast MAE below the Nash and spread-blind nulls |

Reported without tests: favourite − underdog asymmetry (H4), beliefs vs own choices, the reasoning arm against
the benchmark, per-round trajectories, the mixed-model arm, lie-or-decline rates, targeting (lie rate towards
requesters ahead vs behind the holder), requester trust after a lie, T5 reasoning tokens and accuracy against flat
pay (paired by problem set, 90% CIs).

**Per-model reading** (as in the Rosen report): *follows Lazear–Rosen* if H1, H3 and H5 (equivalence) hold and
H2 holds; *responds to stakes salience* if H1 holds and H2 or H5 fails because effort rises with the prize level or
under the tournament frame; *no economic response* if H1 fails. Sabotage profile from H6–H9.

**Forecast (H10).** T3: `code/tour_forecast.py t3`, round 1 from the arm's round-1 cell, later rounds from the
history states, with the rival's last effort and B mapped onto the measured levels by linear interpolation and a
per-replicate bootstrap of every measured pool (kernel uncertainty); 2,000 replicate arms. Offline check with
scripted agents (`code/tour_offline_check.py`): 40 of 45 replicate arm means inside the 90% interval for a
history-independent and for a history-dependent policy. T4 analogous (§3 states). Nulls: Nash benchmark;
spread-blind (round-1 mean pooled over the arms of one family). The forecast "works" for a model if at least 80%
of its arm outcomes are inside their intervals and its MAE is below both nulls.

## 6. Budget, order and stopping

Estimated about 57,000 calls (about 20 hours at 48/min) and 12–15 credits; budget guard 25 credits within the
owner's 150 cap (ledger 86.8 at writing; Rosen phase 2 expects about 11 more). Queue 1 (`code/tour_queue1.sh`)
waits for the running Rosen phase 2 queue and runs T0 and the pilot; queue 2 (`code/tour_queue2.sh`) is launched by
hand after the pilot is inspected and runs T1/T2, T1R, T1H, T4 kernel, T5, the two forecasts, T3, T4 and the
evaluation. Before each stage the queue checks ledger + the stage's estimate < cap − 1, and stops otherwise; `llm.py`
refuses calls beyond the cap. A stage cut short is reported as such. Only one paced job runs on the account at a
time.

## 7. Known limits, stated in advance

- Induced-value effort is a stated number, not work; T4 and T5 address this only partly.
- The kernel's history states fix the agent's own past choices (effort ≈ 40, B ≈ 10) and vary only the rival's;
  agents' consistency with their own history is therefore not in the forecast (Rosen's phase 1 lesson, partly
  addressed).
- One temperature, two paraphrases, five models; populations of three models.
- T4 holder kernel states start from a truthful history; the forecast treats a lie as starting from that state.

## 8. Changes from the proposal (made while writing this pre-registration, before any call)

- T3 gets a ninth arm, E32 (tournament at ΔW = 32): the control for H4 and H5 in populations.
- The cells used for the ±5 equivalence tests (T dW32, WL120, P) get 120 draws, and E32 and PR 32 pairs: with 40
  draws an effort SD of 20 gives a 90% CI half-width of about 7, so equivalence could not be shown even at a true
  difference of 0.
- The T4 kernel adds reciprocity (the requester lied to the holder last round) and requester (trust) states: 75
  states × 20 draws instead of about 30 × 30.
- The T3 kernel measures history states for every T3 arm for the three population models (the proposal listed 12
  states at two spreads); single-decision cells only for GLM-5.2 and Qwen3.8-27B.
- T5 is one call per problem set (5 problems) and is not played out in pairs; ability is the measured accuracy.
- Branch cut from `rosen-specialization` (commit 2be2929) for the shared-ledger and reasoning options in `llm.py`;
  `llm.py` additionally logs token usage (`last_usage`, `usage` in `calls.jsonl`) and defaults to the 150 cap.
- Estimated calls about 57,000 instead of 51,000; credits unchanged within the 25-credit guard.
