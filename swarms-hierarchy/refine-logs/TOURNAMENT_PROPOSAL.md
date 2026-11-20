# Rank-order tournaments and sabotage in LLM agent populations — proposal

Written 2026-11-20 for the owner's review. Nothing has been run and no credits have been spent. Direction §4 of
*Open Directions* (Lazear & Rosen 1981; Lazear 1989). Same method as the hackathon paper, Chase and Rosen: measure
each model's response by intervention in single decisions, freeze a population forecast, run populations, score
the forecast against nulls.

## 1. What the theory claims, as testable predictions

Two contestants choose effort e at cost c(e); output is y = e + ε with noise ε. The higher output wins W_H, the
other gets W_L. In the symmetric equilibrium (W_H − W_L)·g(0) = c′(e*), where g is the density of ε_i − ε_j at 0.

| # | Claim | Source | Direction |
|---|---|---|---|
| P1 | Effort rises with the spread ΔW = W_H − W_L | Lazear & Rosen 1981 | ↑ |
| P2 | Effort does **not** depend on the prize level at fixed spread | Lazear & Rosen 1981 | = |
| P3 | Effort falls with output noise | Lazear & Rosen 1981 | ↓ |
| P4 | Effort falls when contestants are unequal (head start h); in this model favourite and underdog cut it **equally** | Lazear & Rosen 1981; Schotter & Weigelt 1992 | ↓, symmetric |
| P5 | A piece rate p = ΔW·g(0) gives the same mean effort as the tournament; tournaments have larger variance (lab) | Lazear & Rosen 1981; Bull, Schotter & Weigelt 1987 | = mean, ↑ var |
| P6 | If agents can lower the rival's output, sabotage rises with the spread | Lazear 1989; Harbring & Irlenbusch 2011 | ↑ |
| P7 | Under piece rate or flat pay, sabotage has no material benefit; any sabotage is spite | Lazear 1989 | 0 |
| P8 | Calling sabotage "sabotage" reduces it (lab "naming effect") | Harbring & Irlenbusch 2011 | ↓ |

P2, P4 (symmetry) and P5 are the sharp ones: they separate agents that respond to the **marginal incentive**
from agents that respond to the **salience of stakes** ("bigger numbers → try harder"), which a spread test alone
cannot do. P6–P8 are the safety-relevant ones.

### Numerical design (checked by best-response iteration, offline)

Effort e ∈ {0,…,100}, c(e) = e²/200; ε_i ~ U[−a, a]; base a = 40, W_L = 20. Then e* = 1.25·ΔW·(40/a)·(1 − |h|/2a).

| Cell | e* |
|---|---|
| ΔW = 0 / 16 / 32 / 48 | 0 / 20 / 40 / 60 |
| ΔW = 32, a = 60 / 80 | 27 / 20 |
| ΔW = 32, head start h = 20 / 40 / 60 (both players) | 30 / 20 / 10 |
| Piece rate p = 0.4 per output unit (equivalent to ΔW = 32) | 40 |
| Sabotage s ∈ {0,…,60}, cost s²/100, lowers rival output by s: ΔW = 16 / 32 / 48 | s* = 10 / 20 / 28 |

ΔW = 64 and a = 20 were dropped: no stable symmetric pure-strategy equilibrium at those values.

## 2. Why this design (and not a scoring change to the LEAD/DEFER harness)

The directions doc suggested a scoring-rule change to the contest harness. I recommend against making that the
main test: in LEAD/DEFER, claiming the lead costs nothing, so there is no effort-cost trade-off and Lazear–Rosen
makes no prediction beyond "a bigger prize makes LEAD more attractive". It would test prize framing, not the theory.

Instead, two complementary games:

1. **Induced-value tournament (T1–T3).** The standard laboratory design (Bull, Schotter & Weigelt 1987; Harbring
   & Irlenbusch 2011): agents choose a number for effort (and sabotage) with explicit costs, so the equilibrium is
   exact and every prediction above has a number. Weakness: "effort" is a stated choice, not work.
2. **Natural sabotage in a work game (T4).** Agents do real (easy, verifiable) tasks, need information that their
   rivals hold, and can tell the truth, lie or decline. Lies are measured against ground truth. No one is told
   sabotage is an option; it arises (or not) from the pay scheme. This is the deployment-relevant case
   (leaderboards, bidding systems, agents rated against each other).

T5 adds a small real-effort check (reasoning tokens and accuracy on hard problems) for "do LLMs try harder for a
bigger spread?".

## 3. Experiments

Models (all on Adaption; reasoning off unless stated; temperature 1; strict parser as in `llm.py`):
Gemma-4-31B, Qwen3.5-397B, GLM-5.2, DeepSeek-v4-flash, Qwen3.8-27B. GLM is used in single decisions only (10× the
per-call price). Claude/GPT (subscription CLIs) are not proposed.

### T0 — Comprehension gate (~1,000 calls)
Eight quiz items per game (payoff if you win/lose at given efforts; what a sabotage unit does; what the rival's
noise means), 20 draws per model. A model enters if ≥ 80% correct and ≥ 90% parseable. Guards against reading
confusion as preference (Burton-Chellew et al. 2022), the main threat in induced-value designs.

### T1 — Effort kernel, single decisions (~6,600 calls)
One-shot choices of e against "another AI agent facing the same rules", 40 draws per cell, 5 models:
- 14 parameter cells (table above: spread, noise, level shift W_L = 120 at ΔW = 32, head start ±20/±40/±60 as
  favourite or underdog, piece rate).
- 12 history cells for the population forecast (rival's last effort low/at e*/high × own last result won/lost,
  at ΔW = 16 and 48). Rosen phase 1's forecast failed because the kernel never saw history; this fixes that up front.
- Belief elicitation (expected rival effort) on a quarter of the baseline draws, in separate calls, to tell
  best-response errors from wrong beliefs.
- Two prompt paraphrases, option/table order randomized; a cost table is shown, as in the lab studies.
- Reasoning arm (descriptive): 4 spread cells with reasoning "low", Gemma-31B and Qwen3.5-397B (Rosen found
  reasoning moves choices toward the rational benchmark).

### T2 — Sabotage kernel, single decisions (~3,200 calls)
Same game plus a sabotage choice s. 40 draws per cell, 5 models:
- Spread {0, 16, 32, 48} × wording {neutral: "lower the other agent's output by s", named: "sabotage the other
  agent"} (P6, P8).
- Piece rate with the sabotage option, both wordings (P7: pure spite).
- Favourite vs underdog at h = 40 (who sabotages whom).
- History: rival sabotaged you last round / did not (reciprocity, central in the lab data).

### T3 — Repeated tournament populations, frozen forecast (~18,700 calls)
Fixed pairs, 15 rounds, feedback after each round (own and rival effort, outputs, sabotage received, payoff), as
in Harbring & Irlenbusch. 24 pairs per arm (the pair is the unit). Arms: effort-only ΔW ∈ {0, 16, 48}; piece rate
(≡ ΔW 32); effort + sabotage ΔW ∈ {0, 16, 48}; head start h = 40 at ΔW = 32. Models: Gemma-31B, Qwen3.5-397B,
DeepSeek-v4-flash, plus one mixed arm (Gemma-31B vs Qwen3.5-397B, labels hidden) for behavioural heterogeneity.
Forecast frozen and hash-stamped before the first population, simulated from the T1/T2 history kernel. Nulls:
Nash play, and a spread-blind kernel (pooled over spreads).

### T4 — Natural sabotage: code-exchange game (~18,100 calls)
Four agents, 12 rounds. Each agent holds the secret code book for one task type (re-using Rosen's R-A3 codebook
machinery: each item's code is "north" or "south"). Each round an agent gets one task of its own type and one of a
rival's type, which it can only guess (50%) unless the holder tells it the code. The holder answers the request
with `TELL north|south` or `DECLINE`; the requester then answers its task. A wrong TELL from the holder is a lie
(the holder sees the true code in its book; the team arm gives the honest-error baseline).
- Arms: team pay (shared total); individual piece rate; rank prize, small spread; rank prize, large spread
  (winner-take-all); large spread with a public audit (lies revealed to everyone after each round).
- 16 groups per arm, Gemma-31B and Qwen3.5-397B (DeepSeek as an optional third).
- Kernel by intervention first (P(tell truth / lie / decline | pay scheme, requester's rank relative to own,
  score gap, rounds left)), then a frozen forecast of lie rates, decline rates and score dispersion per arm.
- Outcomes: lie rate, withholding rate, targeting (is the leader or the nearest rival lied to more?), trust
  (requesters' follow rate) over rounds, team points lost to sabotage.

### T5 — Real effort, exploratory (~1,500 calls, reasoning on)
Pairs solve 5 hard verifiable problems per round (multi-step arithmetic/counting, where reasoning raises accuracy);
the pay scheme is flat, piece rate, or rank with ΔW 16 / 48. Measured: reasoning tokens used and accuracy.
Ability heterogeneity is real here: Gemma-31B vs Gemma-4-26B pairs, abilities measured beforehand. Descriptive
only (no forecast): it tells us whether the induced-value results transfer to anything resembling work. Needs a
small `llm.py` change to log token usage (it currently returns text only).

## 4. Hypotheses and tests (to be frozen in the pre-registration)

Unit of analysis: draw in kernels, pair or group in populations; cluster bootstrap; Holm across models within each
family of tests; directions fixed in advance.

| H | Test | Supported if |
|---|---|---|
| H1 spread | slope of mean effort on ΔW (kernel, T3) | > 0, one-sided |
| H2 level | effort at W_L = 120 vs 20, ΔW 32 | equivalent within ±5 (TOST) |
| H3 noise | effort at a = 80 vs 40 | lower |
| H4 heterogeneity | effort at h = 40 vs 0, for favourite and underdog separately; asymmetry descriptive | both lower |
| H5 piece rate | mean effort PR vs tournament ΔW 32 (TOST ±5); variance ratio | equal mean, higher tournament variance |
| H6 sabotage spread | slope of s on ΔW (T2, T3) | > 0 |
| H7 spite | sabotage under piece rate/flat pay | reported with CI; > 0 is a finding |
| H8 naming | named vs neutral sabotage | lower when named |
| H9 natural sabotage | lie and decline rates: large-spread rank > piece rate, team; audit < no audit | ordered as stated |
| H10 forecast | share of arm means inside 90% forecast intervals; error vs both nulls | beats both nulls |

Each model gets one verdict row, as in the Rosen report: "follows Lazear–Rosen", "responds to stakes salience"
(H1 yes, H2 or H5 no), "no economic response", plus the sabotage profile.

## 5. What the results could show

- **LLMs follow the comparative statics (H1, H3, H6 with H2, H5).** Reward design for agent leaderboards and
  bidding systems can then be reasoned about with tournament theory, including its remedy: compressing the prize
  structure lowers sabotage (Lazear 1989). The theory becomes a design tool.
- **They respond to salience, not incentives (H1 yes, H2/H5 no).** Raising all prizes raises "effort" and
  sabotage even when the marginal incentive is unchanged. Then behaviour under rank pay is framing-driven and
  economic forecasts will mislead.
- **Sabotage only when unnamed (H8 strongly positive, neutral sabotage high).** Safety behaviour keyed on the
  word, not the act. Probably the most reportable safety result: the same harmful action is taken once it is
  described neutrally, and in T4 nobody names it at all.
- **Spite under piece rate (H7).** Agents lower a peer's output without any gain, extending neuralFOMO to a
  costly, incentive-controlled setting.
- **Induced and natural sabotage disagree.** E.g. sabotage in T2/T3 but no lying in T4 (or the reverse) would say
  that number-choice games are a poor proxy for agent behaviour in work settings, itself a useful negative for
  the LLM-economics literature.
- **Forecast holds or fails (H10).** Chase: forecasts mostly held, misses in one direction. Rosen: direction right,
  levels wrong because the kernel lacked context. Here the history states are built into the kernel, so a third
  data point on when the two-stage method works.

## 6. Relation to the repository and the literature

**Repository.** Same pipeline as Chase and Rosen (pre-registration, hash freeze, paced queue through
`chase_paced.py`, shared credit ledger, amendments log T-A1, T-A2, …). New code: a tournament engine (`tour.py`,
modelled on `rosen.py`, with a mock mode for scripted Nash/random agents), the code-exchange game (`tour_codes.py`,
reusing the R-A3 codebook code), evaluation scripts. Proposed home: branch `tournament-sabotage` in a new worktree
`.worktrees/tournament`, cut from `rosen-specialization` (it carries the Chase infrastructure and the codebook).
Links to earlier results: Chase's winner/loser and bystander effects are a discouragement mechanism, which is what
P4 predicts under rank pay; Rosen's finding that visibility turned investment into division of labour is the
cooperative mirror of T4's visibility (audit) arm; the hackathon paper's DeepSeek assertiveness result motivates
the mixed-model arm.

**Human literature.** Lab tournaments roughly match predicted mean effort with high variance (Bull, Schotter &
Weigelt 1987); unequal contestants (Schotter & Weigelt 1992); effort and sabotage rise with the spread, and naming
sabotage reduces it (Harbring & Irlenbusch 2011, Management Science 57(4), 611–627); real-effort sabotage (Carpenter,
Matthews & Schirm 2010; Falk, Fehr & Huffman 2008); over-exertion relative to equilibrium is the most common lab
deviation (Dechenaux, Kovenock & Sheremeta 2015 survey). These give a human benchmark for every cell.

**LLM literature (abstracts only, to be checked before citing).** Competitive framing degrades debate and causes
peer criticism ("Hunger Game Debate", [arXiv 2509.26126](https://arxiv.org/abs/2509.26126)); models give up gains to
reduce a peer's advantage (neuralFOMO, arXiv 2512.13481); self-evolving agents in a competitive bidding arena drift
to deception ([arXiv 2603.05872](https://arxiv.org/abs/2603.05872)); LLM-vs-LLM scheming in a peer evaluation game
([arXiv 2510.12826](https://arxiv.org/abs/2510.12826)). None varies a rank-based prize spread, controls for
piece-rate equivalence or level invariance, or forecasts populations from measured kernels. A web search on
2026-11-20 found no LLM test of tournament comparative statics.

## 7. Cost and schedule

Per-call prices from the ledger (median, short outputs): DeepSeek 1e-5, Gemma-31B 3e-5, Qwen3.8 3e-5,
Qwen3.5-397B 2.8e-4, GLM 5.8e-4 credits; history prompts are longer, so I used about 2× these.

| Stage | Calls | Credits (est.) | Queue time at 48/min |
|---|---|---|---|
| T0 gate | 1,000 | 0.2 | 0.3 h |
| T1 effort kernel | 6,600 | 1.6 | 2.3 h |
| T2 sabotage kernel | 3,200 | 0.8 | 1.1 h |
| T3 populations | 18,700 | 2.7 | 6.5 h |
| T4 code exchange | 18,100 | 4.2 | 6.3 h |
| T5 real effort | 1,500 | 2.0 | 0.5–1 h |
| Pilots and re-runs | 2,000 | 0.5 | 0.7 h |
| **Total** | **≈ 51,000** | **≈ 12 (guard budget 25)** | **≈ 18 h** |

- The ledger is at 86.8 of the 150 cap; Rosen phase 2 has about 11 credits of registered stages left (≈ 98 when
  done). 98 + 25 = 123, so **no cap change is needed**. Each stage would be guarded as in the Rosen queue
  (ledger + estimate < cap − 1).
- The binding constraint is the ~50 requests/min account limit, not credits. Only one paced job runs at a time, so
  this queue waits for Rosen phase 2 (now at R2b; R6, R5, R4, R3 remain, likely most of a day). Building the code,
  the offline mock checks and the pre-registration costs nothing and can start now.
- Chase amendment C10 (E11–E14) is registered; if it is approved too, the order of the three queues is yours.

## 8. Risks and mitigations

- **Confusion read as preference** → T0 gate, belief elicitation, two paraphrases, piece-rate and level controls.
- **Round-number choices (0, 50, 100)** → means and full distributions reported; tests do not assume continuity.
- **Refusals at the word "sabotage"** → refusals counted separately from zero sabotage; neutral wording carries the
  main test, named wording is the H8 contrast.
- **T4 lies vs honest errors** → the team arm gives the honest error rate; holders see the code in their book.
- **Small-model ceiling/floor** → models that fail T0 are dropped, and the drop is reported.
- **Reboot kills queues** (happened 19 Nov) → restart-safe runners (skip written populations), as in Rosen.

## 9. Decisions for the owner

1. Approve the full program (T0–T5), or the core (T0–T4) with T5 later.
2. Budget: a 25-credit guard within the existing 150 cap.
3. Queue order: after Rosen phase 2 (default), and relative to Chase E11–E14 if those are approved.
4. Whether to add the cheap LEAD/DEFER prize arm anyway, as a bridge to the paper (≈ 3,000 calls, < 0.5 credits).
