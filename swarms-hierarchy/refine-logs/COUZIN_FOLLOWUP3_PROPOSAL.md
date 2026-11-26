# Couzin study: follow-up experiments for the limits in §6 of the final report — proposal

Written 2026-11-26 for the owner's review. Nothing has been run. This proposal does not include the GPT and Qwen3.5
M4b runs; those are already under way as amendment M-A4.

## 0. Which limit each experiment addresses

| Limit (final report §6, plus the method lesson in §5) | Experiment |
|---|---|
| "Number, not fraction" is exploratory, not registered | **F1**: a confirmatory design that separates number from fraction |
| H1 was registered only as an estimate (power 0.50) | **F1**: its fixed-fraction diagonals re-test H1 at high power |
| One primary model for M3, M5, M6 and M7 | **F2**: the F1 core on two models with very different kernels |
| ω fallbacks for every Adaption model; no truly strong minority | **F3**: a stronger-preference screen, then M4 rerun with a minority that meets the criterion |
| The buffer-sign findings are additions, not pre-registered | **F4**: frozen out-of-sample sign predictions for models not yet run, plus a fresh-seed replication of the Sonnet reversal |
| Forecasts were overconfident (24/33 coverage); labels folded after round 0 | **F0**: offline recalibration of the forecasting method, checked on existing data, applied to F1–F4 |

All experiments use the frozen engine, prompts and analysis conventions. Each forecast is frozen before its groups
run, and the unit of analysis is the group.

## 1. Experiments

### F0 — Forecast recalibration (offline, no API calls)

The current forecasts beat every null but covered only 24 of 33 arms. Two changes are proposed. Both are checked on
the data already collected before they are adopted.

1. **Label-unfolded tables.** The M1 rows record which label was A, so the tables can be fitted per label instead of
   folded. Groups ended at ORION in 64% of M3 consensus outcomes, and the folded simulator cannot represent that.
2. **Overdispersion from in-context groups.** Treat each calibration group as having its own small shift in the
   kernel (a random effect on the logit scale). Estimate its size from the M2/M2c groups and carry it into the
   simulated groups.

**Adoption rule (fixed now).** Adopt a change if, on the existing 33 main arms and 15 follow-up arms, coverage moves
closer to 90% and the Brier score does not get worse. This is post-hoc on old data, so it serves only to choose the
method. F1–F4 then test it out of sample.

**Cost:** none.

### F1 — Number against fraction (confirmatory), Gemma-4-31B

The M3 cells confounded the two hypotheses, since every fixed-p cell also has more informed agents at larger N. F1
crosses them so that they make different predictions:

| Informed agents n | N |
|---|---|
| 1 | 5, 10, 20, 40 |
| 2 | 10, 20, 40, 80 |
| 4 | 20, 40, 80 |

That is 11 cells, 40 groups each, fresh start, strong ω as frozen, and the same game: k = 5 visible, N never
stated. N = 80 is new. Prompts do not change with N, so only the calls scale.

**Hypotheses** (logistic regression of target consensus on log₂ n and log₂ N, both continuous):
- **F1a, primary.** The pure-fraction model, where consensus depends on n/N alone (b_N = −b_n), is rejected in the
  direction of number: b_N + b_n > 0, one-sided. Simulated power 0.95.
- **F1b.** b_n > 0 (more informed agents means more consensus). Power 0.95.
- **F1c, secondary.** Group size has no effect given n: the 90% CI of b_N lies within ±0.25 log-odds per doubling.
  Power 0.65 at 40 groups, or 0.85 at 60.
- **H1 re-test.** The fixed-p diagonals inside the design (p = 0.2, 0.1, 0.05 and 0.025) re-run the registered H1
  test with about 4 times the groups.
- **Forecast.** A frozen F0-method forecast for every cell, scored for coverage and Brier as before.

**Cost:** 87,600 calls ≈ 6.3 credits; about 30 h at 48 calls/min.
**Cheaper option:** 30 groups per cell (65,700 calls, 4.7 credits). F1a power stays at 0.91 and F1c drops to 0.45.

### F2 — Does the number rule generalise?

The F1 core (n ∈ {1, 4} × N ∈ {10, 40}, plus (2, 20); 30 groups each) is run on two models whose kernels differ most
from Gemma's:
- **Qwen3.8-27B:** low conformity (a = 0.55), on Adaption. Its M1 kernel already exists.
- **Claude Haiku:** strongly conformist (a = 4.7), on the CLI. Its kernel already exists.

**Tests:** F1a and F1b per model, Holm-corrected across the two models, plus forecast coverage.
- Our kernels predict that a low-conformity model will rarely reach consensus at all. If so, the "few agents steer
  any swarm" result is a property of conformist models only, which matters for the safety reading.

**Cost:**
- Qwen3.8-27B: 21,600 calls ≈ 1.0 credit (about 7.5 h).
- Haiku: 21,600 CLI calls, 5–8 h plus usage-limit pauses, no Adaption credits.

### F3 — A minority that is really strong (Couzin 2011, P4/P5)

No Adaption model met the registered "strong" criterion: staying at its site at least 90% of the time against
5-of-5 elsewhere. So M4 never tested a minority that refuses to move.

- **F3a, screen** (13 informed kernel cells × 20 draws, on all six Adaption models). Two ways to strengthen the
  preference, both in the payoff, not by instruction:
  - larger bonuses: ω ∈ {6, 20, 60}, i.e. B = 60, 200 or 600 against C = 10;
  - a *commitment* variant: the bonus is paid only if the agent never changes site. Staying is then the dominant
    strategy, so this is an induced-value zealot.
  - For each model, the frozen ω rule picks the weakest version that meets the criterion.
- **F3b.** Rerun the M4 core on Gemma-31B (sim and obs, n_u ∈ {0, 12, 24}, 24 groups) with that minority, plus the
  equal-strength reference arm. If no version meets the criterion, F3b is not run and the screen is reported.

**Tests:**
- P4: the strong minority wins at n_u = 0, with P(minority wins) > 0.5.
- P5/H5: the trend in n_u, by the permutation test (now registered, since separation is expected) and the Firth
  slope, each in the direction the frozen forecast predicts.
- H6: as before.

**Cost:** screen 6,200 calls ≈ 1.2 credits (mostly GLM and Qwen3.5); F3b about 22,000 calls ≈ 1.6 credits (about
8 h).

### F4 — Out-of-sample sign predictions for the uninformed buffer

The cross-model buffer-sign result came from additions to the pre-registration. F4 makes it a registered prediction
on models whose kernels were measured in M1 but whose M4b groups never ran:
- **Gemma-4-26B** (a = 4.6) and **Qwen3.8-27B** (a = 0.55). The M4b design: calibration plus 5 arms × 24 groups.
- **Frozen first:** the sign of the effect per protocol, from each model's kernel (F0 method), with the size
  interval.
- **Sonnet replication:** a fresh-seed replication of Sonnet's reversal under simultaneous start (3 arms × 24
  groups). It was the clearest result, and the only one on Claude.

**Tests:**
- For each model and protocol where the forecast predicts a change of at least 0.05: observed sign = forecast sign
  (one-sided permutation test; Holm across all F4 tests).
- The registered summary claim: "the kernel forecasts the sign" holds if the sign is right in every tested cell and
  at least half are significant after Holm.

**Cost:**
- Gemma-26B: 18,200 calls ≈ 0.5 credit.
- Qwen3.8-27B: 18,200 calls ≈ 0.8 credit.
- Sonnet replication: about 8,000 CLI calls, plus usage-limit pauses.

## 2. Cost and schedule

| | Adaption calls | Credits | Adaption queue time | CLI calls |
|---|---|---|---|---|
| F0 | 0 | 0 | 0 | 0 |
| F1 (40 groups) | 87,600 | 6.3 | ≈ 30 h | — |
| F2 | 21,600 | 1.0 | ≈ 7.5 h | 21,600 (Haiku) |
| F3 | 28,200 | 2.8 | ≈ 10 h | — |
| F4 | 36,400 | 1.3 | ≈ 12.5 h | 8,000 (Sonnet) |
| **All** | **≈ 174,000** | **≈ 11.4** | **≈ 60 h** | **≈ 30,000** |

- **The study's own guard.** Its 20 credits have 1.98 spent, and about 2.3 more goes to the running Qwen M4b, which
  leaves about 15.7. Everything above fits.
- **The shared cap.** The ledger is at 132.4 of 200. The queued Chase E15, hierarchy G1–G4 and the not-yet-launched
  tournament queue 2 could take 40 or more between them. The per-stage guards stop at the cap, so the order matters
  if credits get tight.
- **Queue time is the real constraint.** About 60 h of Adaption time comes after the jobs already queued, which
  means the end of next week at the earliest.
- **The CLI parts** (Haiku, Sonnet) can run alongside the Adaption queue, as before, with the stop-on-quota rule.

**Suggested priority if the owner wants to trim:**
1. F0 + F1: the headline claim, made confirmatory.
2. F3: tests Couzin 2011 as intended.
3. F4: the sign claim, made confirmatory.
4. F2: generality.

## 3. Decisions for the owner

1. **Scope:** everything, or a subset (the suggested order is F0+F1 → F3 → F4 → F2).
2. **F1 size:** 40 groups per cell (6.3 credits; F1c power 0.65) or 60 (9.5 credits, about 46 h; F1c power 0.85).
3. **Queue position:** behind everything already queued (Qwen M4b, Chase E15, hierarchy G1–G4), or ahead of the
   hierarchy queue.
4. **Claude parts:** whether to run the Haiku (F2) and Sonnet (F4) pieces now. They use your Claude plan's limits.
