# Couzin study, amendment M-A6 — G1 and G2: pre-registration

Frozen before any call of G1 or G2 (stamp `results/couzin_g_freeze.json`; `code/couzin_g_freeze.py check`). Code:
`code/couzin_g.py`, which reuses `couzin_f.py` (M-A5) unchanged. M-A5's own stamp therefore still checks.

## 0. Owner decision (2026-12-13)

"Run M4b on deepseek-v4.1-flash-1017 and GLM-5.3-flash, as well as the number vs. fraction tests on the five models
listed in that bullet point." The five models are Claude Sonnet, GPT-6-Luna, DeepSeek-v4-flash, Gemma-4-26B and
Qwen3.5-397B: the models that had been tested only in the M4b design.

- **Queue position:** not stated. The Adaption part waits behind the safety tests (T1/T4), which hold the account.
  The CLI part (Sonnet, GPT) uses no Adaption credits and starts at once.
- **Caps:** unchanged. Shared cap 500; this study's guard 40 (spent so far 7.52).

## 1. Common

- **Engine.** Frozen (`couzin.py`), unchanged.
- **Forecasts.** The F0 method adopted in M-A5:
  - label-unfolded tables;
  - model error τ = 0.55 on the logit scale (`results/couzin_f0_method.json`);
  - 100 kernel draws × 100 groups, with the point from 4,000 groups.

  Every forecast is frozen, write-once, before any group of its experiment runs. The Adaption queue freezes all its
  forecasts before its first population.
- **Seeds.** Every group uses fresh seeds: G1 701–724; G2 601–630; calibration 1001+.
- **Stop rule.** The stop-on-quota guard (M-A1, extended in M-A4) applies to every CLI call. An empty CLI reply also
  stops the run.
- **Completeness.** A test runs only if every arm it uses has its planned groups (M-A3). All tests are one-sided at
  α = 0.05.

## 2. G1 — M4b on two new Adaption models

| | Folder | Models | Arms × groups | Calibration |
|---|---|---|---|---|
| G1 | couzin_g1 | DeepSeek-v4.1-flash-1017, GLM-5.3-flash | M4b_sim_nu0 / 12 / 24, M4b_obs_nu12 / 24 × 24 | new M2c_obs_nu6 × 8 |

- **Measurement first.** Neither model has been measured. Each goes through the same steps as GPT in M-A4
  (`couzin_followup.py`, in `results/couzin_g1`):
  - the M0 quiz and label screen, with a write-once gate whose label pair is chosen by the frozen rule;
  - the M1 kernel (main cells, 20 draws);
  - the frozen ω rule and the nonlinearity index.
- **Gate failure.** A model that fails the M0 gate is not run, and the failure is the result.
- **Tests:**
  - **Sign, per model × protocol:** where the frozen forecast's change in P(minority wins) from n_u 0 to 24 is at
    least 0.05, a permutation test (20,000) of the trend in the forecast direction. Otherwise "flat", and coverage is
    the test. Holm is applied over all G1 sign tests.
  - **G1 claim:** "the measured kernel forecasts the sign" is supported if every tested observed change has the
    forecast sign and at least half of the tests are significant after Holm (the F4 rule).
  - **H6 analogue:** observe-first, n_u 12 and 24 pooled, one-sided 95% Wilson upper bound < 0.5.
  - **Every arm:** coverage of the frozen 90% interval.
- **Descriptive:**
  - the measured ω rule and whether the model meets the F3 criteria at the main study's levels (0.5, 2, 6). No new
    bonus levels are screened.
  - the post-hoc exact trend tests (`couzin_exact.py`, rerun at the end).

## 3. G2 — number against fraction on five more models

| | Folder | Models | Cells × groups | Calibration |
|---|---|---|---|---|
| G2a | couzin_g2a | DeepSeek-v4-flash, Gemma-4-26B, Qwen3.5-397B (Adaption) | the F2 cells (n, N) = (1, 10) (4, 10) (1, 40) (4, 40) (2, 20) × 30 | seeded main-study rows + new M2_N10_p0.1 × 12 |
| G2s | couzin_g2s | Claude Sonnet (CLI) | the same × 30 | Claude M2c (seeded) + new M2_N10_p0.1 × 12 |
| G2g | couzin_g2g | GPT-6-Luna (CLI) | the same × 30 | GPT M2c (seeded) + new M2_N10_p0.1 × 12 |

- **Seeding** is exactly as in F2a and F2b. Each model gets the frozen gate and label pair, M1 kernel rows, ω rules
  and calibration groups of the study where it was measured: the main study (Adaption models), the Claude follow-up
  (Sonnet) or M-A4 (GPT).
- **Design.** All cells are fresh starts with the model's frozen strong ω.
  - Gemma-26B keeps the main-study fallback (strong 6), not its F3 level, as Qwen3.8 did in F2a.
- **Tests:** logistic regression of target consensus on log₂ n, log₂ N and a constant.
  - **F1a, primary** (the pure-fraction model is rejected in the direction of number): z for b_n + b_N > 0. Holm is
    applied over the five G2 models.
  - **F1b:** b_n > 0.
  - **F1c:** the 90% CI of b_N lies within ±0.25.
  - **Every arm:** coverage of the frozen 90% interval.
  - **Reported:** the number of models for which the fraction model is rejected after Holm, and any cell where
    every group, or none, reached consensus (separation).

## 4. Across experiments

- **Out-of-sample F0 coverage:** over the G arms, and over all F + G arms.
- **Final report:** it will be updated with G1 and G2 when both are complete.

## 5. Queues, guards and cost

- **Adaption queue** (`code/couzin_queue5.sh`). Launched as `COUZIN_BUDGET=40 couzin_launch.sh 5 500`.
  - **Waiting:** it waits while any safety-test script (`safety_run.sh`, `safety_t*.py`) runs, then for an idle
    account.
  - **Order:** G2a seed → G1 gate → G1 kernel and rules (each model passing the gate) → calibrations (G1, G2a) →
    **all forecasts** → G1 populations → G1 eval → G2a populations (DeepSeek, Gemma-26B, Qwen3.5) → G2a eval →
    summary → exact tests.
  - **Guards:** before each stage, ledger + estimate < cap − 1 and study spend + estimate ≤ 40. Each estimate is
    planned calls × the model's measured price (median of its last 500 non-reasoning ledger entries) × 1.5. A model
    with no price yet is charged 7 credits per 10,000 calls, above every price seen so far (GLM-5.2: about 6.3).
  - **Size:** about 109,000 calls, about 38 h at 48 per minute. G1 is about 21,000 calls per model; G2a about
    22,300 per model.
  - **Cost:** about 1–8 credits for G2a (Qwen3.5 is most of it) plus 1–15 for G1, depending on the new models'
    prices. Upper total about 23.
- **CLI part** (`code/couzin_g_cli.sh <g2s|g2g>`, each under `code/couzin_autoresume.sh`: 30-minute waits, at most 80
  attempts).
  - Sonnet and GPT run side by side; they use different accounts.
  - Each is about 22,300 calls.
  - GPT took about 5 h for a run of this size in M-A4.
  - Sonnet ran at about 450 calls per hour in F4b, so expect several days including usage-limit waits.
- **Offline check.** `DRY=1` runs of all three scripts, with scripted agents, completed before the stamp. That
  includes a forced usage-limit stop (exit 75, no affected rows written) and its resume.
