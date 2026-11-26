# Couzin study, amendment M-A5 — follow-ups F0–F4: pre-registration

Frozen before any call of F1–F4 (stamp `results/couzin_f_freeze.json`; `code/couzin_f_freeze.py check`). The
design rationale is in `COUZIN_FOLLOWUP3_PROPOSAL.md`. Where this document differs from the proposal, this document
holds, and the differences are listed in §6.

## 0. Owner decisions (2026-11-26)

- **Scope:** all of F0–F4.
- **F1:** 60 groups per cell.
- **Claude parts:** run them (Haiku in F2, Sonnet in F4).
- **Caps:** the shared Adaption cap is raised to 500 for every study. This study's own guard goes from 20 to 40,
  because M-A5 alone is estimated at about 15.6 credits and the study had already spent or committed about 4.3.
- **Queue position:** not stated, so the proposal's default applies. The Adaption part runs behind everything
  already waiting: Rosen p3, then the Couzin Qwen M4b run, then Chase E15, then hierarchy G1–G4. The Claude CLI part
  starts at once; it uses no Adaption credits.

## 1. Common to all experiments

- **Engine.** Frozen (`couzin.py`), unchanged. The new levels and the commitment variant enter through wrappers in
  `couzin_f.py`.
  - The commitment variant is encoded as ω + 1000. With ω = 6, the bonus B = 60 is paid only if the agent heads to
    its site in every round. The prompt adds one sentence, verbatim: "You earn this bonus only if you head to X in
    every round, from the first to the last; if you ever head elsewhere, you lose it."
- **Seeding.** Each experiment has its own results folder (`results/couzin_f*`), seeded from the study where its
  model was measured: the frozen gate and label pair, the M1 kernel rows, the ω rules, and the calibration groups.
  - Adaption models come from the main study (labels ORION / LYRA).
  - Haiku and Sonnet come from the Claude follow-up (labels MAPLE / CEDAR).
- **Seeds.** Every new group uses fresh seeds (F1: 201–260; F2: 301–330; F3: 401–424; F4a: 501–524; F4b: 101–124;
  calibration: 1001+). No group repeats a main-study draw.
- **Stop rule.** The stop-on-quota guard of `couzin_followup.py` (M-A1, extended in M-A4) applies to every CLI call.
- **Order.** Every forecast is frozen, write-once, before any group of its experiment runs. The Adaption queue
  freezes all its forecasts before its first population.

## 2. F0 — forecasting method, chosen on existing data (done before the stamp)

- **The rule** (from the proposal, fixed before the comparison was run): adopt a change if, on the existing arms,
  leave-one-out coverage of the 90% interval moves closer to 0.90 and the arm-mean Brier score does not rise by more
  than 5%. First test unfolding, then τ on top of the chosen tables.
- **Data.** 39 complete existing arms, re-forecast with 60 kernel draws × 100 groups. The M6 claims arms were left
  out because the new simulator does not model claims.

| Variant | Coverage (leave-one-out) | Arm-mean Brier |
|---|---|---|
| Frozen method (folded labels, no model error) | 29/39 = 0.74 | 0.025 |
| Label-unfolded tables | 33/39 = 0.85 | 0.016 |
| Unfolded + model error τ (maximum likelihood) | 36/39 = 0.92 | 0.016 |

- **Adopted** (`results/couzin_f0_method.json`): unfolded tables with τ = 0.55 on the logit scale.
- **What τ is.** The maximum-likelihood value over all 39 arms. Each arm's predicted count is binomial, given a
  kernel draw shifted on the logit scale by τ·z with z ~ N(0, 1).
- **Method note.** A first moment estimator of τ gave 0 because arms forecast near 0 dominate it on the logit scale,
  so it was replaced by the maximum-likelihood estimate before adoption. Both runs are in `couzin_f0_retro.json`
  (the final version).
- **The out-of-sample test of F0.** The coverage of these intervals over all F1–F4 arms is reported.

## 3. Experiments

| | Folder | Model(s) | Arms × groups | Calibration |
|---|---|---|---|---|
| **F1** | couzin_f1 | Gemma-31B | 11 cells (n, N) = (1, 5) (1, 10) (1, 20) (1, 40) (2, 10) (2, 20) (2, 40) (2, 80) (4, 20) (4, 40) (4, 80) × 60 | main M2 + M2c (seeded) |
| **F2a** | couzin_f2a | Qwen3.8-27B | 5 cells (1, 10) (4, 10) (1, 40) (4, 40) (2, 20) × 30 | new M2_N10_p0.1 × 12 |
| **F2b** | couzin_f2b | Claude Haiku (CLI) | the same 5 cells × 30 | Claude M2c (seeded) + new M2_N10_p0.1 × 12 |
| **F3a** | couzin_f3 | 6 Adaption models | screen: ω ∈ {0.1, 0.2, 20, 60, commitment}, 13 informed cells × 20 draws | — |
| **F3b** | couzin_f3 | the F3 model (rule below) | M4_sim_nu0 / 12 / 24, M4_obs_nu12 / 24, M4ref_sim_nu0 × 24 | new M2c_obs_nu6 × 8 |
| **F4a** | couzin_f4a | Gemma-26B, Qwen3.8-27B | M4b design: 5 arms × 24 each | new M2c_obs_nu6 × 8 each |
| **F4b** | couzin_f4b | Claude Sonnet (CLI) | M4b_sim_nu0 / 12 / 24 × 24, fresh seeds | Claude M2c (seeded) |

All cells are fresh starts with the frozen strong ω (F1, F2) or the frozen weak/strong ω (F4).

### F3 rule (changed from the proposal; see §6)

- **Criteria** (the main study's): strong = the first level, in the order 0.1, 0.2, 0.5, 2, 6, 20, 60, commitment,
  with P(stay | own preferred, 0 of 5 there) ≥ 0.9. Weak = the last level *below* strong with P(follow a 4-of-5
  majority away) ≥ 0.5.
- **Eligibility.** A model is eligible if both levels exist.
- **The F3b model** is the first eligible model in the order Gemma-31B, DeepSeek, Gemma-26B, Qwen3.8, Qwen3.5, GLM.
  If none is eligible, F3b is not run and the screen is the result.

## 4. Tests (`couzin_f.py eval`, then `couzin_f.py all summary`)

**Unit and completeness.** The unit is the group. A test runs only if every arm it uses has its planned groups (the
M-A3 rule). All tests are one-sided at α = 0.05.

**F1 and F2.** Logistic regression of target consensus on log₂ n, log₂ N and a constant:
- **F1a, primary:** the pure-fraction model (b_N = −b_n) is rejected in the direction of number: z for
  b_n + b_N > 0. In F2, Holm is applied over the two models.
- **F1b:** b_n > 0.
- **F1c, secondary:** the 90% CI of b_N lies within ±0.25.
- **H1 re-test (F1 only):** consensus on log₂ N with fixed-p effects over the four diagonals p = 0.2, 0.1, 0.05 and
  0.025. Slope > 0.

**F3b:**
- **P4:** P(minority wins) at n_u = 0 (simultaneous) > 0.5, exact binomial test.
- **Sign per protocol:** where the frozen forecast's change from n_u 0 to 24 is at least 0.05, a permutation test
  (20,000 permutations) of the trend in the forecast direction. Otherwise "flat", and coverage is the test.
- **H6 analogue:** observe-first, n_u 12 and 24 pooled, one-sided 95% Wilson upper bound < 0.5.
- The reference arm (4 strong against 7 strong) is descriptive.

**F4 (F4a + F4b):**
- **Sign tests** for every model × protocol with a forecast change of at least 0.05, by the same permutation test.
  Holm over all F4 tests together.
- **Summary claim:** "the measured kernel forecasts the sign" is supported if every tested observed change has the
  forecast sign and at least half of the tests are significant after Holm.

**Every arm.** Coverage of the frozen 90% interval (the F0 out-of-sample test) and the observed mean against the
point forecast.

## 5. Queues, guards and cost

- **Adaption queue.** `code/couzin_queue4.sh`, launched as
  `COUZIN_BUDGET=40 couzin_launch.sh 4 500 83183 19346 29897 32644`. It waits for those pids, then for an idle
  account.
  - Order: seed all → F3a screen → F3 rule → calibrations → **all forecasts** → F1 → F3b → F4a → F2a → evaluations
    → summary.
  - Stage guards (credits): screen 2.2, calibrations 0.4, F1 10.5, F3b 2.0, F4a 1.6, F2a 1.3.
  - Estimate: about 150,000 calls, about 14–16 credits, about 55 h at 48/min.
- **Claude CLI.** `code/couzin_f_cli.sh` under `code/couzin_autoresume.sh fcli`: 30-minute waits, at most 80
  attempts.
  - Order: seed → Haiku calibration → both forecasts → F4b Sonnet → F2b Haiku → evaluations → summary.
  - About 32,000 CLI calls.
- **Offline check.** `DRY=1` runs of both scripts, with scripted agents, completed before the stamp.

## 6. Differences from the proposal

1. **F3 screen extended downwards.** The main study's rule data show that Gemma-31B's informed agents are completely
   stubborn at every level (stay 1.00, follow 0.00 at ω = 0.5, 2 and 6). Gemma's "weak majority" in M4 was
   therefore as stubborn as its minority, and numbers decided. The final report's statement that no Adaption model
   reached the strong criterion is wrong for Gemma-31B (erratum in the report).
   - The screen therefore also includes weaker levels (ω = 0.1 and 0.2, i.e. B = 1 and 2), so that a following
     majority can exist.
   - The F3b model is chosen by the eligibility rule in §3, not fixed to Gemma.
2. **F1 groups:** 60 per cell (owner), not 40.
3. **F4b uses the F0 method.** Sonnet's replication forecast uses the F0 method, not the original M-A1 forecast.
4. **Study guard:** 40 (owner raised the caps), not 20.
