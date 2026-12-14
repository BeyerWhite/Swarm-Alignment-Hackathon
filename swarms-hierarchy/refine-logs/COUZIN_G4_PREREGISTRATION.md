# Couzin study, amendment M-A8 — G4: the F3b design on Claude Haiku and GPT-6-Luna: pre-registration

Frozen before any G4 call (stamp `results/couzin_g4_freeze.json`; `code/couzin_g4_freeze.py check`). Owner go-ahead
2026-12-14: "Stamp and launch". Code: `code/couzin_g4.py` and `code/couzin_g4_cli.sh`. They reuse
`couzin_f.py` (M-A5), `couzin_g.py` (M-A6) and `couzin_g3.py` (M-A7) unchanged, so those amendments' stamps still
check.

## 0. Owner decisions (2026-12-14)

"Draft the amendment", then "Stamp and launch" — an F3b-style run on the two models that G3 (M-A7) found eligible.

**Why.** F3 asks Couzin's central question with agents that really are strong and weak: does a strongly committed
minority dictate to a weakly committed majority (P4), and do uninformed agents hand control back to the majority?
- In M-A5 only Gemma-26B was eligible. Its minority won 0/24 groups without uninformed agents, and 0.50 with 24, so
  the premise failed there, and uninformed agents helped the minority.
- Haiku and GPT already ran the M4b arms, but at the main levels (weak 0.5×, strong 6×), where neither model was
  strong against weak. Haiku stays at 6× only 0.63 of the time; GPT follows a majority at 0.5× only 0.14 of the time.
  G3 found levels at which both are.

## 1. Models and levels (from G3, frozen)

| Model | Weak level (follow a 4-of-5 majority) | Strong level (stay with 0 of 5 there) |
|---|---|---|
| Claude Haiku | ω 0.5 (B = 5): follow 1.00 | commitment (B = 60, paid only if the agent heads to its site in every round): stay 1.00 |
| GPT-6-Luna | ω 0.1 (B = 1): follow 0.55 | ω 2 (B = 20): stay 0.92 |

- **Caveat (Haiku).** Haiku's strong agents are strong only through the commitment clause. At ω 20 and 60 they stay
  0.68 and 0.65 of the time. So G4 tests "committed minority against a weak majority" on Haiku, not "high-paid
  minority".
- **Caveat (GPT).** GPT's weak level only just qualifies (follow 0.55 against the 0.5 cutoff), so its majority is
  only mildly weak.

## 2. Design

The F3b arms of M-A5, unchanged, per model:

| Arm | Agents | Protocol | Groups |
|---|---|---|---|
| M4_sim_nu0 | 4 strong (prefer A) + 7 weak (prefer B) | simultaneous | 24 |
| M4_sim_nu12 / nu24 | + 12 / 24 uninformed | simultaneous | 24 each |
| M4_obs_nu12 / nu24 | + 12 / 24 uninformed | observe-first | 24 each |
| M4ref_sim_nu0 | 4 strong (A) + 7 strong (B), reference | simultaneous | 24 |

- **Outcome:** `majA`, the final majority at the minority's site A (ties 0.5).
- **Seeds:** 801–824, never used before.
- **Seeding.** From the model's G3 folder: frozen gate and label pair, M1 rows (main levels plus the G3 screen rows),
  rules, and the M2/M2c calibration groups of the study where the model was first measured. The model's weak and
  strong levels are then set to its G3 levels (flag "G3 rule"; the main levels are kept in the file for reference).
- **Calibration:** new M2c_obs_nu6 × 8 groups at the G3 levels (seeds 1001–1008).
- **Forecast:** the F0 method (label-unfolded tables, frozen τ), seed 2030, written once before any population group.

## 3. Tests (`couzin_g4.py eval`, then `couzin_g4.py all summary`)

The F3b tests of M-A5, per model. Unit: the group. One-sided, α = 0.05. A test runs only if every arm it uses has
its planned groups (M-A3).
- **P4 (primary):** P(minority wins) at simultaneous n_u = 0 > 0.5, exact binomial test. Holm over the two models
  (family G4-P4).
- **Sign per protocol:** where the frozen forecast's change from n_u 0 to 24 is at least 0.05, a permutation test
  (20,000 permutations) of the trend in the forecast direction; otherwise "flat", and coverage is the test. Holm
  over all G4 sign tests (family G4-sign). **Sign claim:** every tested change has the forecast sign and at least
  half are significant after Holm.
- **H6 analogue:** observe-first, n_u 12 and 24 pooled, one-sided 95% Wilson upper bound < 0.5.
- **Descriptive:** the reference arm; the model's earlier M4b rates at the main levels (Haiku: n_u 0 → 0.38, sim 24
  → 0.33, obs 24 → 0.00; GPT: 0.00, 0.38, 0.29); Couzin's predicted direction (uninformed agents lower `majA`)
  against the observed one.
- **Every arm:** coverage of the frozen 90% interval (the F0 out-of-sample test), reported for G4 and for all F + G
  + G4 arms.

## 4. Running, size and cost

- **Runners.** Two independent runs, side by side (different accounts):
  - `COUZIN_G4_EXP=g4g ... couzin_autoresume.sh g4g code/couzin_g4_cli.sh` (GPT);
  - `COUZIN_G4_EXP=g4h ... couzin_autoresume.sh g4h code/couzin_g4_cli.sh` (Haiku).
  - Order in each: seed → calibration → forecast → 6 arms → eval → summary.
- **Size.** About 20,700 decisions per model (calibration 816; arms 19,872), plus parse retries. GPT_CALL_BUDGET
  26,000 per process.
- **Cost.** No Adaption credits; the Adaption queue (queue 5) is not touched.
  - GPT uses the GPT API account as in M-A4/M-A6; a run of this size took about 5–9 h there.
  - Haiku uses the Claude plan. Sonnet's G2 run of similar size took about 20 h with about 30 plan-limit waits;
    Haiku is expected to take about a day. While it runs, it draws on the same plan limits as interactive Claude
    use.
- **Stop rule.** Each run stops on a usage limit, a sign-in failure (the M-A6 fix) or an empty reply; groups are
  written only when all their decisions succeeded, and the run resumes where it stopped (30-minute waits, at most 80
  attempts).
- **Offline check.** `DRY=1` runs of both experiments with scripted agents completed before the stamp (2026-12-14),
  including a run with commitment as the strong level, which confirmed that population agents at level 1006 get the
  commitment prompt (the same `decide` path as the G3 screen).

## 5. Outputs

`results/couzin_g4h/`, `results/couzin_g4g/` (forecast, population rows, `couzin_f_eval.json`) and
`results/couzin_g4_summary.json`.
