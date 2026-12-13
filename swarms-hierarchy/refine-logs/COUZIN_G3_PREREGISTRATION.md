# Couzin study, amendment M-A7 — G3: F3 screen on Claude Haiku and GPT-6-Luna: pre-registration

Frozen before any G3 call (stamp `results/couzin_g3_freeze.json`; `code/couzin_g3_freeze.py check`). Code:
`code/couzin_g3.py` and `code/couzin_g3_cli.sh`. They reuse `couzin_f.py` (M-A5) and `couzin_g.py` (M-A6)
unchanged, so those amendments' stamps still check.

## 0. Owner decision (2026-12-13)

"Screen the open cases for F3."

- **The open cases** are the two CLI models whose F3 eligibility could not be read from existing data:
  - **Claude Haiku:** it follows a majority readily (0.5× bonus: follow 1.00) but never holds out up to 6×
    (stay 0.52). A strong level may exist above 6×.
  - **GPT-6-Luna:** it is stubborn from 0.5× up (stay 0.90 or more) and never follows (0.10 or less). A weak level
    may exist below 0.5×.
- **Not screened:**
  - **Claude Sonnet** already meets the criteria at the main levels (strong 2×: stay 1.00; weak 0.5×: follow 0.65).
  - **The two new M-A6 models** are measured at the main levels in G1, and their eligibility at those levels will
    be reported descriptively.

## 1. Design

The F3a screen of M-A5, unchanged:
- **Bonus levels:** ω = 0.1, 0.2, 20, 60 and the commitment variant (B = 60, paid only if the agent never leaves its
  site; encoded as 1006).
- **Situations:** the 13 informed situations per level are round 0, plus round 2 with the agent's own site
  preferred or not × j = 0…5 of 5 neighbours there.
- **Draws:** 20 per situation, so 1,300 decisions per model.

**Seeding.** Each model's existing M1 rows at ω = 0.5, 2 and 6, its frozen gate and label pair, and its calibration
groups come from the study where it was measured: the Claude follow-up for Haiku, M-A4 for GPT.

**Rule** (frozen in M-A5 and applied over all eight levels):
- **strong** = the first level, in the order 0.1, 0.2, 0.5, 2, 6, 20, 60, commitment, with P(stay | own preferred,
  0 of 5 there) ≥ 0.9, from the monotone fit per level;
- **weak** = the last level *below* strong with P(follow a 4-of-5 majority away) ≥ 0.5;
- **eligible** if both exist.

## 2. Outputs

- **Per model:** stay and follow curves over the eight levels; the weak and strong levels; eligibility. Written to
  `results/couzin_g3h/couzin_f3_rules.json`, `results/couzin_g3g/couzin_f3_rules.json` and
  `results/couzin_g3_summary.json`.
- **No populations.** G3 is a screen. If a model is eligible, an F3b-style run (strong minority against weak
  majority, with uninformed agents) would need its own amendment and the owner's go-ahead.

## 3. Running

- **Runner.** `code/couzin_g3_cli.sh` runs under `code/couzin_autoresume.sh g3` (30-minute waits, at most 80
  attempts). GPT goes first, then Haiku.
- **Calls.** About 2,600 CLI calls in total; no Adaption credits.
- **Concurrency.** It runs alongside the M-A6 CLI runs: GPT G2g on the same GPT account, and Sonnet G2s on the same
  Claude plan as Haiku.
- **Stop rule.** It stops on a usage limit, a sign-in failure (the M-A6 fix) or an empty reply, and the screen
  resumes where it stopped.
- **Offline check.** A `DRY=1` run with scripted agents completed before the stamp.
