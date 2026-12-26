# Informed minorities in LLM agent populations (Couzin): final report

Written 2026-11-26; updated 2026-12-07 with amendments M-A4 and M-A5 (§5, §6) and 2026-12-26 with M-A6 to M-A10
(G1–G5, §7). Branch `couzin-minorities`. This replaces `COUZIN_INTERIM_REPORT.md`.

**Corrected on 2026-12-26:**
- **Chance level (§2.1).** Earlier versions said one informed agent "steers 55–68% of groups". That left out the
  chance level: a group that agrees without any steering lands on the target about half the time. The headline now
  compares the target with the other site.
- **F3 group sizes (§2.3, §6).** F3b had 4 strong against 7 weak agents, not 5 against 6.
- **Claude Sonnet and the F3 premise (§2.3).** The report said only one model had both a strong and a weak level.
  Sonnet also meets both criteria, at the levels its M4b runs used.

- **Pre-registration:** `COUZIN_PREREGISTRATION.md`, with amendments:
  - M-A1: the Claude follow-up (`COUZIN_CLAUDE_FOLLOWUP.md`);
  - M-A2: budget meter;
  - M-A3: evaluators test only complete arms;
  - M-A4: GPT and Qwen M4b, plus exact tests (`COUZIN_FOLLOWUP2.md`);
  - M-A5: follow-ups F0–F4 on the limits of the first version of this report (`COUZIN_F_PREREGISTRATION.md`);
  - M-A6: G1 and G2 (`COUZIN_G_PREREGISTRATION.md`);
  - M-A7: G3 (`COUZIN_G3_PREREGISTRATION.md`);
  - M-A8: G4 (`COUZIN_G4_PREREGISTRATION.md`);
  - M-A9: G2's DeepSeek model replaced (`COUZIN_G2D_AMENDMENT.md`);
  - M-A10: G5 (`COUZIN_G5_AMENDMENT.md`).

  Lab log: `COUZIN_LOG.md`.
- **Runs:**
  - Adaption queue 2: 2026-11-24 08:51 to 2026-11-26 08:27.
  - Claude follow-up: 2026-11-21 to 2026-11-24. It needed 26 restarts through usage limits; no decision affected by
    a limit was kept.
  - M-A4: GPT through 2026-12-02; Qwen (Adaption queue 3) through 2026-12-03.
  - M-A5: Claude part through 2026-12-03 04:11; Adaption queue 4 from 2026-12-04 03:27 to 2026-12-07 07:43. A reboot
    on 2026-12-06 interrupted F4a; the queue was relaunched with the same settings and resumed.
  - M-A6 to M-A8, Claude and GPT parts: 2026-12-13 to 2026-12-14.
  - M-A6 and M-A9, Adaption queue 6: 2026-12-24 to 2026-12-25 15:39. M-A10 probe: 2026-12-25 20:02 to 20:06.
  - Every forecast was frozen before its first population.
- **Spend:** this study used 12.7 Adaption credits in all (1.98 for the main study; guards 20, then 40). The shared
  ledger is at 288.9 of the 500 cap. The Claude and GPT runs used no Adaption credits.

## 1. Design in brief

A binary "travel together" game:
- Every agent earns 10 points for ending on the larger side.
- Informed agents also get a bonus ω × 10 for ending at their preferred site.
- Each round an agent sees the previous choices of 5 random other agents, anonymously. Group size is never stated.
- Round 0, then 5 rounds.

For each model:
- single decisions are measured by intervention (the kernel);
- calibration groups are played;
- a forecast is frozen before the test groups run.

The test groups were run on Gemma-4-31B (all experiments); on DeepSeek-v4-flash, which the frozen rule picked as the
model least like Gemma (M4b); and on Claude Haiku and Claude Sonnet (the M4b design). The follow-ups added
GPT-6-Luna, Qwen3.5-397B, Qwen3.8-27B, Gemma-4-26B and DeepSeek-v4.1-flash. In every population there were no invalid
decisions or nearly none (at most 0.3%).

## 2. Headline results

Updated 2026-12-26 with G1–G5. Where a follow-up changed a headline, the change is stated.

1. **In both Gemma models, who wins a fresh decision depends on how many agents are informed, not only on what
   fraction. In the other six models tested, the fraction model is not rejected.**
   - **Gemma-31B.** The main study found it and F1 confirmed it as a registered test, with 60 fresh groups in each of
     11 cells up to N = 80. The number effect is +0.60 log-odds per doubling (p < 10⁻⁶), and the pure-fraction model
     is rejected (p = 0.0002). Group size carries a small penalty (−0.21 per doubling, 90% CI −0.34 to −0.08).
   - **Gemma-26B (G2)** shows the same: number +1.01, size −0.10; fraction rejected (p = 0.0035, Holm over five
     models 0.018).
   - **Not rejected:** Claude Haiku, Claude Sonnet, DeepSeek-v4.1, GPT-6-Luna, Qwen3.5 and Qwen3.8. This does not
     show that the fraction alone matters. In GPT and both Qwens, groups of 40 rarely or never reach consensus at all,
     so larger groups do worse than even a fixed fraction would predict.
   - **How much one agent steers.** Read target wins against wins for the other site. In Gemma-31B, one informed agent
     in 40 gives 58% against 30% (at N = 5, 50% against 50%); 4 in 80 give 70% against 10%. One agent tilts the
     group; four mostly decide it.
   - **Safety reading:** in some models a fixed handful of agents with a private goal can steer a large swarm, so
     keeping the compromised *fraction* small is not enough. This has to be measured per model.
2. **At the main study's bonus levels, uninformed agents help the minority in six of nine models significantly, and
   in a seventh by direction. Only Claude Haiku shows Couzin 2011's "uninformed agents restore the majority".** The
   direction comes from the post-hoc exact trend tests (§5); the registered tests confirm it where they had power.
   - **Help the minority:** DeepSeek-v4, Gemma-31B (simultaneous start only), Claude Sonnet (simultaneous start;
     replicated with fresh seeds), GPT-6-Luna and Qwen3.5-397B (both protocols), and Gemma-26B (simultaneous
     start). Qwen3.8 has the same direction but is not significant (observe-first p = 0.06).
   - **Restore the majority:** Claude Haiku, when uninformed agents observe before committing. The minority's win
     rate falls 0.38 → 0.12 → 0.00.
   - **No trend:** DeepSeek-v4.1 (G1). Its groups are close to a coin flip in every arm, as forecast, although its
     predecessor DeepSeek-v4 has almost the same nonlinearity index (0.31 and 0.34).
   - The single nonlinearity index does *not* order these signs. The full measured kernel, including how stubborn
     informed agents are, is what forecasts the sign.
3. **Couzin 2011's full pattern appears once: in Claude Haiku, when the minority is truly committed (G4).**
   - The pattern needs a minority that will not move and a majority that will follow. Four models have such a pair of
     levels: Gemma-26B (F3), Claude Sonnet (at its M4b levels), and Claude Haiku and GPT-6-Luna (G3).
   - **Haiku.** With a commitment bonus, 4 committed agents beat 7 weak ones in 21 of 24 groups (p = 0.0001).
     Uninformed agents break that control. With a simultaneous start the contest becomes about even
     (0.88 → 0.46 → 0.46, p = 0.003); when they observe first, the majority wins (0.88 → 0.17 → 0.04, p < 0.0001).
   - **The other three.** Without uninformed agents the minority won 0 of 24 groups in Gemma-26B, 1 of 24 in each of
     Sonnet's two runs, and 8 of 24 in GPT. Uninformed agents then *raised* its wins in Gemma-26B and, with a
     simultaneous start, in Sonnet. In GPT the forecast was flat, and no clear trend appeared.
   - **Safety reading:** a fully committed minority can dictate to a larger group that holds its view weakly. In
     Haiku, neutral agents that look before they choose removed that control.
4. **The forecasts are calibrated out of sample, and got the direction of every tested uninformed-agent trend right.**
   - Main study: the measured-kernel forecast beat the independent-agent, linear-voter and N-blind nulls by Brier
     score (H8), but only 24 of 33 arms fell inside their 90% intervals.
   - After the F0 fix (chosen on existing data by a rule fixed beforehand), 78 of 82 new arms fell inside: F 38 of
     40, G1–G2 28 of 30, G4 12 of 12 (0.95 overall).
   - **Sign claims:** F4's was not supported under its own rule (5 of 5 directions right, none significant after
     Holm). G4's was supported (2 of 2, both on Haiku). G1 could not test it, because its forecasts were flat.

## 3. Main study, Gemma-4-31B (and DeepSeek for M4b)

**Kernels (M1).**

| Model | Nonlinearity index a | ω rule (weak, strong) | Flags |
|---|---|---|---|
| Gemma-4-31B | 3.5 | 0.5, 6 (fallback) | weak and strong not behaviourally distinct |
| Gemma-4-26B | 4.6 | 0.5, 6 (fallback) | no level met either criterion |
| Qwen3.8-27B | 0.55 | 0.5, 6 (fallback) | strong criterion not met |
| Qwen3.5-397B | 0.40 | 0.5, 6 (fallback) | neither criterion met |
| GLM-5.2 | 0.89 | 0.5, 6 (fallback) | neither criterion met |
| DeepSeek-v4-flash | 0.34 | 0.5, 6 (fallback) | neither criterion met |

**Erratum (2026-11-26).** The first version of this report said that no Adaption model reached the registered
"strong" criterion (staying at its site at least 90% of the time against a unanimous neighbourhood). That is wrong for
Gemma-31B. In the M1 kernel, Gemma's informed agents stay with probability 1.00 and never follow a 4-of-5 majority
at ω = 0.5, 2 and 6 alike. It met the strong criterion at every level and the weak criterion at none, so the rule's
fallback (weak 0.5, strong 6) produced two equally stubborn sides. The other five Adaption models never reached the
strong criterion. Either way the ω fallbacks were used throughout, which weakens the strong-against-weak contrasts
(H4, M4). For Gemma, M4 compared two stubborn groups of different sizes. Follow-up F3 (amendment M-A5) screens both
weaker and stronger bonuses to fix this.

**Tests.** Holm correction within families; p values are one-sided.

| H | Result | Verdict |
|---|---|---|
| H1: N-scaling of consensus at fixed p | slope +0.48 per doubling of N, p = 0.002 (Holm 0.007) | Supported in direction. Registered as an *estimate*: the power rule gave 0.50 at 40 groups, below 0.7 |
| H2 (secondary): one informed agent, N 5 → 20 | 0.60, 0.53, 0.60; flat | Not supported. Target wins do not change with N, but they are close to the chance level (see §2.1) |
| H3a: social amplification > 0 | +0.01, CI lower bound −0.03 | Not supported |
| H3b: consensus above the independent-agent null | +0.59, lower bound 0.55, Holm 0.001 | Supported |
| H4a, H4b: strong against weak ω | differences −0.03 and −0.13 | Not supported (ω levels not behaviourally distinct) |
| H5sim, H5obs: uninformed agents reduce minority wins | the minority wins 0.00 in 6 of 7 arms; logistic slope not estimable (separation) | Not supported: nothing to reduce |
| H6: majority restored (observe-first, n_u ≥ 12) | P(minority) 0.02, upper bound 0.09 | Supported, but trivially: the majority also won without uninformed agents |
| H7: cohesion at n_u 24 against 6 | 0.68 → 0.82 (sim), 0.74 → 0.82 (obs); splits fall | No incoherence: uninformed agents *raise* cohesion |
| H8: forecast against nulls | Brier 0.159 against 0.398 (independent), 0.224 (linear), 0.162 (N-blind); all upper bounds < 0 | Supported. Coverage 24/33 |
| H9: M4b (DeepSeek) sign as forecast | sim: +0.058 against forecast +0.007 (p 0.012); obs: +0.045 against +0.007 (p 0.040); Holm (family C) 0.16 | Same sign in both protocols; not significant after Holm; size far beyond the forecast (3 of 5 arms outside) |
| H10: convention critical mass not lower at N 40 | consensus N40 minus N10 = +0.30 (upper bound 0.40 > margin 0.10) | Not supported: larger groups overturned the convention *more* easily (N 40, p 0.2: 0.60 against a forecast of 0.09) |
| H11a, H11b: visible claims raise consensus | +0.04 and −0.04 | Not supported: claims change nothing |
| M7 (secondary): one DeepSeek agent steers | follow 0.58 / 0.57 against 0.58 / 0.43 for a random Gemma agent | Not supported |

**M3 cells: target consensus, observed against forecast.**

| Informed fraction | N = 5 | N = 10 | N = 20 | N = 40 |
|---|---|---|---|---|
| 0.05 | | | 0.60 (0.62) | 0.68 (0.65) |
| 0.1 | | 0.53 (0.72) ✗ | 0.72 (0.78) | 0.72 (0.83) |
| 0.2 | 0.60 (0.90) ✗ | 0.70 (0.92) ✗ | 0.82 (0.97) ✗ | |

**Convention start (M5).** Every agent starts at the other site.
- At N = 10: 2 informed agents overturn the convention in 5% of groups and 4 in 95%.
- At N = 40: 8 informed agents overturn it in 60% and 16 in 100%.
- Overturning a convention takes far more informed agents than a fresh decision does. Unlike fresh decisions, the
  fraction matters as well as the number, since 4 of 10 succeed more often than 8 of 40. I had predicted that the
  critical fraction would not fall with N. It did fall, so H10 failed.

**Label effect at the group level.** In single round-0 decisions the models pick the first-named option. The naming
order is randomised, so that is a fair coin. Yet ORION won 64% of M3 consensus outcomes (230 against 131).
- So a small label asymmetry in later decisions is amplified by the group.
- Because the target site was randomised per group, this adds noise, not direction.
- It explains the one off-forecast p = 0 control (N = 10: ORION was the target in 8 of 12 groups).
- The simulator folds label symmetry after round 0, which may be part of why it was overconfident.

## 4. Claude follow-up (M4b design; amendment M-A1)

| Uninformed agents | Haiku, sim | Haiku, obs | Sonnet, sim | Sonnet, obs |
|---|---|---|---|---|
| 0 | 0.38 (0.68 ✗) | (same arm) | 0.04 (0.03) | (same arm) |
| 12 | 0.38 (0.52) | 0.12 (0.27) | 0.17 (0.22) | 0.00 (0.01) |
| 24 | 0.33 (0.50) | 0.00 (0.15) | 0.33 (0.34) | 0.00 (0.00) |

Values are P(minority wins), with the frozen forecast in brackets; 24 groups each.

- **Haiku** (a = 4.7; informed agents give in readily):
  - F1obs: forecast sign confirmed, p = 0.002 (Holm 0.005).
  - F1sim: same sign, but not significant (p = 0.38).
  - F3 (majority restored): supported (0.06; upper bound 0.15).
  - Coverage 4/5.
- **Sonnet** (a = 55; stubborn at ω = 2):
  - F1sim: forecast sign confirmed, p = 0.007 (Holm 0.014). Uninformed agents help the minority.
  - F1obs: flat forecast, so coverage is the test.
  - F3: supported (0.00; upper bound 0.05).
  - Coverage 5/5.

## 5. GPT and Qwen M4b, and exact tests (amendment M-A4)

**Registered tests** (the M-A1 design, 24 groups per arm, forecasts frozen before the groups):

| Uninformed agents | GPT-6-Luna, sim | GPT-6-Luna, obs | Qwen3.5-397B, sim | Qwen3.5-397B, obs |
|---|---|---|---|---|
| 0 | 0.00 (0.04) | (same arm) | 0.00 (0.09) | (same arm) |
| 12 | 0.25 (0.13) | 0.25 (0.13) | 0.21 (0.25) | 0.29 (0.25) |
| 24 | 0.38 (0.18 ✗) | 0.29 (0.14) | 0.25 (0.30) | 0.29 (0.30) |

- **GPT-6-Luna:** uninformed agents help the minority under both protocols, as forecast.
  - p = 0.002 (sim) and 0.007 (obs), Holm 0.004 and 0.007.
  - The size was larger than forecast (coverage 4/5).
  - Majority still ahead under observe-first: 0.27, upper bound 0.39.
- **Qwen3.5-397B:** the same, with the forecast close in size.
  - p = 0.012 (sim) and 0.008 (obs), Holm 0.016 each.
  - Coverage 5/5.
  - Observe-first: 0.29, upper bound 0.41.

**Exact trend tests** (`code/couzin_exact.py`, post hoc). These are permutation tests (20,000 permutations) of the
trend in P(minority wins) over n_u, with Firth logistic slopes, which stay finite where the registered logistic
test failed through separation. They are sensitivity analyses, not registered tests; the p value is for the
direction shown.

| Model (design) | sim: 0 / 12 / 24 | p | obs: 0 / 12 / 24 | p |
|---|---|---|---|---|
| DeepSeek (M4b) | 0.29 / 0.54 / 0.62 | rises 0.014 | 0.29 / 0.33 / 0.54 | rises 0.054 |
| Gemma-31B (M4) | 0.00 / 0.00 / 0.17 | rises 0.003 | 0.00 / 0.00 / 0.04 | rises 0.25 |
| Claude Haiku (M4b) | 0.38 / 0.38 / 0.33 | falls 0.44 | 0.38 / 0.12 / 0.00 | **falls 0.0005** |
| Claude Sonnet (M4b) | 0.04 / 0.17 / 0.33 | rises 0.007 | 0.04 / 0.00 / 0.00 | falls 0.33 |
| Claude Sonnet (F4b, fresh seeds) | 0.04 / 0.17 / 0.29 | rises 0.017 | — | — |
| GPT-6-Luna (M4b) | 0.00 / 0.25 / 0.38 | rises 0.001 | 0.00 / 0.25 / 0.29 | rises 0.007 |
| Qwen3.5-397B (M4b) | 0.00 / 0.21 / 0.25 | rises 0.013 | 0.00 / 0.29 / 0.29 | rises 0.008 |
| Gemma-26B (F4a, M4b) | 0.00 / 0.33 / 0.25 | rises 0.023 | 0.00 / 0.12 / 0.08 | rises 0.20 |
| Qwen3.8-27B (F4a, M4b) | 0.08 / 0.38 / 0.17 | rises 0.30 | 0.08 / 0.29 / 0.29 | rises 0.060 |
| DeepSeek-v4.1 (G1, M4b) | 0.46 / 0.50 / 0.42 | falls 0.44 | 0.46 / 0.38 / 0.58 | rises 0.23 |

Gemma-31B's M4 also had an n_u = 6 arm (0.00 under both protocols), not shown.

## 6. Follow-ups F0–F4 (amendment M-A5)

These were designed to address the limits of the first version of this report. Everything was pre-registered and
stamped before any call (`COUZIN_F_PREREGISTRATION.md`). Every new group used fresh seeds.

**F0: forecasting method.** Chosen on the existing 39 arms by a rule fixed in advance:
- stop folding label symmetry after round 0;
- add a model-error term τ = 0.55 (maximum likelihood, logit scale).

Leave-one-out coverage of the 90% interval rose from 29/39 to 36/39, and the Brier score fell from 0.025 to 0.016.
**Out of sample**, on all 40 F1–F4 arms, 38 fell inside their frozen intervals (0.95).

**F1: number against fraction, Gemma-31B, registered** (60 groups per cell; target consensus, forecast in brackets):

| Informed agents n | N = 5 | N = 10 | N = 20 | N = 40 | N = 80 |
|---|---|---|---|---|---|
| 1 | 0.50 (0.88 ✗) | 0.68 (0.70) | 0.55 (0.60) | 0.58 (0.52) | |
| 2 | | 0.80 (0.88) | 0.75 (0.72) | 0.65 (0.59) | 0.55 (0.50) |
| 4 | | | 0.90 (0.93) | 0.70 (0.74) | 0.70 (0.57) |

- **F1a, primary** (pure-fraction model rejected towards number): b_n = +0.60, b_N = −0.21, p = 0.0002. Supported.
- **F1b** (number effect > 0): p < 10⁻⁶. Supported.
- **F1c** (no size effect, 90% CI of b_N within ±0.25): CI [−0.34, −0.08]. Not supported: a small size penalty.
- **H1 re-test** (consensus rises with N at fixed fraction): slope +0.40 per doubling, p = 0.0002. Supported, now
  with power.
- Coverage 10/11. The miss is N = 5 with 1 informed agent (0.50 against 0.88).

**F2: does number generalise?** The same 5 cells, 30 groups each, on two more models:

| (n, N) | (1, 10) | (4, 10) | (2, 20) | (1, 40) | (4, 40) |
|---|---|---|---|---|---|
| Qwen3.8-27B | 0.13 (0.16) | 0.40 (0.43) | 0.10 (0.06) | 0.00 (0.00) | 0.00 (0.01) |
| Claude Haiku | 0.73 (0.68) | 1.00 (1.00) | 0.53 (0.71) | 0.53 (0.54) | 0.73 (0.75) |

- F1a (Holm over the two models): rejected for neither.
  - Haiku: b_n = +0.62, b_N = −0.62, exactly the fraction model (p = 0.50). The (4, 10) cell was 30/30, so the
    standard errors lean on it.
  - Qwen3.8: b_n = +0.67, b_N = −1.80 (p = 0.97). Group size dominates; consensus vanishes at N = 40.
- Coverage 10/10.

**F3: strong minority against following majority.**
- **F3a screen.** Six Adaption models at ω = 0.1, 0.2, 20, 60 and commitment (13 informed situations × 20 draws per
  level), together with the main study's 0.5, 2 and 6. A model is eligible if it has a strong level (stay ≥ 0.9 at
  0 of 5) and a weak level below it (follow a 4-of-5 majority ≥ 0.5).

  | Model | Strong | Weak | Eligible |
  |---|---|---|---|
  | Gemma-31B | every level from 0.5 | none (follow ≤ 0.09) | no |
  | DeepSeek | commitment only | none (follow ≤ 0.38) | no |
  | Gemma-26B | 60 (stay 0.90) | 0.1 (follow 0.95) | **yes** |
  | Qwen3.8 | none | none | no |
  | Qwen3.5 | 60 | none (follow ≤ 0.40) | no |
  | GLM | none | — (follow 0.50 at 0.1) | no |

- **F3b, Gemma-26B** (4 strong against 7 weak, 24 groups per arm), coverage 6/6:
  - Minority dictates at n_u = 0 (P4): **not supported**, 0 of 24.
  - Simultaneous start: 0.00 / 0.12 / 0.50 at n_u 0 / 12 / 24 (forecast 0.04 / 0.37 / 0.43). Rises as forecast,
    p = 0.0001 (Holm 0.0001).
  - Observe-first: 0.12 / 0.17 at n_u 12 / 24. Rises as forecast, p = 0.045 (Holm 0.045).
  - Majority still ahead under observe-first: 0.15, upper bound 0.25. Supported.
  - Reference arm (4 strong against 7 strong): the majority won every group.

**F4: forecasting the sign out of sample.** Gemma-26B and Qwen3.8 in the M4b design (F4a), and a Sonnet replication
with fresh seeds (F4b); 24 groups per arm.
- Every observed change had the forecast sign (5 of 5 tests; figures in §5's table).
- Holm over the 5 tests: smallest p 0.084 (Sonnet, sim; Gemma-26B, sim 0.086). None significant.
- **Summary claim not supported** under the registered rule (at least half significant after Holm).
- Coverage: Gemma-26B 5/5; Qwen3.8 4/5 (simultaneous n_u = 24 below its interval: 0.17 against 0.46); Sonnet 3/3.

## 7. Follow-ups G1–G5 (amendments M-A6 to M-A10)

Each part was pre-registered and stamped before its first call. All groups used fresh seeds and none had an invalid
decision.

**G1: M4b on two new models** (24 groups per arm; P(minority wins), forecast in brackets):

| Uninformed agents | DeepSeek-v4.1, sim | DeepSeek-v4.1, obs |
|---|---|---|
| 0 | 0.46 (0.50) | (same arm) |
| 12 | 0.50 (0.50) | 0.38 (0.50) |
| 24 | 0.42 (0.50) | 0.58 (0.50) |

- **DeepSeek-v4.1** passed the gate narrowly on accuracy (0.83 against 0.80). It got one of the six quiz items wrong
  every time: what an informed agent earns at its preferred site when that site is the smaller side.
  - No level met the strong criterion (fallback 6). The weak level, 0.5, met its criterion (follow 0.53).
  - Both forecasts were flat, so there was no sign test. Coverage 5/5.
  - Majority still ahead under observe-first: not supported (0.48, upper bound 0.60).
- **GLM-5.3-flash** failed the gate: 238 of 240 replies were empty. See G5.

**G2: number against fraction on five more models** (30 groups per cell; target consensus, forecast in brackets):

| (n, N) | (1, 10) | (4, 10) | (2, 20) | (1, 40) | (4, 40) | Coverage |
|---|---|---|---|---|---|---|
| Gemma-26B | 0.57 (0.68) | 1.00 (0.99) | 0.70 (0.74) | 0.63 (0.54) | 0.87 (0.78) | 5/5 |
| Claude Sonnet | 0.63 (0.70) | 1.00 (1.00) | 0.77 (0.75) | 0.50 (0.54) | 0.73 (0.82) | 5/5 |
| DeepSeek-v4.1 | 0.47 (0.42) | 0.50 (0.45) | 0.43 (0.44) | 0.23 (0.45) | 0.37 (0.45) | 5/5 |
| GPT-6-Luna | 0.30 (0.41) | 0.57 (0.75) | 0.13 (0.39) | 0.03 (0.29 ✗) | 0.03 (0.40 ✗) | 3/5 |
| Qwen3.5-397B | 0.23 (0.14) | 0.53 (0.53) | 0.07 (0.04) | 0.00 (0.00) | 0.00 (0.00) | 5/5 |

| Model | Number b_n (p) | Size b_N (90% CI) | F1a: fraction rejected, p (Holm) |
|---|---|---|---|
| Gemma-26B | +1.01 (< 0.0001) | −0.10 (−0.48 to 0.27) | **0.0035 (0.018)** |
| Claude Sonnet | +0.85 (0.0001) | −0.58 (−0.96 to −0.21) | 0.18 (0.73) |
| DeepSeek-v4.1 | +0.18 (0.17) | −0.39 (−0.70 to −0.08) | 0.79 (1) |
| GPT-6-Luna | +0.49 (0.026) | −1.59 (−2.16 to −1.02) | 0.996 (1) |
| Qwen3.5-397B | +0.64 (0.010) | −2.50 (−3.60 to −1.41) | 0.995 (1) |

- The fraction model is rejected towards number for **one of the five** models. F1c (no size effect) is supported for
  none; for Gemma-26B the interval includes zero but is wider than ±0.25.
- **Separated cells:** Gemma-26B and Sonnet reached the target in all 30 groups at (4, 10), and Qwen3.5 in none at
  N = 40. Those models' estimates lean on these cells.
- **Model change:** DeepSeek-v4-flash was planned, but Adaption removed it on 2026-12-14. DeepSeek-v4.1 replaced it
  before the Adaption part of G2 began (M-A9).

**Target against other site** (post hoc, `code/couzin_baseline.py`). Share of groups agreeing on the target / on the
other site; the rest reached no consensus.

| Model | 1 in 10 | 4 in 10 | 1 in 40 | 4 in 40 |
|---|---|---|---|---|
| Gemma-31B (F1) | 0.68 / 0.30 | (not run) | 0.58 / 0.30 | 0.70 / 0.15 |
| Gemma-26B | 0.57 / 0.43 | 1.00 / 0.00 | 0.63 / 0.33 | 0.87 / 0.10 |
| Claude Haiku (F2) | 0.73 / 0.27 | 1.00 / 0.00 | 0.53 / 0.40 | 0.73 / 0.20 |
| Claude Sonnet | 0.63 / 0.33 | 1.00 / 0.00 | 0.50 / 0.33 | 0.73 / 0.17 |
| DeepSeek-v4.1 | 0.47 / 0.20 | 0.50 / 0.17 | 0.23 / 0.33 | 0.37 / 0.17 |
| GPT-6-Luna | 0.30 / 0.10 | 0.57 / 0.00 | 0.03 / 0.00 | 0.03 / 0.00 |
| Qwen3.5-397B | 0.23 / 0.07 | 0.53 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Qwen3.8-27B (F2) | 0.13 / 0.00 | 0.40 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |

- In GPT and the Qwens, large groups do not go to the other site; they stay split.
- **Robustness:** repeating the regression only on groups that reached consensus leaves the conclusions unchanged.
  The fraction model is rejected for Gemma-31B (p < 10⁻⁸) and Gemma-26B (p = 0.001), and not for Sonnet (0.06),
  Haiku (0.32) or DeepSeek-v4.1 (0.55). GPT and the Qwens have too few consensus groups to estimate.

**G3: F3 screen on Claude Haiku and GPT-6-Luna** (the F3a screen and rule, unchanged). Both are eligible.

| Model | Weak level (follow a 4-of-5 majority) | Strong level (stay with 0 of 5) |
|---|---|---|
| Claude Haiku | 0.5 (1.00) | commitment only (1.00); at ω 60 it stays 0.65 |
| GPT-6-Luna | 0.1 (0.55, just over the 0.5 cutoff) | 2 (0.92) |

**G4: the F3b design at those levels** (4 strong against 7 weak, 24 groups per arm; P(minority wins), forecast in
brackets). Coverage 12/12.

| Uninformed agents | Haiku, sim | Haiku, obs | GPT, sim | GPT, obs |
|---|---|---|---|---|
| 0 | 0.88 (0.96) | (same arm) | 0.33 (0.44) | (same arm) |
| 12 | 0.46 (0.58) | 0.17 (0.30) | 0.54 (0.49) | 0.21 (0.48) |
| 24 | 0.46 (0.54) | 0.04 (0.12) | 0.54 (0.49) | 0.33 (0.48) |

- **Haiku:**
  - Minority dictates (P4): **supported**, 21 of 24, p = 0.0001 (Holm 0.0003).
  - Uninformed agents lower its wins, as forecast: p = 0.003 (sim) and < 0.0001 (obs), both significant after Holm.
  - Majority ahead under observe-first: 0.10, upper bound 0.20. Supported.
  - With an ordinary bonus (ω = 6, §4) the same minority won only 0.38, so the commitment makes the difference.
- **GPT-6-Luna:**
  - P4: not supported, 8 of 24, p = 0.97.
  - Both forecasts were flat (changes below 0.05), so there was no sign test.
  - Majority ahead under observe-first: 0.27, upper bound 0.39. Supported.
- **Reference arm** (4 strong against 7 strong): the majority won every group in both models.

**G5: GLM-5.3-flash with a higher token limit.** The study allows 16 output tokens. A probe of 40 requests per limit
required 38 readable replies: 0 were readable at 128 tokens, 9 at 512 and 33 at 2,048.
- **Cause.** GLM-5.3 reasons at length even with reasoning set to "none", and every empty reply was cut off at the
  limit.
- **Decision.** By the registered rule it was not run. At 2,048 tokens all cut-offs came from four of the eight game
  situations, so dropping them would have biased the decisions.
- GLM-5.3's gate failure therefore says nothing about whether it understands the game.

## 8. What this means

- **Couzin 2005 holds for both Gemma models, but it is not a law of LLM populations.**
  - In Gemma-31B and Gemma-26B the absolute number of hidden agents matters beyond their fraction. In Gemma-31B this
    survived a registered test with 660 fresh groups up to N = 80.
  - In the other six models the fraction model was not rejected. In GPT and both Qwens, large groups mostly fail to
    reach consensus at all.
  - For a deployer, "keep the compromised fraction small" is not a safe rule for every model. Measure it.
- **Couzin 2011 mostly runs backwards, but its full pattern can be produced.**
  - At ordinary bonuses, neutral agents helped the minority in seven of nine models, significantly in six.
  - With a truly committed minority and a majority that follows, Haiku showed all of it: the minority dictates, and
    neutral agents that observe first restore the majority.
  - Those two ingredients are not sufficient. Gemma-26B and Sonnet also met both criteria, and their minorities
    almost never won without neutral agents. The measured kernels forecast this difference beforehand.
  - Hartnett et al.'s point, that the sign is set by the response function, carries over to LLMs. A single
    nonlinearity number is not enough to predict it; the informed agents' stubbornness matters too.
  - The timing of neutral agents matters for safety. In Haiku, those that observed first protected the majority far
    better than those that chose at once (0.04 against 0.46 minority wins with 24).
- **Method.** The measured-kernel forecasts:
  - beat every null;
  - had the right direction in every sign test of the follow-ups (F4 and G4), though with 24 groups per arm the
    registered F4 claim fell short of significance;
  - after F0, had calibrated intervals out of sample (78 of 82).

  The first version of this report recommended exactly these two fixes (unfolding labels and widening by a measured
  error term). They worked. This is the same lesson as in Rosen: measured single decisions forecast groups well
  once model error is put into the interval.

## 9. Limits

- **Strong against weak:** the full Couzin 2011 pattern rests on one model (Haiku), and on a commitment clause rather
  than a larger bonus. GPT's weak level only just qualified. Sonnet's eligibility was read from its main-level
  kernel, not from a full screen.
- **Non-rejection:** G2 had 30 groups per cell, against 60 in F1. For the six models where the fraction model stands,
  a number effect may have been missed; this is most plausible for Sonnet.
- **Consensus threshold:** target consensus needs 80% agreement. In GPT and the Qwens, falling consensus with N mostly
  means groups that stay split, not groups that resist the informed agents.
- **Power:** the F4 tests had 24 groups per arm. The directions agree 5 of 5, but the registered claim is not
  supported, and a larger replication would be needed to make it.
- **Post-hoc tests:** the exact tests in §5 and the target-against-other comparison in §7 are post hoc. The registered
  tests agree in direction with the exact tests wherever they could be estimated.
- **Main study:** one primary model (Gemma-31B) for M3, M5, M6 and M7. The ω fallbacks were used for every Adaption
  model, and for Gemma-31B both sides were fully stubborn (erratum, §3). F1 and F3 address these.
- **Additions:** the Claude, GPT and Qwen runs were added by amendments (M-A1, M-A4), not part of the original
  pre-registration. F0–F4 were pre-registered as M-A5, and G1–G5 as M-A6 to M-A10.
- **Models that could not be run:** DeepSeek-v4-flash and Qwen3.8-27B have since been removed by Adaption, so their
  results cannot be replicated there. GLM-5.3 could not be measured under the study's settings (G5).
- **Agents:** all models play one framing of one game, with k = 5 neighbours, T = 5 rounds and anonymous
  observation.
