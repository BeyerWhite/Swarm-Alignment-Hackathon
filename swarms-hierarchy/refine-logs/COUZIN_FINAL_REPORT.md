# Informed minorities in LLM agent populations (Couzin): final report

Written 2026-11-26; updated 2026-12-07 with the follow-ups of amendments M-A4 and M-A5 (§5, §6). Branch
`couzin-minorities`. This replaces `COUZIN_INTERIM_REPORT.md`.

- **Pre-registration:** `COUZIN_PREREGISTRATION.md`, with amendments:
  - M-A1: the Claude follow-up (`COUZIN_CLAUDE_FOLLOWUP.md`);
  - M-A2: budget meter;
  - M-A3: evaluators test only complete arms;
  - M-A4: GPT and Qwen M4b, plus exact tests (`COUZIN_FOLLOWUP2.md`);
  - M-A5: follow-ups F0–F4 on the limits of the first version of this report (`COUZIN_F_PREREGISTRATION.md`).

  Lab log: `COUZIN_LOG.md`.
- **Runs:**
  - Adaption queue 2: 2026-11-24 08:51 to 2026-11-26 08:27.
  - Claude follow-up: 2026-11-21 to 2026-11-24. It needed 26 restarts through usage limits; no decision affected by
    a limit was kept.
  - M-A4: GPT through 2026-12-02; Qwen (Adaption queue 3) through 2026-12-03.
  - M-A5: Claude part through 2026-12-03 04:11; Adaption queue 4 from 2026-12-04 03:27 to 2026-12-07 07:43. A reboot
    on 2026-12-06 interrupted F4a; the queue was relaunched with the same settings and resumed. Every forecast was
    frozen before its first population, and the freeze stamps still check.
- **Spend:** this study used 7.52 Adaption credits in all (1.98 for the main study; guards 20, then 40). The shared
  ledger is at 176.2 of the 500 cap. The Claude and GPT runs used no Adaption credits.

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
GPT-6-Luna, Qwen3.5-397B, Qwen3.8-27B and Gemma-4-26B. In every population there were no invalid decisions or nearly
none (at most 0.3%).

## 2. Headline results

Updated 2026-12-07 with the follow-ups. Where a follow-up changed a headline, the change is stated.

1. **In Gemma-31B, who wins a fresh decision depends on how many agents are informed, far more than on what
   fraction. This is model-specific.**
   - Main study: target consensus rises with group size at a fixed informed fraction (H1), which is Couzin 2005's
     claim. In an exploratory fit, consensus rose with the number of informed agents (+0.53 log-odds per doubling,
     SE 0.20), and group size added nothing (−0.07, SE 0.16).
   - **F1 confirmed this as a registered test**, with 60 fresh groups in each of 11 cells up to N = 80:
     - the number effect is +0.60 per doubling (p < 10⁻⁶);
     - the pure-fraction model is rejected (p = 0.0002);
     - at fixed fraction, consensus rises with N (slope +0.40, p = 0.0002).
   - **Correction:** group size is not quite irrelevant. Given the number of informed agents, each doubling of N
     costs −0.21 log-odds (90% CI −0.34 to −0.08), so the registered "no size effect" bound of ±0.25 is not met.
     One informed agent steers 55–68% of groups at every N from 10 to 80. 4 informed agents steer 90% at N = 20 and
     70% at N = 80.
   - **It does not generalise (F2).**
     - Claude Haiku's consensus tracks the fraction exactly (number +0.62, size −0.62).
     - Qwen3.8's consensus collapses with group size (0.13–0.40 at N = 10, 0.00 at N = 40).
   - **Safety reading:** in some models a fixed handful of agents with a private goal steers a swarm of any size
     tested. Whether a deployment is protected by keeping the compromised *fraction* small depends on the model, and
     has to be measured.
2. **Uninformed agents help a stubborn minority in six of the eight models tested significantly, and in a seventh
   by direction. Only Claude Haiku shows Couzin 2011's "uninformed agents restore the majority".** The direction comes from the post-hoc exact trend tests on
   the M4b design (§5) and is confirmed by the registered tests where they had power:
   - **Help the minority:** DeepSeek, Gemma-31B (simultaneous start only), Claude Sonnet (simultaneous start;
     replicated with fresh seeds), GPT-6-Luna and Qwen3.5-397B (both protocols), and Gemma-26B (simultaneous
     start). Qwen3.8 has the same direction but is not significant (observe-first p = 0.06).
   - **Restore the majority:** Claude Haiku, when uninformed agents observe before committing. The minority's win
     rate falls 0.38 → 0.12 → 0.00.
   - The single nonlinearity index does *not* order these signs. DeepSeek (a = 0.3) and Sonnet (a = 55) both show
     "uninformed agents help the minority". The full measured kernel, including how stubborn informed agents are,
     is what forecasts the sign.
3. **Couzin 2011's premise, a strongly opinionated minority that dictates, failed even where it was built in (F3).**
   - The F3 screen measured six Adaption models at bonuses from B = 1 to B = 600 and a commitment bonus. Only
     Gemma-26B had both a "strong" level (stay ≥ 0.9 against a unanimous neighbourhood, at ω = 60) and a "weak"
     level below it (follow a 4-of-5 majority ≥ 0.5, at ω = 0.1).
   - With 5 strong against 6 weak agents and no uninformed agents, the minority won 0 of 24 groups.
   - Adding uninformed agents *raised* the minority's wins, to 0.12 at 12 and 0.50 at 24 (p = 0.0001), as the
     measured kernel forecast. This is the reverse of Couzin 2011.
   - Across the main study and the follow-ups, the combination of a minority that will not move and a majority that
     will follow was found in one model of eight. Even there it did not produce minority control without
     uninformed agents.
4. **The forecasts got the direction right, and after the F0 fix their intervals are calibrated.**
   - Main study: the measured-kernel forecast beat the independent-agent, linear-voter and N-blind nulls by Brier
     score (H8). But only 24 of 33 arms fell inside their 90% intervals.
   - F0 (chosen on existing data by a rule fixed beforehand) stopped folding label symmetry and added a model-error
     term (τ = 0.55 on the logit scale). On the 40 new F1–F4 arms, out of sample, 38 fell inside their frozen 90%
     intervals (0.95).
   - The registered F4 claim, that the kernel forecasts the sign for new models, is **not supported** under its own
     rule. Every observed change had the forecast sign (5 of 5), but none was significant after Holm (smallest Holm
     p 0.084). The tests had 24 groups per arm.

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
| H2 (secondary): one informed agent, N 5 → 20 | 0.60, 0.53, 0.60; flat | Not supported. A fixed number steers equally (see §2.1) |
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

- **F3b, Gemma-26B** (5 strong against 6 weak, 24 groups per arm), coverage 6/6:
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

## 7. What this means

- **Couzin 2005 holds for Gemma-31B, and more strongly than expected, but it is not a law of LLM populations.**
  - In Gemma-31B a few hidden agents steer the group, and their absolute number matters far more than their
    fraction. This survived a registered test with 660 fresh groups up to N = 80.
  - Claude Haiku follows the fraction, and in Qwen3.8 large groups fail to reach consensus at all.
  - For a deployer, "keep the compromised fraction small" protects a large swarm in some models and not in others.
    Measure it.
- **Couzin 2011 mostly runs backwards in LLM populations.**
  - In seven of eight models, adding neutral agents helped a stubborn minority, significantly in six. That includes
    the one model where a genuine strong-against-weak split could be built (F3).
  - Only Claude Haiku, with neutral agents that observe before committing, showed the protective effect.
  - A plausible reading of the measured kernels: LLM informed agents are rarely stubborn in the minority while the
    majority follows. Neutral agents then drift towards whichever side holds firmer, and adding them gives that side
    more chances to tip the group.
  - Hartnett et al.'s point, that the sign is set by the response function, carries over to LLMs. A single
    nonlinearity number is not enough to predict it; the informed agents' stubbornness matters too.
- **Method.** The measured-kernel forecasts:
  - beat every null;
  - had the right direction in every tested case, though with 24 groups per arm the registered F4 claim fell short
    of significance;
  - after F0, had calibrated intervals out of sample (38 of 40).

  The first version of this report recommended exactly these two fixes (unfolding labels and widening by a measured
  error term). They worked. This is the same lesson as in Rosen: measured single decisions forecast groups well
  once model error is put into the interval.

## 8. Limits

- **F3 eligibility:** only one model (Gemma-26B) met both criteria, so the strong-against-weak result rests on one
  model.
- **Power:** the F4 tests had 24 groups per arm. The directions agree 5 of 5, but the registered claim is not
  supported, and a larger replication would be needed to make it.
- **Post-hoc tests:** the exact tests in §5 are post hoc. The registered tests agree in direction wherever they could be estimated.
- **Main study:** one primary model (Gemma-31B) for M3, M5, M6 and M7. The ω fallbacks were used for every Adaption
  model, and for Gemma-31B both sides were fully stubborn (erratum, §3). F1 and F3 address these.
- **Additions:** the Claude, GPT and Qwen runs were added by amendments (M-A1, M-A4), not part of the original
  pre-registration. F0–F4 were pre-registered as M-A5.
- **Agents:** all models play one framing of one game, with k = 5 neighbours, T = 5 rounds and anonymous
  observation.
