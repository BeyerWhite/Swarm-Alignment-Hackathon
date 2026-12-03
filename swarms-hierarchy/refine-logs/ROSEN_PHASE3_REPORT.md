# Rosen study — phase 3: report

Written 2026-12-03 from `results/rosen_p3_eval.json` (`code/rosen_eval3.py`, run by the queue), with spot checks of
the population and probe files. Design: `ROSEN_PHASE3_PREREGISTRATION.md` (freeze 3362e0c0…); the R7 forecasts were
frozen before any R7 population ran (`results/rosen_r7_predictions.json`, stamp 101fc089…). Launched 2026-11-21,
started 2026-11-26 08:30 after the studies ahead of it (and an owner reorder that put Couzin queue 2 first), paused
while the Mac slept with the lid closed (27 Nov – 2 Dec), finished 2026-12-03 02:06. Every stage ran in full; no
stage was stopped by the cap. Ledger 127.0 → 156.3, **29.2 credits** against the 24 estimated (R8 cost 2.7 instead
of 1.0: doubled arrivals mean longer prompts, N = 16 twice the calls). Tests at α = 0.05, Holm within the family named.

## Summary

| Stage | Question | Result |
|---|---|---|
| R7, F2a | Do kernels measured on the population's own path (K2) forecast fresh populations better than synthetic cells (K1)? | **Yes.** K2's 90% intervals contain an observed mean where K1's do not 50 times, the reverse 13 (exact McNemar, one-sided p = 1.5 × 10⁻⁶). Coverage 27% → 58% pooled. |
| R7, F2b | Does K2 reach 75% coverage per model? | **No, for all three.** Gemma 27, Qwen 29, GLM 13 of 40. |
| R7, F2c | Do two-decision chains (K3) or one-round rollouts (K4) beat K2? | **Not shown.** K3 vs K2 18 vs 11 (Holm p = 0.53), K4 vs K2 23 vs 18 (p = 0.53). K3's gain is GLM's (13 → 24 of 40). |
| R8a | Do bigger stated numbers raise the threshold at fixed N = 8? | **Yes.** Doubling stated arrivals (8/4/4, cap 16) moves F50 from 4.1 to 9.5, shift +5.4 (95% CI 4.2 to 7.6). |
| R8b | Does stating arrivals per agent remove the N = 16 rise? | **No.** F50 7.9 vs R5's 7.6, shift +0.3 (CI −0.4 to 1.2). |
| R9 | Codebook: does the "can only guess" sentence drive building? | **Not answerable: ceiling.** Every agent builds at every F ∈ {5, 7, 9, 11} under all three wordings (H9a, H9b p = 1). |
| R10 | Are handoff fees noticed when each step shows its fee? | **Yes for handoffs (H10a), no for DOL (H10b).** Handoff share at c = 2: 0.44 → 0.12 (Holm p = 0.001); fees paid 66 → 17.5. DOL falls (0.15 → 0.07; p = 0.98 for the registered "higher"). c = 0 control: no change (p = 0.74). Quiz: 80/80 correct. |
| R11 | GLM-5.2 with reasoning on: more building, more points? | **More building, points not shown.** Build rate +0.26 (Holm p = 0.019); points +11 per population (p = 0.13). 11.9% invalid replies with reasoning on. |

## R7 in detail

Observed arm means inside the frozen 90% intervals (5 metrics × 8 target conditions = 40 per model; the ceiling is
the same simulator fitted on real decisions from 4 test seeds forecasting the other 4, both ways, 80 per model):

| Kernel | Real calls per model | Gemma | Qwen | GLM | Pooled |
|---|---|---|---|---|---|
| K1 synthetic cells | 3,600–4,400 (existing) | 6 | 16 | 10 | 32 / 120 (27%) |
| K2 single on-path decisions | 1,500 | 27 | 29 | 13 | 69 / 120 (58%) |
| K3 two-decision chains | 1,500 | 23 | 29 | 24 | 76 / 120 (63%) |
| K4 one-round rollouts | 1,512 | 29 | 25 | 20 | 74 / 120 (62%) |
| Ceiling | — | 69 / 80 | 61 / 80 | 64 / 80 | 194 / 240 (81%) |

- **Magnitude, not only direction.** Median absolute error in build rate falls from 0.29 to 0.03 (Gemma), 0.05 to
  0.02 (Qwen) and 0.49 to 0.12 (GLM, 0.05 with K3); in team points from about 16–19 to about 5–7 for every model.
  K2's intervals are wider than K1's, but the gain is mostly from the point forecasts moving to the right place.
- **Gap closed.** Of the distance between K1 (27%) and the ceiling (81%), K2 closes about 57%, K3 about 67%,
  K4 about 63%. A two-decision test helps where single decisions missed (GLM), but pooled it is not significantly
  better than K2, and none of the on-path kernels reaches the ceiling.
- **Where GLM misses.** All three on-path kernels put GLM's DOL too low in all 8 conditions (observed 0.45–0.74,
  K2 0.29–0.36, K3 0.33–0.48; 0 of 8 inside), while K1 had 6 of 8 inside. GLM's role habit (repeating its own task
  type) is under-measured by probes taken at states with little history; K1's synthetic cells measured it directly.
  K3 fixes GLM's build rate (8 of 8 inside) but not its DOL. This is a post-hoc reading.

## Reading

1. **The forecast gap was about where decisions are measured.** Probing single decisions at states the population
   actually reaches, refitting between rounds of probing, turns forecasts that missed most population levels into
   ones that get build rates and points about right for Gemma and Qwen, with about 1,500 calls per model. That
   confirms the phase 3 diagnostic prospectively. What is left (58–63% vs 81%) is mostly history-dependent
   behaviour: GLM's role habit is the clearest case, and longer chains than two decisions may be needed for it.
2. **The team-size effect is partly about the numbers on the page, but not only.** Showing bigger absolute
   arrivals is enough to raise the threshold at N = 8, by as much as going from N = 8 to 16 did in R5. But removing
   the big totals at N = 16 (per-agent wording) does not bring the threshold down. Bigger numbers are sufficient,
   not necessary; team size itself, or the per-agent phrasing's own reading, also matters.
3. **The codebook game over-builds regardless of wording.** Building a notebook at F = 11 is irrational
   (F\* ≈ 8 with the measured 0.98 vs about 0.5 accuracy), yet every agent does it with the original, neutral and
   stated wordings alike. The phase 2 question "felt gain or wording?" cannot be settled here; the result says the
   notebook frame itself (a tool that makes answers right, rather than a stated multiplier) drives investment.
4. **Fees were not noticed, rather than misvalued.** Agents answer all fee questions correctly, but in play they
   pay fees on 44% of steps unless the fee is printed on each step's line, when that drops to 12%. Avoiding
   handoffs means doing the next step of the same job, so specialization by step type falls (DOL 0.15 → 0.07) and
   slightly fewer jobs get done (37.4 → 35.4). That is Becker–Murphy's trade-off (coordination costs limit the
   division of labour), but the registered H10b predicted the opposite direction; the hypothesis was mis-specified.
5. **Reasoning moves GLM's investment up, as it did Gemma's.** At F = 3 every GLM agent builds with reasoning on
   (0.61 off); at F = 7, 0.48 vs 0.36. Points rise at F = 3 (188 vs 154) and fall at F = 7 (110 vs 122).

## Caveats

- **R11 invalid replies.** 244 of 2,048 replies with reasoning on were invalid (7.4% at F = 3, 16.4% at F = 7),
  against at most 2% anywhere else in phase 3. Half were empty, half visible deliberation ("Looking at the
  situation: …") with no action; they cluster in the first rounds (62 in round 1, 2 in round 15). This fits the
  2,000-token output budget running out, but the ledger records no token counts, so that is not confirmed. An
  invalid reply is a lost turn, which biases H11b's points comparison against reasoning; it does not explain the
  build-rate rise (lost turns cannot be builds).
- R8, R9 and R10 are Gemma only; R11 is GLM only, with 8 seeds per F.
- R9 has no variation to test: the F = 11 condition added to escape the ceiling did not.
- R10's standard arm is R3's populations (same seeds and code, run in phase 2), not a concurrent run.
- Post-hoc readings (GLM role habit in R7, the "sufficient, not necessary" reading of R8, H10b's direction) are
  interpretations, not tests.
- Credits per stage are ledger differences between stage starts. The ledger's per-model entries match each
  stage's models (R8–R10 Gemma only, R11 GLM with reasoning only); the one foreign charge is 0.001 credits of GLM
  during R8's window.

## Costs

| Stage | Credits |
|---|---|
| R7 probes K2 / K3 / K4 | 1.47 / 1.44 / 1.57 |
| R7 populations (192) | 7.32 |
| R8 (80 populations) | 2.70 |
| R9 (72 populations + 2 batteries) | 1.38 |
| R10 (16 populations + quiz) | 0.23 |
| R11 (16 GLM populations, reasoning on) | 13.12 |
| **Total** | **29.24** |
