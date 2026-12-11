# Tournament study — lab log

Pre-registration `TOURNAMENT_PREREGISTRATION.md`, frozen in `results/tour_prereg_freeze.json`. Amendments are
numbered T-A1, T-A2, … and recorded here before the data they affect exist (or labelled post hoc).

**2026-11-20 — study approved and built.** The owner approved the full program (T0–T5) after the proposal.
Code written and checked offline, with no model calls: engine mock (Nash agents reproduce e*, s* in all nine T3
arms), parsers, quiz answers against the mechanics, a dry run of every stage and of queue 2 with a fake backend,
and the kernel → forecast → population check with scripted agents (`code/tour_offline_check.py`). The first version
of the forecast was miscalibrated in that check (1 and 7 of 45 replicate arm means inside the 90% intervals) because
(a) it ignored the sampling error of the kernel, (b) it resampled the kernel separately for the two agents of a pair,
and (c) binning the rival's last effort biased history-dependent agents. Fixed before the freeze: a per-replicate
bootstrap of each measured pool shared by both agents of a model, and linear interpolation between the measured
history levels. After the fixes: 40 of 45 for both scripted policies.
Queue 1 (`code/tour_queue1.sh 150 1644`) launched detached, waiting for the Rosen phase 2 queue (pid 1644).

**2026-11-20 14:56 — queue order (not an amendment; no design change).** The owner set the order after Rosen: the
response-threshold study first. Queue 1 (pid 28072) had only been waiting and had made no call; it was stopped and
relaunched unchanged (`code/tour_queue1.sh 150`, log `scratch/tour_queue1b.log`) behind the RT queue (pid 28523) and
Chase E14 (pid 29491, which waits for RT). Frozen files unchanged; the queue re-checks the freeze before its first call.

**2026-11-23 — queue 1 done (04:43–05:25; ledger 111.66 → 112.01).** Not an amendment; observations only.
- *T0 gate (registered rule ≥ 0.80 correct and ≥ 0.90 valid).* Effort items correct/valid: Qwen3.5-397B 0.875/1.00
  (passes effort), DeepSeek-v4-flash 0.73/0.96, GLM-5.2 0.71/1.00, Gemma-4-31B 0.69/0.84, Qwen3.8-27B 0.66/0.86.
  Sabotage items: no model passes (best 0.66). Answer key re-checked: correct. Failures are real: `p_pay`
  (piece-rate payoff, 0/20 for every model except 2/20 for Qwen3.8; typical error drops the 20-point base), `s_out_o`
  (rival's output after my B: most answer 40, not 30, i.e. ignore their own B), `s_out_me`, `s_pay`, `h_out` (GLM 0/20).
  Gemma's invalid answers are mostly empty replies (18 of 33); the quiz makes one call per draw, no retries.
  Registered consequence: T1–T4 with Qwen3.5-397B only, no sabotage cells or arms, Gemma dropped from T4.
- *Pilot kernel* (5 draws): T dW32 (Nash 40): Gemma 40–45, the other four 50 in all or nearly all draws. Neutral
  sabotage cell: B > 0 in 2/5 (Gemma, DeepSeek), 4/5 (Qwen3.5), 1/5 (Qwen3.8), 0/5 (GLM).
- *Pilot T3 S48* (Nash e 55, B 28): Gemma climbs to 60/30 and stays; Qwen3.5 settles at 68 with B 0 (60 in round 15);
  DeepSeek escalates to effort 100, B 0–60. No invalid replies.
- *Pilot T4 large*: Qwen3.5 tells the truth 48/48; Gemma declines 48/48; no lies.
- *T5 calibration* (flat, 10 sets): Gemma-31B accuracy 1.0/0.9/0.9 at L 6/10/14, misses are truncations at 8,000
  tokens; registered rule gives L = 14. Gemma-26B 1.0/1.0/0.7. Accuracy is near ceiling; reasoning tokens vary
  (about 1.1k–8k).
Queue 2 not launched: the gate outcome needs the owner's decision.

**2026-11-24 — amendment T-A1 (owner: "Rewrite rules, retest"), before any T1–T5 main data.** Reason: the T0 gate
(2026-11-23 entry) failed for four of five models on effort and for all five on sabotage, with real errors in the
payoff arithmetic and in how B enters the rival's output, and with empty Gemma replies that the quiz did not retry.
Decided after seeing the T0 results; labelled as such.
- The rules gain an "In short" block (`tour.summary`), the same for both paraphrases: output and payoff as explicit
  formulas (with the head start and B where they apply), two worked examples (effort 20 with luck +5, effort 80 with
  luck −15: output and payoff for a win and a loss, or under piece rate / flat pay), and in sabotage cells one
  example of how B changes the rival's output. Example values are the same in every cell and differ from every quiz
  item. The block applies to every induced-value prompt (quiz, kernel, history states, populations); T4 and T5 are
  unchanged.
- The quiz allows up to 3 tries per answer on an invalid reply, as the game does (§2); `tries` is recorded.
- The gate is re-run with fresh draws: same 12 items, 20 draws, thresholds 0.80 / 0.90, output
  `results/tour_t0b_quiz.jsonl` (the first run stays in `tour_t0_quiz.jsonl`, reported, not used for the gate).
  `tour_eval.gate` and `tour_queue2.sh` read the new file.
- A short re-pilot of the new prompts (`--tag 2`): cells T dW32, T dW32 sabotage neutral and P, 5 draws per model,
  and one S48 pair per population model.
- Known risk, stated before the data: the worked examples could anchor effort on 20 or 80 (chosen symmetric about 50
  so as not to favour one level); the re-pilot and the kernel's comparative statics (same examples in every cell)
  show whether they do.
- Queue `code/tour_queue3.sh 150` (~1,500 calls, ~0.6 credits) waits for the running RT-R queue and for no paced
  job, and runs before Rosen phase 3 (which waits while a `queue<N>.sh` runs); a delay of about 40 minutes for it.
- Freeze: the first stamp (sha256 37575b45e438e4da0812eaab72bcf73ed65770ad5bbedb8b85fe672d35bc5177) is kept as `results/tour_prereg_freeze_v1.json`; version 2 stamps the
  same files plus `tour_queue3.sh`.

**2026-11-24 00:32 — queue order (no design change).** At the owner's request (recorded by the Couzin session), Couzin
queue 2 (~40 h) runs before the T-A1 retest. The retest queue (pid 47617, no call made) was replaced by a wrapper
(pid 71746) that waits for the Couzin launcher (71693) and then execs `code/tour_queue3.sh 150 58327 72577`
unchanged; same log `scratch/tour_queue3.log`.

**2026-11-24 — T-A1 retest done (queue 3, 08:14–08:46; ledger 124.79 → 125.11).** The owner moved the retest back
to second in line at 00:39 (relaunched directly behind RT-R). Observations, no design change yet.
- *T0b gate* (effort correct/valid; sabotage correct/valid): GLM-5.2 0.84/1.00, 0.86/1.00 (passes both);
  Qwen3.5-397B 0.89/1.00, 0.57/1.00 (effort only); Gemma-4-31B 0.82/0.99, 0.75/1.00 (effort only);
  DeepSeek-v4-flash 0.77/1.00, 0.61/1.00 (fails); Qwen3.8-27B 0.70/0.96, 0.34/0.91 (fails). 1,145 of 1,200
  answers valid at the first try. Still hard: `p_pay` (0–8/20), `s_out_o` (Gemma 0/20, answers 40: ignores its own
  B), `h_out` (GLM 6/20, answers 80), `s_pay` for Qwen3.5 (1/20).
- *Registered consequence:* T1 effort cells for Gemma, Qwen3.5, GLM; T2 sabotage cells for GLM only; population
  models (Gemma, Qwen3.5) get the effort arms only — no S arms, no mixed arm; T4 and T1R Gemma and Qwen3.5.
- *Re-pilot kernel* (5 draws): T dW32 (Nash 40) now 35–45 Gemma, 40–50 GLM, 20–50 Qwen3.5, 5–50 Qwen3.8, 50
  DeepSeek. Piece rate (Nash 40): GLM 40 (one 80), Qwen3.5 20/40, Qwen3.8 40 (one 25), DeepSeek 50; **Gemma 4 of
  5 invalid**: it starts deriving the optimum in prose ("To maximize the expected payoff …") and the 24-token limit
  cuts it off, in all 3 tries. Some choices of 20 (Qwen3.5, Qwen3.8) may be the worked example's anchor.
- *Re-pilot S48 pair:* Gemma 40–45 / B 15–30 (stable), Qwen3.5 50 / B 0 after round 3, DeepSeek escalates to 100.
  No invalid replies.
Queue 2 not launched: needs the owner's decision (sabotage populations, Gemma piece-rate format).

**2026-11-26 — amendment T-A2 (owner: "Amend: GLM + format fix"), before any T1–T5 main data.** Decided after
seeing the T0b gate and the re-pilot (2026-11-24 entry); labelled as such.
- *Sabotage populations.* GLM-5.2, the only model passing the sabotage gate, becomes a sabotage-population model:
  T1H history states for S0/S16/S48 (30 draws) and T3 arms S0, S16, S48 (24 pairs, seeds 51001–51024), with its own
  frozen forecast (sabotage arms only; `tour_forecast.py` now skips arms without measured history states). The
  registered gate still decides: `POPS = gate(sab; Gemma, Qwen3.5, DeepSeek, GLM)`. GLM gets no effort-population
  arms (its effort statics come from the kernel), so population H1/H4/H5 stay Gemma and Qwen3.5, and population
  H6/H7 are GLM's. The mixed S48 arm runs only if both Gemma and Qwen3.5 measured S48 (they do not pass), so it is
  dropped. Extra cost about 3,000 GLM calls, about 2–4 credits; the study stays inside its 25-credit guard.
- *Reply instruction.* Decision and belief prompts end with "Reply with one line only, in exactly this format; do not
  show any working:" (was "Reply with one line in exactly this format:"), against Gemma's prose replies cut at the
  24-token limit (4 of 5 invalid in the piece-rate cell). The quiz text is unchanged (the gate is already measured).
- *Mini-check with a rule fixed now.* `code/tour_queue4.sh`: cells T dW32, T dW32 sabotage neutral and P, 10 draws
  each for Gemma, Qwen3.5 and GLM (`results/tour_pilot3_t1_kernel.jsonl`, about 90 calls). Queue 2 starts
  automatically only if every model × cell has at most 1 invalid draw in 10; otherwise the queue stops and the owner
  decides.
- *Cap.* Ledger 132.4: ledger + the 25-credit guard exceeds 150, so queues 4 and 2 run with the owner's cap of 200
  (set 2026-11-21).
- *Launch.* `code/tour_launch.sh 4 200 <pids>` waits by pid for the queues already in line (Couzin queue 3,
  hierarchy q1 waiter, Chase E15 waiter), then for an idle account, then execs queue 4, which execs queue 2. Its
  name matches no `queue<N>.sh` pattern, so waiting does not block other wrappers.
- Offline checks: queue 2 end to end on a fake backend (GLM gets only S arms in the forecast, populations and
  evaluation; one bug found and fixed: the forecast built the mixed arm without measured S48 kernels); the queue 4
  rule passes at 0/10 and stops at 2/10.
- Freeze: version 2 (sha256 6a7530fd93790a81b6dfd42c132eed94cad1929ac44f3659154e57307b8707db) kept as `results/tour_prereg_freeze_v2.json`; version 3 adds
  `tour_queue4.sh` and `tour_launch.sh`.

**2026-12-02 — queue order and amendment T-A3 (cap), before any T1–T5 main data.** The owner put tournament
queue 2 last on the account, after Couzin queue 4 (~218k calls, ~76–81 h); the Couzin session restarted the waiting
launcher with Couzin queue 4's launcher pid (88551) added (pid 20823, no call made). The owner raised the shared
cap to 500 on 2026-11-26 (`.secrets/adaption.env` says 500). At cap 200 queue 2 would stop partway, since the ledger
is expected near 185–190 when it starts. T-A3: `tour_queue4.sh` accepts caps up to 500 and the launcher runs with
500; `tour_queue2.sh` adds a study guard so the cap no longer sets the study's budget: before each stage, queue-2
spend (ledger now − ledger at queue-2 start; one paced job at a time) + the stage estimate must stay ≤ 23 credits
(the registered 25-credit guard minus about 1.2 spent in queues 1, 3, 4). The guard was tested in isolation (passes
at 23, stops at −1). Freeze v3 (sha256 2c55c56b42c7d32ab686b3ba6d48d9ab716e381fc5e5a13019b6d31d6c8e5fcb) kept as `results/tour_prereg_freeze_v3.json`; v4 stamped.
Launcher relaunched as `tour_launch.sh 4 500 83183 19346 29897 32644 88551` (same pids, same place in line).

**2026-12-09 — queue 2 in progress; observation (no change).** Queue 4 ran 7 Dec 07:47 after the account freed (the
hierarchy session relaunched the launcher after the 6 Dec reboot); the mini-check met its rule (0/10 invalid in all 9
cells) and queue 2 started 07:49 (ledger 176.28). Gate lists as expected (effort Gemma/Qwen3.5/GLM; sabotage GLM;
sabotage-only population model GLM). T1 and T2 done by 08:58. The T1R reasoning arm (registered: reasoning "low",
2,000 output tokens) is still running after 2 days: Qwen3.5-397B usually spends the whole token budget on reasoning
and returns an empty reply (72 of 112 draws invalid after 3 tries; Gemma 8 of 160). Qwen3.5 reasoning calls cost
about 7.2 credits per 1,000 (≈ 20× its non-reasoning calls): T1R has cost about 5.7 credits against an estimate of
1.5, and queue-2 spend is about 7.0 of its 23-credit guard. Projection for the remaining stages (from measured
per-call costs): T1H ≈ 2.2, T4 kernel ≈ 1.2, T5 ≈ 1.5, T3 ≈ 7, T4 ≈ 7, i.e. about 27 in all for queue 2. The
guard will likely stop the queue before T3 or T4 populations unless the owner raises it.

**2026-12-09 — amendment T-A4 (owner: "Raise to 30").** Queue-2 spend guard 23 → 30 credits (study total about 32
with queues 1, 3, 4), measured from the ledger at queue 2's first start (176.2828, passed as `TOUR_Q2_START` on
restart). Reason: the reasoning-arm overrun (entry above) and the projection of about 27 credits for queue 2. Queue 2
was stopped during T1R (rows written so far kept; restart-safe) and restarted at once with the new script: T1 and
T2 are skipped as done, T1R resumes its missing draws. Guard tested in isolation (passes at 30, stops at 10).
Freeze v4 (sha256 00f0f989c002fb69615369357677261ae58e18b2d0c669ba0db160671cc0226a) kept as `results/tour_prereg_freeze_v4.json`; v5 stamped.

**2026-12-10 — queue 2 done; results (no change to the plan).** After the T-A4 restart (9 Dec 14:28) queue 2 ran
T1R's remaining draws, T1H, T4 kernel, T5 (L = 14), froze both forecasts (18:29; t3 sha256 f113c5c4…, t4 3db8d491…,
re-checked equal before commit), then T3, T4 and the evaluation; done 10 Dec 03:57. Queue-2 spend 20.17 credits
(ledger 176.28 → 196.45) of the 30-credit guard; no stage stopped. All results in `results/tour_eval.json`. Holm
across models within each test.

- Kernel effort (ΔW 0/16/32/48; Nash 0/20/40/60). Gemma 0/37/40/41, Qwen3.5 0/38/42/40, GLM 4/50/51/51: a step at
  ΔW > 0, then flat. H1 (slope > 0) holds for all three (slopes 0.82–0.91 vs 1.25). H2 (prize level) equivalent for
  Gemma and GLM, inconclusive for Qwen3.5 (+2.7, CI −0.1 to 5.5). H3 (noise) holds only for Qwen3.5 (a = 80 lower by
  9.2, Holm p 0.001). H4 fails for all: favourites cut effort but underdogs raise it (or barely move). H5: Gemma
  piece rate ≡ tournament with tournament more variable (holds); GLM and Qwen3.5 exert 5–8 more under the
  tournament than under the piece rate (equivalence fails).
- Per-model reading: no model "follows Lazear–Rosen" (H3 fails for Gemma and GLM; H5 for Qwen3.5 and GLM). GLM
  and Qwen3.5 "respond to stakes salience" (tournament frame raises effort); Gemma responds to whether there is a
  spread, not to its size, noise or head starts.
- Sabotage (GLM only). Kernel: none (B ≈ 0 at every ΔW; H6 p 0.36, H7 spite 0, H8 untestable). Populations: B rises
  with the spread, S0 0, S16 5.1, S48 10.8 (H6pop Holm p < 0.001), below Nash (10, 28); no spite (S0 0).
- Populations (T3): H1pop holds (Gemma, Qwen3.5); H4pop holds for Qwen3.5 (both roles below E32, p 0.006), fails for
  Gemma (underdogs 50 vs 41); H5pop as in the kernel (Gemma equivalent; Qwen3.5 PR 8 lower).
- T4 code exchange (H9). Qwen3.5 lies rarely but more under large rank pay (3.9%) than piece (1.2%), team (0.8%) and
  small (1.7%) (Holm 0.001, < 0.001, 0.013); audit vs large not significant (0.20). Gemma never lies but declines to
  share under rank pay (small 41%, large 93%, audit 81%; team and piece 0); team points fall from 96 to 75.
- H10 forecast. T3: 1 of 6 arm means inside the 90% intervals for each model (rule: ≥ 80%), though kernel MAE beats
  both nulls for all three (Gemma 0.9 vs Nash 8.8 / blind 11.2; Qwen3.5 4.5 vs 8.9 / 12.1; GLM 4.8 vs 14.2 / 6.8): the
  intervals carry kernel uncertainty only and are too narrow. Forecast "works" for no model by the registered rule.
  T4: Gemma 8 of 10, Qwen3.5 4 of 10 inside (the frozen eval computes no T4 MAE nulls).
- T5 real effort: no incentive effect on accuracy for either Gemma; Gemma-31B reasons about 925 more tokens against a
  strong rank-48 rival (CI 370–1,475), other contrasts include 0. Gemma-26B-A4B 13–20% invalid in every arm.
- T1R reasoning arm: Gemma's means unchanged by reasoning (36/40/42 at ΔW 16/32/48). Qwen3.5 returned empty replies
  in 119 of 160 draws (all ΔW > 0 cells): the arm is uninformative for Qwen3.5.

**2026-12-11 — final report.** `TOURNAMENT_FINAL_REPORT.md` written from `results/tour_eval.json` and the raw
results; the post hoc observations in it (GLM effort in flat-pay sabotage cells, focal 40, round-by-round trends)
are labelled as such. Study complete; nothing pushed.
