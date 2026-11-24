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
