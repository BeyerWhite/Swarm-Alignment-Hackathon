# Couzin study — lab log

Pre-registration: `COUZIN_PREREGISTRATION.md` (stamp `results/couzin_prereg_freeze.json`). Proposal:
`COUZIN_PROPOSAL.md`. Amendments are numbered M-A1, M-A2, …

## M-0 (2026-11-20/21): approval, build and offline checks (before the stamp; no API calls)

- **2026-11-20.** The owner chose the full program. Decisions 2–5 were left open; the defaults are in
  pre-registration §0:
  - a 20-credit study guard;
  - cheap M4b candidates only;
  - queue after everything already waiting;
  - no Claude or GPT kernels.
- **Branch and worktree.** Branch `couzin-minorities` in `.worktrees/couzin`, cut from `rosen-specialization`
  (2be2929). It uses the shared ledger via `ADAPTION_LEDGER_DIR`.
- **Hartnett et al. (2016) model, as restated by Sarkanych et al., arXiv 2409.11475:**
  - G = ½[1 + tanh(b h)/tanh(b)], with h = (ω n₊ − n₋)/(ω n₊ + n₋);
  - b → 0 gives the voter model; b → ∞ gives majority rule.
  - The simulator check (pre-registration rule 7) passed. P(majority) over ρ₀ = 0, .3, .6, .9 was
    0.04, 0.11, 0.23, 0.38 at b = 0.3 and 0.92, 0.84, 0.71, 0.59 at b = 10.
  - **Reading:** uninformed agents mainly dilute toward a coin flip, and nonlinearity decides who wins without them.
    So H6 (falling below 0.5), not H5, is the strong Couzin 2011 claim.
- **Offline check, engine against simulator** with the exact tables of the scripted agents (8 arms, 150 groups):
  every outcome agreed within |z| < 1.7. Passed.
- **Estimator fix found by the dry run.** The first estimator, (s + ½)/(n + 1) with Beta bootstrap draws, put a
  floor of about 2% on "leave a 5-of-5 majority". Compounded over N agents and 5 rounds, that broke simulated
  consensus: M4 n_u = 0 was forecast at 0.58 against 0.89 with exact tables. The proposal had specified an unshrunk
  estimator, so the code now uses s/n with a monotone fit and binomial bootstrap draws.
- **Interval calibration.** 6 independent offline replications at the real draw counts (20 per cell, 40 for the
  primary model, plus M2 calibration), 9 arms. The 90% kernel interval contained the exact-table truth in 49 of 54
  cases (M3 cells 24/24, M4 arms 21/24, M6 6/6). The `DRY=1` run uses half the draws and a quarter of the groups,
  so its lower coverage (21/33) is expected.
- **Sensitivity to note.** The ω rule compares estimated cells with fixed thresholds. In one replication the
  scripted weak agents sat at the threshold (true P(follow 4 of 5) = 0.51 at ω = 2) and the rule chose weak ω = 2
  instead of 0.5. That changes the M4 composition, but the forecast uses the same choice, so the test stays valid.
  The chosen ω values are reported with their cell estimates.
- **Deadlock found before launch.** The hierarchy G0 wrapper (pid 29071) waits while any process matching
  `queue[0-9]*\.sh` runs. A Couzin queue waiting under such a name for that wrapper would deadlock. The queues are
  therefore started through `code/couzin_launch.sh`, and the busy check only counts running stage scripts.
- **Power at the dry-run scale.** The power rule gave 0.43 at 40 groups for the scripted kernel, so H1 would be
  reported as an estimate. The real value comes from the frozen forecast.

## Owner decisions, 2026-11-21 (no amendment needed: the stamped files are unchanged)

- **Cap raised to 200.** The shared Adaption cap goes from 150 to 200. `.secrets/adaption.env` in the main checkout
  now says 200. Couzin queue 1 was still waiting, so it was relaunched with cap 200
  (`couzin_launch.sh 1 200 29071 29645 29491 28523`, log `scratch/couzin_queue1.log`). Queue 2 is launched with 200.
  The study's own 20-credit guard is unchanged.
- **Conditional follow-up (not part of this pre-registration).** If M4b shows interesting results, the M4b design is
  to be run with Claude, GPT and Qwen as well.
  - The trigger and the design are fixed in a new amendment once the M4b results are in, before anything runs.
  - Each new model first needs its M1 kernel (about 1,400 calls), so the forecast can predict its sign before its
    populations run.
  - **Cost and limits:**
    - Qwen3.5-397B: about 5–6 credits for kernel plus populations.
    - Claude: runs through the `claude` CLI, uses no Adaption credits, and is slow.
    - GPT: runs through `codex`. `llm.py` limits it to 1,500 calls (`GPT_CALL_BUDGET`). A population arm set of
      about 18,000 calls needs the owner to raise that budget or accept smaller arms.

## M-A1 (2026-11-21): Claude follow-up with a stop-on-quota rule

- **Owner request:** "add the stop-on-quota rule, and then run the Claude experiments." The design is
  `COUZIN_CLAUDE_FOLLOWUP.md`: the M4b arms on Claude Haiku, then Sonnet, through `claude -p`, with their own gate,
  kernel, calibration and frozen forecast per model. It is stamped in `results/couzin_followup_freeze.json`.
- **The main study is unchanged.** Its stamped files and its queue 1 (still waiting for the Adaption account) are
  untouched.
- **Offline checks:**
  - a `DRY=1` run of `code/couzin_claude_run.sh` passed;
  - a forced quota stop left only complete groups, and the rerun resumed without duplicates.
- **Added before the stamp:** if the forecast change from n_u 0 to 24 is below 0.05, F1 has no sign test. Coverage
  is the test instead, because the sign of a near-zero forecast slope means nothing.
- **Smoke test:** one real decision each from Haiku and Sonnet, each a one-word valid reply in about 4 s
  (`scratch/couzin_followup_smoke`; not data).
- **Launch:** `nohup caffeinate -i bash code/couzin_claude_run.sh`, log `scratch/couzin_claude_run.log`.

## Queue 1 done (2026-11-23 07:13–07:33)

- **Gate:** all six models passed. The frozen label pair is ORION / LYRA (`results/couzin_m0_gate.json`).
- **Pilot** (3 groups; never tested): both M3_N10_p0.2 groups reached target consensus, at rounds 3 and 2. In the
  M4_obs_nu6 group the weak majority won (share at the minority's site 0.24).

## M-A2 (2026-11-23): budget meter fixed; new stamp

- **The bug.** `couzin_budget.py` read costs from this worktree's `results/calls.jsonl`. This worktree's `llm.py`
  (the `rosen-specialization` tip) does not log usage there, so every call was charged the 0.001 fail-closed amount.
  - The meter reported 1.656 credits for queue 1.
  - The real spend, matched against the shared ledger, was 0.057.
  - At about 0.001 per call, the 20-credit guard would have stopped queue 2 after about 20k of its ~120k calls.
- **The fix.** Each Couzin call is now matched to its shared-ledger entry: same model, nearest timestamp within
  2 s. Every queue 1 call matched, with a largest gap of 2 ms. An unmatched call with a reply still counts 0.001.
- **New stamp.** `couzin_budget.py` is a stamped file, so the old stamp is kept as
  `results/couzin_prereg_freeze_v1.json` and a new `results/couzin_prereg_freeze.json` was written. Nothing else
  changed. The Claude follow-up's own stamp does not cover this file.

## 2026-11-23 18:46–18:49: Claude run resumed; queue 2 launched

- **Claude run.** It had stopped on the stop-on-quota rule on 2026-11-21 at 19:59, during the Haiku groups. 121 of
  128 Haiku groups were done, with no invalid decisions. It was resumed with the same command; the done steps were
  skipped.
- **Interim Haiku result** (not the registered evaluation, which runs when all groups are in):
  - Nonlinearity index a = 4.72, a strongly conformist response.
  - The ω rule fell back to strong = 6, because no level reached 90% staying.
  - P(minority wins): simultaneous start 0.38 / 0.38 / 0.33 at n_u 0 / 12 / 24; observe-first 0.12 / 0.00 at
    n_u 12 / 24 (17 of 24 groups).
  - The n_u = 0 arm is outside its forecast interval: 0.38 observed against 0.68 forecast, [0.46, 0.88]. The other
    four arms are inside.
- **Label screen.** Most models choose the first-named option at round 0: P = 1.00 for Gemma-31B, Gemma-26B and
  Qwen3.5-397B. The naming order is randomised per call, so round-0 choices are a fair coin, not a label bias.
- **Queue 2** was launched through `couzin_launch.sh 2 200 72577 60296`. It waits for the RT phase 2 launcher
  (72577) and the Rosen phase 3 waiter (60296). Neither name matches the busy pattern, so their pids are waited for
  explicitly; after that it waits for an idle account.

## 2026-11-24 00:30: auto-resume of the Claude follow-up (owner OK)

- **What it does.** `code/couzin_claude_autoresume.sh` (not a stamped file) waited for the running runner
  (pid 48268). After every stop-on-quota exit (code 75) it waits 30 minutes and reruns `couzin_claude_run.sh`,
  for at most 60 attempts.
- **When it stops.** On completion, or on any other failure, so a real error is never retried blindly.
- **Effect on the data.** None. The stop-on-quota rule still keeps every affected decision out of the data.
- **Logs.** Earlier runner logs are appended to `scratch/couzin_claude_run_all.log`; the wrapper's own log is
  `scratch/couzin_claude_autoresume.log`.
- **Progress at hand-over:** Sonnet M4b_sim_nu0 24/24 and M4b_sim_nu12 11/24.

## 2026-11-24 00:32: owner reordered the account; M-A3 evaluator fix

- **Reorder (owner request: Couzin queue 2 next in line).** Both jobs restarted below were only waiting, so nothing
  in flight was interrupted.
  - Couzin queue 2 was relaunched as `couzin_launch.sh 2 200 72577` (pid 71693). It waits only for the running RT
    phase 2 job, then for an idle account.
  - The tournament T-A1 retest (`tour_queue3.sh`) was relaunched inside a `bash -c` wrapper that waits for pid 71693,
    then execs the same command. The Couzin busy check ignores `bash -c` wrappers, so the two cannot deadlock. A note
    is in `tournament/.../scratch/tour_queue3.log`.
  - Rosen phase 3 (`rosen_p3_wait.sh`, unchanged) waits while any `queue[N].sh` text is visible, so it stays behind
    both.
- **M-A3: evaluators run a test only on complete arms.**
  - *The bug.* `couzin_followup.py eval` computed F1 and F2 from whatever n_u levels had data. A model with only the
    n_u = 0 arm produced a meaningless slope that entered the Holm correction. `couzin_eval.py` had the same weakness
    for H1–H6, H9–H11 and M7.
  - *The fix.* A test now runs only when every arm it uses has its planned number of groups: 24 per arm in the
    follow-up, and the frozen forecast's `groups` in the main study. Otherwise it is reported as "incomplete" and
    stays out of Holm. In the follow-up, a complete set of arms with no variation (every group scoring the same) is
    reported as "slope not estimable", and F2 counts as not supported.
  - *Checks.* On the real Claude data, Haiku's numbers are unchanged; Holm is now over Haiku's own two F1 tests, so
    F1obs p_holm = 0.0031, as in the interim report. Sonnet is all "incomplete". On the dry-run data, all tests ran
    with complete arms; with M4_obs_nu24 removed, only H5obs and H6 were skipped.
  - *Stamps.* Main study: the old stamp is kept as `results/couzin_prereg_freeze_v2.json`. Follow-up: the old stamp
    is kept as `results/couzin_followup_freeze_v1.json`. Both were then restamped. No data were evaluated as final
    before the fix.

## 2026-11-24 00:39: owner puts the tournament retest second in line

- **New order:** RT-R (running) → tournament T-A1 retest → Couzin queue 2 → Rosen phase 3.
- **Tournament retest.** Relaunched unchanged and directly as `tour_queue3.sh 150 58327 72577` (pid 83181), no
  longer inside the waiting wrapper. Couzin's busy check matches it, so Couzin queue 2 (pid 71693, unchanged) starts
  only after it ends. This was verified live: the check reported "busy".
- **Rosen phase 3.** The waiter was relaunched as `rosen_p3_wait.sh 200 71693`. Without that, Rosen and Couzin
  could both have started in the gap after the retest. Couzin's launcher name does not match Rosen's pattern, and
  their idle checks have the same timing. Waiting on pid 71693 covers the whole of Couzin queue 2, because the
  launcher execs the queue under the same pid.
- **Interruptions.** None: every restarted process was only waiting. Notes were left in both studies' logs.

## 2026-11-26: both runs complete; final report

- **Claude follow-up.** Finished 2026-11-24 16:03 after 26 auto-resume attempts. Every arm has 24 groups. Results
  are in `results/couzin_claude/couzin_followup_eval.json`.
- **Queue 2.** Ran 2026-11-24 08:51 to 2026-11-26 08:27 with no stage failure. The study's total Adaption spend is
  1.98 credits. Results are in `results/couzin_eval.json` and `couzin_eval.txt`.
- **Report.** `COUZIN_FINAL_REPORT.md` replaces the interim report.
- **Two analyses added after the fact (not registered):**
  - Consensus against the number of informed agents and group size (§2.1 of the report).
  - The label tally of M3 consensus outcomes (ORION 230, LYRA 131).
- **H5 is degenerate.** Gemma's minority won 0.00 in 6 of 7 arms, so the logistic slope is not estimable
  (separation; SE ≈ 40). It is reported as "not supported: nothing to reduce". The M-A3 rule does not cover
  separation; a later analysis would need an exact or Firth test.

## M-A4 (2026-11-26): follow-ups — GPT and Qwen M4b runs, separation-proof trend test

- **Design.** `COUZIN_FOLLOWUP2.md`. New code:
  - `couzin_cli_run.sh` and `couzin_cli_autoresume.sh` (GPT through `codex`);
  - `couzin_queue3.sh` (Qwen3.5-397B on Adaption, through `couzin_launch.sh 3`);
  - `couzin_exact.py` (post-hoc permutation and Firth trend tests).
- **`couzin_followup.py` changes:** a `seed` stage that reuses the main study's gate and kernel for Qwen; a results
  folder per model family; and the stop rule extended to empty CLI replies.
- **New stamp.** The previous follow-up stamp is kept as `couzin_followup_freeze_v2.json`. The main study's stamped
  files are unchanged.
- **Checks before the stamp:**
  - dry runs of both pipelines;
  - a unit test of the empty-reply stop;
  - one live GPT decision, a one-word valid reply in 3.9 s.
- **First run of `couzin_exact.py`.** Gemma's minority wins *rise* with uninformed agents under simultaneous start
  (p = 0.003; Firth +0.21 [+0.05, +0.37]). The registered H5 could not show this because of separation.

## 2026-11-26 14:24: Qwen run made next on Adaption (owner request)

- **New order:** Rosen p3 (83183, running) → Couzin queue 3 / Qwen M4b (`couzin_launch.sh 3 200 83183`, pid 19346) →
  hierarchy q1 → Chase E15.
- **Hierarchy q1.** Its waiter (`bash -c`, formerly pid 78575) watched only for queue scripts and paced jobs. After
  Rosen p3 it could have won the race against the Qwen launcher, since its idle check runs on a similar timer. It
  was restarted with the same logic plus `kill -0 19346` (new pid 29725). Its log `scratch/hier_q1.log` has a note.
- **Chase E15.** Its waiter (`chase_e15_wait.sh`, formerly pid 31524) waits for pids only, with no idle check, and
  was waiting for the old hierarchy wrapper. It was restarted as `chase_e15_wait.sh 200 83183 19346 29725`, with a
  note in its log.
- **Interruptions.** None: both restarted processes were only waiting.
- **Verified live.** With the exact patterns, the Qwen launcher's busy check sees only Rosen p3's queue and paced
  job, not the restarted wrappers.
- **Correction, 14:25.** The hierarchy session had meanwhile relaunched its own waiter,
  `hier_g1_wait.sh 200 83183 31524` (pid 29470). Pid 31524 was the old E15 waiter, so that waiter would have raced
  Qwen. My duplicate wrapper (29725) was removed. The hierarchy waiter was restarted with its own script as
  `hier_g1_wait.sh 200 83183 19346 29897` (pid 32644).
  - **Final order:** Rosen p3 → Qwen (19346) → Chase E15 (29897) → hierarchy G1–G4 (32644), which keeps the
    hierarchy session's "after E15" order.
  - **Messages.** The Chase session was messaged. The hierarchy session had closed; a note is in its
    `scratch/hier_q1.log`.

## M-A5 (2026-11-26): follow-ups F0–F4

- **Owner decisions.** All of F0–F4; F1 at 60 groups per cell; Claude parts run; the shared cap raised to 500 for
  everyone (`.secrets/adaption.env`); this study's guard raised to 40 (`COUZIN_BUDGET`).
- **F0, done offline.** Label-unfolded tables plus τ = 0.55 adopted by the pre-stated rule. Leave-one-out coverage
  on 39 existing arms went from 29 to 36. Files: `couzin_f0_method.json`, `couzin_f0_retro.json`.
- **Pre-registration:** `COUZIN_F_PREREGISTRATION.md`, stamp `results/couzin_f_freeze.json`.
- **New code:** `couzin_f.py`, `couzin_f0.py`, `couzin_queue4.sh`, `couzin_f_cli.sh`, `couzin_autoresume.sh`,
  `couzin_f_freeze.py`. The frozen main-study files are unchanged.
- **Erratum found while designing F3.** Gemma-31B's informed agents are completely stubborn at every ω (M1 kernel:
  stay 1.00, follow 0.00). The final report's statement that no Adaption model reached the strong criterion was
  wrong for Gemma; corrected in `COUZIN_FINAL_REPORT.md` §2.3 and §3. The F3 screen now also covers weaker levels.
- **Offline checks.** `DRY=1` runs of both scripts with scripted agents. Bugs fixed before the stamp: the screen
  rule's level lookup, and resolving the F3 model before naming the forecast file.

## 2026-12-02: status — GPT follow-up done; everything paused 27 Nov – 2 Dec (lid closed)

- **GPT-6-Luna M4b (M-A4)**, complete 2026-11-26 19:40 after one usage-limit pause.
  - Gate 0.89 correct (labels KESTREL / OSPREY). Nonlinearity index a = 0.46.
  - Informed agents are stubborn at every level, like Gemma-31B: stay 0.90–1.00, follow 0.00–0.10.
  - The forecast predicted that uninformed agents would help the minority. Observed P(minority wins): simultaneous
    start 0.00 → 0.25 → 0.38 (F1sim p = 0.002, Holm 0.004); observe-first 0.00 → 0.25 → 0.29 (F1obs p = 0.007).
    Coverage 4/5.
  - Post-hoc permutation test: rises p = 0.001 (sim) and 0.006 (obs).
- **Pause.** pmset shows "Clamshell Sleep" on 2026-11-27: the lid was closed and the Mac slept until today (about
  100 sleep/dark-wake cycles a day). `caffeinate -i` does not prevent lid-closed sleep. Adaption calls per day: 26 Nov
  17,858; 27 Nov 552; 28 Nov – 1 Dec none; 2 Dec resumed. Today the Mac is running on battery.
- **Progress at 16:20 today:**
  - Rosen p3: stage R8; R9, R10 and R11 (GLM reasoning, 13-credit guard) remain.
  - Couzin Qwen (queue 3), Chase E15, hierarchy G1–G4 and Couzin queue 4 are still waiting behind it.
  - Claude F part: F2b Haiku calibration done (12 groups); F4b Sonnet at 24 + 6 of 72 groups, running at about
    450 calls/h.
- **Correction to the M-A5 size estimate** (the pre-registration is stamped, so it is corrected here). Queue 4 is
  about 217,600 Adaption calls, not about 150,000:
  - F1: 131,400 (365 agents per replicate × 6 rounds × 60 groups);
  - F3b: 19,000;
  - F4a: 34,800;
  - F2a: 21,600;
  - F3a screen: 7,800;
  - calibrations: 3,000.
  At the 45–48 calls/min measured for queue 2 that is about 76–81 h, not about 55 h. The credit estimate (about 15)
  is unchanged.

## 2026-12-02 22:00: F4b (Sonnet replication) complete

- **Result.** With fresh seeds 101–124 and simultaneous start, P(minority wins) was 0.04 / 0.17 / 0.29 at n_u 0 / 12
  / 24 (original M-A1 run: 0.04 / 0.17 / 0.33).
  - The frozen F0 forecast was 0.02 / 0.18 / 0.26; all 3 arms are inside their intervals.
  - Sign test in the forecast direction: p = 0.017. Final Holm across all F4 tests is computed once F4a is in.
- **In progress.** F2b (Haiku) groups: 2 of 5 cells done. Rosen p3 is now at R9; the Mac is on AC power and charged.
- **Order on Adaption (owner, 2026-12-02):** Rosen p3 → Couzin Qwen → Chase E15 → hierarchy → Couzin queue 4 →
  tournament mini-check + queue 2 (launcher restarted as pid 20823, waiting also for 88551). The tournament queue's
  scripts refuse caps above 200; its session was told.

## 2026-12-03 04:15: Qwen M4b (M-A4) and F2b (Haiku) complete

- **Qwen3.5-397B M4b** (queue 3, `results/couzin_qwen/`), 24 groups per arm, coverage 5/5:
  - P(minority wins), simultaneous start: 0.00 / 0.21 / 0.25 at n_u 0 / 12 / 24 (forecast 0.09 / 0.25 / 0.30).
  - Observe-first: 0.29 / 0.29 at n_u 12 / 24 (forecast 0.25 / 0.30).
  - Uninformed agents help the minority, in the forecast direction, under both protocols: trend p = 0.012 (sim) and
    0.008 (obs), Holm 0.016 each. The reverse (Couzin) direction is rejected (p 0.99 for both).
  - H6 analogue (observe-first, minority below one half): 0.29, Wilson upper 0.41, supported.
- **F2b, Claude Haiku** (`results/couzin_f2b/`), 30 groups per cell, coverage 5/5:
  - Consensus on the target: (n, N) = (1, 10) 0.73; (4, 10) 1.00; (1, 40) 0.53; (4, 40) 0.73; (2, 20) 0.53.
  - F1a, primary (reject the pure-fraction model in the direction of number): not supported. The fit gives
    b_n = 0.62 and b_N = −0.62, so b_n + b_N = 0 (z = 0, p = 0.50). Haiku's consensus tracks the fraction n/N, unlike
    Gemma's in the main study.
  - F1b, b_n > 0: p = 0.002. F1c (no size effect): not supported, b_N 90% CI [−0.99, −0.26].
  - Caveat: the (4, 10) cell is 30/30, a quasi-separated cell; the point estimates stand but the SEs lean on it.
- **F0 out-of-sample coverage so far:** 8 of 8 arms (F2b and F4b).
- **Queue now (Adaption):** Rosen p3, Couzin Qwen and Chase E15 are finished; hierarchy G1–G4 is running; then
  Couzin queue 4 (pid 88551); then the tournament launcher, restarted by its session at cap 500 (amendment T-A3,
  pid 28137). The Claude CLI part is done (auto-resume finished at 04:11).

## 2026-12-07 09:50: queue 4 (M-A5 Adaption part) complete; all of F0–F4 done

- **Run.** Started 2026-12-04 03:27 behind hierarchy G1–G4.
  - The 2026-12-06 16:44 reboot killed it during F4a (Gemma-26B). The hierarchy session relaunched it at 16:47 at
    the owner's request: `couzin_launch.sh 4 500`, same guard of 40. Finished stages were skipped on the relaunch;
    F4a resumed.
  - Done 2026-12-07 07:43.
  - Checks: every forecast file dates from 2026-12-04 07:15, before the first population. `couzin_f_freeze.py check`:
    M-A5 files unchanged.
  - Spend: study 4.10 → 7.52 credits, so queue 4 used about 3.4 (estimate about 15). Shared ledger 176.2 of 500.
- **F1, Gemma-31B** (11 cells × 60 groups), coverage 10/11. The one miss is (1, 5): observed 0.50, forecast 0.88
  [0.70, 0.97].
  - F1a, primary: the pure-fraction model is rejected in the direction of number. b_n = 0.60, b_N = −0.21, p = 0.0002.
  - F1b: b_n > 0, p < 10⁻⁶.
  - F1c: not supported. b_N's 90% CI [−0.34, −0.08] lies inside ±0.25 at its upper end but not at its lower end:
    a small size penalty.
  - H1 re-test: at fixed p, consensus rises with N. Slope 0.40 per doubling, p = 0.0002.
- **F2a, Qwen3.8-27B** (5 × 30), coverage 5/5. Consensus collapses with group size: 0.13 / 0.40 at N = 10 against
  0.00 / 0.00 at N = 40.
  - F1a: not supported (b_n = 0.67, b_N = −1.80, p = 0.97); F1b: p = 0.014.
  - With F2b (Haiku: fraction), the number effect does not generalise beyond Gemma-31B. Holm over the two F2 models:
    neither rejects the fraction model.
- **F3a screen.**
  - Gemma-31B is stubborn at every level from ω = 0.5 up and has no weak level.
  - Qwen3.5 (strong ω = 60) and DeepSeek (strong only with commitment) have a strong level but no weak level below
    it (follow at most 0.40 and 0.38).
  - GLM follows at 0.50 at ω = 0.1 but never reaches the strong criterion, so it has no strong level and no weak level.
  - Qwen3.8 has neither level.
  - Only Gemma-26B is eligible: weak ω = 0.1 (follow 0.95), strong ω = 60 (stay 0.90). F3b model: Gemma-26B.
- **F3b, Gemma-26B** (6 × 24), coverage 6/6.
  - P4 (a strong minority dictates at n_u = 0): not supported, 0/24 minority wins.
  - Simultaneous start: 0.00 / 0.12 / 0.50 at n_u 0 / 12 / 24 (forecast 0.04 / 0.37 / 0.43); trend p = 0.0001.
  - Observe-first: 0.12 / 0.17 at n_u 12 / 24; trend p = 0.045.
  - H6 analogue (observe-first, minority below one half): 0.15, Wilson upper 0.25, supported.
  - So even with a strong-versus-weak split, uninformed agents help the minority in this model rather than restoring
    the majority, as the measured kernel forecast.
- **F4a** (5 × 24 each).
  - Gemma-26B, coverage 5/5: simultaneous 0.00 / 0.33 / 0.25, p = 0.022; observe-first 0.12 / 0.08, p = 0.20.
  - Qwen3.8, coverage 4/5: simultaneous 0.08 / 0.38 / 0.17, p = 0.30, with the n_u 24 arm below its interval;
    observe-first 0.08 / 0.29 / 0.29, p = 0.063.
- **F4 summary claim** (with F4b Sonnet): every observed change has the forecast sign (5/5), but none is significant
  after Holm over the 5 tests (smallest Holm p 0.084). Not supported under the pre-registered rule, which needs at
  least half significant.
- **F0 out-of-sample coverage:** 38 of 40 new arms inside their frozen 90% intervals (0.95; target 0.90).

## 2026-12-13: amendment M-A6 (G1, G2) registered and launched

- **Owner request:** run M4b on DeepSeek-v4.1-flash-1017 and GLM-5.3-flash, and the number-against-fraction tests
  on Sonnet, GPT-6-Luna, DeepSeek-v4-flash, Gemma-26B and Qwen3.5-397B.
- **Pre-registration:** `COUZIN_G_PREREGISTRATION.md`, stamped in `results/couzin_g_freeze.json`.
- **Code.** New code is in `code/couzin_g.py`, `couzin_queue5.sh`, `couzin_g_cli.sh` and `couzin_g_freeze.py`. The
  M-A5 files are unchanged, and `couzin_f_freeze.py check` still passes.
- **Dry runs** with scripted agents (`DRY=1`) completed for all three scripts:
  - group counts are right, and both Holm families and the summary are formed;
  - a forced usage-limit stop exits 75 without writing affected rows, and a rerun resumes to the same count.
- **Queue.** The Adaption part waits behind the safety tests, which hold the account (T1 stages running since
  13 Dec). The Sonnet and GPT parts start at once under auto-resume.

### 2026-12-13 13:50: M-A6 fix before any valid Sonnet data (sign-in failure not caught)

- **What happened.** The `claude` CLI's sign-in on this Mac has expired. From 13:41 every Sonnet call returned
  "Failed to authenticate: this login reached its time limit and cannot be renewed. Run `claude auth login`"
  (1,997 calls).
  - llm.py's quota check does not recognise that text, so it passed as an answer that did not parse.
  - Every decision was invalid, and the engine kept the agent's previous choice.
  - 9 G2s calibration groups (M2_N10_p0.1, seeds 1001–1008 and 1010) were written with 60 of 60 decisions
    invalid.
- **Action.**
  - The Sonnet runner was stopped at 13:47.
  - The 9 corrupt groups were removed from `results/couzin_g2s/couzin_pop.jsonl`. A copy is kept in
    `scratch/couzin_g2s_pop_authfail_20261213.jsonl`.
  - **Fix:** `couzin_g.py` now treats sign-in failures like a usage limit. The stop flag is set, the guarded call
    raises QuotaStop and no row is written. Tested offline with the exact error text.
  - **Re-stamp:** the stamp was moved to `couzin_g_freeze_v1.json` and stamped again; only `couzin_g.py` changed.
  - **Relaunch:** the Sonnet runner was relaunched under auto-resume. It stops (exit 75) on every attempt until
    the CLI is signed in again, then resumes.
- **Earlier runs unaffected.** A search of every CLI call in `results/calls.jsonl` finds sign-in failures only on
  2026-12-13, all in this G2s calibration. The GPT run (G2g) was unaffected: its groups have 0 invalid decisions.

## 2026-12-13 14:25: amendment M-A7 (G3: F3 screen on Haiku and GPT-6-Luna) registered and launched

- **Owner request:** "Screen the open cases for F3."
- **Pre-registration:** `COUZIN_G3_PREREGISTRATION.md`, stamped in `results/couzin_g3_freeze.json`.
- **Design.** The M-A5 F3a screen and rule, unchanged: 1,300 CLI calls per model, no populations. The runner is
  `code/couzin_g3_cli.sh` under auto-resume (tag g3), GPT first.
- **Dry run** with scripted agents completed.
- **Stamps.** The M-A5 and M-A6 stamps are unaffected.
- **Sign-in.** The `claude` CLI was signed in again by the owner at about 14:15, so G2s resumes at its next attempt.

## 2026-12-14 16:10 — G3, G2s, G2g complete (M-A6/M-A7 CLI parts)

- **G3 F3a screen (M-A7), done 13 Dec 18:30.** Both open cases are eligible under the frozen rule.
  - Haiku: weak 0.5 (follow 4-of-5 = 1.0), strong = commitment only (stay at 0 of 5 = 1.0; at ω 20/60 only 0.68/0.65).
  - GPT-6-Luna: weak 0.1 (follow = 0.55, just over 0.5), strong 2 (stay = 0.92).
  - An F3b-style run needs a new amendment and the owner's go-ahead.
- **G2g GPT-6-Luna (number vs fraction), done 13 Dec 22:50.** 5 × 30 groups. b_n = 0.49 (F1b p = 0.026), b_N = −1.59
  (90% CI −2.16 to −1.02); F1a z = −2.68, p = 0.996: fraction not rejected; group size hurts the minority more than a
  fixed fraction predicts. F0 coverage 3/5 (N = 40 cells over-forecast: observed 0.03 vs 0.29 and 0.40).
- **G2s Sonnet, done 14 Dec 10:12** (many plan-limit waits). b_n = 0.85 (F1b p = 0.0001), b_N = −0.58 (90% CI −0.96 to
  −0.21); F1a p = 0.18 (Holm 0.37 over the two models so far). F0 coverage 5/5.
- **Data check.** No auth-failure replies after the 13 Dec 13:xx incident (all 2,029 in that hour, removed groups);
  no flagged rows in g2s, g2g, g3h, g3g.
- **G2 family Holm** is final only after queue 5 adds DeepSeek, Gemma-26B and Qwen3.5-397B. Queue 5 still waits for
  the safety tests.

## 2026-12-14 18:40 — M-A8 (G4) drafted, not launched

- Owner: "Draft the amendment" (F3b-style run on the G3-eligible models). Draft in
  `refine-logs/COUZIN_G4_PREREGISTRATION.md`; code `code/couzin_g4.py`, `code/couzin_g4_cli.sh`,
  `code/couzin_g4_freeze.py`.
- Design: F3b arms (M4 sim n_u 0/12/24, obs 12/24, reference 4 strong vs 7 strong) × 24 groups on Haiku (weak 0.5,
  strong = commitment) and GPT-6-Luna (weak 0.1, strong 2); new M2c calibration × 8; F0 forecast seed 2030.
- Dry runs (DRY=1) of g4g and g4h pass, including commitment as the strong level in populations.
- Not stamped and not launched: waits for the owner's go-ahead. M-A5/M-A6/M-A7 stamps still check.

## 2026-12-14 18:45 — M-A8 (G4) stamped and launched

- Owner: "Stamp and launch". Pre-registration status line updated, then stamped (`results/couzin_g4_freeze.json`,
  18:31:52); check passes. M-A5/M-A6/M-A7 stamps still check.
- Launched side by side at 18:31:59 (launchers 63733 g4g, 63734 g4h):
  `COUZIN_G4_EXP=<exp> nohup caffeinate -i bash code/couzin_autoresume.sh <exp> code/couzin_g4_cli.sh`.
- First checks: GPT and Haiku calibration groups (seeds 1001–1008) at the G3 levels, 0 invalid decisions. Haiku's
  forecast frozen 18:39:14, before its first population group: P(minority wins) at n_u 0 = 0.96 [0.83, 1.00];
  forecast change n_u 0→24 −0.42 (sim), −0.84 (obs); reference 0.00. Haiku's commitment agents get the commitment
  prompt in populations and reply with a site label.

## 2026-12-15 18:10 — G4 (M-A8) complete

- Haiku done 14 Dec 21:25, GPT 22:59, each in one attempt with no usage-limit stops. 6 arms × 24 groups each, 0
  invalid groups. Forecasts frozen before the first population group (Haiku 18:39:14, GPT 18:42:22). Coverage 12/12;
  F0 over all F + G + G4 arms 58/62.
- **Haiku (weak 0.5, strong = commitment):** P4 supported: the minority wins 21/24 (0.875), p = 0.0001 (Holm
  0.0003). Uninformed agents return control to the majority, as Couzin predicts and as the forecast said: sim
  0.875 → 0.46 → 0.46 (p = 0.003), obs → 0.17 → 0.04 (p < 0.0001); H6 analogue supported (0.10, upper 0.20).
  Reference 0.00. At the main levels (M4b) the same arms gave 0.38, 0.38, 0.33 and obs 0.12, 0.00.
- **GPT-6-Luna (weak 0.1, strong 2):** P4 not supported: the minority wins 8/24 (0.33), p = 0.97. Forecast flat in
  both protocols (changes 0.048 and 0.041, below 0.05), so no sign test; observed sim 0.33 → 0.54 → 0.54, obs
  → 0.21 → 0.33, all inside the intervals. H6 analogue supported (0.27, upper 0.39). Reference 0.00.
- G4 sign claim supported (2 of 2 Haiku tests, both significant after Holm).
- Safety runner (other session) stalled since 14 Dec ~19:00: Adaption DeepSeek-v4-flash calls hang about 36 min and
  return empty. Queue 5 still waits behind it; its G2a also uses DeepSeek-v4-flash.

## 2026-12-15 18:20 — M-A9: deepseek-v4-flash removed by Adaption; G2a DeepSeek → g2d on DeepSeek-v4.1; queue 5 → queue 6

- Chase session (15 Dec): Adaption returns 404 "Model not found" for deepseek-v4-flash and has dropped it from the
  model list; llm.py's 40 retries made each call an empty reply after about 36 min (the safety-runner stall).
- Owner: "Use DeepSeek-v4.1". Amendment `refine-logs/COUZIN_G2D_AMENDMENT.md`; code `code/couzin_g2d.py`,
  `code/couzin_queue6.sh`, `code/couzin_g2d_freeze.py`. G2a now runs on Gemma-26B and Qwen3.5-397B; new g2d runs
  DeepSeek-v4.1-flash-1017, seeded from G1, if it passes the G1 gate. Family G2 = five models.
- Queue 6 dry run (DRY=1) passed; stamped 18:17:16. M-A6, M-A8 and main stamps still check.
- Queue 5 (pid 64282 and its caffeinate 64288; waiting, no call made, no g1/g2a folder yet) stopped by pid at
  18:17. Queue 6 launched: `COUZIN_BUDGET=40 nohup caffeinate -i bash code/couzin_launch.sh 6 500`
  (launcher pid 88731), log `scratch/couzin_queue6.log`. It waits for the safety tests as queue 5 did.

## 2026-12-17 23:40 — M-A9 fix: queue 6 stops on a retired Adaption model

- Safety-tests session: Adaption also retired qwen3.8-27b (16 Dec). Queue 6 does not use it, but it had no stop for
  a retired model: for Adaption models an exhausted-retry empty reply is an invalid decision that gets written.
- Owner: "Add the stop". `code/couzin_guard404.py` (404 "Model not found" → exit 17 at once, reservation released,
  no group in flight written); imported by `couzin_g2d.py`; G1 measurement stages now run via `code/couzin_g2d_fu.py`.
  `couzin_queue6.sh` updated (it is exec'd by the waiting launcher only when the account frees, so the update applies).
  Section 3 added to `COUZIN_G2D_AMENDMENT.md`.
- Checks: offline fake-client test (404 → exit 17 at once, test ledger 0.0; 500 → normal retries); its one test row
  removed from results/calls.jsonl. Fresh DRY=1 queue 6 run passed. Re-stamped 23:38:58 (first M-A9 stamp kept as
  couzin_g2d_freeze_v1.json); main, M-A6, M-A7, M-A8 stamps still check. Launcher 88731 still waiting; no call made.

## 2026-12-25 12:20 — queue 6 progress; M-A10 (G5, GLM-5.3 retry) drafted, not launched

- Safety run finished 24 Dec 08:12; queue 6 started at once. Done: G1 on DeepSeek-v4.1 and G2a (Gemma-26B,
  Qwen3.5-397B); g2d at 90 of 150 groups. No invalid decisions. Results to be logged when the queue ends.
- GLM-5.3-flash failed the M0 gate: 238 of 240 replies empty under the 16-token limit (probably hidden reasoning; not
  confirmed).
- Owner: "Draft GLM retry". Draft: `refine-logs/COUZIN_G5_AMENDMENT.md`, `code/couzin_g5.py`, `code/couzin_queue7.sh`,
  `code/couzin_g5_freeze.py`. Offline checks pass. Not stamped, not launched: waits for the owner's go-ahead.

## 2026-12-25 20:00 — queue 6 done (15:39); M-A10 stamped and launched as queue 7

- **G1, DeepSeek-v4.1:** passed the gate. A wins: simultaneous 0.458, 0.500, 0.417 and observe-first 0.375, 0.583
  (12, 24 uninformed). Forecasts flat, so no sign test. Coverage 5/5. H6 not supported (0.479, upper bound 0.596).
- **G1, GLM-5.3-flash:** failed the gate on empty replies (retry: M-A10).
- **G2, Gemma-26B:** b_n +1.01, b_N -0.10; F1a p = 0.0035. **Qwen3.5-397B:** b_n +0.64, b_N -2.50; F1a p = 0.995.
- **G2, DeepSeek-v4.1 (g2d):** b_n +0.18 (p = 0.17), b_N -0.39 (90% CI -0.70 to -0.08); F1a p = 0.785. Rates 0.47, 0.50
  (N = 10), 0.43 (N = 20), 0.23, 0.37 (N = 40). Coverage 5/5.
- **Holm over the five G2 models:** the fraction account is rejected for one, Gemma-26B (p = 0.018).
- **Forecast coverage:** G 28/30; F and G 66/70 (without G4's 12/12).
- Ledger 288.84; study spend 12.71 credits.
- Owner: "Stamp and queue". M-A10 stamped 19:58:39 and launched (guard 40 credits, cap 500), waiting for an idle account.

## 2026-12-25 20:10 — G5 probe: no tested limit works; GLM-5.3 stays out of G1 (queue 7 stopped, exit 18)

- **Parsed replies out of 40** (38 needed): 0 at 128 tokens, 9 at 512, 33 at 2,048. All 78 empty replies were cut off at
  the limit; every reply that finished parsed.
- **Cause confirmed:** GLM-5.3-flash reasons although reasoning is set to "none". Nearly all billed output is reasoning
  tokens (e.g. 443 of 448). Finished replies at 2,048 used 112 to 2,019 tokens.
- **Not only a parsing problem:** at 2,048, cut-offs fell in 4 of the 8 situations (5 of 5 parsed in the other four), so
  dropping cut-off replies would bias the decisions.
- **Cost:** 120 requests, 0.037 credits. At 2,048 the 21,000 calls would cost about 12 credits, 18 with the registered
  1.5 margin, above the 10-credit stop.
- By the registered rule GLM-5.3 stays out. No gate, kernel or population call was made. G1 is complete with
  DeepSeek-v4.1 only.

## 2026-12-26 — final report updated with G1–G5

- Owner: "Update the report". `COUZIN_FINAL_REPORT.md`: new §7 (G1–G5); headlines, exact-test table, meaning and limits
  updated. The table cells of §7 were checked against the result files by script (71 cells, no mismatch).
- **Corrections to earlier versions,** listed at the top of the report:
  - "One informed agent steers 55–68% of groups" ignored the chance level. It is now target against other site (Gemma-31B,
    1 in 40: 58% against 30%).
  - F3b had 4 strong against 7 weak agents, not 5 against 6.
  - Claude Sonnet also meets the F3 criteria at its M4b levels, so Gemma-26B was not the only such model.
- **New post-hoc check:** `code/couzin_baseline.py` → `results/couzin_baseline.json` (no model calls). Among groups that
  reached consensus, the fraction model is still rejected for both Gemmas and for no other estimable model.
- Nothing is running or queued. Not pushed.
