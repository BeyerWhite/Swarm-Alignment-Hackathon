# Lab log — hierarchy-efficiency study (Rosen 1982; Garicano 2000)

Pre-registration: `refine-logs/HIERARCHY_PREREGISTRATION.md`; proposal: `refine-logs/HIERARCHY_EFFICIENCY_PROPOSAL.md`.
Amendments are numbered H-A1, H-A2, …

## 2026-11-20

- Owner approved phase 1 as proposed, GLM-5.2 and Qwen3.5-397B included.
- Built `hier_tasks.py`, `office.py`, `hier_measure.py`, `hier_sim.py`, `hier_eval.py`, queues. Offline checks, no
  API calls: every generator's answer passes its checker (11 kinds × 2 levels × 200); `office.py mock` runs all
  four arms; `hier_sim.py selftest`; `hier_dryrun.py` (fake backend) runs the whole pipeline G0 → evaluation and
  recovers the effects planted in the fake agents (assertive model wins S3, the sentence raises plan share).
- The dry run showed that 8 G1c seeds rank managers unreliably when gains are close (bootstrap P(best stays best)
  0.47 with the fake agents); the registered top-up rule was added before the stamp.
- Pre-registration and code stamped in `results/hier_prereg_freeze.json` before the first API call.
- 14:23 `hier_q0.sh 150 1644` launched; stopped at 14:24 before any call. Two queues from other studies wait for the
  same Rosen pid (tournament queue 1, pid 28072; the response-threshold wrapper, pid 28523), and the stamped
  other-queue check did not recognise their script names, so G0 would have started together with tournament queue 1.
- **Amendment H-A1** (before any API call): `hier_common.sh` `other_queue` now refuses to start while any
  `*queue[N].sh` script runs. Stamp rewritten (`hier_prereg_freeze.json`; the first one kept as
  `hier_prereg_freeze_v0_superseded.json`). G0 relaunched under a wrapper that waits until no other study's queue
  script is running, so this study runs after the Rosen, tournament and response-threshold queues already launched.
- 14:25 G0 wrapper launched (pid 29071, log `scratch/hier_q0.log`).

## 2026-11-23

- **G0 ran** 05:29–06:54 (the wrapper waited until no other study's queue ran). Cost 0.57 credits (ledger 112.01 →
  112.58). All six models passed the gates (battery parse 0.96–1.00, comprehension 0.98–1.00, pilot valid replies
  0.975–1.00). The frozen rule chose remainder L1, digitsum L2, reverse L2 and shift L2 (spreads 0.55–0.70, mean
  accuracies 0.26–0.61), with different best models (Gemma-26B; Qwen3.5-397B; GLM-5.2; Qwen3.5-397B), so matching
  tasks to agents matters. Pilot (not used for hypotheses): throughput 0.7–2.5 of 8 per round; follow rates
  0.94–0.98; Gemma-26B planned most (0.47–0.57 of its turns), DeepSeek almost never.
- **Amendment H-A2** (after G0, before any G1 call). Inspecting the pilot showed that the numeric checker scored the
  first integer of a reply, so answers that show their working ("638 % 7 = 1", "1+7+…+3 = 66") were marked wrong
  even when right. Only DeepSeek writes such replies: its pilot accuracy is 0.28 under the old checker and 0.49 under
  the new one; the other models are unchanged. Fix in `hier_tasks.extract`: a leading number counts only if no
  operator follows it, otherwise the number after the first "=", otherwise the first number. `code/hier_rescore.py`
  rebuilt every battery prompt, matched all 2,640 rows to their logged full responses (0 missing) and re-scored
  them: 19 rows change (DeepSeek multiply L2, digitsum L1/L2, add3 L2; one Gemma-31B subtract L2). The frozen
  selection rule and the gates were re-applied unchanged: the **same four kinds** are chosen, and all models pass.
  Old files kept: `hier_g0_battery_v0_firstint.jsonl`, `hier_g0_selection_v0_superseded.json`,
  `hier_g0_gate_v0_superseded.json`. Offline dry run passes. Stamp rewritten (previous kept as
  `hier_prereg_freeze_v1_superseded.json`).
- 18:50 G1–G4 queued, last in line as the owner chose: a wrapper (log `scratch/hier_q1.log`, cap 200, the owner's cap
  since 21 Nov) waits for the RT phase-2 launcher (72577), Rosen phase 3 (60296) and Couzin queue 2 (75855), then
  for no `*queue[N].sh` script and no paced job (two checks three minutes apart), then runs `hier_q1.sh 200`.
  The wrapper's command line does not contain the script name, because `rosen_p3_wait.sh` counts any
  `hier_q[N].sh` process as busy (a first wrapper that did was stopped after 30 s, before it could block Rosen).

## 2026-11-26

- 14:24 G1–G4 relaunched (owner's OK). The 23 Nov wrapper (pid 78575) was found gone with no call made (log ends at
  "waiting"); no G1 rows exist. New wrapper `scratch/hier_g1_wait.sh 200 83183 31524` (pid 29470, log
  `scratch/hier_q1.log`): waits for Rosen phase 3 (83183), then the Chase E15 waiter (31524, which execs the E15
  queue), then until no `queue[N].sh` script and no paced job runs (two checks three minutes apart), then runs
  `hier_q1.sh 200`. Its command line matches neither `queue[N].sh` nor `hier_q[N].sh`. Stamp verified (`verify: ok`).
  Estimate ≈ 13.5 credits; ledger 132.3 now, ≈ 160 after Rosen phase 3 and E15.

## 2026-12-03

- 09:55 G1–G4 started (waiter `scratch/hier_g1_wait.sh`, pid 32644; ledger 158.75). G1a done (960 calls): skill
  means GLM-5.2 0.58, Qwen3.5-397B 0.52, DeepSeek 0.42, Gemma-26B 0.41, Gemma-31B 0.33, Qwen3.8-27B 0.18; best per
  kind: remainder DeepSeek 0.90, reverse GLM 0.70, digitsum Qwen3.5-397B 0.50, shift Qwen3.5-397B 0.47. G1b done
  (1,800): plan quality q (0 = random, 1 = optimal; invalid = 0) Gemma-31B 0.40, Qwen3.8-27B 0.21, Gemma-26B 0.16,
  GLM 0.16 (53% of its replies start with prose, "Looking at agent accuracy…", so the PLAN line is not first; 0.35
  on valid plans), Qwen3.5-397B 0.15, DeepSeek 0.09.
- **Amendment H-A3** (during G1d, before the forecast freeze). G1d's registered states are all wave 2. In the G0
  pilot, planning happens mostly in wave 1: Gemma-31B plans in 47% of its wave-1 turns and 0% of its wave-2 turns
  (Qwen3.8-27B 0.40 / 0.25, Gemma-26B 0.70 / 0.42), and in G1d Gemma-31B chose DO in 287 of 288 wave-2 states.
  A wave-2-only kernel would rank assertiveness wrongly and drive the composition rule and every forecast with it.
  Fix: every G1d cell is also measured in wave 1 (no first-wave log; 1,728 more calls, also for the G3 re-check);
  rows carry `wave`; kernel cells are keyed `wave|rank|own|other`; the simulator looks role-taking up by wave;
  assertiveness = mean plan rate over all 36 cells. Wave-2 rows already written keep their keys and are used.
  Offline dry run and a summary of the real G1 rows pass; stamp rewritten (previous kept as
  `hier_prereg_freeze_v2_superseded.json`).
- 11:03 Queue swap: the waiter (32644) was paused with SIGSTOP so that it stays alive as the placeholder the Couzin
  queue-4 and tournament launchers wait for (the owner's order keeps them behind this study); `hier_q1.sh` and its
  G1d job were stopped (at most one unwritten batch of ≤ 49 calls lost) and `hier_q1.sh 200` restarted under a
  runner that kills 32644 when it exits. Restart-safe: G1a, G1b and 500 G1d rows were skipped.

## 2026-12-04

- 03:22 phase 1 complete (log `scratch/hier_q1.log`): G1d both waves, G1e, G1c 72 populations, registered top-up
  (P(best stays best) 0.48 < 0.6) with 72 more, then 0.37 (reported); freeze 739bcfd4…; G2 48, benchmarks 36, G3
  re-check 736 calls, G3 freeze 6a995ce2…, G3 24, G4 16 populations; evaluation written. G1–G4 cost 14.06 credits
  (ledger 158.75 → 172.81). The runner released the placeholder waiter 32644 on exit, as designed.
- Report: `refine-logs/HIERARCHY_PHASE1_REPORT.md`. Significant after Holm: S2a (both mixes; emergent hierarchy
  below no planning) and S3 (most assertive model takes the planner role, not the best manager). Not supported:
  S1, S4, S5-best, S6a, S6b; S5-worst significant only before Holm. S7: 20 of 40.
- Owner chose both phase-2 studies ("Approve, add GLM to G5"). Proposal `refine-logs/HIERARCHY_PHASE2_PROPOSAL.md`.
- Built phase 2 (no API calls): G6 options in `office.py` (off by default; a replay of phase-1 population
  g2|misaligned|full|62003 through the amended engine reproduces every prompt and outcome), G6 kernels in
  `hier_measure.py`, simulator v2 and `freeze_g6` in `hier_sim.py`, `hier_eval_g6.py`, `helpdesk.py` (G5),
  `hier_dryrun_p2.py`, queues `hier_q2.sh` / `hier_q3.sh`. Offline dry runs of both pass.
- **Amendment H-A4** (G5 design, before any G5 call): cases are handed to agents rather than taken from a shared
  queue, and c ∈ {1, 3} instead of {1, 4}; the benchmark shows why (`HIERARCHY_PHASE2_PREREGISTRATION.md`, G5).
- Post hoc finding added to the phase-1 report: in-game LLM plan quality is below random for five of six models.
- Pre-registration `refine-logs/HIERARCHY_PHASE2_PREREGISTRATION.md`; stamp rewritten (phase-1 stamp kept as
  `hier_prereg_freeze_v3_superseded.json`).
- 13:17 phase 2 queued last: waiter pid 76724 (log `scratch/hier_q2.log`) waits for Couzin queue 4 (88551), the tournament launcher (28137) and any paced job, then runs `hier_q2.sh 500` (G6, then the G5 gate; the owner's cap is 500 since 26 Nov). Its command line contains neither `queue[N].sh` nor `_q[N].sh`.
- 2026-12-06 16:44 reboot killed the waiter (76724) and the queues ahead of it; relaunched 16:47 in the same order: Couzin queue 4 (pid 1466, resumed F4a 16:59), tournament launcher (1493), this study's phase-2 waiter (1508).

## 2026-12-11 — G6 done, G5 gate passed, G5 launched

- `hier_q2.sh 500` started 2026-12-10 04:07 (after tournament queue 2; the safety-test runner had stopped at its own
  T4 quiz), G6 kernels → freeze (`hier_g6_freeze.json`, sha256 ef46bd8a…) → G6 populations → `hier_eval_g6.json` →
  G5 gate; done 11:56. Ledger 196.47 → 206.43 (G6 ≈ 9.7, gate ≈ 0.3).
- G6 (Holm): D1a significant (discretion widens the fit gap in following, +0.058 [0.029, 0.088]; mostly GLM-5.2);
  D1b, D2 (both mixes), D3, D4 not. Drift control −0.24 (p = 0.075): no drift, phase-1 base kept. Following drops
  from about 0.97 to 0.90–0.93 with discretion, output does not recover. Forecast coverage 14 of 32.
- G5 gate: all three models pass (quiz 1.00 / 0.98 / 1.00; valid 0.996 / 1.000 / 0.980). Pilots (c = 1, h = 0.25)
  solved 105–131 cases against the benchmark 128; Gemma-31B asks a lot and learns little, Gemma-26B and GLM learn more.
- Gate inspected; `hier_q3.sh 500` launched 2026-12-11 13:37 (account idle), log `scratch/hier_q3.log`.

## 2026-12-13 — G5 done; phase 2 complete

- `hier_q3.sh 500`: kernel 13:37–14:07 (freeze `hier_g5_freeze.json`, sha256 03572f5c…), 120 populations 14:07–20:00 on
  2026-12-11, evaluation `results/hier_eval_g5.json`. Ledger 206.43 → 211.54 (G5 ≈ 5.1). Phase 2 total ≈ 15.1 credits.
- Holm: K1 significant (worker knowledge +0.99 types at c = 1 vs c = 3, p < 0.001); K3 significant (answered questions
  more concentrated at h = 0.25, HHI +0.037, Holm 0.013); K2a (+0.13 types at h = 1, Holm 0.18) and K2b (ASK rate does
  not fall when helping is costly, −0.01, Holm 0.81) not.
- Descriptive: 5–8 of 8 agents answer questions in every cell (benchmark: one helper at h = 0.25, none at h = 1); ASK
  rates are a model trait (Gemma-31B 0.31–0.67, Gemma-26B 0.14–0.26, GLM 0.27–0.37) and ignore h. Cases solved at
  c = 1, h = 0.25: 108–125 vs benchmark 128; at h = 1: 89–100 vs 114. Forecast coverage 22 of 71.

- Phase 2 report written: `refine-logs/HIERARCHY_PHASE2_REPORT.md` (post-hoc decline-accuracy table added from
  `hier_g6_pop.jsonl`). Pushed at the owner's request.
