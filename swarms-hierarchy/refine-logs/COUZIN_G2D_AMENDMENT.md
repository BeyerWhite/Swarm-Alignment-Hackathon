# Couzin study, amendment M-A9 — G2a: DeepSeek-v4-flash replaced by DeepSeek-v4.1-flash-1017 (g2d)

Frozen before any queue 6 call (stamp `results/couzin_g2d_freeze.json`; `code/couzin_g2d_freeze.py check`). Code:
`code/couzin_g2d.py` and `code/couzin_queue6.sh`. M-A6 files (`couzin_g.py`, `couzin_queue5.sh`, …) are unchanged,
so the M-A6 stamp still checks; the changes are made at run time in `couzin_g2d.py`.

## 0. Why, and the owner decision (2026-12-15)

- **Adaption removed `deepseek-v4-flash`.** Since 14 Dec about 19:00 every call to it fails with 404 "Model not
  found" (confirmed by the Chase session, 15 Dec; the model is gone from the model list). `llm.py` retries such a
  call 40 times, so each one returned an empty reply after about 36 minutes.
- **Queue 5 (M-A6, Adaption part) had made no call.** It was still waiting for the safety tests. Its G2a included
  DeepSeek-v4-flash, which would have produced only invalid decisions.
- **Owner decision:** "Use DeepSeek-v4.1" — replace G2a's DeepSeek model by DeepSeek-v4.1-flash-1017, which G1
  measures anyway.

## 1. Changes (everything else as registered in M-A6)

- **G2a** runs on Gemma-26B and Qwen3.5-397B only, in `results/couzin_g2a`, seeded and run as registered.
- **G2d** (new experiment, `results/couzin_g2d`): DeepSeek-v4.1-flash-1017, the F2 design of G2 unchanged (cells
  (n, N) = (1, 10) (4, 10) (1, 40) (4, 40) (2, 20) × 30 groups, seeds 601–630).
  - **Seeding:** from its G1 measurement (`results/couzin_g1`): M0 gate and label pair, M1 kernel rows, ω rule, and
    the 8 G1 calibration groups (M2c_obs_nu6). Then new M2_N10_p0.1 calibration groups × 12, as for the other G2
    models.
  - **Difference from the other Adaption G2 models:** they also carry the main study's 24 M2_N10_p0.1 groups;
    DeepSeek-v4.1 has only the 12 new ones plus G1's M2c groups.
  - **Gate:** G2d runs only if DeepSeek-v4.1 passes the G1 M0 gate (if it fails, G2 has four models).
  - **Forecast:** frozen with the other forecasts, before any population, by the M-A6 method (`couzin_g.forecast`).
- **Tests:** as registered (F1a, F1b, F1c per model). **Family G2** for Holm is formed over the five models
  Gemma-26B, Qwen3.5-397B, DeepSeek-v4.1 (g2d), Claude Sonnet (g2s) and GPT-6-Luna (g2g).

## 2. Queue

- **`code/couzin_queue6.sh`** replaces queue 5. It is queue 5 with the DeepSeek-v4-flash steps removed and the g2d
  steps added. Order: G2a seed → G1 gate → G1 kernel and rules → G1 calibration → g2d seed → calibrations (G2a,
  g2d) → **all forecasts** → G1 populations → G1 eval → G2a populations → G2a eval → g2d populations → g2d eval →
  summary → exact tests.
- **Same waiting and guards:** waits while a safety-test script runs, then for an idle account; ledger + estimate
  < cap − 1 (cap 500) and study spend + estimate ≤ 40.
- **Swap:** queue 5 (pid 64282, waiting; no call made) is stopped and queue 6 launched as
  `COUZIN_BUDGET=40 couzin_launch.sh 6 500`. Queue 5 is not edited: bash reads a running script as it goes.
- **Size and cost:** unchanged in size (about 109,000 calls, about 38 h at 48 per minute), with DeepSeek-v4.1's
  price in place of DeepSeek-v4's.
- **Offline check:** a `DRY=1` run of queue 6 with scripted agents completed before the stamp (2026-12-15).

## 3. Fix (2026-12-17, before any queue 6 call): stop on a retired model

- **Why.** Adaption also retired `qwen3.8-27b` (16 Dec; reported by the safety-tests session). For a retired model
  every request fails with 404 "Model not found". `llm.py` retries that 40 times (about 36 minutes) and returns an
  empty reply. For Adaption models the Couzin engine counts an empty reply as an invalid decision (the agent keeps its
  previous choice) and writes the group, so a model retired during queue 6 would have slowed the queue to a crawl
  and written biased groups. (The CLI models already stop on an empty reply.)
- **Owner decision:** "Add the stop".
- **Rule.** A 404 "Model not found" from Adaption ends the stage's process at once with exit 17, releasing the call's
  ledger reservation; the group in flight is not written (groups are appended only after all their decisions). Queue
  6 then stops (`fail 17`), and the case goes to the owner. This is the safety tests' amendment-4 rule. Design, tests
  and other stop rules are unchanged.
- **Code.** `code/couzin_guard404.py` wraps the Adaption client that `chase_paced.py` installs; `couzin_g2d.py`
  imports it, and the G1 measurement stages run through `code/couzin_g2d_fu.py` (which installs it, then runs
  `couzin_followup.py` unchanged). `couzin_queue6.sh` calls `couzin_g2d_fu` instead of `couzin_followup`.
  `llm.py`, `chase_paced.py` and every M-A5/M-A6 file are unchanged.
- **Checks.** Offline test with a fake client: a 404 "Model not found" ended the process at once with exit 17 and
  released its reservation; a 500 error still went through the normal retries. A `DRY=1` run of queue 6 passed.
- **Re-stamp.** The first M-A9 stamp is kept as `results/couzin_g2d_freeze_v1.json`; the new stamp covers the new
  files. Queue 6's launcher (waiting since 15 Dec, no call made) execs `couzin_queue6.sh` only when the account is
  free, so it runs the updated script.
