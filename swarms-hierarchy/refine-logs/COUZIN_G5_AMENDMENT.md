# Couzin study, amendment M-A10 — G5: GLM-5.3-flash retried at a higher token limit

**Status: draft, 2026-12-25. Not stamped, not launched.** To be frozen by `code/couzin_g5_freeze.py stamp` before any
G5 call, after the owner's go-ahead. Code: `code/couzin_g5.py`, `code/couzin_queue7.sh`. No earlier file is changed.

## 0. Why

Owner, 2026-12-25: "Draft GLM retry".

- **What happened.** In queue 6, GLM-5.3-flash failed the M0 gate: 238 of 240 replies were empty (quiz 118 of 120,
  label screen 120 of 120). G1 therefore ran on DeepSeek-v4.1 only.
- **Likely cause, not confirmed.** The study allows 16 output tokens. The billed cost was the same for every request
  with the same prompt, except for one early success, which cost less. That fits a model that spends the whole limit
  on hidden reasoning although reasoning is set to "none". Token counts were not logged.
- **So the gate result does not measure comprehension.** The failed gate stays on record in `results/couzin_g1`.
- **What was known when this was written.** No GLM-5.3 game decision exists. DeepSeek-v4.1's G1 results had been read.

## 1. Step 1: probe

- **Requests.** 8 game situations × 5 draws = 40 single requests (no retries) per limit, at 128, then 512, then 2,048
  output tokens. Reasoning stays "none". Token usage is logged for every request.
- **Rule.** Use the first limit at which at least 38 of 40 replies (95%) parse. Only parsing counts; what the model
  chooses is not used.
- **Stops for the owner:** if no limit passes (GLM-5.3 stays out), or if the projected cost of the whole run (21,000
  calls × the probe's mean cost × 1.5) is above 10 credits.

## 2. Step 2: G1 on GLM-5.3, unchanged except for the limit

- **Gate:** a new M0 gate (120 quiz and 120 label calls) with the registered thresholds: quiz ≥ 80% correct, ≥ 90% of
  replies parsed in each part. This is the only retry; if it fails, GLM-5.3 is out of G1.
- **Then, as registered in M-A6:** kernel (1,400 decisions), ω rule, calibration (8 groups), frozen forecast, and the
  five M4b arms (simultaneous with 0, 12 and 24 uninformed agents; observe-first with 12 and 24) × 24 groups, seeds
  701–724.
- **Tests:** the registered G1 tests. The Holm family and the G1 claim cover DeepSeek-v4.1 and GLM-5.3 together.
  DeepSeek-v4.1's forecast was flat, so it adds no test.
- **Also reported:** invalid decisions, empty replies, and requests that ran into the limit.

## 3. Limits on interpretation

- GLM-5.3 may answer after hidden reasoning, while the other Adaption models answer directly. A difference between
  them could come from the reasoning, not the model.
- If long reasoning is cut off, those requests are repeated, which favours decisions reached quickly. The share of
  requests at the limit shows how large this could be.
- GLM-5.3 joins G1 only. It was not one of the five models chosen for the number-against-fraction test.

## 4. Running

- **Queue 7,** launched with `COUZIN_BUDGET=40 couzin_launch.sh 7 500 <queue 6 pid>`: waits for queue 6, then for an
  idle account. Output goes to `results/couzin_g5` and `results/couzin_g5_summary.json`.
- **Size:** up to 120 probe requests, then about 21,000 calls; at least 7.3 h at 48 per minute, longer if replies are
  slow or repeated.
- **Cost:** not known until the probe has run. Guards: 10 credits projected for this run, 40 for the study, 500 for the
  shared ledger. A retired model stops the queue (exit 17).
- **Offline checks (2026-12-25):** a `DRY=1` run of queue 7; and the probe against a fake client, covering the choice
  of limit, the "no limit works" stop and the cost stop.
