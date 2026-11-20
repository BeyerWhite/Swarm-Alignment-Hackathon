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
