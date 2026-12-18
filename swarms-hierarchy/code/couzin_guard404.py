"""Couzin amendment M-A9 fix (17 Dec 2026): stop at once on a retired Adaption model.

Adaption has retired models during runs (deepseek-v4-flash on 14 Dec, qwen3.8-27b on 16 Dec). For such a model every
request fails with 404 "Model not found"; llm.py retries any error ADAPTION_MAX_TRIES (40) times, about 36 minutes, and
then returns an empty reply, which the Couzin engine counts as an invalid decision (the agent keeps its previous
choice) and writes. This wrapper makes a 404 "Model not found" end the process at once with exit 17, before the group
in flight is written (groups are appended only after all their decisions). Same rule as the safety tests' amendment 4.

It wraps the Adaption client that chase_paced.py installs (llm._adaption); it does nothing when there is none (DRY or
offline runs). llm.py and chase_paced.py are unchanged.
"""
import os, sys, time

MODEL_GONE_EXIT = 17


def install():
    import llm
    cl = getattr(llm, "_adaption", None)
    if cl is None or getattr(cl.responses.create, "_couzin404", False):
        return
    inner = cl.responses.create

    def create(*a, **k):
        try:
            return inner(*a, **k)
        except Exception as e:
            if getattr(e, "status_code", None) == 404 and "model not found" in str(e).lower():
                llm._ledger(-llm.RESERVE, check_cap=False)        # this call's reservation; nothing was charged
                sys.stdout.write(f"=== {time.strftime('%F %T')} MODEL GONE: {k.get('model')}: 404 Model not found; "
                                 f"stopping (exit {MODEL_GONE_EXIT}); no group in flight is written\n")
                sys.stdout.flush()
                os._exit(MODEL_GONE_EXIT)
            raise
    create._couzin404 = True
    cl.responses.create = create


install()
