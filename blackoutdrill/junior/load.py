"""JUNIOR TASK J3. Send generated payments to the J2 API and measure speed. Standard library + numpy."""
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np


def run_load(send, payments: list[dict], workers: int = 8) -> dict:
    # JUNIOR: call send(payment) for every payment from a ThreadPoolExecutor with `workers` threads.
    #  Time each call with time.perf_counter. Return {"count", "errors", "p50_ms", "p99_ms", "approved"}.
    #  An exception counts as one error and is left out of the times. "approved" counts action == "approve".
    def call_one(payment: dict):
        t0 = time.perf_counter()
        try:
            res = send(payment)
        except Exception:
            return None, False
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        approved = isinstance(res, dict) and res.get("action") == "approve"
        return elapsed_ms, approved

    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(call_one, payments))

    times = [t for t, _ in outcomes if t is not None]
    errors = sum(1 for t, _ in outcomes if t is None)
    approved = sum(1 for _, ok in outcomes if ok)
    if times:
        p50_ms, p99_ms = (float(v) for v in np.percentile(times, [50, 99]))
    else:
        p50_ms, p99_ms = 0.0, 0.0
    return {
        "count": len(payments),
        "errors": errors,
        "p50_ms": p50_ms,
        "p99_ms": p99_ms,
        "approved": approved,
    }
