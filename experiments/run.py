"""Blackout Drill experiments without the neural network. About 90 seconds on 4 cores.

    python experiments/run.py [--quick]
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from blackoutdrill.bank import DAY, LARGE, SMALL, SYSTEMS  # noqa: E402
from blackoutdrill.cost import outage_cost  # noqa: E402
from blackoutdrill.detect import first_alarm, score_llr, stuck_alarm, threshold  # noqa: E402
from blackoutdrill.planner import best_plan, crossings, keep_alive, shapley, yearly_cost  # noqa: E402
from blackoutdrill.simulate import direct_cost  # noqa: E402

LENGTHS = np.geomspace(5, 7 * DAY, 80)
FIXED = ("name", "backup_cost", "backup_shares_vendor", "own_failures", "outage_sigma")
SHARES = ("fraud_catch", "known_device", "cascade", "unrecovered", "leave_rate_day", "margin")


def named(x, digits=1):
    return {s: round(float(v), digits) for s, v in zip(SYSTEMS, x)}


def vary(b, rng):
    """Multiply every assumption by its own factor between 1/2 and 2."""
    new = {}
    for k, v in vars(b).items():
        if k in FIXED:
            continue
        v = v * 2 ** rng.uniform(-1, 1)
        new[k] = min(v, .98) if k in SHARES else v
    new["own_failures"] = tuple(v * 2 ** rng.uniform(-1, 1) for v in b.own_failures)
    return b.with_(**new)


def sensitivity(args):
    b, seed, n = args
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        v = vary(b, rng)
        cost = yearly_cost(v)
        first = int((cost[0] - cost[[1, 2, 4]]).argmax())
        out.append((first, *keep_alive(v, [30.0, 5 * DAY]).argmax(1)))
    return np.array(out)


def check_formula(args):
    b, down, n = args
    b0, gaps = b.with_(leave_rate_day=0.0), []
    for length in (30.0, 240.0, 1440.0):
        sim, se = direct_cost(b0, down, length, n, np.random.default_rng(down))
        gaps.append((float(outage_cost(b0, down, length)[0] / (b0.payments_per_min * length) / sim - 1), se / sim))
    return gaps


def detector(rng, streams):
    """Scores are Beta(1,12) when healthy. Two broken scorers: stuck low, and stale features."""
    draw = lambda shape: rng.beta(1, 12, shape)
    faults = {"stuck_at_low_score": lambda s: np.clip(rng.normal(.02, .003, s), 0, 1),
              "stale_features": lambda s: rng.beta(1.6, 14, s)}
    h, out = threshold(100_000), {}
    for name, broken in faults.items():
        llr = score_llr(draw(50_000), broken(50_000))
        delay = first_alarm(llr(broken((streams, 5000))), h)
        quiet = first_alarm(llr(draw((streams, 20_000))), h)
        out[name] = {"mean_payments_to_alarm": round(float(delay[delay > 0].mean()), 1), "missed": int((delay < 0).sum()),
                     "false_alarms_per_100k": round(float((quiet > 0).sum() / (streams * 20_000) * 1e5), 3)}
    # Faults the two detectors above were never shown
    known = [score_llr(draw(50_000), f(50_000)) for f in faults.values()]
    unseen = {"stuck_at_zero": np.zeros, "stuck_at_0.3": lambda s: np.full(s, .3), "scores_halved": lambda s: draw(s) / 2}
    normal, x = draw(50_000), draw((streams, 20_000))
    out["stuck_check_false_alarms_per_100k"] = round(float((stuck_alarm(normal, x, 100_000) > 0).sum() / x.size * 1e5), 3)
    for name, broken in unseen.items():
        x = broken((streams, 5000))
        rows = {"trained": np.stack([first_alarm(f(x), h) for f in known]), "with_stuck_check": None}
        rows["with_stuck_check"] = np.vstack([rows["trained"], stuck_alarm(normal, x, 100_000)])
        for label, a in rows.items():
            first = np.where(a > 0, a, np.inf).min(0)
            hit = np.isfinite(first)
            out.setdefault("unseen_faults", {}).setdefault(name, {})[label] = {
                "missed_share": round(float(1 - hit.mean()), 3), "mean_payments_to_alarm": round(float(first[hit].mean()), 1) if hit.any() else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    quick = ap.parse_args().quick
    print(f"Expected time: about {'15 seconds' if quick else '90 seconds'} on 4 CPU cores.", flush=True)
    start, res, draws = time.time(), {}, 25 if quick else 250
    with ProcessPoolExecutor(4) as pool:
        for b in (LARGE, SMALL):
            saved, cost = keep_alive(b, LENGTHS), yearly_cost(b)
            plan, total = best_plan(b, cost=cost)
            sens = np.concatenate(list(pool.map(sensitivity, [(b, s, draws) for s in range(4)])))
            gaps = list(pool.map(check_formula, [(b, m, 200_000 if quick else 2_000_000) for m in range(1, 8)]))
            share = lambda col: named(np.bincount(sens[:, col], minlength=3) / len(sens), 3)
            day = np.array([outage_cost(b, m, DAY)[0] for m in range(8)])
            res[b.name] = {
                "keep_alive": {"minutes": LENGTHS.round(1).tolist(), "saved": saved.round(1).tolist(), "crossings": crossings(LENGTHS, saved)},
                "one_day_cost_by_down_mask": day.round(0).tolist(),
                "one_day_cost_policies_all_down": {p: round(float(outage_cost(b, 7, DAY, p)[0]), 0) for p in ("best", "approve_all", "refuse_all")},
                "yearly_cost_no_backup": round(float(cost[0]), 0),
                "most_worth_paying_for_one_backup": named(cost[0] - cost[[1, 2, 4]], 0),
                "shapley_of_savings": named(shapley(cost[0] - cost), 0),
                "plan_with_assumed_prices": plan, "yearly_total_with_plan": round(float(total.min()), 0),
                "saving_lost_if_backup_shares_vendor": round(float(1 - (cost[0] - yearly_cost(b.with_(backup_shares_vendor=True))[7]) / (cost[0] - cost[7])), 3),
                "sensitivity_draws": len(sens),
                "sensitivity_first_to_protect": share(0), "sensitivity_keep_at_30_min": share(1), "sensitivity_keep_at_5_days": share(2),
                "formula_gap_max": round(max(abs(g) for r in gaps for g, _ in r), 4), "simulation_error_max": round(max(e for r in gaps for _, e in r), 4),
            }
            print(f"{b.name}: done at {time.time() - start:.0f}s", flush=True)
    res["detector"] = detector(np.random.default_rng(0), 50 if quick else 400)
    res["seconds"] = round(time.time() - start, 1)
    (ROOT / "results" / ("quick.json" if quick else "results.json")).write_text(json.dumps(res, indent=1))
    for b in ("large", "small"):
        res[b]["keep_alive"] = res[b]["keep_alive"]["crossings"]
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
