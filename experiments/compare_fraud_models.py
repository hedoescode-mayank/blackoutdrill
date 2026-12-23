"""Why three versions gave three answers for the small bank. Same assumptions, two switches. About 5 seconds.

Fraud:    "share"   fraud is a share of payments, so more fraud means fewer genuine customers (old, wrong)
          "on_top"  fraud comes on top of genuine payments (cost.py now)
Leaving:  "any"     every refused payment annoys a customer (cost.py)
          "funded"  only a refused payment that would have gone through does (the extended version's audit)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from blackoutdrill.bank import DAY, LARGE, LEDGER, LOGIN, SMALL, SYSTEMS  # noqa: E402
from blackoutdrill.cost import balance_points, choices, fraud_rate, lognormal_points, outage_cost  # noqa: E402
from blackoutdrill.planner import crossings  # noqa: E402

LENGTHS = np.geomspace(5, 7 * DAY, 80)


def cost(b, down, length, fraud, leaving, nodes=40):
    """cost.outage_cost with the two switches."""
    if down == 0:
        return np.zeros_like(length)
    u = np.linspace(0, np.sqrt(length.max()), nodes)

    def rate(mask, minutes):
        t = np.asarray(minutes, float)[:, None, None, None]
        a, wa = lognormal_points(b.amount_mean, b.amount_cv)
        bal, wb = balance_points(b, a)
        a, bal, known = a[None, :, None, None], bal[None, :, :, None], np.array([True, False])
        w = (wa[:, None] * wb)[:, :, None] * np.array([b.known_device, 1 - b.known_device])
        yes, no = np.broadcast_arrays(*choices(b, mask, t, a, bal, known))
        attempts = fraud_rate(b, a, t, mask) * (np.where(known, b.takeover_known, b.takeover_unknown) if mask & LOGIN else 1.0)
        if fraud == "share":
            capped = np.minimum(attempts, 1.0)
            caught = 1.0 if mask & 2 else 1 - b.fraud_catch
            pays = 1.0 if mask & LEDGER else bal >= a
            yes = yes - (attempts - capped) * caught * a * pays
            no = no * (1 - capped)
        refuse = no < yes if mask else np.zeros_like(yes, bool)
        if leaving == "any":
            hurt = no > 0
        elif mask & LEDGER:
            hurt = ndtr((bal - a - b.spend_per_day * t / DAY) / np.maximum(b.spend_sd_per_day * np.sqrt(t / DAY), 1e-9))
        else:
            hurt = bal >= a
        return (np.where(refuse, no, yes) * w).sum((1, 2, 3)), (refuse * hurt * w).sum((1, 2, 3))

    r, refused = rate(down, u ** 2)
    base = rate(0, [0.0])[0][0]
    total = CubicSpline(u, np.stack([r - base, refused], 1) * 2 * u[:, None]).antiderivative()(np.sqrt(length))
    left = b.accounts * b.account_value * np.minimum(b.leave_rate_day * (np.maximum(total[:, 1], 0) / DAY) ** 1.5, 1.0)
    return b.payments_per_min * total[:, 0] + left


def main():
    out = {}
    short = LENGTHS <= 5 * DAY
    for b in (LARGE, SMALL):
        for m in range(1, 8):
            np.testing.assert_allclose(cost(b, m, LENGTHS, "on_top", "any"), outage_cost(b, m, LENGTHS), rtol=1e-9)
        for fraud in ("share", "on_top"):
            for leaving in ("any", "funded"):
                full = cost(b, 7, LENGTHS, fraud, leaving)
                saved = np.stack([full - cost(b, 7 & ~(1 << i), LENGTHS, fraud, leaving) for i in range(3)], 1)
                out[f"{b.name}: fraud {fraud}, leaving {leaving}"] = {
                    "switch_hours": [[round(t / 60, 1), x, y] for t, x, y in crossings(LENGTHS, saved)],
                    "lowest_saving_up_to_5_days": {s: round(float(v)) for s, v in zip(SYSTEMS, saved[short].min(0))}}
    (ROOT / "results" / "compare_fraud_models.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    main()
