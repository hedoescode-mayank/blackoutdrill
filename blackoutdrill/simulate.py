"""Payment-by-payment simulation. Slow and simple on purpose: it checks the formulas."""
from __future__ import annotations

import numpy as np
from scipy.stats import poisson

from .bank import DAY, FRAUD, LEDGER, LOGIN, Bank
from .cost import choices, fraud_rate


def lognormal(rng, mean, cv, n):
    s = np.sqrt(np.log1p(cv ** 2))
    return np.exp(np.log(mean) - s ** 2 / 2 + s * rng.standard_normal(n))


def direct_cost(b: Bank, down: int, length: float, n: int, rng) -> tuple[float, float]:
    """Extra cost per payment and its standard error, from `n` sampled payments with real outcomes.

    The same payments are priced in normal running and in the outage, which removes most noise.
    """
    t = length * rng.random(n)
    amount, seen = lognormal(rng, b.amount_mean, b.amount_cv, n), lognormal(rng, b.balance_mean, b.balance_cv, n)
    known = rng.random(n) < b.known_device
    u, w = rng.random((2, n))
    spent = b.spend_per_day * t / DAY + b.spend_sd_per_day * np.sqrt(t / DAY) * rng.standard_normal(n)
    sale = b.margin * amount + b.refusal_cost

    def run(mask):
        rate = fraud_rate(b, amount, t, mask)
        if mask & LOGIN:
            rate = rate * np.where(known, b.takeover_known, b.takeover_unknown)
        if not mask & FRAUD:
            rate = rate * (1 - b.fraud_catch)
        attempts = poisson.ppf(u, rate)                    # uncaught fraud, on top of the genuine payment
        true = seen - spent if mask & LEDGER else seen
        good = true >= amount
        if mask:
            yes, no = choices(b, mask, t, amount, seen, known)
            refuse = no < yes
        else:
            refuse = np.zeros(n, bool)
        loss = attempts * amount
        alarm = np.zeros(n, bool)
        if not mask & FRAUD:
            alarm = w < b.fraud_false_alarm
        if mask & LEDGER:
            over = np.maximum(amount - true, 0) - np.maximum(-true, 0)
            loss = loss + b.unrecovered * over + b.repair_cost
        else:
            loss = loss * (true >= amount)
        loss = loss + alarm * (true >= amount) * sale
        return np.where(refuse, good * sale, loss)

    d = run(down) - run(0)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(n))
