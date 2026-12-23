"""What an outage costs, minute by minute, without simulating a single payment.

For one payment there are two choices, and the best fallback policy takes the cheaper:

    cost = min( expected loss if approved , expected loss if refused )

Averaging that minimum over amounts, balances and devices gives the cost per payment. Those
averages are Gaussian quadrature sums, which replace millions of random draws. The jump at
"balance = amount" would ruin plain quadrature, so the balance range is split exactly there.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline
from scipy.special import ndtr

from .bank import DAY, FRAUD, LEDGER, LOGIN, Bank

POLICIES = ("best", "approve_all", "refuse_all")


def lognormal_points(mean: float, cv: float, n: int = 24, tail: float = 6.0):
    """Quantile-free quadrature for a log-normal: Gauss-Legendre in z over +-tail."""
    s = np.sqrt(np.log1p(cv ** 2))
    x, w = leggauss(n)
    z = tail * x
    w = w * tail * np.exp(-z ** 2 / 2) / np.sqrt(2 * np.pi)
    return np.exp(np.log(mean) - s ** 2 / 2 + s * z), w / w.sum()


def expected_excess(mean, sd):
    """E[max(X, 0)] for X ~ Normal(mean, sd). Closed form: mean*Phi(z) + sd*phi(z)."""
    sd = np.maximum(sd, 1e-12)
    z = mean / sd
    return mean * ndtr(z) + sd * np.exp(-z ** 2 / 2) / np.sqrt(2 * np.pi)


def fraud_rate(b: Bank, amount, minutes, down: int):
    """Fraud attempts per genuine payment, by amount. They only grow with time if a check is off."""
    grow = 1 + b.fraud_growth_per_hour * minutes / 60 if down & (FRAUD | LOGIN) else 1.0
    return b.fraud_rate * (amount / b.amount_mean) ** b.fraud_slope * grow


def choices(b: Bank, down: int, minutes, amount, balance, known):
    """Expected loss if approved and if refused, for broadcastable arrays.

    `balance` is the last balance the bank saw. With the ledger up it is the true balance,
    and payments above it are declined at no extra cost. All costs are per genuine payment. Fraud
    comes on top of genuine payments, so a wave of fraud never makes genuine customers vanish.
    """
    takeover = np.where(known, b.takeover_known, b.takeover_unknown) if down & LOGIN else 1.0
    fraud = fraud_rate(b, amount, minutes, down) * takeover
    lost_sale = b.margin * amount + b.refusal_cost
    if down & FRAUD:
        approve, scored_off = fraud * amount, 0.0
    else:
        approve = fraud * (1 - b.fraud_catch) * amount
        scored_off = b.fraud_false_alarm * lost_sale
    if down & LEDGER:
        drift = b.spend_per_day * minutes / DAY
        sd = b.spend_sd_per_day * np.sqrt(minutes / DAY)
        extra = expected_excess(drift + amount - balance, sd) - expected_excess(drift - balance, sd)
        approve = approve + b.unrecovered * extra + b.repair_cost
        can_pay = ndtr((balance - amount - drift) / np.maximum(sd, 1e-9))
    else:
        can_pay = np.asarray(balance >= amount, float)
        approve = approve * can_pay
    refuse = can_pay * lost_sale                         # refusing a payment that would bounce loses nothing
    return approve + scored_off * can_pay, refuse          # a refused payment cannot also be a false alarm


def balance_points(b: Bank, amount: np.ndarray, n: int = 16, tail: float = 6.0):
    """Balances and weights for each amount, in two panels that meet at balance = amount."""
    s = np.sqrt(np.log1p(b.balance_cv ** 2))
    mu = np.log(b.balance_mean) - s ** 2 / 2
    cut = np.clip((np.log(amount) - mu) / s, -tail, tail)[:, None]
    x, w = leggauss(n)
    low, high = (cut + tail) / 2, (tail - cut) / 2
    z = np.concatenate([-tail + low * (x + 1), cut + high * (x + 1)], 1)
    w = np.concatenate([low * w, high * w], 1) * np.exp(-z ** 2 / 2) / np.sqrt(2 * np.pi)
    return np.exp(mu + s * z), w


def cost_rate(b: Bank, down: int, minutes, policy: str = "best", n: int = 24):
    """Mean cost and refused share per payment at each time since the outage began."""
    t = np.atleast_1d(np.asarray(minutes, float))[:, None, None, None]
    a, wa = lognormal_points(b.amount_mean, b.amount_cv, n)
    bal, wb = balance_points(b, a)
    a, bal, known = a[None, :, None, None], bal[None, :, :, None], np.array([True, False])
    w = (wa[:, None] * wb)[:, :, None] * np.array([b.known_device, 1 - b.known_device])
    yes, no = np.broadcast_arrays(*choices(b, down, t, a, bal, known))
    refuse = {"best": no < yes, "approve_all": np.zeros_like(yes, bool), "refuse_all": np.ones_like(yes, bool)}[policy]
    if down == 0:                                        # nothing is broken, so no fallback is used
        refuse = np.zeros_like(refuse)
    cost = (np.where(refuse, no, yes) * w).sum((1, 2, 3))
    return cost, ((refuse & (no > 0)) * w).sum((1, 2, 3))


def outage_cost(b: Bank, down: int, length, policy: str = "best", nodes: int = 40):
    """Extra cost of an outage of each `length` (minutes) compared with normal running.

    One pass over time serves every length: the running integral is a spline antiderivative.
    Time is measured as u = sqrt(minutes), because ledger risk grows like sqrt(time) near zero.
    """
    length = np.atleast_1d(np.asarray(length, float))
    if down == 0:
        return np.zeros_like(length)
    u = np.linspace(0, np.sqrt(length.max()), nodes)
    rate, refused = cost_rate(b, down, u ** 2, policy)
    base = cost_rate(b, 0, [0.0])[0][0]
    total = CubicSpline(u, np.stack([rate - base, refused], 1) * 2 * u[:, None]).antiderivative()(np.sqrt(length))
    leaving = b.accounts * b.account_value * np.minimum(b.leave_rate_day * (np.maximum(total[:, 1], 0) / DAY) ** 1.5, 1.0)
    return b.payments_per_min * total[:, 0] + leaving


def length_points(b: Bank, n: int = 16):
    """Outage lengths and probabilities (Gauss-Hermite on the log-normal), capped at 7 days."""
    z, w = hermegauss(n)
    return np.minimum(b.outage_median * np.exp(b.outage_sigma * z), 7 * DAY), w / w.sum()
