"""Which systems to protect. Exact answers over all 8 failure masks and all 8 plans."""
from __future__ import annotations

from math import factorial

import numpy as np

from .bank import SYSTEMS, Bank
from .cost import length_points, outage_cost

MASKS = np.arange(8)
BITS = (MASKS[:, None] >> np.arange(3)) & 1


def failure_rates(b: Bank):
    """Yearly rate of each down-mask: own failures that may spread, and the shared vendor.

    One system fails, then each other system falls independently with chance `cascade`.
    """
    own = np.zeros(8)
    for i, rate in enumerate(b.own_failures):
        others = BITS[:, [j for j in range(3) if j != i]].sum(1)
        own += rate * BITS[:, i] * b.cascade ** others * (1 - b.cascade) ** (2 - others)
    vendor = np.zeros(8)
    vendor[7] = b.vendor_failures
    return own, vendor


def yearly_cost(b: Bank, policy: str = "best") -> np.ndarray:
    """Expected outage cost per year for every protection plan (mask of systems with a backup)."""
    length, p = length_points(b)
    per_event = np.array([outage_cost(b, int(m), length, policy) @ p for m in MASKS])
    own, vendor = failure_rates(b)
    left = MASKS[:, None] & ~MASKS[None, :]                # still down: failed and not protected
    under_vendor = np.broadcast_to(MASKS[:, None], left.shape) if b.backup_shares_vendor else left
    return own @ per_event[left] + vendor @ per_event[under_vendor]


def best_plan(b: Bank, budget: float = np.inf, cost: np.ndarray | None = None):
    """Plan with the lowest outage cost plus backup cost, within the budget."""
    cost = yearly_cost(b) if cost is None else cost
    price = BITS @ np.array(b.backup_cost)
    total = np.where(price <= budget, cost + price, np.inf)
    best = int(total.argmin())
    return [s for i, s in enumerate(SYSTEMS) if best >> i & 1], total


def shapley(value: np.ndarray) -> np.ndarray:
    """Fair share of each system in the savings, exact for 3 systems: value[mask]."""
    n = 3
    size = BITS.sum(1)
    out = np.zeros(n)
    for i in range(n):
        without = MASKS[BITS[:, i] == 0]
        w = np.array([factorial(s) * factorial(n - s - 1) / factorial(n) for s in size[without]])
        out[i] = w @ (value[without | 1 << i] - value[without])
    return out


def keep_alive(b: Bank, length) -> np.ndarray:
    """All three are failing and one can be kept up. Money saved by each choice, (lengths, 3)."""
    full = outage_cost(b, 7, length)
    return np.stack([full - outage_cost(b, 7 & ~(1 << i), length) for i in range(3)], 1)


def crossings(length: np.ndarray, saved: np.ndarray):
    """Outage lengths where the best system to keep changes: [(minutes, from, to)]."""
    top = saved.argmax(1)
    out = []
    for k in np.flatnonzero(np.diff(top)):
        i, j = top[k], top[k + 1]
        g0, g1 = saved[k, i] - saved[k, j], saved[k + 1, i] - saved[k + 1, j]
        x = np.log(length[k]) + g0 / (g0 - g1) * np.log(length[k + 1] / length[k])
        out.append((round(float(np.exp(x)), 1), SYSTEMS[i], SYSTEMS[j]))
    return out
