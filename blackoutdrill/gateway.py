"""The decision made for each live payment, using the same formula as the planner.

`Receipt` is the safety rule: a payment without proof that the fraud scorer ran is treated
as "scorer down", even if the scorer claims to be healthy.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bank import FRAUD, LEDGER, Bank
from .cost import choices


@dataclass(frozen=True)
class Receipt:
    payment_id: str
    score: float
    block: bool


@dataclass(frozen=True)
class Decision:
    action: str                  # "approve", "refuse"
    reason: str
    down: int
    expected_loss: float


def decide(b: Bank, payment_id: str, amount: float, balance_seen: float, known_device: bool,
           down: int, minutes: float, receipt: Receipt | None) -> Decision:
    """`minutes` is the time since the outage began, which is also the age of `balance_seen`."""
    if not np.isfinite([amount, balance_seen, minutes]).all() or amount <= 0 or minutes < 0:
        raise ValueError("bad payment")
    if receipt is None or receipt.payment_id != payment_id:
        down |= FRAUD
    if not down & FRAUD and receipt.block:
        return Decision("refuse", "fraud score", down, 0.0)
    if not down & LEDGER and balance_seen < amount:
        return Decision("refuse", "not enough money", down, 0.0)
    if down == 0:
        return Decision("approve", "normal", 0, 0.0)
    yes, no = (float(x) for x in choices(b, down, minutes, amount, balance_seen, known_device))
    return (Decision("approve", "cheaper than refusing", down, yes) if yes <= no
            else Decision("refuse", "expected loss too high", down, no))
