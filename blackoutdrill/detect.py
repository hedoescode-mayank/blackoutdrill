"""Notice a scorer that is alive but wrong, from its scores alone.

Page's CUSUM: add up log-likelihood ratios and restart at zero,

    S = max(0, S + llr(x)),   alarm when S > h

It is the fastest possible detector for a known change (Moustakides, 1986). The recursion
has a closed form, S_n = C_n - min(C_0..C_n) with C the running total, so a whole stream is
two cumulative operations and no loop.
"""
from __future__ import annotations

import numpy as np


def score_llr(normal: np.ndarray, broken: np.ndarray, bins: int = 20):
    """Learn a log-likelihood ratio per score bin. Laplace smoothing keeps it finite."""
    edges = np.unique(np.quantile(normal, np.linspace(0, 1, bins + 1)[1:-1]))
    count = lambda x: np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1) + 1.0
    p, q = count(normal), count(broken)
    table = np.log(q / q.sum()) - np.log(p / p.sum())
    return lambda x: table[np.searchsorted(edges, x, side="right")]


def cusum(llr: np.ndarray) -> np.ndarray:
    total = np.cumsum(llr, axis=-1)
    floor = np.minimum(np.minimum.accumulate(total, axis=-1), 0.0)
    return total - floor


def threshold(false_alarm_every: float) -> float:
    """Lorden's bound: h = ln(N) gives at least N observations between false alarms."""
    return float(np.log(false_alarm_every))


def first_alarm(llr: np.ndarray, h: float) -> np.ndarray:
    """1-based index of the first alarm on the last axis, or -1."""
    hit = cusum(llr) > h
    return np.where(hit.any(-1), hit.argmax(-1) + 1, -1)


def stuck_alarm(normal: np.ndarray, scores: np.ndarray, false_alarm_every: float, bins: int = 20) -> np.ndarray:
    """First alarm for a scorer frozen at ANY value, without having seen that fault before.

    One CUSUM per score bin, each asking "did half of all payments move into my bin?". Running
    k detectors at once multiplies false alarms by at most k, so the threshold is ln(k N).
    """
    edges = np.unique(np.quantile(normal, np.linspace(0, 1, bins + 1)[1:-1]))
    k = len(edges) + 1
    share = (np.bincount(np.searchsorted(edges, normal, side="right"), minlength=k) + 1.0) / (len(normal) + k)
    where, first = np.searchsorted(edges, scores, side="right"), np.full(scores.shape[:-1], np.iinfo(int).max)
    for j in range(k):
        alarm = first_alarm(np.where(where == j, np.log(.5 / share[j] + .5), np.log(.5)), threshold(k * false_alarm_every))
        first = np.where(alarm > 0, np.minimum(first, alarm), first)
    return np.where(first == np.iinfo(int).max, -1, first)
