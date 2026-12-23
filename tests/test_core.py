from itertools import permutations

import numpy as np
import pytest

from blackoutdrill.bank import FRAUD, LARGE, LEDGER, SMALL
from blackoutdrill.cost import cost_rate, expected_excess, length_points, lognormal_points, outage_cost
from blackoutdrill.detect import cusum, first_alarm, score_llr, stuck_alarm, threshold
from blackoutdrill.gateway import Receipt, decide
from blackoutdrill.planner import BITS, best_plan, failure_rates, shapley, yearly_cost
from blackoutdrill.simulate import direct_cost

banks = pytest.mark.parametrize("bank", [LARGE, SMALL], ids=lambda b: b.name)


def test_excess_formula():
    x = np.random.default_rng(0).normal(-3, 10, 2_000_000)
    assert expected_excess(-3.0, 10.0) == pytest.approx(np.maximum(x, 0).mean(), rel=.01)


def test_quadrature_recovers_mean_and_variance():
    x, w = lognormal_points(50, 1.5)
    assert x @ w == pytest.approx(50, rel=.002)
    assert np.sqrt(x ** 2 @ w - 50 ** 2) / 50 == pytest.approx(1.5, rel=.02)


@banks
@pytest.mark.parametrize("down", range(1, 8))
def test_formula_matches_payment_simulation(bank, down):
    b = bank.with_(leave_rate_day=0.0)
    for length in (30.0, 1440.0):
        sim, se = direct_cost(b, down, length, 400_000, np.random.default_rng(down))
        formula = outage_cost(b, down, length)[0] / (b.payments_per_min * length)
        assert abs(formula - sim) < 4 * se + .02 * abs(sim)


@banks
def test_costs_make_sense(bank):
    length = np.array([5., 60, 600, 1440])
    for m in range(1, 8):
        best = outage_cost(bank.with_(leave_rate_day=0.0), m, length)
        assert np.all(np.diff(best) > 0)
        for p in ("approve_all", "refuse_all"):
            assert np.all(best <= outage_cost(bank.with_(leave_rate_day=0.0), m, length, p) + 1e-6)
    assert cost_rate(bank, 0, [0.0])[1][0] == 0


@banks
def test_keeping_a_system_alive_never_costs_more(bank):
    """Up to 5 days, the range the model is meant for. Fails if a flood of fraud makes genuine customers disappear from the model."""
    length = np.geomspace(5, 5 * 1440, 30)
    cost = np.array([outage_cost(bank, m, length) for m in range(8)])
    for m in range(8):
        for bit in (1, 2, 4):
            if m & bit:
                assert np.all(cost[m & ~bit] <= cost[m] * (1 + 1e-6) + 1e-6)


@banks
def test_integration_is_converged(bank):
    for m in range(1, 8):
        assert outage_cost(bank, m, 700.0, nodes=40)[0] == pytest.approx(outage_cost(bank, m, 700.0, nodes=160)[0], rel=.01)
    assert length_points(bank)[1].sum() == pytest.approx(1)


@banks
def test_failure_rates_add_up(bank):
    own, vendor = failure_rates(bank)
    assert own.sum() == pytest.approx(sum(bank.own_failures)) and own[0] == 0
    assert vendor.sum() == bank.vendor_failures


@banks
def test_protection_helps_and_budget_is_respected(bank):
    cost = yearly_cost(bank)
    assert cost[7] == pytest.approx(0, abs=1e-6) and cost.argmax() == 0
    assert best_plan(bank, budget=0)[0] == []
    same = yearly_cost(bank.with_(backup_shares_vendor=True))
    assert same[7] > 0


def test_shapley_matches_all_orderings():
    v = np.random.default_rng(1).random(8)
    slow = np.zeros(3)
    for order in permutations(range(3)):
        m = 0
        for i in order:
            slow[i] += v[m | 1 << i] - v[m]
            m |= 1 << i
    np.testing.assert_allclose(shapley(v), slow / 6)
    assert BITS.shape == (8, 3)


def test_cusum_closed_form_matches_the_loop():
    x = np.random.default_rng(2).normal(-.1, 1, 500)
    s, slow = 0.0, []
    for v in x:
        s = max(0.0, s + v)
        slow.append(s)
    np.testing.assert_allclose(cusum(x), slow)


def test_detector():
    rng = np.random.default_rng(3)
    normal, stuck = rng.beta(1, 12, 20000), np.full(20000, .02)
    llr = score_llr(normal, stuck)
    h = threshold(100_000)
    assert (first_alarm(llr(rng.beta(1, 12, (200, 2000))), h) > 0).mean() < .05
    assert first_alarm(llr(np.full(200, .02)), h) > 0


def test_scorer_frozen_at_any_value_is_noticed():
    rng = np.random.default_rng(4)
    normal = rng.beta(1, 12, 20000)
    for value in (0.0, .02, .3, 1.0):
        assert 0 < stuck_alarm(normal, np.full((1, 200), value), 100_000)[0] < 20
    assert (stuck_alarm(normal, rng.beta(1, 12, (200, 2000)), 100_000) > 0).mean() < .05


def test_gateway():
    ok = Receipt("p1", .1, False)
    pay = dict(b=LARGE, payment_id="p1", amount=20.0, balance_seen=500.0, known_device=True, minutes=5.0)
    assert decide(**pay, down=0, receipt=ok).reason == "normal"
    assert decide(**pay, down=0, receipt=None).down == FRAUD              # no proof means not scored
    assert decide(**pay, down=0, receipt=Receipt("other", .1, False)).down == FRAUD
    assert decide(**pay, down=0, receipt=Receipt("p1", .9, True)).action == "refuse"
    assert decide(**{**pay, "balance_seen": 5.0}, down=0, receipt=ok).reason == "not enough money"
    assert decide(**{**pay, "amount": 5000.0, "known_device": False}, down=7, receipt=None).action == "refuse"
    assert decide(**pay, down=LEDGER, receipt=ok).action == "approve"
    with pytest.raises(ValueError):
        decide(**{**pay, "amount": float("nan")}, down=0, receipt=ok)
