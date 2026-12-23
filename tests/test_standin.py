import numpy as np
import pytest

torch = pytest.importorskip("torch")

from blackoutdrill.standin import MAX_AGE, StandIn, approve, make_accounts, nll, outcome_cost, predict


def test_nll_matches_scipy():
    from scipy.stats import norm
    w, m, s = np.array([.3, .7]), np.array([0., 2.]), np.array([1., .5])
    y = np.array([.4, 1.9])
    want = -np.log((w * norm.pdf(y[:, None], m, s)).sum(1)).mean() - .5 * np.log(2 * np.pi)
    out = [torch.tensor(np.tile(v, (2, 1))) for v in (np.log(w), m, s)]
    assert nll(out, torch.tensor(y)).item() == pytest.approx(want)


def test_a_sure_prediction_gives_the_perfect_decision():
    balance, spent, amount = np.array([100., 100.]), np.array([20., 95.]), np.array([50., 50.])
    yes = approve(np.ones((2, 1)), spent[:, None], np.full((2, 1), 1e-6), balance, amount)
    assert yes.tolist() == [True, False] and outcome_cost(yes, balance, spent, amount).sum() == 0


def test_shapes_and_future_is_hidden():
    a = make_accounts(8, np.random.default_rng(0))
    out = predict(StandIn(), a.history, np.full(8, MAX_AGE))
    assert all(x.shape == (8, 4) for x in out) and np.allclose(out[0].sum(1), 1)
    assert a.history.shape[1] == 60 and a.future.shape[1] == MAX_AGE
