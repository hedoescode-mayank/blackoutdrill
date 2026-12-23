"""Stand-in decisions while the ledger is down: is there still money in this account?

The model never says yes or no. It predicts how much money left the account since the last
balance we saw, as a mixture of normals. The decision is then the same cost rule as everywhere
else, because the expected excess of a normal mixture is a weighted sum of a closed form.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .cost import expected_excess

HISTORY, MAX_AGE = 60, 5                       # days
UNRECOVERED, MARGIN, REFUSAL = 0.35, 0.02, 0.60


@dataclass
class Accounts:
    history: np.ndarray                        # (n, HISTORY) net outflow per day, oldest first
    future: np.ndarray                         # (n, MAX_AGE)


def make_accounts(n: int, rng) -> Accounts:
    """Synthetic accounts: pay day, rent day, weekend habits and random large purchases."""
    days = np.arange(HISTORY + MAX_AGE)
    daily = rng.lognormal(3.2, .6, (n, 1))
    start = rng.integers(0, 30, (n, 1))
    weekend = 1 + rng.uniform(0, 1.5, (n, 1)) * (((days + rng.integers(0, 7, (n, 1))) % 7) >= 5)
    flow = daily * weekend * rng.gamma(1.5, 1 / 1.5, (n, len(days)))
    flow += (rng.random((n, len(days))) < .03) * daily * rng.lognormal(1.8, .6, (n, len(days)))
    month = (days + start) % 30
    income = daily * rng.uniform(32, 48, (n, 1))
    rent = income * rng.uniform(.15, .45, (n, 1))
    rent_day = rng.integers(1, 30, (n, 1))
    flow += rent * (month == rent_day) - income * (month == 0)
    return Accounts(flow[:, :HISTORY], flow[:, HISTORY:])


def last_month(history):
    """(n, MAX_AGE) total outflow over the same days one pay cycle (30 days) earlier."""
    return np.cumsum(history[:, HISTORY - 30:HISTORY - 30 + MAX_AGE], 1)


def scale_of(history):
    return np.abs(history).mean(1, keepdims=True) + 1.0


class StandIn(nn.Module):
    """Transformer encoder over days. Each day is one token; the query token carries the age."""

    def __init__(self, width: int = 48, layers: int = 2, parts: int = 4):
        super().__init__()
        self.parts = parts
        self.value = nn.Linear(2, width)
        self.day = nn.Parameter(torch.randn(HISTORY, width) * .02)
        self.age = nn.Embedding(MAX_AGE + 1, width)
        block = nn.TransformerEncoderLayer(width, 4, 2 * width, 0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.head = nn.Linear(width, 3 * parts)

    def forward(self, history, age):
        """history is already divided by its scale. Returns log-weights, means, sds."""
        squash = torch.sign(history) * torch.log1p(history.abs())
        x = self.value(torch.stack([history / 10, squash], -1)) + self.day
        x = self.body(torch.cat([x, self.age(age)[:, None]], 1))[:, -1]
        w, m, s = self.head(x).chunk(3, -1)
        return w.log_softmax(-1), m * 5, nn.functional.softplus(s) + .05


def nll(out, target):
    w, m, s = out
    z = (target[:, None] - m) / s
    return -(w - s.log() - z ** 2 / 2).logsumexp(-1).mean()


def train(data: Accounts, seed: int, residual: bool = False, steps: int = 900, batch: int = 256) -> StandIn:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scale = scale_of(data.history)
    x = torch.tensor(data.history / scale, dtype=torch.float32)
    # residual=True: predict only what last month does not already explain
    known = last_month(data.history) if residual else 0.0
    y = torch.tensor((np.cumsum(data.future, 1) - known) / scale, dtype=torch.float32)
    net = StandIn()
    opt = torch.optim.AdamW(net.parameters(), 3e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    for _ in range(steps):
        i = torch.as_tensor(rng.integers(0, len(x), batch))
        age = torch.as_tensor(rng.integers(1, MAX_AGE + 1, batch))
        loss = nll(net(x[i], age), y[i, age - 1])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        plan.step()
    return net.eval()


@torch.no_grad()
def predict(net: StandIn, history, age, residual: bool = False):
    scale = scale_of(history)
    w, m, s = net(torch.tensor(history / scale, dtype=torch.float32), torch.as_tensor(age))
    base = last_month(history)[np.arange(len(age)), np.asarray(age) - 1][:, None] if residual else 0.0
    return w.exp().numpy().astype(float), m.numpy() * scale + base, s.numpy() * scale


def approve(weight, mean, sd, balance, amount):
    """Approve when the expected unrecovered overspend is below the expected lost sale."""
    from scipy.special import ndtr
    gap = (balance[:, None] - mean)
    extra = expected_excess(amount[:, None] - gap, sd) - expected_excess(-gap, sd)
    can_pay = ndtr((gap - amount[:, None]) / sd)
    sale = MARGIN * amount + REFUSAL
    return UNRECOVERED * (weight * extra).sum(1) < (weight * can_pay).sum(1) * sale


def outcome_cost(yes, balance, spent, amount):
    """What each decision really cost once the true balance is known."""
    left = balance - spent
    over = np.maximum(amount - left, 0) - np.maximum(-left, 0)
    return np.where(yes, UNRECOVERED * over, (left >= amount) * (MARGIN * amount + REFUSAL))
