"""Stand-in model against simpler rules, 3 seeds in parallel. About 9 minutes on 4 cores."""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from blackoutdrill.standin import MAX_AGE, approve, last_month, make_accounts, outcome_cost, predict, train  # noqa: E402

RULES = ("trust_old_balance", "fixed_limit_50", "normal_drift_formula", "same_days_last_month", "transformer", "transformer_plus_last_month")


def one(seed, n_train=20_000, n_test=20_000):
    data = make_accounts(n_train, np.random.default_rng(seed))
    plain, plus = train(data, seed), train(data, seed, residual=True)
    rng = np.random.default_rng(1000 + seed)
    a = make_accounts(n_test, rng)
    typical = np.abs(a.history).mean(1)
    balance, amount = typical * rng.lognormal(1.2, 1.0, n_test), typical * rng.lognormal(-.6, .9, n_test)
    ones, out = np.ones((n_test, 1)), {}
    for age in range(1, MAX_AGE + 1):
        spent = a.future[:, :age].sum(1)
        mean, sd = a.history.mean(1) * age, a.history.std(1) * np.sqrt(age)
        same, days = last_month(a.history)[:, age - 1], np.full(n_test, age)
        usual = np.abs(a.history - np.median(a.history, 1, keepdims=True))
        noise = 1.48 * np.median(usual, 1) * np.sqrt(2 * age) + 1        # robust spread, ignores pay day and rent
        yes = {"trust_old_balance": amount <= balance,
               "fixed_limit_50": (amount <= 50) & (amount <= balance),
               "normal_drift_formula": approve(ones, mean[:, None], sd[:, None], balance, amount),
               "same_days_last_month": approve(ones, same[:, None], noise[:, None], balance, amount),
               "transformer": approve(*predict(plain, a.history, days), balance, amount),
               "transformer_plus_last_month": approve(*predict(plus, a.history, days, residual=True), balance, amount)}
        real = amount <= balance - spent
        out[age] = {k: (outcome_cost(yes[k], balance, spent, amount).mean(), (yes[k] == real).mean()) for k in RULES}
    return out


def main(seeds=3):
    print("Expected time: about 9 minutes on 4 CPU cores.", flush=True)
    start = time.time()
    with ProcessPoolExecutor(seeds) as pool:
        runs = list(pool.map(one, range(seeds)))
    res = {"seeds": seeds, "by_age_days": {age: {k: {
        "cost_per_payment": round(float(np.mean([r[age][k][0] for r in runs])), 4),
        "cost_min_max": [round(float(f([r[age][k][0] for r in runs])), 4) for f in (min, max)],
        "match_with_bank": round(float(np.mean([r[age][k][1] for r in runs])), 4)} for k in RULES} for age in runs[0]}}
    res["seconds"] = round(time.time() - start, 1)
    (ROOT / "results/standin.json").write_text(json.dumps(res, indent=1))
    for age, row in res["by_age_days"].items():
        print(age, {k: (v["cost_per_payment"], v["match_with_bank"]) for k, v in row.items()})


if __name__ == "__main__":
    main()
