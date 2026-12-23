"""S3: Repeat the Blackout Drill stand-in test on REAL public bank transactions.

Dataset: Czech Bank / Berka (PKDD'99 Financial Dataset, 1993-1998; Teradata mirror
`dnoeth/1999_Czech_financial_dataset_Teradata` with dates shifted +20 years to 2013-2018
and amounts divided by 10). 1,056,320 real transactions across 4,500 accounts.

Strict zero-leakage split:
  - Accounts are partitioned disjointly: 80% train accounts, 20% test accounts.
  - Time is partitioned disjointly: train windows end strictly before 2017-01-01;
    test windows start their 5-day horizon on or after 2017-01-01.
  - Test `balance_seen` is the account's actual end-of-day balance from the bank ledger.
  - Test `amount` is sampled from real debit transaction magnitudes in the test period
    (never from the target account's future rows, avoiding leakage).

Also directly tests the hypothesis in TASKS_TO_COMPLETE.md:
  "Our accounts have tidy pay days, which favours the 'last month' rule."
"""
from __future__ import annotations

import calendar
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from blackoutdrill.standin import (  # noqa: E402
    HISTORY,
    MAX_AGE,
    Accounts,
    approve,
    last_month,
    outcome_cost,
    predict,
    train,
)

RULES = (
    "trust_old_balance",
    "fixed_limit_50",
    "normal_drift_formula",
    "same_days_last_month",
    "same_calendar_day_last_month",
    "transformer",
    "transformer_plus_last_month",
)


def prev_month_offset(anchor_date: pd.Timestamp) -> int:
    """Days between `anchor_date` and the same calendar day one month earlier (28..31)."""
    y, m = anchor_date.year, anchor_date.month
    pm_y, pm_m = (y - 1, 12) if m == 1 else (y, m - 1)
    return int(calendar.monthrange(pm_y, pm_m)[1])


def load_berka_windows(n_train: int = 24_000, n_test: int = 20_000, seed: int = 0):
    path = ROOT / "data/berka/fin_trans.tsv"
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["trans_id", "account_id", "date", "amount", "balance", "type", "op", "k_symbol", "bank", "partner"],
        usecols=["trans_id", "account_id", "date", "amount", "balance", "type"],
        low_memory=False,
    )
    df["date"] = pd.to_datetime(df["date"])
    min_date = df["date"].min()
    df["day_idx"] = (df["date"] - min_date).dt.days.astype(np.int32)
    n_days = int(df["day_idx"].max()) + 1

    # Verify daily-level balance conservation:
    # For each (account, day), net amount delta should equal end_bal - prev_end_bal
    # (picking the transaction on that day matching prev_bal + day_sum when multiple exist).
    daily_amt = df.groupby(["account_id", "day_idx"], sort=True)["amount"].sum()
    daily_last_bal = df.sort_values(["account_id", "day_idx", "trans_id"]).groupby(["account_id", "day_idx"])["balance"].last()
    daily_multi = df.groupby(["account_id", "day_idx"])["balance"].apply(lambda s: s.values)
    # Fast exact conservation check on consecutive single-tx or ordered days:
    daily_df = pd.DataFrame({"sum_amt": daily_amt, "last_bal": daily_last_bal}).reset_index()
    daily_df["prev_bal"] = daily_df.groupby("account_id")["last_bal"].shift(1)
    ok = daily_df["prev_bal"].notna()
    simple_err = np.abs((daily_df.loc[ok, "prev_bal"] + daily_df.loc[ok, "sum_amt"]) - daily_df.loc[ok, "last_bal"])
    # Check multi-tx ambiguity: does ANY transaction row's balance on that day equal prev_bal + sum_amt?
    matched = 0
    total_chk = 0
    rng_chk = np.random.default_rng(0)
    sample_idx = rng_chk.choice(np.flatnonzero(ok.values), size=min(10_000, int(ok.sum())), replace=False)
    for idx in sample_idx:
        row = daily_df.iloc[idx]
        bals = daily_multi.loc[(row["account_id"], row["day_idx"])]
        target = row["prev_bal"] + row["sum_amt"]
        if np.min(np.abs(bals - target)) < 0.05:
            matched += 1
        total_chk += 1

    # Build per-account dense daily outflow & end-of-day balance arrays (compact float32).
    # Note sign: standin.py uses positive = net outflow (money leaving account).
    accounts = np.sort(df["account_id"].unique())
    acct_pos = {a: i for i, a in enumerate(accounts)}
    n_acct = len(accounts)

    daily_outflow = np.zeros((n_acct, n_days), dtype=np.float32)
    daily_end_bal = np.full((n_acct, n_days), np.nan, dtype=np.float32)
    # Track exact first/last active day per account.
    rows_a = daily_df["account_id"].map(acct_pos).to_numpy()
    rows_d = daily_df["day_idx"].to_numpy()
    daily_outflow[rows_a, rows_d] = (-daily_df["sum_amt"]).to_numpy(dtype=np.float32)
    daily_end_bal[rows_a, rows_d] = daily_df["last_bal"].to_numpy(dtype=np.float32)
    # Forward-fill end-of-day balance using exact cumulative outflow so no-tx days carry balance.
    # For any day with a balance observation, reset to it; otherwise prev_bal - outflow (= prev_bal).
    first_day = np.full(n_acct, n_days, dtype=np.int32)
    last_day = np.full(n_acct, -1, dtype=np.int32)
    np.minimum.at(first_day, rows_a, rows_d)
    np.maximum.at(last_day, rows_a, rows_d)

    # Disjoint account split (80% train / 20% test) AND disjoint time split (cutoff 2017-01-01).
    cutoff_date = pd.Timestamp("2017-01-01")
    cutoff_day = int((cutoff_date - min_date).days)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_acct)
    n_tr_acct = int(0.8 * n_acct)
    tr_accts = perm[:n_tr_acct]
    te_accts = perm[n_tr_acct:]

    def sample_windows(acct_ids, lo_day, hi_day, target_n, rng_s):
        # Eligible anchor days t0: history is [t0 - HISTORY + 1 .. t0], future is [t0 + 1 .. t0 + MAX_AGE].
        candidates = []
        for ai in acct_ids:
            d0 = max(int(first_day[ai]) + HISTORY - 1, lo_day)
            d1 = min(int(last_day[ai]) - MAX_AGE, hi_day)
            if d1 >= d0:
                candidates.append((ai, d0, d1, d1 - d0 + 1))
        weights = np.array([c[3] for c in candidates], dtype=np.float64)
        probs = weights / weights.sum()
        picks = rng_s.choice(len(candidates), size=target_n, p=probs)
        hist = np.empty((target_n, HISTORY), dtype=np.float64)
        fut = np.empty((target_n, MAX_AGE), dtype=np.float64)
        bal = np.empty(target_n, dtype=np.float64)
        offsets = np.empty(target_n, dtype=np.int32)
        for k, ci in enumerate(picks):
            ai, d0, d1, _ = candidates[ci]
            t0 = int(rng_s.integers(d0, d1 + 1))
            hist[k] = daily_outflow[ai, t0 - HISTORY + 1 : t0 + 1]
            fut[k] = daily_outflow[ai, t0 + 1 : t0 + 1 + MAX_AGE]
            # Exact last observed balance on or before t0
            obs = daily_end_bal[ai, first_day[ai] : t0 + 1]
            valid = np.flatnonzero(~np.isnan(obs))
            bal[k] = float(obs[valid[-1]]) if len(valid) else 0.0
            offsets[k] = prev_month_offset(min_date + pd.Timedelta(days=t0))
        return Accounts(hist, fut), bal, offsets

    tr_data, _, _ = sample_windows(tr_accts, HISTORY - 1, cutoff_day - MAX_AGE - 1, n_train, np.random.default_rng(seed + 11))
    te_data, te_bal, te_offsets = sample_windows(te_accts, cutoff_day, n_days - MAX_AGE - 1, n_test, np.random.default_rng(seed + 23))

    # Real debit magnitudes from the test period (independent pool, no target-account future leakage).
    debit_mask = (df["date"] >= cutoff_date) & (df["amount"] < 0)
    real_debits = (-df.loc[debit_mask, "amount"]).to_numpy(dtype=np.float64)
    real_debits = real_debits[real_debits > 0]
    te_amt = np.random.default_rng(seed + 37).choice(real_debits, size=n_test, replace=True)

    meta = {
        "source": "dnoeth/1999_Czech_financial_dataset_Teradata (PKDD'99 Berka Czech Bank)",
        "rows": int(len(df)),
        "accounts_total": int(n_acct),
        "accounts_train": int(len(tr_accts)),
        "accounts_test": int(len(te_accts)),
        "date_range": [str(df["date"].min().date()), str(df["date"].max().date())],
        "cutoff_date": str(cutoff_date.date()),
        "n_train_windows": int(n_train),
        "n_test_windows": int(n_test),
        "daily_balance_conservation_last_row_lt_005": round(float((simple_err < 0.05).mean()), 4),
        "daily_balance_conservation_any_intraday_row_lt_005": round(float(matched / total_chk), 4),
        "test_balance_quantiles": {str(q): round(float(v), 2) for q, v in zip((0.05, 0.25, 0.5, 0.75, 0.95), np.quantile(te_bal, (0.05, 0.25, 0.5, 0.75, 0.95)))},
        "test_balance_negative_share": round(float((te_bal < 0).mean()), 4),
        "real_debit_amount_quantiles": {str(q): round(float(v), 2) for q, v in zip((0.1, 0.25, 0.5, 0.75, 0.9), np.quantile(te_amt, (0.1, 0.25, 0.5, 0.75, 0.9)))},
        "test_history_zero_day_share": round(float((te_data.history == 0).mean()), 4),
        "test_future_nonzero_5d_share": round(float((np.abs(te_data.future).sum(1) > 0).mean()), 4),
    }
    return tr_data, te_data, te_bal, te_amt, te_offsets, meta


def _train_one_job(args):
    tr_data, seed, residual, steps = args
    t0 = time.time()
    net = train(tr_data, seed=seed, residual=residual, steps=steps)
    state = {k: v.cpu() for k, v in net.state_dict().items()}
    return seed, residual, state, round(time.time() - t0, 1)


def calendar_month_rule(history: np.ndarray, offsets: np.ndarray, age: int) -> np.ndarray:
    """Cumulative outflow over the same calendar days one month earlier (offset in 28..31)."""
    n = history.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for k in range(age):
        idx = HISTORY - offsets + k
        idx = np.clip(idx, 0, HISTORY - 1)
        out += history[np.arange(n), idx]
    return out


def eval_models(te_data: Accounts, te_bal: np.ndarray, te_amt: np.ndarray, te_offsets: np.ndarray, models_by_seed):
    from blackoutdrill.standin import StandIn
    import torch

    n_test = len(te_bal)
    ones = np.ones((n_test, 1))
    seeds = sorted(models_by_seed.keys())
    per_seed = []
    for seed in seeds:
        plain = StandIn()
        plain.load_state_dict(models_by_seed[seed][False])
        plain.eval()
        plus = StandIn()
        plus.load_state_dict(models_by_seed[seed][True])
        plus.eval()

        row_out = {}
        for age in range(1, MAX_AGE + 1):
            spent = te_data.future[:, :age].sum(1)
            mean = te_data.history.mean(1) * age
            sd = np.maximum(te_data.history.std(1) * np.sqrt(age), 1e-3)
            same = last_month(te_data.history)[:, age - 1]
            same_cal = calendar_month_rule(te_data.history, te_offsets, age)
            days = np.full(n_test, age)
            # Robust spread on active days (fallback to 1.0 when median(|x-med|) == 0 due to sparse real days!)
            usual = np.abs(te_data.history - np.median(te_data.history, 1, keepdims=True))
            mad = np.median(usual, 1)
            noise = np.where(mad > 0, 1.48 * mad * np.sqrt(2 * age) + 1.0, np.maximum(sd, 1.0))

            wp, mp, sp = predict(plain, te_data.history, days, residual=False)
            wr, mr, sr = predict(plus, te_data.history, days, residual=True)

            yes = {
                "trust_old_balance": te_amt <= te_bal,
                "fixed_limit_50": (te_amt <= 50.0) & (te_amt <= te_bal),
                "normal_drift_formula": approve(ones, mean[:, None], sd[:, None], te_bal, te_amt),
                "same_days_last_month": approve(ones, same[:, None], noise[:, None], te_bal, te_amt),
                "same_calendar_day_last_month": approve(ones, same_cal[:, None], noise[:, None], te_bal, te_amt),
                "transformer": approve(wp, mp, sp, te_bal, te_amt),
                "transformer_plus_last_month": approve(wr, mr, sr, te_bal, te_amt),
            }
            real = te_amt <= te_bal - spent
            # Also track point-forecast MAE of spending
            mae = {
                "trust_old_balance": float(np.abs(spent).mean()),
                "normal_drift_formula": float(np.abs(mean - spent).mean()),
                "same_days_last_month": float(np.abs(same - spent).mean()),
                "same_calendar_day_last_month": float(np.abs(same_cal - spent).mean()),
                "transformer": float(np.abs((wp * mp).sum(1) - spent).mean()),
                "transformer_plus_last_month": float(np.abs((wr * mr).sum(1) - spent).mean()),
            }
            row_out[age] = {
                k: (
                    float(outcome_cost(yes[k], te_bal, spent, te_amt).mean()),
                    float((yes[k] == real).mean()),
                    mae.get(k),
                )
                for k in RULES
            }
        per_seed.append(row_out)

    by_age = {}
    for age in range(1, MAX_AGE + 1):
        by_age[str(age)] = {}
        for k in RULES:
            costs = [r[age][k][0] for r in per_seed]
            matches = [r[age][k][1] for r in per_seed]
            maes = [r[age][k][2] for r in per_seed if r[age][k][2] is not None]
            entry = {
                "cost_per_payment": round(float(np.mean(costs)), 4),
                "cost_min_max": [round(float(min(costs)), 4), round(float(max(costs)), 4)],
                "match_with_bank": round(float(np.mean(matches)), 4),
            }
            if maes:
                entry["mae_spent"] = round(float(np.mean(maes)), 2)
            by_age[str(age)][k] = entry
    return by_age


def plot_comparison(syn: dict, berka: dict, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    keys_order = [
        ("trust_old_balance", "trust old balance"),
        ("fixed_limit_50", "fixed limit 50"),
        ("normal_drift_formula", "normal drift formula"),
        ("same_days_last_month", "same days last month (-30d)"),
        ("same_calendar_day_last_month", "same calendar day last mo"),
        ("transformer", "transformer"),
        ("transformer_plus_last_month", "transformer + last month"),
    ]
    for ax, data, title in ((axes[0], syn, "Synthetic (tidy 30-day pay days)"), (axes[1], berka, "Real Berka Czech Bank (2017–2018 test)")):
        by_age = data["by_age_days"]
        age_keys = sorted(by_age.keys(), key=int)
        ages = np.array([int(k) for k in age_keys])
        for key, label in keys_order:
            if key not in by_age[age_keys[0]]:
                continue
            y = np.array([by_age[k][key]["cost_per_payment"] for k in age_keys])
            lo = np.array([by_age[k][key]["cost_min_max"][0] for k in age_keys])
            hi = np.array([by_age[k][key]["cost_min_max"][1] for k in age_keys])
            (line,) = ax.plot(ages, y, marker="o", linewidth=2, label=label)
            ax.fill_between(ages, lo, hi, color=line.get_color(), alpha=0.14)
        ax.set_xticks(ages)
        ax.set_xlabel("Age of last known balance (days)")
        ax.set_ylabel("Cost per payment (lower is better)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5, loc="best")
    fig.suptitle("S3 Stand-in test: synthetic vs real bank transactions (3 seeds)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    t0 = time.time()
    seeds = 3
    steps = 900
    print("Loading real Berka bank dataset...", flush=True)
    tr_data, te_data, te_bal, te_amt, te_offsets, meta = load_berka_windows(n_train=24_000, n_test=20_000, seed=0)
    print(json.dumps(meta, indent=1), flush=True)
    print(f"Training {seeds} seeds x 2 versions ({steps} steps each) across 6 workers...", flush=True)

    jobs = [(tr_data, s, res, steps) for s in range(seeds) for res in (False, True)]
    models_by_seed = {s: {} for s in range(seeds)}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for seed, res, state, secs in pool.map(_train_one_job, jobs):
            models_by_seed[seed][res] = state
            print(f"  seed={seed} residual={res} done in {secs}s", flush=True)

    by_age = eval_models(te_data, te_bal, te_amt, te_offsets, models_by_seed)
    res = {
        "seeds": seeds,
        "steps": steps,
        "dataset": meta,
        "by_age_days": by_age,
        "seconds": round(time.time() - t0, 1),
    }
    out_json = ROOT / "results/standin_berka.json"
    out_json.write_text(json.dumps(res, indent=1))

    syn_json = ROOT / "results/standin.json"
    if syn_json.exists():
        plot_comparison(json.loads(syn_json.read_text()), res, ROOT / "results/standin_berka.png")

    print(f"Saved {out_json} in {res['seconds']}s")
    for age, row in by_age.items():
        print(age, {k: (v["cost_per_payment"], v["match_with_bank"]) for k, v in row.items()})


if __name__ == "__main__":
    main()
