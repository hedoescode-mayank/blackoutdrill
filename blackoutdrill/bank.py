"""Two example banks. EVERY NUMBER IS AN ASSUMPTION, not data from a real bank.

Banks do not publish cost per minute per system, so results are only trusted where they
survive the sensitivity test in experiments/run.py. Money is in one currency unit; time is in minutes.
"""
from dataclasses import dataclass, replace

LOGIN, FRAUD, LEDGER = 1, 2, 4                 # bits of a "down" mask
SYSTEMS = ("login", "fraud", "ledger")
DAY, YEAR = 1440.0, 525_600.0


@dataclass(frozen=True)
class Bank:
    name: str
    accounts: float
    payments_per_min: float
    # payments
    amount_mean: float = 50.0
    amount_cv: float = 1.5
    margin: float = 0.02                       # income as a share of the amount
    refusal_cost: float = 0.60                 # support and goodwill per refused payment
    # fraud: rate(a) = fraud_rate * (a / amount_mean) ** fraud_slope
    fraud_rate: float = 0.002
    fraud_slope: float = 0.5
    fraud_catch: float = 0.80                  # share caught when the scorer works
    fraud_false_alarm: float = 0.005
    fraud_growth_per_hour: float = 0.40        # criminals notice that checks are off
    # login
    known_device: float = 0.75                 # share of payments from a recognised device
    takeover_known: float = 1.5                # fraud multiplier without login checks
    takeover_unknown: float = 12.0
    # ledger
    balance_mean: float = 900.0
    balance_cv: float = 1.8
    spend_per_day: float = 45.0                # net outflow of an account
    spend_sd_per_day: float = 120.0
    unrecovered: float = 0.35                  # share of overspending never paid back
    repair_cost: float = 0.05                  # per payment posted later by hand or replay
    # customers leaving
    account_value: float = 60.0
    leave_rate_day: float = 0.004              # leaving after a full day of total refusal
    # failures per year and their length
    own_failures: tuple = (2.0, 2.0, 1.0)
    cascade: float = 0.15                      # chance that one failure also takes down each other system
    vendor_failures: float = 0.05              # shared vendor: all three stop together
    outage_median: float = 45.0
    outage_sigma: float = 1.2                  # log-normal spread
    backup_cost: tuple = (1.5e6, 1.2e6, 3.0e6)  # per year
    backup_shares_vendor: bool = False         # a backup on the same vendor dies with it

    def with_(self, **k):
        return replace(self, **k)


LARGE = Bank("large", accounts=4e7, payments_per_min=20_000)
SMALL = Bank("small", accounts=2e5, payments_per_min=60, amount_mean=30.0, balance_mean=500.0,
             spend_per_day=25.0, spend_sd_per_day=70.0, fraud_catch=0.65, refusal_cost=0.80,
             own_failures=(0.5, 0.5, 0.5), cascade=0.05, vendor_failures=1.0, outage_median=300.0,
             backup_cost=(1.2e4, 1.0e4, 2.5e4))
