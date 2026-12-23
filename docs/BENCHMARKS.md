# S2 Benchmark Notes: Public Evidence vs Unobservable Assumptions

> **Status: Partial (research only).** No bank or payments engineer has reviewed `blackoutdrill/bank.py` yet.
> Per `RULES.md` and `TASKS_TO_COMPLETE.md`, **no assumption in `bank.py` has been overwritten with invented numbers.**
> This document separates verified public statistics from parameters that still require real internal bank data.

## 1. Verified Public Benchmarks (2024–2025)

| Metric | Published figure | Source | Relation to `bank.py` |
| --- | --- | --- | --- |
| Overall EEA payment fraud rate (all rails, 2024) | **0.002%** of value (0.2 bps), EUR 4.2B total losses (up from EUR 3.5B in 2023) | EBA & ECB *Report on Payment Fraud* (Dec 2025) | Lower than `bank.py`'s assumed `fraud_rate = 0.002` (20 bps) — that 100x gap reflects all-rail value vs card/attack-exposed transaction count! |
| EU/EEA card fraud rate (2024) | **~0.033%** of value (~3 bps), ~EUR 1.3B losses, ~17M fraudulent card txs; **83–85%** CNP/remote; **17x higher** cross-border non-SCA | EBA & ECB (2024/2025 data) | Still ~6x lower than `bank.py`'s `0.002` (20 bps) baseline; **the 17x cross-border non-SCA multiplier** directly brackets `takeover_unknown = 12.0`! |
| Unplanned UK bank IT downtime (Jan 2023 – Feb 2025) | **>= 803 hours** across **>= 158 incidents** at 9 major UK banks (~8.8 outages/bank/year, avg ~5.1 h / ~305 min per incident) | UK Parliament Treasury Committee (2025) | Compare with `LARGE`: `sum(own_failures) + vendor = 5.05/yr`, `outage_median = 45 min`; `SMALL`: `2.5/yr`, `outage_median = 300 min`! Real bank mean incident duration is closer to `SMALL` (~5 h) than `LARGE` (45 min). |
| Major bank outage payment failure share | **56%** of online payments failed during Barclays Jan 31, 2025 mainframe degradation; est. up to **GBP 12.5M** compensation across incidents | UK Parliament Treasury Committee (2025) | Supports partial/degraded failure modeling rather than only binary up/down. |
| EU DORA ICT incidents | **733+** ICT-related incidents reported to BaFin in first active DORA monitoring window through late 2025 (effective Jan 17, 2025) | BaFin / EU DORA monitoring | Confirms third-party / ICT failures are frequent and regulated, motivating backup vendor diversity. |
| Systemic shared-vendor shock | July 2024 CrowdStrike update: est. **$5.4B** collective Fortune 500 loss | J.P. Morgan / industry analyses | Illustrates correlated `vendor_failures` tail risk modeled by `backup_shares_vendor`. |

## 2. What Remains Unobservable (Needs a Bank / Payments Engineer)

These parameters in `blackoutdrill/bank.py` **cannot** be accurately inferred from public reports and drive the sensitivity result (H4 failed: `fraud` came first in 60.5% of large-bank draws and 43.2% of small-bank draws):

1. `fraud_growth_per_hour = 0.40` — how quickly attackers discover disabled checks and ramp up volume.
2. `takeover_known = 1.5`, `takeover_unknown = 12.0` — device-recognition lift during a real login outage (public 17x non-SCA figure is cross-border, not login downtime).
3. `unrecovered = 0.35` — net charge-off rate on stand-in overdrafts after collections.
4. `refusal_cost = 0.60 / 0.80` and `leave_rate_day = 0.004` — support friction and non-linear churn (`(refused/DAY)^1.5`).
5. `repair_cost = 0.05` — manual reconciliation / replay cost per deferred payment.
6. `cascade = 0.15 / 0.05` and `vendor_failures = 0.05 / 1.0` — bank-specific shared-infrastructure topology.
7. `backup_cost = (1.5M, 1.2M, 3.0M)` / `(12k, 10k, 25k)` — real multi-vendor active-active quotes (see D6).

## 3. Implications for `bank.py` (without changing locked defaults)

If a bank engineer runs `experiments/run.py` with their own `Bank(...)` values, pay special attention to:
- **`fraud_rate`**: `0.002` (20 bps) is ~6x above average EU/EEA card fraud value rate (~3 bps), which inflates the value of `fraud` backups relative to `login` and `ledger` unless the bank operates in a high-CNP/high-risk segment.
- **`outage_median`**: UK Treasury Committee disclosures imply major-bank incidents average ~5 hours (skewed by multi-day events), so testing higher `outage_median` shifts value toward `fraud` and `ledger` (see `keep_alive.png`).
- **Modeling caveat discovered in `cost.py`**: see `results/history/audit_cost.json` — at long outages (`> 5.2 days` for `LARGE`), `cost.py`'s exogenous fraud ratio shrinks genuine lost-sale demand `(1 - fraud) * lost_sale`, causing `keep_alive(login)` to turn negative (`-14.66M` at 7 days). An additive-fraud formulation eliminates this artifact.
