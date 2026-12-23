# Blackout Drill: which payment system must stay alive?

Login, fraud scoring and the ledger can each go down. A bank cannot choose what fails, only what to
protect and how to act. This project prices all 7 failure combinations for a large and a small bank,
then kills the real services in Docker to check that the gateway behaves as planned.

**Every cost is an assumption** (`blackoutdrill/bank.py`). Payments are synthetic and everything ran on one computer.
Trust the patterns that survive the sensitivity test, not the amounts.

## The most a backup is worth per year (currency units)

| Backup | Large bank | Small bank |
| --- | --- | --- |
| login | 890,686 | 16,191 |
| fraud | 1,122,294 | 15,555 |
| ledger | 360,225 | 10,591 |

- **The answer can change with time.** In a total blackout the small bank should first save login, and after about
  36 hours fraud scoring. The large bank should save fraud scoring throughout.
- **Vendor choice matters most for the small bank.** With backups at the same vendor it loses 60% of their
  value, the large bank 2.5%. This follows largely from how often we assume each vendor fails.
- **Do not simply refuse everything.** Pricing each payment cuts the cost of a one-day blackout by 40% (large) and
  56% (small).
- **"Protect fraud first" is not a safe rule.** With assumptions varied between half and double, fraud came first in
  60% of large-bank and 39% of small-bank draws. We predicted at least 70%, so that hypothesis failed.

![Money saved by keeping one system alive](results/keep_alive.png)

## Killing and freezing real services

Four containers and 100 payments per second. Each of the 7 combinations was killed 3 times for about 5 seconds, and each
service was frozen once. Ranges show the runs.

**Large bank**

| System | Approved / refused | p50 ms | p99 ms | Slowest ms | Noticed within, ms* |
| --- | --- | --- | --- | --- | --- |
| killed: login | 1288 / 260 | 14 to 15 | 29.7 to 31 | 270 | 78 to 109 |
| killed: fraud | 1278 / 269 | 13 to 14 | 28 to 31 | 270 | 63 to 78 |
| killed: login+fraud | 1275 / 318 | 13 to 14 | 184.2 to 197.4 | 285 | 63 to 78 |
| killed: ledger | 1300 / 248 | 4 to 6 | 19 to 21.7 | 268 | 62 to 78 |
| killed: login+ledger | 1299 / 290 | 4 to 5 | 17 to 20 | 264 | 62 |
| killed: fraud+ledger | 1320 / 268 | 4 to 5 | 19 to 19.7 | 264 | 62 to 78 |
| killed: login+fraud+ledger | 1290 / 345 | 2 to 3 | 244 to 252.3 | 265 | 78 to 94 |
| frozen: login | 429 / 71 | 18 | 330 | 386 | 328 |
| frozen: fraud | 436 / 64 | 19 | 322.2 | 386 | 328 |
| frozen: ledger | 430 / 72 | 5 | 270.9 | 283 | 297 |

**Small bank**

| System | Approved / refused | p50 ms | p99 ms | Slowest ms | Noticed within, ms* |
| --- | --- | --- | --- | --- | --- |
| killed: login | 1115 / 432 | 13 to 14 | 28.9 to 66.4 | 269 | 62 to 94 |
| killed: fraud | 1132 / 410 | 12 to 14 | 28.9 to 39.5 | 270 | 78 |
| killed: login+fraud | 1092 / 498 | 11 to 12 | 183.4 to 190.6 | 285 | 62 to 78 |
| killed: ledger | 1152 / 396 | 4 to 6 | 19 to 23.4 | 264 | 78 to 94 |
| killed: login+ledger | 1115 / 476 | 4 to 5 | 17 to 179.3 | 264 | 62 to 78 |
| killed: fraud+ledger | 1158 / 431 | 4 | 19 to 189.1 | 265 | 63 to 78 |
| killed: login+fraud+ledger | 1105 / 530 | 2 to 3 | 245.4 to 254 | 264 | 78 |
| frozen: login | 375 / 127 | 17 | 331 | 392 | 297 |
| frozen: fraud | 383 / 117 | 16 | 316 | 326 | 328 |
| frozen: ledger | 379 / 121 | 7.5 | 276.1 | 296 | 297 |

\* Upper bound: from issuing the Docker command to the first *answer* with the right failure mask. For kills, Docker's own
clock puts detection at a few milliseconds.

- **No payment got an error** in 27,938 sent during 48 outages, and no healthy service was marked down.
- **All 25,094 decisions match the formula** when recomputed outside the containers. That checks the plumbing, not the
  model. The old, wrong fraud model would have changed 17 of them, because these outages last seconds.
- **The books balance.** 15,136 payments approved without a ledger were posted later, each exactly once. The price:
  48 account overdrafts over the 48 runs.
- **Freezing is harder than killing.** A killed service drops its connections at once. A frozen one makes payments wait
  for the 250 ms timeout, for the first 0.9 seconds or so.
- **A short stall is not an outage.** An earlier version called a healthy ledger dead after one slow moment. With ten 400 ms
  stalls, the old rule marked it down 10 times and decided 2,179 of 3,256 payments without it. The new rule: 0 times and 175.
  The price is slower payments in real outages (D12 in docs/DECISIONS.md).
- **A scorer that runs but is wrong is caught too:** a forged receipt at payment 1, a score stuck at a low value or at
  zero after 5 to 7 payments.

The approved column is not the cost of an outage. Accounts also run low on money during each run.

## Old balances and hidden failures

- **Real accounts reversed the synthetic result.** On 1,056,320 Berka bank transactions, trusting the old balance beat every
  model: cost 0.54 per payment at 5 days, against 0.99 for the drift formula and 3.18 for transformer plus last month.
  On synthetic accounts the transformer plus last month was best (0.38) and the old balance worst among the table's rules (6.18).
- **Fraud graph (Elliptic Bitcoin).** Graph features raised F1 from 0.728 to 0.770. Every model collapsed after a market shift.
- **A scorer whose values are all halved is missed** 55% of the time within 5,000 payments.

![Cost of deciding on an old balance](results/standin.png)

## What is still weak

- No bank engineer has checked the assumptions. This is the biggest gap (S2, docs/BENCHMARKS.md).
- The cost model is meant for outages up to 5 days. Beyond that, customers without a pay day run out of money in it, and for
  the large bank keeping the ledger alive then looks harmful.
- The gateway keeps unposted payments in memory. If it dies too, they are lost.
- One gateway, one computer, outages of seconds, and one freeze per service. Network cuts were not tested.
- Recovery is tested on real customer payments, which then wait up to 250 ms. This lifts p99 when several services are down.
- While login is down, the "known device" flag is whatever the payer sends.

## Run it

```
pip install -e ".[dev,services,standin,data]"
pytest -q                                          # about 30 seconds
python experiments/run.py                          # about 95 seconds
python experiments/compare_fraud_models.py         # about 5 seconds
python experiments/kill_matrix.py --bank large     # about 6 minutes, needs Docker and ports 18000 to 18003
python experiments/stall_test.py                    # about 3 minutes, same needs
```

The Berka and Elliptic scripts need the public files under `data/` (docs/DECISIONS.md).

Read next: docs/DECISIONS.md, docs/HYPOTHESES.md, docs/ROADMAP.md, PROGRESS.md, TASKS_TO_COMPLETE.md.
