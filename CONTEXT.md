# Context

**What this is.** Login, fraud scoring and the ledger can each fail, alone or together. Blackout
Drill prices every failure, picks the least costly fallback for each payment, and says which
system deserves a backup first, for a large and a small bank.

| Word | Meaning |
| --- | --- |
| down | bitmask of failed systems: login 1, fraud 2, ledger 4 (so 7 = everything) |
| fallback | approve or refuse a payment when a system is down |
| stand-in | deciding on an old balance while the ledger is down |
| receipt | proof that the fraud scorer checked this exact payment |
| plan | bitmask of systems that have a backup |
| shared vendor | one supplier whose failure stops all three systems |

**Flow.** `cost.choices` prices approve and refuse for one payment -> `cost.outage_cost` averages it
over all payments and time -> `planner` combines it with failure rates -> `gateway.decide` uses the
same formula live. `detect` notices a scorer that runs but is wrong. `standin` predicts old balances.
`simulate` checks the formulas payment by payment.

**Setup.** `pip install -e ".[dev,standin]"`, then `pytest -q` (about 30 seconds).
`python experiments/run.py` takes about 95 seconds, `python experiments/standin.py` about 9 minutes.
