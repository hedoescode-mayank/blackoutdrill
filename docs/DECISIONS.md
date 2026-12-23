# Decisions and trade-offs

**D1. One rule everywhere.** Approve if the expected loss from approving is lower than from refusing.
The planner and the live gateway share the same function, so the plan describes the real behaviour.

**D2. Formulas instead of simulation.** `E[max(X,0)] = mean*Phi(z) + sd*phi(z)` gives overspending
directly. A yearly cost takes about 0.03 s, which makes 1,000 sensitivity draws possible.
A slow simulator exists only to check the formulas.

**D3. Balance spending follows a normal drift in the planner.** Real accounts have pay days, so
`standin.py` tests that assumption, and it does badly. The planner probably overstates ledger costs.

**D4. A missing receipt means "not scored".** This costs some false alarms and prevents unchecked
payments. It would have flagged the failure reported in Germany in 2025, if the reports are right.

**D5. Backups are treated as perfect.** Real ones fail too. This makes every backup look better.

**D6. Prices of backups are invented.** So the results show the most each backup is worth. Compare that
with a real quote.

**D7. PyTorch only for the stand-in.** It is the one part where the pattern is not known in advance.

## What came from where

"First version" is the original design, in its corrected copy. "Extended version" is the owner's folder, built on top of it.

| Part | Taken from | Why |
| --- | --- | --- |
| Problem split, planner, gateway rule, rules | First version, unchanged in both | Same files |
| `cost.py`, `simulate.py`, `detect.py`, `run.py`, core tests, planner results | First version, corrected copy | The extended version still had the old fraud model. Rerun here: identical results |
| J1 charts, J2 API, J3 load tester | Extended version | The first version had only stubs |
| Services, circuit breaker, signed receipts, live CUSUM | Extended version | Tested against real containers, including a DNS stall found that way |
| Berka test, fraud graph, benchmarks | Extended version | Real data. Results copied, not rerun |
| Cost audit | Replaced by `compare_fraud_models.py` | The audit found the fraud flaw independently. Its output is in `results/history/` |
| Kill and freeze test | New | The old one had 5 of 7 cases, about 60 payments each and no detection time |
| Live check for a scorer stuck at any value | New, from the corrected `stuck_alarm` | The live detector knew only one stuck value |
| Queue, reservation, lasting ledger | New | See D8 to D10 |

## Why the audit said 31.9 hours and the core says 35.8

Both fixed the same bug, and both add fraud on top of genuine payments. They differ in one more switch: which
refusals make a customer leave. Same assumptions, small bank, switch from login to fraud (`compare_fraud_models.py`):

| | Any refusal annoys | Only refusing a payment that had the money annoys |
| --- | --- | --- |
| Fraud replaces genuine payments (old bug) | 18.6 h | 17.3 h |
| Fraud comes on top | **35.8 h (used)** | 31.9 h (audit) |

The right column sounds fairer, but in a long ledger outage the model lets balances drain, so refusals stop hurting
and keeping the ledger alive looks harmful well inside 5 days (large bank: down to -22 million). The left column does not have
that problem up to 5 days, so it is used. The gap also shows how soft the "36 hours" is.

**D8. Money approved without a ledger is reserved and posted later.** Before, the same old balance could be spent
again and again, and those payments never reached the ledger. Payment ids make a repeat posting harmless.

**D9. The ledger can overrule an approval.** Before, "not enough money" at posting was ignored.

**D10. A balance sent by the payer is ignored.** An unknown account counts as empty while the ledger is down.
This refuses some good customers and stops a payer from inventing a balance.

**D11. Payments arrive at a fixed rate in the kill test.** A tester that waits for each answer sends less
when the system is slow and so hides the delay.

**D12. A timeout is a suspicion, a broken connection is proof.** A broken connection opens the circuit at once. Timeouts
open it only after 300 ms without any answer. "Three timeouts in a row" was rejected: at 100 payments per second one
400 ms stall causes about 15 timeouts together. After opening, a probe goes out after 0.25 s, then 0.5, 1 and 2 s.

| | Old rule | New rule |
| --- | --- | --- |
| Healthy ledger marked down in ten 400 ms stalls | 10 of 10 | 0 of 10 |
| Payments decided without the ledger in that test | 2,179 of 3,256 | 175 of 3,255 |
| False "down" events in the 48 kill and freeze runs | 1 | 0 |
| Kill: first right answer (small bank) | 62 to 94 ms | 62 to 94 ms |
| Freeze: last long wait after the freeze (test above) | 290 to 310 ms | 850 to 870 ms |
| Freeze: payments that waited over 200 ms | 27 to 28 | 59 to 60 |
| Freeze: gateway healed after the service is back | about 1.5 s | under 0.1 s |
| Kill: p99, one service | 17 to 51 ms | 19 to 66 ms |
| Kill: p99, two or three services | 15 to 30 ms | 17 to 254 ms |

One false event in 48 runs is too rare to compare, so the stall test is the real evidence. The higher p99 comes from more
probes, each carried by a customer payment. A service that is slow but still answers sometimes is never marked down.

**D13. The queue can wake the circuit.** The stall test showed that if customers stop paying while the circuit is open, nothing
probed the ledger and 1,538 approved payments stayed unposted. The queue now sends its own probe.

**Data.** `data/` (750 MB, Berka and Elliptic) was left in the original folder. Copy it here to rerun S3 and S4.
