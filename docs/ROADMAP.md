# Roadmap: how the problem was cut into parts

**Business problem.** A bank cannot choose what fails. It can choose what to protect in advance
and how to act during the failure. Both are money decisions.

| Part | Question | Answer used | Status |
| --- | --- | --- | --- |
| 1. One payment | Approve or refuse while blind? | Take the cheaper expected loss | Built |
| 2. All payments | What does an outage cost over time? | Quadrature and one spline integral, no simulation | Built, checked by simulation |
| 3. Many failures | Which combinations happen, and how often? | Own failures that spread, plus a shared vendor | Built |
| 4. Protection | What deserves a backup? | Exact search over 8 plans, Shapley values | Built |
| 5. Hidden failure | The scorer runs but is wrong | CUSUM on scores, plus receipts | Built |
| 6. Old balances | Is the money still there? | Rule, formula and transformer compared | Built, reversed on real accounts (S3) |
| 7. Real services | Does it hold in running software? | Four containers, 7 kill cases, 3 freezes | Built: `kill_matrix.py` |
| 8. Real numbers | Are the costs realistic? | Expert review | Public figures only, no expert yet |

**Large and small bank design**

| | Large | Small |
| --- | --- | --- |
| Main danger | One system fails, sometimes spreading | The shared vendor stops everything |
| Backup | Its own small standby for fraud, then login | Must sit with a different vendor, or most of its value is lost |
| During an outage | Automatic price-based decisions | The same formula as a printed limit table |
| First to protect | Fraud scoring | Close call: login first, fraud after about 36 hours |
