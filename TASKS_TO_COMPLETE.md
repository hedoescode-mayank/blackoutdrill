# Tasks to complete

Read CONTEXT.md and RULES.md first. One task at a time, in order. The `# JUNIOR:` comment in
each stub is the exact specification. Its test is skipped until you start.

J1, J2 and J3 are done.

| ID | Work | Who | Status |
| --- | --- | --- | --- |
| C1 | Put in the corrected core and rerun everything that depends on it | Senior | Done |
| S1 | Kill login, fraud and ledger in all 7 combinations | Senior | Done, `experiments/kill_matrix.py` |
| S2 | Ask a bank or payments engineer to correct `bank.py` | Mayank | Open, the biggest weakness |
| S3 | Stand-in test on real accounts | - | Done, `experiments/standin_berka.py` |
| S4 | Graph fraud model | - | Done, `experiments/fraud_graph.py` |
| S5 | Keep the gateway's queue on disk and kill the gateway too | Senior | Open |
| S6 | Cut the network between containers (freezing is done, once per service) | Senior | Open |
| S7 | One slow answer must not mark a healthy service down | Senior | Done, `experiments/stall_test.py` |
| S8 | Probe recovery in the background instead of on a customer payment, to bring p99 back down | Senior | Open |
