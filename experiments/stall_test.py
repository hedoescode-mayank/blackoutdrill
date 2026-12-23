"""S7: does one slow moment make the gateway call a healthy ledger dead? Old rule against new rule.

    python experiments/stall_test.py                    # about 2 minutes, needs Docker

Ten 400 ms stalls of a healthy ledger, then one freeze of each service, for both rules. Same code, same payments;
only OPEN_AFTER_MS and FIRST_PAUSE_S differ.
"""
import json
import os
import secrets
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blackoutdrill.bank import LEDGER, SMALL, SYSTEMS  # noqa: E402
from experiments.kill_matrix import ACCOUNTS, URL, Load, compose, kill_case, summary, wait_up  # noqa: E402

RULES = {"old": {"OPEN_AFTER_MS": "0", "FIRST_PAUSE_S": "2.0"}, "new": {"OPEN_AFTER_MS": "300", "FIRST_PAUSE_S": "0.25"}}
STALLS, STALL_S, GAP_S = 10, .4, 3.0


def main():
    print("Expected time: about 2 minutes, longer if the image must be built.", flush=True)
    start, res = time.time(), {"data": "synthetic payments, one computer", "stalls": STALLS, "stall_ms": STALL_S * 1000}
    client = httpx.Client(timeout=5.0, limits=httpx.Limits(max_connections=80))
    for rule, setting in RULES.items():
        env = {**os.environ, **setting, "RECEIPT_SECRET": secrets.token_hex(32), "BANK_PROFILE": "small"}
        try:
            compose("up", "--build", "-d", env=env)
            wait_up(client, *URL, limit=60)
            ids = {n: compose("ps", "-q", n, env=env) for n in SYSTEMS}
            opening = {f"a{i}": 5000.0 for i in range(ACCOUNTS)}
            client.post(f"{URL['ledger']}/seed", json={"balances": opening}).raise_for_status()
            client.post(f"{URL['gateway']}/reset").raise_for_status()
            with Load(client, f"stall-{rule}", 1) as load:
                time.sleep(2.5)
                for _ in range(STALLS):
                    client.post(f"{URL['ledger']}/stall", json={"seconds": STALL_S}).raise_for_status()
                    time.sleep(GAP_S)
            end = time.monotonic() + 15
            while (health := client.get(f"{URL['gateway']}/health").json())["queued"] and time.monotonic() < end:
                time.sleep(.1)
            books = client.get(f"{URL['ledger']}/books").json()
            paid = {r["payment_id"]: r["amount"] for r in load.rows if r.get("action") == "approve"}
            res[rule] = {"setting": setting, **summary(load.rows), "ledger_marked_down": health["opened"]["ledger"],
                         "payments_decided_without_ledger": sum(bool(r.get("down", 0) & LEDGER) for r in load.rows),
                         "still_queued": health["queued"], "books_match": paid.keys() == books["posted"].keys(),
                         "money_gap": round(sum(opening.values()) - sum(books["balances"].values()) - sum(paid.values()), 2)}
            print(rule, res[rule], flush=True)
            res[rule]["freezes"] = [kill_case(client, SMALL, m, ids, 0, freeze=True) for m in (1, 2, 4)]
        finally:
            compose("down", "-t", "2", env=env)
    client.close()
    res["seconds"] = round(time.time() - start, 1)
    (Path(__file__).resolve().parents[1] / "results" / "stall_test.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"Saved stall_test.json in {res['seconds']} s")


if __name__ == "__main__":
    main()
