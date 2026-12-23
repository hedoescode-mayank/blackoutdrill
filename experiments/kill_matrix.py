"""S1: kill login, fraud and ledger containers in all 7 combinations while payments keep arriving,
and freeze each one once.

    python experiments/kill_matrix.py [--bank small]        # about 6 minutes per bank

Payments arrive at a fixed rate (open loop), and latency counts from the planned send time, so a
stalled gateway cannot hide its own delay. Detection time is the gateway's own "marked down" time
minus Docker's FinishedAt; both come from the clock of the same Docker machine. Docker writes
FinishedAt a few ms after the real death, so values near zero or below only mean "a few ms". The upper
bound is `kill_command_to_first_right_payment_ms`, on this computer's clock.
Synthetic payments on one computer. Touches only the compose project `blackoutdrill-combined`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from blackoutdrill.bank import FRAUD, LARGE, LEDGER, SMALL, SYSTEMS  # noqa: E402
from blackoutdrill.cost import choices  # noqa: E402
from blackoutdrill.gateway import Receipt, decide  # noqa: E402

PROJECT = "blackoutdrill-combined"
URL = {"gateway": "http://127.0.0.1:18000", "login": "http://127.0.0.1:18001",
       "fraud": "http://127.0.0.1:18002", "ledger": "http://127.0.0.1:18003"}
RATE, ACCOUNTS, BEFORE_S, DOWN_S, REPEATS = 100, 200, 2.5, 5.0, 3


def compose(*args, env):
    r = subprocess.run(["docker", "compose", "-p", PROJECT, *args], cwd=ROOT, env=env, capture_output=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError(f"docker compose {args[0]} failed:\n{r.stderr[-2000:]}")
    return r.stdout.strip()


def docker(*args):
    return subprocess.run(["docker", *args], capture_output=True, encoding="utf-8", errors="replace", check=True).stdout.strip()


def docker_time(text):
    """Docker prints nanoseconds; datetime reads at most microseconds."""
    return datetime.fromisoformat(re.sub(r"(\.\d{6})\d*Z$", r"\1", text).rstrip("Z")).replace(tzinfo=timezone.utc).timestamp()


def wait_up(client, *names, limit=30.0):
    end = time.monotonic() + limit
    for n in names:
        while True:
            try:
                if client.get(f"{URL[n]}/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.monotonic() > end:
                raise RuntimeError(f"{n} not healthy after {limit} s")
            time.sleep(.1)


class Load:
    """Sends RATE payments per second until stopped. One row per payment."""

    def __init__(self, client, name, amounts_seed):
        self.client, self.name, self.rows = client, name, []
        self.rng, self.stop = np.random.default_rng(amounts_seed), threading.Event()
        self.pool, self.thread = ThreadPoolExecutor(64), threading.Thread(target=self._run)

    def _send(self, p, planned):
        try:
            r = self.client.post(f"{URL['gateway']}/pay", json=p)
            r.raise_for_status()
            body = r.json()
        except Exception as e:
            body = {"error": type(e).__name__}
        end = time.monotonic()
        self.rows.append({**p, **body, "planned": planned, "ms": (end - planned) * 1000})

    def _run(self):
        start, i = time.monotonic(), 0
        while not self.stop.is_set():
            planned = start + i / RATE
            time.sleep(max(0.0, planned - time.monotonic()))
            self.pool.submit(self._send, {
                "payment_id": f"{self.name}-{i}", "account_id": f"a{i % ACCOUNTS}",
                "amount": round(float(self.rng.lognormal(np.log(40), 1.0)), 2),
                "known_device": bool(self.rng.random() < .75)}, planned)
            i += 1

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.pool.shutdown()


def summary(rows):
    good = [r for r in rows if "error" not in r]
    ms = [r["ms"] for r in good]
    q = lambda p: round(float(np.percentile(ms, p)), 1) if ms else None
    return {"payments": len(rows), "errors": len(rows) - len(good),
            "approved": sum(r["action"] == "approve" for r in good), "refused": sum(r["action"] == "refuse" for r in good),
            "approved_share": round(sum(r["action"] == "approve" for r in good) / max(len(good), 1), 3),
            "p50_ms": q(50), "p99_ms": q(99), "max_ms": q(100),
            "refusal_reasons": dict(Counter(r["reason"] for r in good if r["action"] == "refuse"))}


def check_decisions(bank, rows):
    """Recompute every decision outside the containers. The second count uses the old,
    wrong fraud model (fraud replaces real demand), to see how much that bug mattered in short outages."""
    differ = other_model = priced = 0
    for r in rows:
        if "error" in r or r["reason"] == "not enough money at posting":
            continue
        receipt = None if r["block"] is None else Receipt(r["payment_id"], 0.0, r["block"])
        args = (r["amount"], r["balance_used"], r["known_device"])
        d = decide(bank, r["payment_id"], *args, r["down"], r["minutes"], receipt)
        differ += d.action != r["action"]
        if r["reason"] in ("cheaper than refusing", "expected loss too high"):
            priced += 1
            yes, no = choices(bank, r["down"], r["minutes"], *args)
            old = no
            if no > 0:
                rate = bank.fraud_rate * (r["amount"] / bank.amount_mean) ** bank.fraud_slope
                rate *= 1 + bank.fraud_growth_per_hour * r["minutes"] / 60 if r["down"] & 3 else 1
                rate *= (bank.takeover_known if r["known_device"] else bank.takeover_unknown) if r["down"] & 1 else 1
                old = no * (1 - min(rate, 1))
            other_model += (yes <= no) != (yes <= old)
    return {"decisions_checked": len(rows), "differ_from_formula": int(differ), "priced_by_formula": priced,
            "would_change_under_old_fraud_model": int(other_model)}


def kill_case(client, bank, mask, ids, run, freeze=False):
    names = [s for i, s in enumerate(SYSTEMS) if mask >> i & 1]
    label, stop, go = "+".join(names), *(("pause", "unpause") if freeze else ("kill", "start"))
    rng = np.random.default_rng(100 * run + mask)
    s = np.sqrt(np.log1p(bank.balance_cv ** 2))
    opening = {f"a{i}": round(float(v), 2) for i, v in enumerate(
        np.exp(np.log(bank.balance_mean) - s ** 2 / 2 + s * rng.standard_normal(ACCOUNTS)))}
    client.post(f"{URL['ledger']}/seed", json={"balances": opening}).raise_for_status()
    client.post(f"{URL['gateway']}/reset").raise_for_status()

    with Load(client, f"{stop}{mask}r{run}", 1000 * run + mask) as load:
        time.sleep(BEFORE_S)
        t_kill = time.monotonic()
        docker(stop, *[ids[n] for n in names])
        t_dead = time.monotonic()
        time.sleep(DOWN_S)
        health = client.get(f"{URL['gateway']}/health").json()
        opened_healthy = {n: k for n, k in health["opened"].items() if n not in names and k}
        died = {n: docker_time(docker("inspect", "-f", "{{.State.FinishedAt}}", ids[n])) for n in names if not freeze}
        t_start = time.monotonic()
        docker(go, *[ids[n] for n in names])
        wait_up(client, *names)
        t_up = time.monotonic()
        while client.get(f"{URL['gateway']}/health").json()["down"] and time.monotonic() < t_up + 15:
            time.sleep(.05)
        t_healed = time.monotonic()
        time.sleep(1.0)
    end = time.monotonic() + 15
    while client.get(f"{URL['gateway']}/health").json()["queued"] and time.monotonic() < end:
        time.sleep(.1)
    after = client.get(f"{URL['gateway']}/health").json()

    rows = sorted(load.rows, key=lambda r: r["planned"])
    ok = [r for r in rows if "error" not in r]
    before = [r for r in rows if r["planned"] < t_kill - .3]
    during = [r for r in rows if t_dead <= r["planned"] < t_start]
    switching = [r for r in rows if t_kill <= r["planned"] < t_dead]      # sent while `docker kill` was running
    right = [r["planned"] for r in switching + during if r.get("down") == mask]
    answered = [r["planned"] + r["ms"] / 1000 for r in switching + during if r.get("down") == mask]
    slow = [r["planned"] for r in switching + during if r["ms"] > 200 and r["planned"] < t_kill + 1.5]
    wrong = [r for r in during if "error" not in r and r["down"] != mask]
    books = client.get(f"{URL['ledger']}/books").json()
    approved = {r["payment_id"]: r["amount"] for r in ok if r["action"] == "approve"}
    moved = sum(opening.values()) - sum(books["balances"].values())
    out = {
        "how": stop, "systems": label, "mask": mask, "run": run,
        "detect_ms": {n: round((health["down_since"][n] - died[n]) * 1000) if health["down_since"][n] else None for n in died},
        "healthy_services_marked_down": opened_healthy, "times_opened": {n: health["opened"][n] for n in names},
        "payments_over_200ms": sum(r.get("ms", 0) > 200 for r in switching + during),
        "last_long_wait_after_command_ms": round((max(slow) - t_kill) * 1000) if slow else None,
        "wrong_mask_payments": [{"down": r["down"], "sent_ms_before_restart": round((t_start - r["planned"]) * 1000), "ms": round(r["ms"])} for r in wrong],
        "gateway_view_during_outage": health["down"], "wrong_mask_after_kill": len(wrong),
        "kill_command_to_first_right_payment_ms": round((min(right) - t_kill) * 1000) if right else None,
        "kill_command_to_first_right_answer_ms": round((min(answered) - t_kill) * 1000) if answered else None,
        "kill_command_took_ms": round((t_dead - t_kill) * 1000),
        "before": summary(before), "wrongly_marked_before": sum(r.get("down", 0) != 0 for r in before), "while_killing": summary(switching), "during": {**summary(during), **check_decisions(bank, during)},
        "restart_to_healthy_s": round(t_up - t_start, 2), "healthy_to_gateway_healed_s": round(t_healed - t_up, 2),
        "gateway_down_after": after["down"], "posted_late": after["posted_late"], "still_queued": after["queued"],
        "books": {"approved_payments": len(approved), "posted_payments": len(books["posted"]),
                  "approved_not_posted": len(approved.keys() - books["posted"].keys()),
                  "posted_not_approved": len(books["posted"].keys() - approved.keys()),
                  "money_gap": round(moved - sum(approved.values()), 2),
                  "accounts_overdrawn": sum(v < -.005 for v in books["balances"].values())},
    }
    d = out["during"]
    print(f"{stop:5s} {label:20s} r{run} detect={out['detect_ms']} upper={out['kill_command_to_first_right_payment_ms']} max={d['max_ms']} p50={d['p50_ms']} p99={d['p99_ms']} approved={d['approved']}/{d['payments']} "
          f"errors={d['errors']} false_down={opened_healthy} opened={out['times_opened']} slow={out['payments_over_200ms']} wrong_mask={len(wrong)} before_down={sum(r.get("down", 0) != 0 for r in before)} differ={d['differ_from_formula']} books={out['books']}", flush=True)
    return out


def quiet_faults(client):
    """The fraud container keeps running but is slow, forged or stuck. One payment at a time."""
    out = {}
    for mode, delay in (("timeout", .6), ("bad_receipt", 0.), ("stuck_low", 0.), ("stuck_zero", 0.)):
        client.post(f"{URL['gateway']}/reset").raise_for_status()
        client.post(f"{URL['fraud']}/degrade", json={"mode": mode, "delay_s": delay}).raise_for_status()
        rows, ms = [], []
        for i in range(60):
            t = time.monotonic()
            rows.append(client.post(f"{URL['gateway']}/pay", json={"payment_id": f"{mode}-{i}", "account_id": f"a{i}", "amount": 20.0}).json())
            ms.append((time.monotonic() - t) * 1000)
        hit = [i + 1 for i, r in enumerate(rows) if r["down"] & FRAUD]
        out[mode] = {"payments": len(rows), "marked_fraud_down": len(hit), "first_marked_at_payment": hit[0] if hit else None,
                     "slowest_ms": round(max(ms), 1), "p50_ms": round(float(np.median(ms)), 1)}
        client.post(f"{URL['fraud']}/degrade", json={"mode": "healthy"}).raise_for_status()
    print("quiet faults", out, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", choices=("large", "small"), default="large")
    bank = {"large": LARGE, "small": SMALL}[ap.parse_args().bank]
    print("Expected time: about 6 minutes, longer if the image must be built.", flush=True)
    for u in URL.values():
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", int(u.rsplit(":", 1)[1]))) == 0:
                sys.exit(f"{u} is already in use. Nothing was started.")
    env = {**os.environ, "RECEIPT_SECRET": secrets.token_hex(32), "BANK_PROFILE": bank.name}
    start = time.time()
    res = {"data": "synthetic payments, one computer", "bank": bank.name, "payments_per_second": RATE,
           "outage_seconds": DOWN_S, "repeats": REPEATS, "timeout_ms": 250, "circuit_open_s": 2.0, "docker": docker("version", "-f", "{{.Server.Version}}")}
    client = httpx.Client(timeout=5.0, limits=httpx.Limits(max_connections=80))
    try:
        compose("up", "--build", "-d", env=env)
        wait_up(client, *URL, limit=60)
        ids = {n: compose("ps", "-q", n, env=env) for n in SYSTEMS}
        res["cases"] = [kill_case(client, bank, m, ids, r) for r in range(REPEATS) for m in range(1, 8)]
        res["cases"] += [kill_case(client, bank, m, ids, 0, freeze=True) for m in (1, 2, 4)]
        res["quiet_faults"] = quiet_faults(client)
    finally:
        client.close()
        compose("down", "-t", "2", env=env)            # only this project's containers and network
    res["seconds"] = round(time.time() - start, 1)
    out = ROOT / "results" / f"kill_matrix_{bank.name}.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"Saved {out.name} in {res['seconds']} s")


if __name__ == "__main__":
    main()
