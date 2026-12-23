"""S1 Payment Gateway orchestrator calling login, fraud, and ledger over real HTTP.

Real failure semantics vs J2's single `down` bitmask:
- Calls login, fraud, and ledger in parallel (ThreadPoolExecutor), capped by `TIMEOUT_MS`.
- Per-service single-flight circuit breaker protects against blocking libc `getaddrinfo()`
  DNS stalls in Linux/Docker containers (where `httpx` connect_timeout does NOT abort DNS
  resolution): once a dependency fails, the circuit opens for up to `CIRCUIT_OPEN_S` seconds so
  concurrent payments fail fast (< 1 ms) into `gateway.decide` instead of piling up, and
  only a single probe call attempts recovery once the cooldown expires.
- Fraud receipts are HMAC-SHA256 verified against (payment_id, amount, score, block);
  any missing, forged, or mismatched receipt marks FRAUD as down.
- A live Page CUSUM detector monitors returned fraud scores; if a running scorer
  becomes silently stuck at low scores, CUSUM trips and marks FRAUD as down.
- When the ledger fails, the gateway falls back to its last cached balance and passes
  the real elapsed balance age in minutes to `blackoutdrill.gateway.decide`.
- Money approved while the ledger is down is reserved against that cached balance and queued.
  A background thread posts the queue once the ledger is back; payment ids make retries safe.
- `balance_hint` is accepted but ignored: a balance claimed by the payer is not evidence. An
  account the gateway has never seen counts as empty while the ledger is down.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import asdict, replace
import os
import threading
import time

import httpx
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

from blackoutdrill.bank import FRAUD, LARGE, LEDGER, LOGIN, SMALL, SYSTEMS
from blackoutdrill.detect import score_llr, threshold
from blackoutdrill.gateway import Receipt, decide
from services.common import get_receipt_secret, verify_receipt


def _build_cusum_detector():
    rng = np.random.default_rng(0)
    healthy = rng.beta(1.0, 12.0, 50_000)
    stuck = np.clip(rng.normal(0.02, 0.003, 50_000), 0.0, 1.0)
    return score_llr(healthy, stuck), threshold(100_000)


class StuckCheck:
    """`detect.stuck_alarm`, one payment at a time: one CUSUM per score bin, for a scorer frozen anywhere."""

    def __init__(self, normal: np.ndarray, false_alarm_every: float = 100_000, bins: int = 20):
        self.edges = np.unique(np.quantile(normal, np.linspace(0, 1, bins + 1)[1:-1]))
        k = len(self.edges) + 1
        share = (np.bincount(np.searchsorted(self.edges, normal, side="right"), minlength=k) + 1.0) / (len(normal) + k)
        self.inside, self.h = np.log(.5 / share + .5), threshold(k * false_alarm_every)
        self.reset()

    def reset(self):
        self.stat = np.zeros(len(self.inside))

    def add(self, score: float) -> bool:
        step = np.full(len(self.stat), np.log(.5))
        i = np.searchsorted(self.edges, score, side="right")
        step[i] = self.inside[i]
        self.stat = np.maximum(0.0, self.stat + step)
        return bool((self.stat > self.h).any())


class PayRequest(BaseModel):
    payment_id: str = Field(min_length=1)
    account_id: str = Field(default="acct-0", min_length=1)
    amount: float = Field(gt=0, allow_inf_nan=False)
    balance_hint: float = Field(default=900.0, allow_inf_nan=False)
    known_device: bool = True


class CircuitBreaker:
    """Single-flight circuit breaker with generation fencing tokens.

    Fencing tokens prevent stale zombie threads (e.g., blocked inside Linux libc
    `getaddrinfo()` after a container died) from poisoning a circuit that has since
    been reset or entered a new `half_open` probe epoch.

    A broken connection opens the circuit at once. A timeout may be a short stall, so timeouts open it
    only after `open_after_s` without a single answer. Counting timeouts would not work: one stall makes
    many payments time out together. The pause before a probe starts short and doubles up to `cooldown_s`.
    """

    def __init__(self, cooldown_s: float = 2.0, open_after_s: float = 0.0, first_pause_s: float | None = None):
        self.cooldown_s, self.open_after_s = cooldown_s, open_after_s
        self.first_pause_s = cooldown_s if first_pause_s is None else min(first_pause_s, cooldown_s)
        self.pause_s = self.first_pause_s
        self.suspect_since = None
        self.opened = 0
        self._lock = threading.Lock()
        self.open_until = 0.0
        self.probe_in_flight = False
        self.state = "closed"
        self.gen = 0

    def allow(self) -> tuple[bool, int]:
        """Returns (allowed, fencing_gen)."""
        now = time.monotonic()
        with self._lock:
            if self.state == "closed":
                return True, self.gen
            if now < self.open_until or self.probe_in_flight:
                return False, self.gen
            self.state = "half_open"
            self.probe_in_flight = True
            self.gen += 1
            return True, self.gen

    def record_success(self, gen: int) -> bool:
        with self._lock:
            if gen != self.gen:
                return False
            self.suspect_since = None
            self.pause_s = self.first_pause_s
            if self.state != "closed":
                self.state = "closed"
                self.open_until = 0.0
                self.probe_in_flight = False
                self.gen += 1
            return True

    def record_failure(self, gen: int | None = None, timeout: bool = False) -> bool:
        """True if this failure opened the circuit, so the service now counts as down."""
        with self._lock:
            if gen is not None and gen != self.gen:
                return False
            now = time.monotonic()
            if timeout and self.state == "closed":
                if self.suspect_since is None:
                    self.suspect_since = now
                if now - self.suspect_since < self.open_after_s:
                    return False
            if self.state == "closed":
                self.opened += 1
            self.state = "open"
            self.suspect_since = None
            self.open_until = now + self.pause_s
            self.pause_s = min(2 * self.pause_s, self.cooldown_s)
            self.probe_in_flight = False
            self.gen += 1
            return True

    def reset(self):
        with self._lock:
            self.state = "closed"
            self.open_until = 0.0
            self.probe_in_flight = False
            self.gen += 1
            self.suspect_since, self.pause_s, self.opened = None, self.first_pause_s, 0


def create_gateway_app() -> FastAPI:
    app = FastAPI(title="Blackout Drill - Multi-Service Gateway")
    login_url = os.environ.get("LOGIN_URL", "http://127.0.0.1:8001").rstrip("/")
    fraud_url = os.environ.get("FRAUD_URL", "http://127.0.0.1:8002").rstrip("/")
    ledger_url = os.environ.get("LEDGER_URL", "http://127.0.0.1:8003").rstrip("/")
    timeout_s = float(os.environ.get("TIMEOUT_MS", "250")) / 1000.0
    cooldown_s = float(os.environ.get("CIRCUIT_OPEN_S", "2.0"))
    open_after_s = float(os.environ.get("OPEN_AFTER_MS", "300")) / 1000.0
    first_pause_s = float(os.environ.get("FIRST_PAUSE_S", "0.25"))
    bank = SMALL if os.environ.get("BANK_PROFILE", "large").lower() == "small" else LARGE
    secret = get_receipt_secret()
    llr_fn, cusum_h = _build_cusum_detector()
    stuck = StuckCheck(np.random.default_rng(0).beta(1.0, 12.0, 50_000))

    client = httpx.Client(
        timeout=httpx.Timeout(timeout_s, connect=timeout_s),
        limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
    )
    fanout = ThreadPoolExecutor(max_workers=24)
    breakers = {bit: CircuitBreaker(cooldown_s, open_after_s, first_pause_s) for bit in (LOGIN, FRAUD, LEDGER)}
    lock = threading.Lock()
    state = {
        "down_since": {LOGIN: None, FRAUD: None, LEDGER: None},
        "balance_cache": {},       # account_id -> (balance, ts)
        "cusum_stat": 0.0,
        "cusum_tripped": False,
        "cusum_count": 0,
        "cusum_trip_at": None,
        "last_failure": {},        # bit -> reason string
        "queue": {},               # payment_id -> (account_id, amount), approved but not posted
        "posted_late": 0,
    }

    def _pending(account: str) -> float:      # caller holds the lock
        return sum(a for acc, a in state["queue"].values() if acc == account)

    def _post_queue():
        while True:
            time.sleep(0.25)
            with lock:
                todo = list(state["queue"].items())
            for pid, (account, amount) in todo:
                allowed, gen = breakers[LEDGER].allow()    # also the recovery probe when no customer is paying
                if not allowed:
                    break
                try:
                    client.post(f"{ledger_url}/commit", json={
                        "account_id": account, "payment_id": pid, "amount": amount, "force": True}).raise_for_status()
                except Exception as e:         # still down: keep the rest and try again
                    if breakers[LEDGER].record_failure(gen, timeout=isinstance(e, httpx.TimeoutException)):
                        _mark_bit(LEDGER, True, type(e).__name__)
                    break
                if breakers[LEDGER].record_success(gen):
                    _mark_bit(LEDGER, False)
                with lock:
                    if state["queue"].pop(pid, None):
                        state["posted_late"] += 1

    threading.Thread(target=_post_queue, daemon=True).start()

    def _mark_bit(bit: int, failed: bool, reason: str | None = None):
        now = time.time()
        with lock:
            if failed:
                if state["down_since"][bit] is None:
                    state["down_since"][bit] = now
                if reason:
                    state["last_failure"][bit] = reason
            else:
                state["down_since"][bit] = None
                state["last_failure"].pop(bit, None)

    @app.get("/health")
    def health():
        with lock:
            down_bits = [name for i, name in enumerate(SYSTEMS) if state["down_since"][1 << i] is not None]
            return {
                "service": "gateway",
                "bank": bank.name,
                "timeout_ms": round(timeout_s * 1000, 1),
                "circuit_open_s": cooldown_s,
                "down": down_bits,
                "opened": {name: breakers[1 << i].opened for i, name in enumerate(SYSTEMS)},
                "circuits": {name: breakers[1 << i].state for i, name in enumerate(SYSTEMS)},
                "cusum_stat": round(state["cusum_stat"], 3),
                "cusum_tripped": state["cusum_tripped"],
                "cusum_trip_at": state["cusum_trip_at"],
                "last_failure": {SYSTEMS[b.bit_length() - 1]: why for b, why in state["last_failure"].items()},
                "down_since": {name: state["down_since"][1 << i] for i, name in enumerate(SYSTEMS)},
                "queued": len(state["queue"]),
                "posted_late": state["posted_late"],
            }

    @app.post("/reset")
    def reset():
        with lock:
            state["down_since"] = {LOGIN: None, FRAUD: None, LEDGER: None}
            state["cusum_stat"] = 0.0
            stuck.reset()
            state["cusum_tripped"] = False
            state["cusum_count"] = 0
            state["cusum_trip_at"] = None
            state["last_failure"].clear()
            state["balance_cache"].clear()
            state["posted_late"] = 0
        for br in breakers.values():
            br.reset()
        return {"ok": True}

    def _call_login(req: PayRequest, allowed: bool, gen: int):
        if not allowed:
            return False, req.known_device, "circuit_open"
        try:
            r = client.post(
                f"{login_url}/check",
                json={"payment_id": req.payment_id, "known_device": req.known_device},
            )
            r.raise_for_status()
            if breakers[LOGIN].record_success(gen):
                _mark_bit(LOGIN, False)
            return True, bool(r.json()["known_device"]), None
        except httpx.TimeoutException:
            if breakers[LOGIN].record_failure(gen, timeout=True):
                _mark_bit(LOGIN, True, "timeout")
            return False, req.known_device, "timeout"
        except Exception as e:
            if breakers[LOGIN].record_failure(gen):
                _mark_bit(LOGIN, True, type(e).__name__)
            return False, req.known_device, type(e).__name__

    def _call_fraud(req: PayRequest, allowed: bool, gen: int):
        if not allowed:
            return False, None, "circuit_open"
        try:
            r = client.post(
                f"{fraud_url}/score",
                json={"payment_id": req.payment_id, "amount": req.amount, "known_device": req.known_device},
            )
            r.raise_for_status()
            data = r.json()
            sig_ok = (
                data.get("payment_id") == req.payment_id
                and verify_receipt(
                    secret,
                    data["payment_id"],
                    req.amount,
                    float(data["score"]),
                    bool(data["block"]),
                    data.get("signature"),
                )
            )
            if not breakers[FRAUD].record_success(gen):
                return False, None, "stale_response"
            if not sig_ok:
                _mark_bit(FRAUD, True, "bad_receipt")
                return False, None, "bad_receipt"
            sc = float(data["score"])
            llr_val = float(llr_fn(np.array([sc]))[0])
            with lock:
                state["cusum_count"] += 1
                state["cusum_stat"] = max(0.0, state["cusum_stat"] + llr_val)
                frozen = stuck.add(sc)
                if (state["cusum_stat"] > cusum_h or frozen) and not state["cusum_tripped"]:
                    state["cusum_tripped"] = True
                    state["cusum_trip_at"] = state["cusum_count"]
                tripped = state["cusum_tripped"]
            if tripped:
                _mark_bit(FRAUD, True, "cusum_alarm")
                return False, None, "cusum_alarm"
            _mark_bit(FRAUD, False)
            return True, Receipt(data["payment_id"], sc, bool(data["block"])), None
        except httpx.TimeoutException:
            if breakers[FRAUD].record_failure(gen, timeout=True):
                _mark_bit(FRAUD, True, "timeout")
            return False, None, "timeout"
        except Exception as e:
            if breakers[FRAUD].record_failure(gen):
                _mark_bit(FRAUD, True, type(e).__name__)
            return False, None, type(e).__name__

    def _call_ledger(req: PayRequest, now: float, allowed: bool, gen: int):
        if not allowed:
            return False, 0.0, "circuit_open"
        try:
            with lock:                         # read before the call, so a late posting only makes us stricter
                pending = _pending(req.account_id)
            r = client.post(f"{ledger_url}/balance", json={"account_id": req.account_id})
            r.raise_for_status()
            bal = float(r.json()["balance"]) - pending
            if breakers[LEDGER].record_success(gen):
                with lock:
                    state["balance_cache"][req.account_id] = (bal, now)
                _mark_bit(LEDGER, False)
            return True, bal, None
        except httpx.TimeoutException:
            if breakers[LEDGER].record_failure(gen, timeout=True):
                _mark_bit(LEDGER, True, "timeout")
            return False, 0.0, "timeout"
        except Exception as e:
            if breakers[LEDGER].record_failure(gen):
                _mark_bit(LEDGER, True, type(e).__name__)
            return False, 0.0, type(e).__name__

    def _collect(future, bit: int, gen: int, fallback, timeout_val: float):
        try:
            return future.result(timeout=timeout_val)
        except FutureTimeout:
            if breakers[bit].record_failure(gen, timeout=True):
                _mark_bit(bit, True, "timeout")
            return False, fallback, "timeout"

    @app.post("/pay")
    def pay(req: PayRequest):
        now = time.time()
        down = 0
        failures: dict[str, str] = {}

        # Snapshot circuit permission + fencing generation synchronously before fan-out
        ok_l_gate, gen_l = breakers[LOGIN].allow()
        ok_f_gate, gen_f = breakers[FRAUD].allow()
        ok_k_gate, gen_k = breakers[LEDGER].allow()

        # Parallel fan-out across login, fraud, and ledger; shared deadline bounds
        # latency even if libc getaddrinfo() blocks inside a worker thread.
        f_login = fanout.submit(_call_login, req, ok_l_gate, gen_l) if ok_l_gate else None
        f_fraud = fanout.submit(_call_fraud, req, ok_f_gate, gen_f) if ok_f_gate else None
        f_ledger = fanout.submit(_call_ledger, req, now, ok_k_gate, gen_k) if ok_k_gate else None

        deadline = time.monotonic() + timeout_s
        ok_login, known, err_login = (
            _collect(f_login, LOGIN, gen_l, req.known_device, max(0.0, deadline - time.monotonic()))
            if f_login is not None
            else (False, req.known_device, "circuit_open")
        )
        ok_fraud, receipt, err_fraud = (
            _collect(f_fraud, FRAUD, gen_f, None, max(0.0, deadline - time.monotonic()))
            if f_fraud is not None
            else (False, None, "circuit_open")
        )
        ok_ledger, bal, err_ledger = (
            _collect(f_ledger, LEDGER, gen_k, 0.0, max(0.0, deadline - time.monotonic()))
            if f_ledger is not None
            else (False, 0.0, "circuit_open")
        )

        if not ok_login:
            down |= LOGIN
            failures["login"] = err_login
        if not ok_fraud:
            down |= FRAUD
            failures["fraud"] = err_fraud
        if not ok_ledger:
            down |= LEDGER
            failures["ledger"] = err_ledger

        bal_age_min = 0.0
        with lock:                             # deciding and reserving must be one step per account
            if down & LEDGER and req.account_id in state["balance_cache"]:
                bal, ts = state["balance_cache"][req.account_id]
                bal_age_min = max(0.0, (now - ts) / 60.0)
            active_starts = [
                state["down_since"][bit]
                for bit in (LOGIN, FRAUD, LEDGER)
                if (down & bit) and state["down_since"][bit] is not None
            ]
            outage_age_min = max(0.0, max([(now - s) / 60.0 for s in active_starts] + [bal_age_min]))
            decision = decide(bank, req.payment_id, req.amount, bal, known, down, outage_age_min, receipt)
            if decision.action == "approve" and down & LEDGER:
                state["queue"][req.payment_id] = (req.account_id, req.amount)
                state["balance_cache"][req.account_id] = (bal - req.amount, now - bal_age_min * 60)

        if decision.action == "approve" and not down & LEDGER:
            f = fanout.submit(client.post, f"{ledger_url}/commit", json={
                "account_id": req.account_id, "payment_id": req.payment_id, "amount": req.amount})
            try:
                r = f.result(timeout=timeout_s)
                r.raise_for_status()
                with lock:                     # keep the stand-in balance as fresh as the last posting
                    state["balance_cache"][req.account_id] = (r.json()["balance"] - _pending(req.account_id), now)
                if not r.json()["committed"]:  # another payment took the money first
                    decision = replace(decision, action="refuse", reason="not enough money at posting", expected_loss=0.0)
            except Exception as e:             # posted or not? unknown, so queue it; the id prevents a double posting
                failures["ledger_commit"] = "commit_failed"
                if breakers[LEDGER].record_failure(timeout=isinstance(e, (FutureTimeout, httpx.TimeoutException))):
                    _mark_bit(LEDGER, True, "commit_failed")
                with lock:
                    state["queue"][req.payment_id] = (req.account_id, req.amount)

        out = asdict(decision)
        out["failures"] = failures
        out["minutes"] = outage_age_min
        out["block"] = None if receipt is None else receipt.block
        out["balance_used"] = bal
        return out

    return app


def _default_app():
    if os.environ.get("RECEIPT_SECRET"):
        return create_gateway_app()
    return None


app = _default_app()
