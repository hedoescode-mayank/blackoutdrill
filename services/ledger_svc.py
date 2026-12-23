"""S1 Ledger microservice. Balances live in SQLite, so a killed container keeps its books.

A payment id is posted at most once, so the gateway may safely retry. `force` posts a payment that
was already approved while the ledger was down, even if it overdraws the account.
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Blackout Drill - Ledger Service")
_lock = threading.Lock()
_state = {"mode": "healthy", "delay_s": 0.0}
_stall = {"until": 0.0}
_db = sqlite3.connect(os.environ.get("LEDGER_DB", ":memory:"), check_same_thread=False)
_db.execute("CREATE TABLE IF NOT EXISTS balance (account TEXT PRIMARY KEY, amount REAL NOT NULL)")
_db.execute("CREATE TABLE IF NOT EXISTS posted (payment TEXT PRIMARY KEY, account TEXT, amount REAL)")
_db.commit()


class DegradeBody(BaseModel):
    mode: str = Field(pattern="^(healthy|fail_500|timeout)$")
    delay_s: float = Field(default=0.0, ge=0.0, le=30.0)


class SeedBody(BaseModel):
    balances: dict[str, float]


class BalanceBody(BaseModel):
    account_id: str = Field(min_length=1)


class CommitBody(BaseModel):
    account_id: str = Field(min_length=1)
    payment_id: str = Field(min_length=1)
    amount: float = Field(gt=0, allow_inf_nan=False)
    force: bool = False


def _balance(account: str) -> float:
    row = _db.execute("SELECT amount FROM balance WHERE account = ?", (account,)).fetchone()
    return row[0] if row else 0.0


def _fault():
    time.sleep(max(0.0, _stall["until"] - time.monotonic()))
    with _lock:
        mode, delay_s = _state["mode"], _state["delay_s"]
    if mode == "timeout":
        time.sleep(delay_s or 2.0)
    elif delay_s > 0:
        time.sleep(delay_s)
    if mode == "fail_500":
        raise HTTPException(status_code=500, detail="ledger failure")


@app.get("/health")
def health():
    with _lock:
        n = _db.execute("SELECT COUNT(*) FROM balance").fetchone()[0]
        return {"service": "ledger", **_state, "accounts": n}


@app.post("/degrade")
def degrade(body: DegradeBody):
    with _lock:
        _state.update(mode=body.mode, delay_s=body.delay_s)
        return {"service": "ledger", **_state}


class StallBody(BaseModel):
    seconds: float = Field(ge=0.0, le=5.0)


@app.post("/stall")
def stall(body: StallBody):
    """One short pause: every request that arrives before it ends waits until it ends."""
    _stall["until"] = time.monotonic() + body.seconds
    return {"stalled_for": body.seconds}


@app.post("/seed")
def seed(body: SeedBody):
    with _lock, _db:
        _db.execute("DELETE FROM balance")
        _db.execute("DELETE FROM posted")
        _db.executemany("INSERT INTO balance VALUES (?, ?)", body.balances.items())
        return {"accounts": len(body.balances)}


@app.get("/books")
def books():
    """Everything needed to audit a drill: closing balances and every posted payment."""
    with _lock:
        return {"balances": dict(_db.execute("SELECT account, amount FROM balance")),
                "posted": dict(_db.execute("SELECT payment, amount FROM posted"))}


@app.post("/balance")
def balance(body: BalanceBody):
    _fault()
    with _lock:
        return {"account_id": body.account_id, "balance": _balance(body.account_id), "as_of": time.time()}


@app.post("/commit")
def commit(body: CommitBody):
    _fault()
    with _lock, _db:
        bal = _balance(body.account_id)
        if _db.execute("SELECT 1 FROM posted WHERE payment = ?", (body.payment_id,)).fetchone():
            return {"committed": True, "balance": bal, "repeat": True}
        if bal < body.amount and not body.force:
            return {"committed": False, "balance": bal}
        _db.execute("INSERT INTO posted VALUES (?, ?, ?)", (body.payment_id, body.account_id, body.amount))
        _db.execute("INSERT INTO balance VALUES (?, ?) ON CONFLICT(account) DO UPDATE SET amount = amount - ?",
                    (body.account_id, bal - body.amount, body.amount))
        return {"committed": True, "balance": bal - body.amount}
