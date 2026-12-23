"""S1 Fraud-scoring microservice with HMAC-signed receipts and failure-injection modes."""
from __future__ import annotations

import threading
import time

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from services.common import get_receipt_secret, sign_receipt

app = FastAPI(title="Blackout Drill - Fraud Service")
_lock = threading.Lock()
_rng = np.random.default_rng(2026)
_state = {"mode": "healthy", "delay_s": 0.0}
_block_threshold = 0.65


class DegradeBody(BaseModel):
    mode: str = Field(pattern="^(healthy|stuck_low|stuck_zero|stale|fail_500|timeout|bad_receipt)$")
    delay_s: float = Field(default=0.0, ge=0.0, le=30.0)


class ScoreBody(BaseModel):
    payment_id: str = Field(min_length=1)
    amount: float = Field(gt=0, allow_inf_nan=False)
    known_device: bool


@app.get("/health")
def health():
    with _lock:
        return {"service": "fraud", **_state}


@app.post("/degrade")
def degrade(body: DegradeBody):
    with _lock:
        _state["mode"] = body.mode
        _state["delay_s"] = body.delay_s
        return {"service": "fraud", **_state}


@app.post("/score")
def score(body: ScoreBody):
    secret = get_receipt_secret()
    with _lock:
        mode, delay_s = _state["mode"], _state["delay_s"]
        if mode == "timeout":
            sleep_for = delay_s or 2.0
        else:
            sleep_for = delay_s
        if mode == "stuck_low":
            s = float(np.clip(_rng.normal(0.02, 0.003), 0.0, 1.0))
        elif mode == "stuck_zero":
            s = 0.0
        elif mode == "stale":
            s = float(_rng.beta(1.6, 14.0))
        else:
            s = float(_rng.beta(1.0, 12.0))
    if sleep_for > 0:
        time.sleep(sleep_for)
    if mode == "fail_500":
        raise HTTPException(status_code=500, detail="fraud scorer failure")
    block = s >= _block_threshold
    sig = sign_receipt(secret, body.payment_id, body.amount, s, block)
    if mode == "bad_receipt":
        sig = "0" * 64
    return {
        "payment_id": body.payment_id,
        "score": s,
        "block": block,
        "signature": sig,
    }
