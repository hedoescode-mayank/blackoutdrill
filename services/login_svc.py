"""S1 Login / device-authentication microservice."""
from __future__ import annotations

import threading
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Blackout Drill - Login Service")
_lock = threading.Lock()
_state = {"mode": "healthy", "delay_s": 0.0}


class DegradeBody(BaseModel):
    mode: str = Field(pattern="^(healthy|fail_500|timeout)$")
    delay_s: float = Field(default=0.0, ge=0.0, le=30.0)


class CheckBody(BaseModel):
    payment_id: str = Field(min_length=1)
    known_device: bool


@app.get("/health")
def health():
    with _lock:
        return {"service": "login", **_state}


@app.post("/degrade")
def degrade(body: DegradeBody):
    with _lock:
        _state["mode"] = body.mode
        _state["delay_s"] = body.delay_s
        return {"service": "login", **_state}


@app.post("/check")
def check(body: CheckBody):
    with _lock:
        mode, delay_s = _state["mode"], _state["delay_s"]
    if mode == "timeout":
        time.sleep(delay_s or 2.0)
    elif delay_s > 0:
        time.sleep(delay_s)
    if mode == "fail_500":
        raise HTTPException(status_code=500, detail="login service failure")
    return {
        "payment_id": body.payment_id,
        "known_device": body.known_device,
        "authenticated": True,
    }
