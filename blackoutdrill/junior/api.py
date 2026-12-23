"""JUNIOR TASK J2. A payment gateway API around gateway.decide, with FastAPI."""
from dataclasses import asdict
import threading

from fastapi import FastAPI
from pydantic import BaseModel, Field

from blackoutdrill.bank import SYSTEMS
from blackoutdrill.gateway import Receipt, decide


class FaultBody(BaseModel):
    down: int = Field(ge=0, le=7)
    minutes: float = Field(ge=0, allow_inf_nan=False)


class PayBody(BaseModel):
    payment_id: str = Field(min_length=1)
    amount: float = Field(gt=0, allow_inf_nan=False)
    balance_seen: float = Field(allow_inf_nan=False)
    known_device: bool
    score: float | None = Field(default=None, allow_inf_nan=False)
    block: bool = False


def create_app(bank):
    # JUNIOR: keep `down` (int mask) and `since` (minutes) in app.state, both 0 at the start.
    #  POST /fault  body {"down": 0..7, "minutes": >= 0}  -> stores both, returns them
    #  POST /pay    body {"payment_id", "amount", "balance_seen", "known_device", "score": float|null, "block": bool}
    #               score null means no receipt. Return dataclasses.asdict(decide(...)).
    #  GET  /health -> {"down": ["login", ...]} using bank.SYSTEMS and the bits of `down`
    #  Bad input -> 422. Do not change any amount or decision here.
    app = FastAPI(title="Blackout Drill Gateway")
    app.state.down = 0
    app.state.since = 0.0
    lock = threading.Lock()

    @app.post("/fault")
    def set_fault(body: FaultBody):
        with lock:
            app.state.down = body.down
            app.state.since = float(body.minutes)
            return {"down": app.state.down, "minutes": app.state.since}

    @app.post("/pay")
    def pay(body: PayBody):
        with lock:
            down = app.state.down
            since = app.state.since
        receipt = None if body.score is None else Receipt(body.payment_id, body.score, body.block)
        decision = decide(
            bank,
            body.payment_id,
            body.amount,
            body.balance_seen,
            body.known_device,
            down,
            since,
            receipt,
        )
        return asdict(decision)

    @app.get("/health")
    def health():
        with lock:
            down = app.state.down
        return {"down": [name for i, name in enumerate(SYSTEMS) if down >> i & 1]}

    return app
