"""Acceptance tests for the junior tasks. A test is skipped until its task is started."""
import json
from pathlib import Path

import pytest

from blackoutdrill.bank import LARGE

ROOT = Path(__file__).resolve().parents[2]


def attempt(fn, *a, **k):
    try:
        return fn(*a, **k)
    except NotImplementedError as e:
        pytest.skip(f"{e} not started")


@pytest.mark.parametrize("name,file", [("keep_alive_chart", "results.json"), ("standin_chart", "standin.json")])
def test_j1_charts(tmp_path, name, file):
    from blackoutdrill.junior import charts
    out = attempt(getattr(charts, name), json.loads((ROOT / "results" / file).read_text()), tmp_path / "x.png")
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and out.stat().st_size > 10_000


def test_j2_api():
    from blackoutdrill.junior.api import create_app
    app = attempt(create_app, LARGE)
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    c = TestClient(app)
    pay = {"payment_id": "p", "amount": 20.0, "balance_seen": 500.0, "known_device": True, "score": .1, "block": False}
    assert c.post("/pay", json=pay).json()["reason"] == "normal"
    assert c.post("/pay", json={**pay, "score": None}).json()["down"] == 2
    assert c.post("/fault", json={"down": 5, "minutes": 10}).status_code == 200
    assert c.get("/health").json() == {"down": ["login", "ledger"]}
    assert c.post("/pay", json=pay).json()["down"] == 5
    assert c.post("/fault", json={"down": 9, "minutes": 1}).status_code == 422
    assert c.post("/pay", json={**pay, "amount": -1}).status_code == 422


def test_j3_load():
    from blackoutdrill.junior.load import run_load

    def send(p):
        if p["i"] % 10 == 0:
            raise RuntimeError
        return {"action": "approve" if p["i"] % 2 else "refuse"}

    r = attempt(run_load, send, [{"i": i} for i in range(100)])
    assert (r["count"], r["errors"], r["approved"]) == (100, 10, 50) and 0 <= r["p50_ms"] <= r["p99_ms"]
