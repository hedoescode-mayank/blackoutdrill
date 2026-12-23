"""Tests for S1, S3, and S4 extensions (keeps all original senior/junior tests untouched)."""
from __future__ import annotations

import os
import secrets

import numpy as np
import pytest
from fastapi.testclient import TestClient

from blackoutdrill.bank import FRAUD
from services.common import sign_receipt, verify_receipt


def test_hmac_receipt_signing_and_tamper_rejection():
    secret = secrets.token_hex(32).encode("utf-8")
    sig = sign_receipt(secret, "pay-1", 42.5, 0.1234, False)
    assert verify_receipt(secret, "pay-1", 42.5, 0.1234, False, sig)
    # Tampered payment_id, amount, score, block, or missing signature must fail
    assert not verify_receipt(secret, "pay-2", 42.5, 0.1234, False, sig)
    assert not verify_receipt(secret, "pay-1", 42.51, 0.1234, False, sig)
    assert not verify_receipt(secret, "pay-1", 42.5, 0.01, False, sig)
    assert not verify_receipt(secret, "pay-1", 42.5, 0.1234, True, sig)
    assert not verify_receipt(secret, "pay-1", 42.5, 0.1234, False, None)


def test_s1_individual_services_and_bad_receipt_mode(monkeypatch):
    monkeypatch.setenv("RECEIPT_SECRET", secrets.token_hex(32))
    from services import fraud_svc, ledger_svc, login_svc

    lc = TestClient(login_svc.app)
    assert lc.post("/check", json={"payment_id": "p1", "known_device": True}).status_code == 200
    assert lc.post("/degrade", json={"mode": "fail_500", "delay_s": 0}).status_code == 200
    assert lc.post("/check", json={"payment_id": "p1", "known_device": True}).status_code == 500
    lc.post("/degrade", json={"mode": "healthy", "delay_s": 0})

    fc = TestClient(fraud_svc.app)
    ok = fc.post("/score", json={"payment_id": "p1", "amount": 50.0, "known_device": True}).json()
    secret = os.environ["RECEIPT_SECRET"].encode("utf-8")
    assert verify_receipt(secret, ok["payment_id"], 50.0, ok["score"], ok["block"], ok["signature"])
    fc.post("/degrade", json={"mode": "bad_receipt", "delay_s": 0})
    bad = fc.post("/score", json={"payment_id": "p1", "amount": 50.0, "known_device": True}).json()
    assert not verify_receipt(secret, bad["payment_id"], 50.0, bad["score"], bad["block"], bad["signature"])
    fc.post("/degrade", json={"mode": "healthy", "delay_s": 0})

    kc = TestClient(ledger_svc.app)
    kc.post("/seed", json={"balances": {"a1": 100.0}})
    assert kc.post("/balance", json={"account_id": "a1"}).json()["balance"] == pytest.approx(100.0)
    assert kc.post("/commit", json={"account_id": "a1", "payment_id": "p1", "amount": 40.0}).json()["committed"] is True
    assert kc.post("/commit", json={"account_id": "a1", "payment_id": "p2", "amount": 80.0}).json()["committed"] is False
    assert kc.post("/balance", json={"account_id": "a1"}).json()["balance"] == pytest.approx(60.0)


def test_s3_calendar_month_offset_and_history_bounds():
    import pandas as pd
    from experiments.standin_berka import calendar_month_rule, prev_month_offset

    assert prev_month_offset(pd.Timestamp("2018-03-15")) == 28
    assert prev_month_offset(pd.Timestamp("2016-03-15")) == 29  # leap year
    assert prev_month_offset(pd.Timestamp("2018-05-10")) == 30
    assert prev_month_offset(pd.Timestamp("2018-08-10")) == 31

    hist = np.arange(60, dtype=float)[None, :]
    offsets = np.array([31], dtype=np.int32)
    # Offset 31 -> indices 29, 30, 31 for age=3
    assert calendar_month_rule(hist, offsets, 3)[0] == pytest.approx(29 + 30 + 31)


def test_s4_graph_features_no_cross_component_leak():
    from experiments.fraud_graph import build_graph_features

    # Two disconnected components: changing component 2 must NOT change component 1 features
    X = np.array([[1.0, 2.0], [3.0, 4.0], [10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    src = np.array([0, 2], dtype=np.int64)
    dst = np.array([1, 3], dtype=np.int64)
    g1, _ = build_graph_features(X, src, dst)

    X2 = X.copy()
    X2[2:] *= 100.0
    g2, _ = build_graph_features(X2, src, dst)
    np.testing.assert_allclose(g1[:2], g2[:2], atol=1e-6)
    assert g1.shape[0] == 4 and g1.shape[1] > X.shape[1]


def test_s1_gateway_marks_fraud_down_on_missing_receipt_smoke():
    from blackoutdrill.bank import LARGE
    from blackoutdrill.gateway import decide

    d = decide(LARGE, "p1", 50.0, 900.0, True, 0, 0.0, None)
    assert d.down == FRAUD


def test_s1_circuit_breaker_single_flight_recovery():
    import time
    from services.gateway_svc import CircuitBreaker

    br = CircuitBreaker(cooldown_s=0.05)
    ok, gen0 = br.allow()
    assert ok and gen0 == 0
    assert br.record_failure(gen0) is True
    assert br.state == "open"
    assert br.allow()[0] is False  # fail fast while open
    # Stale zombie failure from gen0 cannot bump open_until or corrupt recovery
    assert br.record_failure(gen0) is False
    time.sleep(0.06)
    # Exactly one probe allowed in half_open; concurrent callers fail fast
    ok_p, gen_p = br.allow()
    assert ok_p and gen_p > gen0
    assert br.allow()[0] is False
    # Stale failure from pre-probe generation must be ignored
    assert br.record_failure(gen0) is False
    assert br.state == "half_open"
    assert br.record_success(gen_p) is True
    assert br.state == "closed"
    assert br.allow()[0] is True
