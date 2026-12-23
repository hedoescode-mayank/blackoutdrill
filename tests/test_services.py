"""The gateway against the real ledger and fraud apps, joined in memory instead of over a network."""
import secrets
import time

import httpx
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def stack(monkeypatch):
    monkeypatch.setenv("RECEIPT_SECRET", secrets.token_hex(32))
    monkeypatch.setenv("CIRCUIT_OPEN_S", "0.1")
    monkeypatch.setenv("TIMEOUT_MS", "2000")
    for name in ("login", "fraud", "ledger"):
        monkeypatch.setenv(f"{name.upper()}_URL", f"http://{name}")
    from services import fraud_svc, gateway_svc, ledger_svc, login_svc
    apps = {"login": TestClient(login_svc.app), "fraud": TestClient(fraud_svc.app), "ledger": TestClient(ledger_svc.app)}
    dead = set()

    class Wire:                                             # stands in for httpx.Client inside the gateway
        def __init__(self, **_):
            pass

        def post(self, url, json, **_):
            host, path = url.removeprefix("http://").split("/", 1)
            if host in dead:
                raise httpx.ConnectError("killed")
            r = apps[host].post(f"/{path}", json=json)
            return httpx.Response(r.status_code, json=r.json(), request=httpx.Request("POST", url))

    monkeypatch.setattr(gateway_svc.httpx, "Client", Wire)
    gateway = TestClient(gateway_svc.create_gateway_app())
    apps["ledger"].post("/seed", json={"balances": {"a": 100.0, "b": 100.0}})

    def pay(pid, account="a", amount=40.0, **extra):
        return gateway.post("/pay", json={"payment_id": pid, "account_id": account, "amount": amount, **extra}).json()

    return pay, dead, apps["ledger"], gateway


def books(ledger):
    return ledger.get("/books").json()


def test_old_balance_is_not_spent_twice(stack):
    pay, dead, _, _ = stack
    pay("warm", amount=1.0)
    dead.add("ledger")
    first, second = pay("p1"), pay("p2")
    assert first["balance_used"] == pytest.approx(99) and second["balance_used"] == pytest.approx(59)


def test_payments_approved_while_ledger_is_down_are_posted_once(stack):
    pay, dead, ledger, gateway = stack
    pay("warm", amount=1.0)
    dead.add("ledger")
    assert pay("p1")["action"] == "approve"
    assert "p1" not in books(ledger)["posted"]
    dead.clear()
    time.sleep(.15)
    pay("wake", account="b", amount=1.0)                    # the probe that closes the circuit
    end = time.monotonic() + 5
    while gateway.get("/health").json()["queued"] and time.monotonic() < end:
        time.sleep(.05)
    assert books(ledger)["balances"]["a"] == pytest.approx(59)
    again = ledger.post("/commit", json={"account_id": "a", "payment_id": "p1", "amount": 40.0, "force": True}).json()
    assert again["repeat"] and books(ledger)["balances"]["a"] == pytest.approx(59)


def test_a_balance_claimed_by_the_payer_is_ignored(stack):
    pay, dead, _, _ = stack
    dead.add("ledger")
    r = pay("p1", account="never-seen", balance_hint=1e9)
    assert r["balance_used"] == 0 and r["action"] == "refuse"


def test_ledger_has_the_last_word(stack, monkeypatch):
    pay, _, ledger, _ = stack
    from services import ledger_svc
    monkeypatch.setattr(ledger_svc, "_balance", lambda account, seen=iter([100.0, 0.0]): next(seen))
    assert pay("p1")["reason"] == "not enough money at posting"


def test_live_stuck_check_equals_the_formula():
    import numpy as np
    from blackoutdrill.detect import stuck_alarm
    from services.gateway_svc import StuckCheck
    rng = np.random.default_rng(1)
    normal = rng.beta(1, 12, 20_000)
    for scores in (np.zeros(50), np.full(50, .3), rng.beta(1, 12, 500), np.r_[rng.beta(1, 12, 200), np.full(50, .05)]):
        check, first = StuckCheck(normal), -1
        for i, x in enumerate(scores):
            if check.add(x):
                first = i + 1
                break
        assert first == stuck_alarm(normal, scores[None], 100_000)[0]


def test_a_short_stall_does_not_open_the_circuit_but_a_long_one_does(monkeypatch):
    from services import gateway_svc
    now = [100.0]
    monkeypatch.setattr(gateway_svc.time, "monotonic", lambda: now[0])
    br = gateway_svc.CircuitBreaker(cooldown_s=2.0, open_after_s=.3, first_pause_s=.25)
    _, gen = br.allow()
    for t in (100.25, 100.26, 100.40):                      # one 400 ms stall: many timeouts, then an answer
        now[0] = t
        assert not br.record_failure(gen, timeout=True)
    assert br.record_success(gen) and br.state == "closed" and br.opened == 0

    now[0] = 200.0
    assert not br.record_failure(gen, timeout=True)
    now[0] = 200.31                                         # still no answer: it is down
    assert br.record_failure(gen, timeout=True) and br.opened == 1
    pauses = []
    for _ in range(5):                                      # failed probes wait 0.25, 0.5, 1, 2, 2 s
        pauses.append(round(br.open_until - now[0], 3))
        now[0] = br.open_until
        ok, gen = br.allow()
        assert ok and br.record_failure(gen, timeout=True)
    assert pauses == [.25, .5, 1, 2, 2] and br.opened == 1


def test_a_broken_connection_opens_the_circuit_at_once():
    from services.gateway_svc import CircuitBreaker
    br = CircuitBreaker(open_after_s=.3)
    assert br.record_failure(br.allow()[1]) and br.state == "open"


def test_the_queue_is_posted_even_if_no_customer_pays_again(stack):
    pay, dead, ledger, gateway = stack
    pay("warm", amount=1.0)
    dead.add("ledger")
    assert pay("p1")["action"] == "approve"
    dead.clear()                                            # ledger is back, but nobody pays
    end = time.monotonic() + 5
    while gateway.get("/health").json()["queued"] and time.monotonic() < end:
        time.sleep(.05)
    assert "p1" in books(ledger)["posted"] and gateway.get("/health").json()["down"] == []
