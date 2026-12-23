"""Shared helpers for the S1 multi-service gateway (HMAC receipts, no hardcoded secrets)."""
from __future__ import annotations

import hashlib
import hmac
import os


def get_receipt_secret() -> bytes:
    secret = os.environ.get("RECEIPT_SECRET", "")
    if not secret:
        raise RuntimeError("RECEIPT_SECRET environment variable must be set")
    return secret.encode("utf-8")


def sign_receipt(secret: bytes, payment_id: str, amount: float, score: float, block: bool) -> str:
    msg = f"{payment_id}|{amount:.6f}|{score:.8f}|{int(bool(block))}".encode("utf-8")
    return hmac.new(secret, msg, hashlib.sha256).hexdigest()


def verify_receipt(secret: bytes, payment_id: str, amount: float, score: float, block: bool, sig: str | None) -> bool:
    if not sig:
        return False
    expected = sign_receipt(secret, payment_id, amount, score, block)
    return hmac.compare_digest(expected, sig)
