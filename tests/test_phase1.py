from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.models import MONEY_TYPES, ack_response

NIGHT_0_PATH = Path(__file__).resolve().parent.parent / "problem_set" / "Night_Watch_Night_0.json"

TS_1 = "2026-12-10T22:30:00+06:00"
TS_2 = "2026-12-10T22:31:00+06:00"
TS_3 = "2026-12-10T22:32:00+06:00"


def sample_customer(cid: str = "C-1") -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 400,
        "last_active_days": 2,
        "avg_monthly_out": 25000,
        "home_geo": "Dhaka",
    }


def session_start_event(session_id: str = "S-1") -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": 1,
        "type": "SESSION_START",
        "ts": TS_1,
        "received_at": TS_1,
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": 5,
            "gap_timeout_ms": 1500,
            "accounts": [
                {"account_id": "A-1", "customer_id": "C-1", "balance": 50000},
                {"account_id": "A-2", "customer_id": "C-2", "balance": 10000},
            ],
            "rules": {
                "version": "R-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [],
            },
        },
    }


def transfer_event(
    session_id: str = "S-1",
    seq: int = 2,
    rail: str = "NPSB",
    cp_account: str = "X-99",
    amount: int = 1000,
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "TRANSFER",
        "ts": TS_2,
        "received_at": TS_2,
        "customer": sample_customer(),
        "account_id": "A-1",
        "amount": amount,
        "rail": rail,
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {
            "account_id": cp_account,
            "bank": "Other Bank",
            "name": "Receiver",
            "first_seen": None,
        },
    }


@pytest.fixture()
def client() -> TestClient:
    app = create_app()
    return TestClient(app, raise_server_exceptions=False)


def test_health(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


@pytest.mark.parametrize(
    "raw_body",
    [
        b"",
        b"{not valid json",
        b"[1, 2, 3]",
        b'"just a string"',
        b'{"amount": NaN}',
    ],
)
def test_malformed_json(client: TestClient, raw_body: bytes) -> None:
    res = client.post("/decide", content=raw_body, headers={"content-type": "application/json"})
    assert res.status_code == 400
    assert res.json() == {"error": "MALFORMED_JSON"}


@pytest.mark.parametrize("bad_type", ["WIRE_TRANSFER", "UNKNOWN", 123])
def test_unknown_type(client: TestClient, bad_type: Any) -> None:
    ev = session_start_event()
    ev["type"] = bad_type
    res = client.post("/decide", json=ev)
    assert res.status_code == 400
    assert res.json() == {"error": "UNKNOWN_TYPE"}


def test_missing_field_matrix(client: TestClient) -> None:
    assert client.post("/decide", json=session_start_event()).status_code == 200

    # Absent envelope key
    ev = transfer_event()
    del ev["ts"]
    res = client.post("/decide", json=ev)
    assert res.status_code == 400 and res.json() == {"error": "MISSING_FIELD"}

    # Null envelope key
    ev = transfer_event()
    ev["session_id"] = None
    res = client.post("/decide", json=ev)
    assert res.status_code == 400 and res.json() == {"error": "MISSING_FIELD"}

    # Absent required nested key inside customer
    ev = transfer_event()
    del ev["customer"]["home_geo"]
    res = client.post("/decide", json=ev)
    assert res.status_code == 400 and res.json() == {"error": "MISSING_FIELD"}

    # Null required nested key inside customer
    ev = transfer_event()
    ev["customer"]["segment"] = None
    res = client.post("/decide", json=ev)
    assert res.status_code == 400 and res.json() == {"error": "MISSING_FIELD"}

    # counterparty.first_seen KEY is required even though its value may be null
    ev = transfer_event()
    del ev["counterparty"]["first_seen"]
    res = client.post("/decide", json=ev)
    assert res.status_code == 400 and res.json() == {"error": "MISSING_FIELD"}

    # Missing config field in SESSION_START
    start = session_start_event("S-missing-cfg")
    del start["config"]["gap_timeout_ms"]
    res = client.post("/decide", json=start)
    assert res.status_code == 400 and res.json() == {"error": "MISSING_FIELD"}


@pytest.mark.parametrize(
    "mutator",
    [
        lambda e: e.__setitem__("amount", True),           # bool is not int
        lambda e: e.__setitem__("amount", 0),              # must be positive
        lambda e: e.__setitem__("amount", -100),           # must be positive
        lambda e: e.__setitem__("amount", 100.5),          # float rejected
        lambda e: e.__setitem__("seq", True),              # bool is not int
        lambda e: e.__setitem__("rail", "SWIFT"),          # unknown rail
        lambda e: e.__setitem__("ts", "2026-12-10T22:30:00Z"),      # wrong offset
        lambda e: e.__setitem__("ts", "2026-02-30T22:30:00+06:00"), # invalid calendar date
        lambda e: e["customer"].__setitem__("segment", "VIP"),
        lambda e: e["customer"].__setitem__("age_band", "10-17"),
        lambda e: e["customer"].__setitem__("account_age_days", False),
        lambda e: e["counterparty"].__setitem__("first_seen", "2026-99-99"),
        lambda e: e.__setitem__("memo", 999),
    ],
)
def test_invalid_field_transfer(client: TestClient, mutator: Any) -> None:
    assert client.post("/decide", json=session_start_event()).status_code == 200
    ev = transfer_event()
    mutator(ev)
    res = client.post("/decide", json=ev)
    assert res.status_code == 400
    assert res.json() == {"error": "INVALID_FIELD"}


def test_invalid_field_other_types(client: TestClient) -> None:
    assert client.post("/decide", json=session_start_event()).status_code == 200

    # Invalid entry_mode on CARD_TXN
    card = {
        "session_id": "S-1",
        "seq": 2,
        "type": "CARD_TXN",
        "ts": TS_2,
        "received_at": TS_2,
        "customer": sample_customer(),
        "account_id": "A-1",
        "amount": 500,
        "card_id": "CARD-1",
        "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
        "entry_mode": "TAP",
    }
    res = client.post("/decide", json=card)
    assert res.status_code == 400 and res.json() == {"error": "INVALID_FIELD"}

    # Invalid verdict on ANALYST_VERDICT
    verdict = {
        "session_id": "S-1",
        "seq": 2,
        "type": "ANALYST_VERDICT",
        "ts": TS_2,
        "received_at": TS_2,
        "ref_seq": 1,
        "verdict": "MAYBE",
    }
    res = client.post("/decide", json=verdict)
    assert res.status_code == 400 and res.json() == {"error": "INVALID_FIELD"}

    # Non-boolean success on LOGIN
    login = {
        "session_id": "S-1",
        "seq": 2,
        "type": "LOGIN",
        "ts": TS_2,
        "received_at": TS_2,
        "customer": sample_customer(),
        "device_id": "D-1",
        "geo": "Dhaka",
        "success": "yes",
    }
    res = client.post("/decide", json=login)
    assert res.status_code == 400 and res.json() == {"error": "INVALID_FIELD"}


def test_unknown_session(client: TestClient) -> None:
    ev = transfer_event(session_id="S-NONEXISTENT")
    res = client.post("/decide", json=ev)
    assert res.status_code == 400
    assert res.json() == {"error": "UNKNOWN_SESSION"}


def test_unknown_account_and_internal_counterparty(client: TestClient) -> None:
    assert client.post("/decide", json=session_start_event()).status_code == 200

    # Unknown sender account_id
    ev = transfer_event()
    ev["account_id"] = "A-999"
    res = client.post("/decide", json=ev)
    assert res.status_code == 400 and res.json() == {"error": "UNKNOWN_ACCOUNT"}

    # Unknown counterparty account_id on INTERNAL transfer
    internal_bad = transfer_event(rail="INTERNAL", cp_account="A-999")
    res = client.post("/decide", json=internal_bad)
    assert res.status_code == 400 and res.json() == {"error": "UNKNOWN_ACCOUNT"}

    # Known counterparty account_id on INTERNAL transfer succeeds (Phase 1 stub)
    internal_ok = transfer_event(rail="INTERNAL", cp_account="A-2")
    res = client.post("/decide", json=internal_ok)
    assert res.status_code == 200 and res.json()["decision"] == "APPROVE"


def test_invalid_event_does_not_mutate_state_or_consume_seq(client: TestClient) -> None:
    assert client.post("/decide", json=session_start_event()).status_code == 200
    session = client.app.state.store.get("S-1")
    assert session is not None
    assert len(session.event_log) == 1

    bad = transfer_event(seq=2, amount=-5)
    res = client.post("/decide", json=bad)
    assert res.status_code == 400
    assert len(session.event_log) == 1
    assert 2 not in session.responses_by_seq

    # Now send a valid event with the same seq=2
    good = transfer_event(seq=2, amount=500)
    res = client.post("/decide", json=good)
    assert res.status_code == 200
    assert len(session.event_log) == 2
    assert 2 in session.responses_by_seq


def test_extra_fields_ignored_and_optional_memo(client: TestClient) -> None:
    assert client.post("/decide", json=session_start_event()).status_code == 200

    # Memo absent + unknown extra field
    ev1 = transfer_event(seq=2)
    ev1["unexpected_extra_field"] = {"nested": True}
    assert client.post("/decide", json=ev1).status_code == 200

    # Memo explicitly null
    ev2 = transfer_event(seq=3)
    ev2["memo"] = None
    assert client.post("/decide", json=ev2).status_code == 200

    # Memo empty string
    ev3 = transfer_event(seq=4)
    ev3["memo"] = ""
    assert client.post("/decide", json=ev3).status_code == 200


def test_all_non_money_events_ack_and_log(client: TestClient) -> None:
    assert client.post("/decide", json=session_start_event()).status_code == 200

    events: list[dict[str, Any]] = [
        {
            "session_id": "S-1", "seq": 2, "type": "LOGIN", "ts": TS_2, "received_at": TS_2,
            "customer": sample_customer(), "device_id": "D-1", "geo": "Dhaka", "success": True,
        },
        {
            "session_id": "S-1", "seq": 3, "type": "SIM_SWAP", "ts": TS_2, "received_at": TS_2,
            "customer": sample_customer(),
        },
        {
            "session_id": "S-1", "seq": 4, "type": "DEVICE_CHANGE", "ts": TS_2, "received_at": TS_2,
            "customer": sample_customer(), "old_device_id": "D-1", "new_device_id": "D-2",
        },
        {
            "session_id": "S-1", "seq": 5, "type": "PASSWORD_RESET", "ts": TS_2, "received_at": TS_2,
            "customer": sample_customer(), "device_id": "D-2", "method": "SMS_OTP",
        },
        {
            "session_id": "S-1", "seq": 6, "type": "BENEFICIARY_ADD", "ts": TS_2, "received_at": TS_2,
            "customer": sample_customer(),
            "beneficiary": {"account_id": "X-1", "bank": "Bank X", "name": "Payee"},
        },
        {
            "session_id": "S-1", "seq": 7, "type": "ANALYST_VERDICT", "ts": TS_2, "received_at": TS_2,
            "ref_seq": 2, "verdict": "LEGIT",
        },
        {
            "session_id": "S-1", "seq": 8, "type": "RULES_UPDATE", "ts": TS_2, "received_at": TS_2,
            "rules": {"version": "R-2", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
        },
        {
            "session_id": "S-1", "seq": 9, "type": "SESSION_END", "ts": TS_3, "received_at": TS_3,
        },
    ]

    for ev in events:
        res = client.post("/decide", json=ev)
        assert res.status_code == 200
        assert res.json() == ack_response()

    session = client.app.state.store.get("S-1")
    assert session is not None
    assert len(session.event_log) == 1 + len(events)
    assert session.ruleset is not None and session.ruleset["version"] == "R-2"


def test_night_0_replay_non_money_exact(client: TestClient) -> None:
    data = json.loads(NIGHT_0_PATH.read_text(encoding="utf-8"))
    for delivery in data["deliveries"]:
        ev = copy.deepcopy(delivery["event"])
        res = client.post("/decide", json=ev)
        assert res.status_code == delivery["status"]
        if ev["type"] not in MONEY_TYPES:
            assert res.json() == delivery["body"]
        else:
            # Money events now evaluate through the live rule + feature engine.
            assert res.json()["decision"] == delivery["body"]["decision"]


def test_global_exception_handler_always_returns_json() -> None:
    app = create_app()

    @app.get("/boom")
    async def boom() -> dict[str, str]:
        raise RuntimeError("unexpected failure")

    c = TestClient(app, raise_server_exceptions=False)
    res = c.get("/boom")
    assert res.status_code == 500
    assert res.headers["content-type"].startswith("application/json")
    assert res.json() == {"error": "INTERNAL_ERROR"}
