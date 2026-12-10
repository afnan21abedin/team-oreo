from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.features.engine import FEATURE_REGISTRY, FeatureEngine, FeatureSpec
from app.ledger import Ledger
from app.main import create_app
from app.rules.compiler import clear_compiler_cache
from app.rules.keywords import KNOWN_FEATURES
from app.session import Session, SessionStore

NIGHT_0_PATH = Path(__file__).resolve().parent.parent / "problem_set" / "Night_Watch_Night_0.json"
DHAKA = timezone(timedelta(hours=6))
BASE_DT = datetime(2026, 12, 10, 23, 30, 0, tzinfo=DHAKA)


@pytest.fixture(autouse=True)
def _reset_cache() -> None:
    clear_compiler_cache()


def _fmt_ts(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%S+06:00")


def _make_session() -> Session:
    cfg = {
        "night_start": "2026-12-10T22:00:00+06:00",
        "night_end": "2026-12-11T04:00:00+06:00",
        "hold_capacity_per_hour": 5,
        "gap_timeout_ms": 1500,
        "accounts": [
            {"account_id": "A-1", "customer_id": "C-1", "balance": 100000},
            {"account_id": "A-2", "customer_id": "C-2", "balance": 100000},
        ],
        "rules": {"version": "R-1", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
    }
    return Session(
        session_id="S-F",
        config=cfg,
        ledger=Ledger(cfg["accounts"], cfg["hold_capacity_per_hour"]),
    )


def _cust(cid: str = "C-1") -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 500,
        "last_active_days": 1,
        "avg_monthly_out": 20000,
        "home_geo": "Dhaka",
    }


def _build_event(
    event_type: str,
    ts_dt: datetime,
    seq: int,
    *,
    account_id: str = "A-1",
    customer_id: str = "C-1",
    card_id: str = "CARD-1",
    device_id: str = "DEV-1",
    cp_id: str = "X-1",
    agent_id: str = "AG-1",
    amount: int = 500,
    success: bool = False,
    first_seen: str | None = None,
    memo: str | None = "note-1",
    method: str = "SMS_OTP",
    new_device_id: str = "DEV-NEW",
) -> dict[str, Any]:
    ts = _fmt_ts(ts_dt)
    base: dict[str, Any] = {
        "session_id": "S-F",
        "seq": seq,
        "type": event_type,
        "ts": ts,
        "received_at": ts,
        "customer": _cust(customer_id),
    }
    if event_type == "TRANSFER":
        base.update(
            {
                "account_id": account_id,
                "amount": amount,
                "rail": "NPSB",
                "device_id": device_id,
                "geo": "Dhaka",
                "counterparty": {
                    "account_id": cp_id,
                    "bank": "Bank X",
                    "name": "Payee",
                    "first_seen": first_seen,
                },
                "memo": memo,
            }
        )
    elif event_type == "MFS_CASHOUT":
        base.update(
            {
                "account_id": account_id,
                "amount": amount,
                "agent_id": agent_id,
                "geo": "Dhaka",
                "device_id": device_id,
                "memo": memo,
            }
        )
    elif event_type == "CARD_TXN":
        base.update(
            {
                "account_id": account_id,
                "amount": amount,
                "card_id": card_id,
                "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
                "entry_mode": "ONLINE",
            }
        )
    elif event_type == "BILL_PAY":
        base.update(
            {
                "account_id": account_id,
                "amount": amount,
                "biller_category": "ELECTRICITY",
            }
        )
    elif event_type == "LOGIN":
        base.update(
            {
                "device_id": device_id,
                "geo": "Dhaka",
                "success": success,
            }
        )
    elif event_type == "DEVICE_CHANGE":
        base.update({"old_device_id": "DEV-OLD", "new_device_id": new_device_id})
    elif event_type == "PASSWORD_RESET":
        base.update({"device_id": device_id, "method": method})
    elif event_type == "SIM_SWAP":
        pass
    return base


def test_registry_matches_keyword_table_exactly() -> None:
    assert set(FEATURE_REGISTRY.keys()) == KNOWN_FEATURES
    assert len(FEATURE_REGISTRY) == 49


# ---------------------------------------------------------------------------
# Table-driven boundary test across ALL 49 features
# ---------------------------------------------------------------------------

def _qualifying_kwargs(spec: FeatureSpec, variant: int = 1) -> dict[str, Any]:
    kw: dict[str, Any] = {
        "amount": 500,
        "success": False,
        "first_seen": None,
        "agent_id": f"AG-{variant}",
        "device_id": f"DEV-{variant}" if spec.key != "device_id" else "DEV-1",
        "account_id": f"A-{variant}" if spec.key == "counterparty.account_id" else "A-1",
        "customer_id": f"C-{variant}" if spec.key == "device_id" else "C-1",
        "memo": f"memo-{variant}",
        "method": f"METHOD-{variant}",
        "new_device_id": f"NEWDEV-{variant}",
    }
    if spec.name == "f.dev_big_60m":
        kw["amount"] = 10000
    elif spec.name == "f.small_card_10m":
        kw["amount"] = 100
    elif spec.name == "f.mins_since_login":
        kw["success"] = True
    elif spec.aggregation == "max":
        kw["amount"] = 1000 * variant
    return kw


@pytest.mark.parametrize("feature_name", sorted(FEATURE_REGISTRY.keys()))
def test_every_feature_boundaries_and_current_inclusion(feature_name: str) -> None:
    spec = FEATURE_REGISTRY[feature_name]
    engine = FeatureEngine()
    session = _make_session()
    et = spec.event_types[0]

    # Build current event: for non-money event_types (LOGIN, SIM_SWAP, etc.) current is a TRANSFER
    # carrying the matching key; for money-out event_types, use the feature's own event type so
    # include_current=True vs False is directly tested.
    curr_type = et if et in ("TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY") else "TRANSFER"
    curr_kw = _qualifying_kwargs(spec, variant=2)
    current = _build_event(curr_type, BASE_DT, seq=10, **curr_kw)

    # 1. Empty history check
    empty_val = engine.compute(session, current, feature_name)
    if spec.include_current:
        if spec.aggregation == "distinct":
            assert empty_val == 1
        elif spec.aggregation in ("sum", "max"):
            assert empty_val == current["amount"]
    else:
        assert empty_val == spec.empty_value

    # 2. Boundary checks
    if spec.window_minutes is not None:
        w = spec.window_minutes
        # Outside window by 1 second (t - W - 1s): MUST be excluded
        ev_out = _build_event(
            et,
            BASE_DT - timedelta(minutes=w, seconds=1),
            seq=1,
            **_qualifying_kwargs(spec, variant=9),
        )
        # Exactly on lower boundary (t - W): MUST be included
        ev_in = _build_event(
            et,
            BASE_DT - timedelta(minutes=w),
            seq=2,
            **_qualifying_kwargs(spec, variant=1),
        )
        # Different key inside window: MUST be excluded
        wrong_key_kw = _qualifying_kwargs(spec, variant=3)
        if spec.key == "account_id":
            wrong_key_kw["account_id"] = "A-OTHER"
        elif spec.key == "customer.id":
            wrong_key_kw["customer_id"] = "C-OTHER"
        elif spec.key == "card_id":
            wrong_key_kw["card_id"] = "CARD-OTHER"
        elif spec.key == "device_id":
            wrong_key_kw["device_id"] = "DEV-OTHER"
        elif spec.key == "counterparty.account_id":
            wrong_key_kw["cp_id"] = "X-OTHER"
        ev_wrong_key = _build_event(et, BASE_DT - timedelta(minutes=1), seq=3, **wrong_key_kw)

        session.record_event(ev_out)
        session.record_event(ev_in)
        session.record_event(ev_wrong_key)

        val = engine.compute(session, current, feature_name)
        if spec.aggregation == "count":
            assert val == (2 if spec.include_current else 1)
        elif spec.aggregation == "distinct":
            assert val == (2 if spec.include_current else 1)
        elif spec.aggregation == "sum":
            expected_sum = ev_in["amount"] + (current["amount"] if spec.include_current else 0)
            assert val == expected_sum
        elif spec.aggregation == "max":
            expected_max = max(ev_in["amount"], current["amount"]) if spec.include_current else ev_in["amount"]
            assert val == expected_max
    else:
        # Unbounded latest / minutes_since
        ev_old = _build_event(et, BASE_DT - timedelta(minutes=40), seq=1, **_qualifying_kwargs(spec, variant=1))
        # 15 minutes 59 seconds ago -> floor must be 15
        ev_new = _build_event(
            et,
            BASE_DT - timedelta(minutes=15, seconds=59),
            seq=2,
            **_qualifying_kwargs(spec, variant=5),
        )
        session.record_event(ev_old)
        session.record_event(ev_new)

        val = engine.compute(session, current, feature_name)
        if spec.aggregation == "minutes_since":
            assert val == 15
        elif spec.aggregation == "latest":
            if spec.value_field == "event.memo":
                assert val == "memo-5"
            elif spec.value_field == "event.method":
                assert val == "METHOD-5"
            elif spec.value_field == "event.new_device_id":
                assert val == "NEWDEV-5"


# ---------------------------------------------------------------------------
# Special cases & spec edge cases
# ---------------------------------------------------------------------------

def test_missing_key_on_current_event_returns_none_not_zero() -> None:
    engine = FeatureEngine()
    session = _make_session()
    bill_pay = _build_event("BILL_PAY", BASE_DT, seq=1)
    # BILL_PAY has no card_id, device_id, or counterparty.account_id
    assert engine.compute(session, bill_pay, "f.card_30m") is None
    assert engine.compute(session, bill_pay, "f.dev_fail_30m") is None
    assert engine.compute(session, bill_pay, "f.payers_60m") is None
    assert engine.compute(session, bill_pay, "f.cp_senders_30m") is None
    # Unknown feature name not in §2 -> None
    assert engine.compute(session, bill_pay, "f.risk_score") is None
    assert engine.compute(session, bill_pay, "f.out_count_12m") is None


def test_special_feature_edge_cases() -> None:
    engine = FeatureEngine()
    session = _make_session()

    # 1. cust_amt_60m: TRANSFER + LOGIN; LOGIN has no amount and must be skipped cleanly
    session.record_event(_build_event("LOGIN", BASE_DT - timedelta(minutes=10), seq=1, success=True))
    session.record_event(_build_event("TRANSFER", BASE_DT - timedelta(minutes=5), seq=2, amount=4200, first_seen="2025-01-01"))
    # 2. out_new_sum_90m: only first_seen is None counts
    session.record_event(_build_event("TRANSFER", BASE_DT - timedelta(minutes=4), seq=3, amount=3300, first_seen=None, memo=None))
    # 3. dev_big_60m: 9999 excluded, 10000 included
    session.record_event(_build_event("MFS_CASHOUT", BASE_DT - timedelta(minutes=3), seq=4, amount=9999, memo="cash-memo"))
    session.record_event(_build_event("MFS_CASHOUT", BASE_DT - timedelta(minutes=2), seq=5, amount=10000, memo=None))
    # 4. small_card_10m: 100 included, 101 excluded
    session.record_event(_build_event("CARD_TXN", BASE_DT - timedelta(minutes=2), seq=6, amount=100))
    session.record_event(_build_event("CARD_TXN", BASE_DT - timedelta(minutes=1), seq=7, amount=101))
    # 5. mins_since_login (success=True at -10m) vs mins_since_fail (success=False at -3m)
    session.record_event(_build_event("LOGIN", BASE_DT - timedelta(minutes=3), seq=8, success=False))

    curr_tr = _build_event("TRANSFER", BASE_DT, seq=9, amount=1000)
    curr_card = _build_event("CARD_TXN", BASE_DT, seq=9, amount=50)

    assert engine.compute(session, curr_tr, "f.cust_amt_60m") == 7500
    assert engine.compute(session, curr_tr, "f.out_new_sum_90m") == 3300
    assert engine.compute(session, curr_tr, "f.dev_big_60m") == 1
    assert engine.compute(session, curr_card, "f.small_card_10m") == 1
    assert engine.compute(session, curr_tr, "f.mins_since_login") == 10
    assert engine.compute(session, curr_tr, "f.mins_since_fail") == 3
    # Latest TRANSFER (seq=3) had memo=None -> f.last_memo MUST be None (not skip back to seq=2)
    assert engine.compute(session, curr_tr, "f.last_memo") is None
    # Latest TRANSFER/MFS_CASHOUT (seq=5) had memo=None -> f.last_out_memo MUST be None
    assert engine.compute(session, curr_tr, "f.last_out_memo") is None


def test_distinct_values_differ_by_json_type() -> None:
    engine = FeatureEngine()
    session = _make_session()
    e1 = _build_event("MFS_CASHOUT", BASE_DT - timedelta(minutes=10), seq=1, agent_id="1")
    e2 = _build_event("MFS_CASHOUT", BASE_DT - timedelta(minutes=5), seq=2)
    e2["agent_id"] = 1
    e3 = _build_event("MFS_CASHOUT", BASE_DT - timedelta(minutes=2), seq=3)
    e3["agent_id"] = True
    session.record_event(e1)
    session.record_event(e2)
    session.record_event(e3)

    curr = _build_event("MFS_CASHOUT", BASE_DT, seq=4, agent_id="1")
    # "1", 1, True are 3 distinct typed values (current "1" duplicates e1)
    assert engine.compute(session, curr, "f.agents_90m") == 3


def test_rules_update_sees_retroactive_history_including_declined_events() -> None:
    store = SessionStore()
    start = {
        "session_id": "S-RETRO",
        "seq": 1,
        "type": "SESSION_START",
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": 5,
            "gap_timeout_ms": 1500,
            "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 5000}],
            "rules": {"version": "R-1", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
        },
    }
    assert store.handle_event(start)[0] == 200

    # Earlier events BEFORE any rule reads f.failed_logins_45m or f.out_count_10m:
    # Two failed logins + one SIM swap + one overdraw transfer declined at step 3
    store.handle_event(
        {
            "session_id": "S-RETRO", "seq": 2, "type": "LOGIN",
            "ts": "2026-12-10T22:10:00+06:00", "received_at": "2026-12-10T22:10:00+06:00",
            "customer": _cust("C-1"), "device_id": "D-1", "geo": "Dhaka", "success": False,
        }
    )
    store.handle_event(
        {
            "session_id": "S-RETRO", "seq": 3, "type": "LOGIN",
            "ts": "2026-12-10T22:12:00+06:00", "received_at": "2026-12-10T22:12:00+06:00",
            "customer": _cust("C-1"), "device_id": "D-1", "geo": "Dhaka", "success": False,
        }
    )
    store.handle_event(
        {
            "session_id": "S-RETRO", "seq": 4, "type": "SIM_SWAP",
            "ts": "2026-12-10T22:15:00+06:00", "received_at": "2026-12-10T22:15:00+06:00",
            "customer": _cust("C-1"),
        }
    )
    # Overdraw (9000 > 5000) -> declined at step 3, STILL enters history!
    _, decl = store.handle_event(
        {
            "session_id": "S-RETRO", "seq": 5, "type": "TRANSFER",
            "ts": "2026-12-10T22:18:00+06:00", "received_at": "2026-12-10T22:18:00+06:00",
            "customer": _cust("C-1"), "account_id": "A-1", "amount": 9000,
            "rail": "NPSB", "device_id": "D-1", "geo": "Dhaka",
            "counterparty": {"account_id": "X-1", "bank": "B", "name": "N", "first_seen": None},
        }
    )
    assert decl["decision"] == "DECLINE" and decl["reason_codes"] == ["INSUFFICIENT_FUNDS"]

    # RULES_UPDATE now introduces rules reading f.out_count_10m, f.mins_since_sim_swap, f.failed_logins_45m
    night0 = json.loads(NIGHT_0_PATH.read_text(encoding="utf-8"))
    r2_rules = night0["deliveries"][4]["event"]["rules"]
    assert store.handle_event(
        {
            "session_id": "S-RETRO", "seq": 6, "type": "RULES_UPDATE",
            "ts": "2026-12-10T22:19:00+06:00", "received_at": "2026-12-10T22:19:00+06:00",
            "rules": r2_rules,
        }
    )[0] == 200

    # Transfer at 22:20 sees seq 5 (declined!) in f.out_count_10m == 1 -> matches R-ATO-02 DECLINE + FREEZE!
    _, res = store.handle_event(
        {
            "session_id": "S-RETRO", "seq": 7, "type": "TRANSFER",
            "ts": "2026-12-10T22:20:00+06:00", "received_at": "2026-12-10T22:20:00+06:00",
            "customer": _cust("C-1"), "account_id": "A-1", "amount": 1000,
            "rail": "NPSB", "device_id": "D-1", "geo": "Dhaka",
            "counterparty": {"account_id": "X-2", "bank": "B", "name": "N", "first_seen": None},
        }
    )
    assert res["decision"] == "DECLINE"
    assert res["matched_rules"] == ["R-ATO-02"]
    assert res["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
    assert res["facts"] == {
        "f.mins_since_sim_swap": 5,
        "counterparty.is_new": True,
        "f.out_count_10m": 1,
        "f.failed_logins_45m": 2,
    }


def test_night_0_full_in_order_exact_match() -> None:
    app = create_app()
    client = TestClient(app)
    night0 = json.loads(NIGHT_0_PATH.read_text(encoding="utf-8"))

    for delivery in night0["deliveries"]:
        ev = copy.deepcopy(delivery["event"])
        res = client.post("/decide", json=ev)
        assert res.status_code == delivery["status"]
        body = res.json()
        expected = delivery["body"]

        for field in ("decision", "reason_codes", "matched_rules", "actions"):
            assert body[field] == expected[field]
        if "balance_after" in expected:
            assert body["balance_after"] == expected["balance_after"]
        if "facts" in expected:
            assert body["facts"] == expected["facts"]
        if "explanation" in expected:
            assert isinstance(body["explanation"], str) and len(body["explanation"]) > 0
