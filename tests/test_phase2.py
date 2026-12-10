from __future__ import annotations

from typing import Any

from app.models import ack_response
from app.pipeline import RuleEvalResult, default_rule_stub
from app.session import Session, SessionStore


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


def _start(
    session_id: str = "S-1",
    hold_capacity: int = 2,
    accounts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if accounts is None:
        accounts = [
            {"account_id": "A-1", "customer_id": "C-1", "balance": 10000},
            {"account_id": "A-2", "customer_id": "C-2", "balance": 5000},
        ]
    return {
        "session_id": session_id,
        "seq": 1,
        "type": "SESSION_START",
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": hold_capacity,
            "gap_timeout_ms": 1500,
            "accounts": accounts,
            "rules": {
                "version": "R-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [],
            },
        },
    }


def _transfer(
    seq: int,
    amount: int,
    ts: str = "2026-12-10T22:05:00+06:00",
    account_id: str = "A-1",
    rail: str = "NPSB",
    cp_id: str = "X-1",
    session_id: str = "S-1",
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "TRANSFER",
        "ts": ts,
        "received_at": ts,
        "customer": _cust("C-1" if account_id == "A-1" else "C-2"),
        "account_id": account_id,
        "amount": amount,
        "rail": rail,
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {
            "account_id": cp_id,
            "bank": "Byte City Bank" if rail == "INTERNAL" else "Other Bank",
            "name": "Payee",
            "first_seen": None,
        },
    }


def _credit(
    seq: int,
    amount: int,
    event_type: str = "SALARY_CREDIT",
    account_id: str = "A-1",
    ts: str = "2026-12-10T22:10:00+06:00",
) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "session_id": "S-1",
        "seq": seq,
        "type": event_type,
        "ts": ts,
        "received_at": ts,
        "customer": _cust(),
        "account_id": account_id,
        "amount": amount,
    }
    if event_type == "SALARY_CREDIT":
        ev["source"] = "ACME Corp"
    else:
        ev["source_country"] = "MY"
    return ev


def _verdict(seq: int, ref_seq: int, verdict: str, ts: str = "2026-12-10T22:20:00+06:00") -> dict[str, Any]:
    return {
        "session_id": "S-1",
        "seq": seq,
        "type": "ANALYST_VERDICT",
        "ts": ts,
        "received_at": ts,
        "ref_seq": ref_seq,
        "verdict": verdict,
    }


def _assert_non_negative_balances(session: Session) -> None:
    for acct in session.ledger.accounts.values():
        assert isinstance(acct.balance, int) and not isinstance(acct.balance, bool)
        assert acct.balance >= 0


def test_overdraw_declined_and_balance_never_negative() -> None:
    store = SessionStore()
    store.handle_event(_start())

    # Exact debit succeeds
    status, resp = store.handle_event(_transfer(seq=2, amount=7000))
    assert status == 200
    assert resp["decision"] == "APPROVE"
    assert resp["balance_after"] == 3000
    assert resp["explanation"]

    # Overdraw attempt -> DECLINE INSUFFICIENT_FUNDS, no rules/actions, balance unchanged
    status, resp = store.handle_event(_transfer(seq=3, amount=3001))
    assert status == 200
    assert resp["decision"] == "DECLINE"
    assert resp["reason_codes"] == ["INSUFFICIENT_FUNDS"]
    assert resp["matched_rules"] == []
    assert resp["actions"] == []
    assert resp["balance_after"] == 3000
    assert "facts" not in resp
    assert resp["explanation"]

    session = store.get("S-1")
    assert session is not None
    assert session.responses_by_seq[3] == (200, resp)
    _assert_non_negative_balances(session)


def test_hold_fraud_release_and_confirmed_fraud_payee() -> None:
    def hold_rule(_s: Session, _e: dict[str, Any]) -> RuleEvalResult:
        return RuleEvalResult(
            decision="HOLD",
            reason_codes=["ACCOUNT_TAKEOVER"],
            matched_rules=["R-HOLD-1"],
            facts={"f.mins_since_sim_swap": 5},
        )

    store = SessionStore(rule_evaluator=hold_rule)
    store.handle_event(_start())

    # Hold reserves 6000 -> available drops to 4000
    _, resp = store.handle_event(_transfer(seq=2, amount=6000, cp_id="X-SCAM"))
    assert resp["decision"] == "HOLD"
    assert resp["reason_codes"] == ["ACCOUNT_TAKEOVER"]
    assert resp["matched_rules"] == ["R-HOLD-1"]
    assert resp["actions"] == []
    assert resp["balance_after"] == 4000
    assert resp["facts"] == {"f.mins_since_sim_swap": 5}

    # Attempting to spend 5000 while 6000 is held fails at step 3
    _, over = store.handle_event(_transfer(seq=3, amount=5000))
    assert over["decision"] == "DECLINE"
    assert over["reason_codes"] == ["INSUFFICIENT_FUNDS"]
    assert over["balance_after"] == 4000

    # FRAUD verdict releases 6000 back to sender and flags X-SCAM as confirmed fraud
    status, ack = store.handle_event(_verdict(seq=4, ref_seq=2, verdict="FRAUD"))
    assert status == 200 and ack == ack_response()

    session = store.get("S-1")
    assert session is not None
    assert session.ledger.available_balance("A-1") == 10000
    assert "X-SCAM" in session.ledger.confirmed_fraud_payees

    # Repeated FRAUD verdict on already-resolved hold has NO double-refund effect
    _, ack2 = store.handle_event(_verdict(seq=5, ref_seq=2, verdict="FRAUD"))
    assert ack2 == ack_response()
    assert session.ledger.available_balance("A-1") == 10000
    _assert_non_negative_balances(session)


def test_hold_legit_capture_and_internal_transfer_mechanics() -> None:
    # Step A: Approved INTERNAL transfer credits receiver immediately
    store = SessionStore(rule_evaluator=default_rule_stub)
    store.handle_event(_start())

    _, r_approve = store.handle_event(
        _transfer(seq=2, amount=2000, rail="INTERNAL", cp_id="A-2")
    )
    session = store.get("S-1")
    assert session is not None
    assert r_approve["decision"] == "APPROVE"
    assert r_approve["balance_after"] == 8000
    assert session.ledger.available_balance("A-2") == 7000

    # Step B: Held INTERNAL transfer reserves from sender, does NOT credit receiver yet
    store.rule_evaluator = lambda _s, _e: RuleEvalResult(
        decision="HOLD",
        reason_codes=["MULE_ACTIVITY"],
        matched_rules=["R-MULE-1"],
    )
    _, r_hold = store.handle_event(
        _transfer(seq=3, amount=3000, rail="INTERNAL", cp_id="A-2")
    )
    assert r_hold["decision"] == "HOLD"
    assert r_hold["balance_after"] == 5000
    assert session.ledger.available_balance("A-2") == 7000  # Not credited while held

    # LEGIT verdict captures reservation and credits receiver A-2
    _, ack = store.handle_event(_verdict(seq=4, ref_seq=3, verdict="LEGIT"))
    assert ack == ack_response()
    assert session.ledger.available_balance("A-1") == 5000
    assert session.ledger.available_balance("A-2") == 10000

    # Subsequent verdict (FRAUD or LEGIT) on already-captured hold has NO money effect
    store.handle_event(_verdict(seq=5, ref_seq=3, verdict="FRAUD"))
    assert session.ledger.available_balance("A-1") == 5000
    assert session.ledger.available_balance("A-2") == 10000
    # Note: FRAUD verdict on a TRANSFER still marks payee confirmed fraud per §10.4
    assert "A-2" in session.ledger.confirmed_fraud_payees
    _assert_non_negative_balances(session)


def test_hold_capacity_exhaustion_no_refund_and_next_hour_reset() -> None:
    def hold_rule(_s: Session, _e: dict[str, Any]) -> RuleEvalResult:
        return RuleEvalResult(
            decision="HOLD",
            reason_codes=["ACCOUNT_TAKEOVER"],
            matched_rules=["R-ATO-1"],
            facts={"f.failed_logins_45m": 3},
        )

    store = SessionStore(rule_evaluator=hold_rule)
    store.handle_event(_start(hold_capacity=2))

    # Hour 22: hold #1 and hold #2 consume all capacity (2/2)
    _, r1 = store.handle_event(_transfer(seq=2, amount=1000, ts="2026-12-10T22:05:00+06:00"))
    _, r2 = store.handle_event(_transfer(seq=3, amount=1000, ts="2026-12-10T22:10:00+06:00"))
    assert r1["decision"] == "HOLD" and r1["balance_after"] == 9000
    assert r2["decision"] == "HOLD" and r2["balance_after"] == 8000

    # Resolving hold #1 does NOT return capacity in hour 22
    store.handle_event(_verdict(seq=4, ref_seq=2, verdict="FRAUD", ts="2026-12-10T22:15:00+06:00"))
    session = store.get("S-1")
    assert session is not None
    assert session.ledger.available_balance("A-1") == 9000

    # Hold #3 in hour 22 -> converted to APPROVE ["HOLD_CAPACITY_EXCEEDED"], matched_rules preserved!
    _, r3 = store.handle_event(
        _transfer(seq=5, amount=1500, ts="2026-12-10T22:59:59+06:00", rail="INTERNAL", cp_id="A-2")
    )
    assert r3["decision"] == "APPROVE"
    assert r3["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
    assert r3["matched_rules"] == ["R-ATO-1"]
    assert r3["actions"] == []
    assert r3["balance_after"] == 7500
    # Because it became APPROVE, INTERNAL receiver A-2 is credited immediately
    assert session.ledger.available_balance("A-2") == 6500
    # Capacity count stayed at 2 (overflow did not add to capacity)
    assert session.ledger.hold_counts_by_hour["2026-12-10T22"] == 2

    # Hour 23: fresh capacity -> HOLD succeeds again
    _, r4 = store.handle_event(_transfer(seq=6, amount=1000, ts="2026-12-10T23:00:00+06:00"))
    assert r4["decision"] == "HOLD"
    assert r4["reason_codes"] == ["ACCOUNT_TAKEOVER"]
    assert r4["balance_after"] == 6500
    assert session.ledger.hold_counts_by_hour["2026-12-10T23"] == 1
    _assert_non_negative_balances(session)


def test_freeze_blocks_outflow_but_money_in_still_credits() -> None:
    def decline_and_freeze(_s: Session, _e: dict[str, Any]) -> RuleEvalResult:
        return RuleEvalResult(
            decision="DECLINE",
            reason_codes=["ACCOUNT_TAKEOVER"],
            matched_rules=["R-ATO-FREEZE"],
            should_freeze=True,
            facts={"f.mins_since_sim_swap": 10},
        )

    store = SessionStore(rule_evaluator=decline_and_freeze)
    store.handle_event(_start())

    # Rule triggers DECLINE + FREEZE -> balance unchanged, account frozen
    _, r1 = store.handle_event(_transfer(seq=2, amount=4000))
    assert r1["decision"] == "DECLINE"
    assert r1["reason_codes"] == ["ACCOUNT_TAKEOVER"]
    assert r1["matched_rules"] == ["R-ATO-FREEZE"]
    assert r1["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
    assert r1["balance_after"] == 10000

    # Later money-out is blocked at step 2 with ACCOUNT_FROZEN (even if rules would approve)
    store.rule_evaluator = default_rule_stub
    _, r2 = store.handle_event(_transfer(seq=3, amount=500))
    assert r2["decision"] == "DECLINE"
    assert r2["reason_codes"] == ["ACCOUNT_FROZEN"]
    assert r2["matched_rules"] == []
    assert r2["actions"] == []
    assert r2["balance_after"] == 10000
    assert "facts" not in r2

    # Money-in (SALARY_CREDIT & REMITTANCE_IN) STILL credits into frozen account!
    _, r3 = store.handle_event(_credit(seq=4, amount=2500, event_type="SALARY_CREDIT"))
    assert r3["decision"] == "APPROVE"
    assert r3["reason_codes"] == ["NONE"]
    assert r3["matched_rules"] == []
    assert r3["actions"] == []
    assert r3["balance_after"] == 12500
    assert "facts" not in r3

    _, r4 = store.handle_event(_credit(seq=5, amount=1500, event_type="REMITTANCE_IN"))
    assert r4["decision"] == "APPROVE"
    assert r4["balance_after"] == 14000

    # Freeze lasts for the rest of the night
    _, r5 = store.handle_event(_transfer(seq=6, amount=100))
    assert r5["decision"] == "DECLINE"
    assert r5["reason_codes"] == ["ACCOUNT_FROZEN"]
    assert r5["balance_after"] == 14000

    session = store.get("S-1")
    assert session is not None
    _assert_non_negative_balances(session)


def test_verdict_edge_cases_no_money_effect() -> None:
    store = SessionStore(rule_evaluator=default_rule_stub)
    store.handle_event(_start())

    # Approved transfer (not a HOLD)
    store.handle_event(_transfer(seq=2, amount=2000, cp_id="X-FRAUD-APPROVED"))
    session = store.get("S-1")
    assert session is not None
    assert session.ledger.available_balance("A-1") == 8000

    # FRAUD verdict on an APPROVED transfer: no money refund, but payee IS marked confirmed fraud
    store.handle_event(_verdict(seq=3, ref_seq=2, verdict="FRAUD"))
    assert session.ledger.available_balance("A-1") == 8000
    assert "X-FRAUD-APPROVED" in session.ledger.confirmed_fraud_payees

    # Verdict referencing non-money event (seq=1 SESSION_START) -> no effect
    store.handle_event(_verdict(seq=4, ref_seq=1, verdict="FRAUD"))
    assert session.ledger.available_balance("A-1") == 8000

    # Verdict referencing future/missing seq (seq=99) -> no effect
    store.handle_event(_verdict(seq=5, ref_seq=99, verdict="LEGIT"))
    assert session.ledger.available_balance("A-1") == 8000
    _assert_non_negative_balances(session)
