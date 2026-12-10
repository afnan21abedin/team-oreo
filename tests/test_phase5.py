from __future__ import annotations

import asyncio
import copy
import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.main import create_app
from app.rules.compiler import clear_compiler_cache
from app.session import SessionStore

NIGHT_0_PATH = Path(__file__).resolve().parent.parent / "problem_set" / "Night_Watch_Night_0.json"


@pytest.fixture(autouse=True)
def _reset_cache() -> None:
    clear_compiler_cache()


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


def _start_event(
    session_id: str,
    *,
    balance: int = 10000,
    gap_timeout_ms: int = 1500,
    rules: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": 1,
        "type": "SESSION_START",
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": 5,
            "gap_timeout_ms": gap_timeout_ms,
            "accounts": [
                {"account_id": "A-1", "customer_id": "C-1", "balance": balance},
            ],
            "rules": {
                "version": "R-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": rules or [],
            },
        },
    }


def _transfer_event(
    session_id: str,
    seq: int,
    amount: int,
    *,
    sec_offset: int | None = None,
    cp_id: str = "X-1",
) -> dict[str, Any]:
    s = seq if sec_offset is None else sec_offset
    mm, ss = divmod(s, 60)
    ts = f"2026-12-10T22:{mm:02d}:{ss:02d}+06:00"
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "TRANSFER",
        "ts": ts,
        "received_at": ts,
        "customer": _cust("C-1"),
        "account_id": "A-1",
        "amount": amount,
        "rail": "NPSB",
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {
            "account_id": cp_id,
            "bank": "Other Bank",
            "name": "Payee",
            "first_seen": None,
        },
    }


def _end_event(session_id: str, seq: int) -> dict[str, Any]:
    mm, ss = divmod(seq, 60)
    ts = f"2026-12-10T23:{mm:02d}:{ss:02d}+06:00"
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "SESSION_END",
        "ts": ts,
        "received_at": ts,
    }


def _make_async_client(app: Any) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


# (a) Night 0 out-of-order wave [4, 3] yields exact same answers
def test_night_0_out_of_order_wave_4_3() -> None:
    async def _run() -> None:
        app = create_app()
        night0 = json.loads(NIGHT_0_PATH.read_text(encoding="utf-8"))
        deliveries = {d["event"]["seq"]: d for d in night0["deliveries"]}

        async with _make_async_client(app) as client:
            # seq 1 & 2 in order
            for seq in (1, 2):
                r = await client.post("/decide", json=copy.deepcopy(deliveries[seq]["event"]))
                assert r.status_code == deliveries[seq]["status"]
                assert r.json() == deliveries[seq]["body"]

            # Wave [4, 3]: seq 4 arrives first, seq 3 arrives 50ms later
            async def send_seq(s: int, delay: float) -> tuple[int, httpx.Response]:
                if delay:
                    await asyncio.sleep(delay)
                resp = await client.post("/decide", json=copy.deepcopy(deliveries[s]["event"]))
                return s, resp

            res4, res3 = await asyncio.gather(send_seq(4, 0.0), send_seq(3, 0.05))
            for s, r in (res4, res3):
                assert r.status_code == deliveries[s]["status"]
                assert r.json() == deliveries[s]["body"]

            # Confirm seq 3 was applied BEFORE seq 4 in history!
            session = app.state.store.get("S-014")
            assert session is not None
            assert [e["seq"] for e in session.event_log] == [1, 2, 3, 4]

            # seq 5, 6, 7 in order -> seq 6 MUST match exact Night 0 HOLD + facts
            for seq in (5, 6, 7):
                r = await client.post("/decide", json=copy.deepcopy(deliveries[seq]["event"]))
                assert r.status_code == deliveries[seq]["status"]
                body = r.json()
                expected = deliveries[seq]["body"]
                for k in ("decision", "reason_codes", "matched_rules", "actions"):
                    assert body[k] == expected[k]
                if "balance_after" in expected:
                    assert body["balance_after"] == expected["balance_after"]
                if "facts" in expected:
                    assert body["facts"] == expected["facts"]

    asyncio.run(_run())


# (b) Lost seq gives up after ~1.5s and later events process + (c) late copy -> 409 STALE_SEQ
def test_lost_seq_gap_timeout_and_late_copy_stale_seq() -> None:
    async def _run() -> None:
        app = create_app()
        async with _make_async_client(app) as client:
            # Use exact 1500ms gap_timeout_ms per spec
            r1 = await client.post("/decide", json=_start_event("S-GAP", balance=10000, gap_timeout_ms=1500))
            assert r1.status_code == 200

            # seq 2 is LOST. Send seq 3 and seq 4 concurrently; they should wait ~1.5s then process.
            t0 = time.monotonic()
            ev3 = _transfer_event("S-GAP", seq=3, amount=2000)
            ev4 = _transfer_event("S-GAP", seq=4, amount=3000)
            r3, r4 = await asyncio.gather(
                client.post("/decide", json=ev3),
                client.post("/decide", json=ev4),
            )
            elapsed = time.monotonic() - t0
            assert 1.35 <= elapsed < 3.5, f"Unexpected gap timeout elapsed: {elapsed:.2f}s"

            assert r3.status_code == 200
            assert r3.json()["decision"] == "APPROVE"
            assert r3.json()["balance_after"] == 8000

            assert r4.status_code == 200
            assert r4.json()["decision"] == "APPROVE"
            assert r4.json()["balance_after"] == 5000

            # (c) Late copy of dropped seq 2 arrives -> 409 STALE_SEQ and changes NO state
            r2_late = await client.post("/decide", json=_transfer_event("S-GAP", seq=2, amount=4000))
            assert r2_late.status_code == 409
            assert r2_late.json() == {"error": "STALE_SEQ"}

            # Balance still 5000, seq 2 not in event_log
            session = app.state.store.get("S-GAP")
            assert session is not None
            assert session.ledger.available_balance("A-1") == 5000
            assert [e["seq"] for e in session.event_log] == [1, 3, 4]

    asyncio.run(_run())


# (d) Duplicate returns identical first response after RULES_UPDATE, buffered duplicate shares Future,
#     conflicting payload -> 409 PAYLOAD_MISMATCH, duplicate of 422 -> same 422
def test_idempotency_duplicates_mismatch_buffered_and_422() -> None:
    async def _run() -> None:
        def translator(text: str, _timeout: float) -> str:
            if "FAIL" in text:
                return "not valid json"
            if "DECLINE_ALL" in text:
                return json.dumps(
                    {
                        "when": {"fact": "event.amount", "op": "gte", "value": 1},
                        "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": False},
                        "stop": True,
                    }
                )
            return json.dumps(
                {
                    "when": {"fact": "event.amount", "op": "gte", "value": 999999},
                    "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": False},
                    "stop": True,
                }
            )

        store = SessionStore(llm_translator=translator, use_fast_path=False)
        app = create_app(store=store)

        async with _make_async_client(app) as client:
            r1 = await client.post("/decide", json=_start_event("S-DUP", balance=10000, gap_timeout_ms=300))
            assert r1.status_code == 200

            # seq 2 succeeds with APPROVE, balance_after=8000
            ev2 = _transfer_event("S-DUP", seq=2, amount=2000)
            r2_first = await client.post("/decide", json=ev2)
            assert r2_first.status_code == 200
            assert r2_first.json()["decision"] == "APPROVE"
            assert r2_first.json()["balance_after"] == 8000

            # seq 3 RULES_UPDATE changes rules to DECLINE everything
            r3 = await client.post(
                "/decide",
                json={
                    "session_id": "S-DUP",
                    "seq": 3,
                    "type": "RULES_UPDATE",
                    "ts": "2026-12-10T22:01:00+06:00",
                    "received_at": "2026-12-10T22:01:00+06:00",
                    "rules": {
                        "version": "R-2",
                        "default": {"decision": "APPROVE", "reason": "NONE"},
                        "rules": [{"id": "R-D", "priority": 1, "enabled": True, "text": "DECLINE_ALL"}],
                    },
                },
            )
            assert r3.status_code == 200

            # Duplicate of seq 2 AFTER RULES_UPDATE (even with different received_at) -> EXACT first response!
            ev2_dup = copy.deepcopy(ev2)
            ev2_dup["received_at"] = "2026-12-10T22:05:00+06:00"
            r2_dup = await client.post("/decide", json=ev2_dup)
            assert r2_dup.status_code == 200
            assert r2_dup.json() == r2_first.json()
            assert app.state.store.get("S-DUP").ledger.available_balance("A-1") == 8000

            # Conflicting payload on seq 2 -> 409 PAYLOAD_MISMATCH
            ev2_bad = copy.deepcopy(ev2)
            ev2_bad["amount"] = 2500
            r2_mismatch = await client.post("/decide", json=ev2_bad)
            assert r2_mismatch.status_code == 409
            assert r2_mismatch.json() == {"error": "PAYLOAD_MISMATCH"}

            # Failed RULES_UPDATE at seq 4 -> 422; duplicate of seq 4 -> same 422!
            ev4_bad_rules = {
                "session_id": "S-DUP",
                "seq": 4,
                "type": "RULES_UPDATE",
                "ts": "2026-12-10T22:02:00+06:00",
                "received_at": "2026-12-10T22:02:00+06:00",
                "rules": {
                    "version": "R-3",
                    "default": {"decision": "APPROVE", "reason": "NONE"},
                    "rules": [{"id": "R-FAIL", "priority": 1, "enabled": True, "text": "FAIL"}],
                },
            }
            r4_first = await client.post("/decide", json=ev4_bad_rules)
            assert r4_first.status_code == 422
            assert r4_first.json() == {"error": "COMPILATION_FAILED"}

            r4_dup = await client.post("/decide", json=ev4_bad_rules)
            assert r4_dup.status_code == 422
            assert r4_dup.json() == {"error": "COMPILATION_FAILED"}

            # Duplicate of an event STILL WAITING in the buffer awaits the SAME Future!
            ev5 = _transfer_event("S-DUP", seq=5, amount=1000, sec_offset=180)
            ev6 = _transfer_event("S-DUP", seq=6, amount=1000, sec_offset=185)

            async def send_delayed(ev: dict[str, Any], delay: float) -> httpx.Response:
                if delay:
                    await asyncio.sleep(delay)
                return await client.post("/decide", json=ev)

            r6_a, r6_b, r5 = await asyncio.gather(
                send_delayed(ev6, 0.0),
                send_delayed(copy.deepcopy(ev6), 0.02),
                send_delayed(ev5, 0.06),
            )
            assert r5.status_code == 200
            assert r6_a.status_code == 200 and r6_b.status_code == 200
            assert r6_a.json() == r6_b.json()

    asyncio.run(_run())


# (e) 30 concurrent withdrawals on one account never overdraw and execute deterministically by seq
def test_30_concurrent_withdrawals_no_overdraft_deterministic() -> None:
    async def _run() -> None:
        app = create_app()
        async with _make_async_client(app) as client:
            # Balance 10000 covers exactly 10 withdrawals of 1000 each
            r1 = await client.post("/decide", json=_start_event("S-RUSH", balance=10000))
            assert r1.status_code == 200

            # Fire seq 2..31 (30 withdrawals of 1000) simultaneously in scrambled arrival order!
            seqs = list(range(2, 32))
            scrambled = list(reversed(seqs))

            async def fire(s: int) -> tuple[int, int, dict[str, Any]]:
                resp = await client.post("/decide", json=_transfer_event("S-RUSH", seq=s, amount=1000))
                return s, resp.status_code, resp.json()

            results = await asyncio.gather(*(fire(s) for s in scrambled))
            by_seq = {s: (code, body) for s, code, body in results}

            for s in range(2, 12):
                code, body = by_seq[s]
                assert code == 200
                assert body["decision"] == "APPROVE"
                assert body["balance_after"] == 10000 - (s - 1) * 1000

            for s in range(12, 32):
                code, body = by_seq[s]
                assert code == 200
                assert body["decision"] == "DECLINE"
                assert body["reason_codes"] == ["INSUFFICIENT_FUNDS"]
                assert body["balance_after"] == 0

            session = app.state.store.get("S-RUSH")
            assert session is not None
            assert session.ledger.available_balance("A-1") == 0

    asyncio.run(_run())


# (f) 50 sessions in parallel remain completely isolated and /health stays responsive
def test_50_parallel_sessions_isolated_and_health_responsive() -> None:
    async def _run() -> None:
        app = create_app()
        async with _make_async_client(app) as client:
            async def run_session(idx: int) -> None:
                sid = f"S-PAR-{idx:02d}"
                opening = (idx + 1) * 1000
                r_start = await client.post("/decide", json=_start_event(sid, balance=opening))
                assert r_start.status_code == 200

                # Out-of-order pair [3, 2] per session
                ev2 = _transfer_event(sid, seq=2, amount=500)
                ev3 = _transfer_event(sid, seq=3, amount=300)
                r3, r2 = await asyncio.gather(
                    client.post("/decide", json=ev3),
                    client.post("/decide", json=ev2),
                )
                assert r2.status_code == 200 and r2.json()["balance_after"] == opening - 500
                assert r3.status_code == 200 and r3.json()["balance_after"] == opening - 800

                r_end = await client.post("/decide", json=_end_event(sid, seq=4))
                assert r_end.status_code == 200

            async def check_health() -> None:
                for _ in range(5):
                    h = await client.get("/health")
                    assert h.status_code == 200 and h.json() == {"status": "ok"}
                    await asyncio.sleep(0.01)

            await asyncio.gather(
                check_health(),
                *(run_session(i) for i in range(50)),
            )

            # Verify every single session has its exact final balance isolated
            for idx in range(50):
                sid = f"S-PAR-{idx:02d}"
                session = app.state.store.get(sid)
                assert session is not None
                assert session.ledger.available_balance("A-1") == (idx + 1) * 1000 - 800

    asyncio.run(_run())


# Invalid 400 out-of-order event returns 400 immediately and does NOT park or consume its slot
def test_invalid_out_of_order_event_does_not_take_slot() -> None:
    async def _run() -> None:
        app = create_app()
        async with _make_async_client(app) as client:
            assert (await client.post("/decide", json=_start_event("S-INV", balance=5000))).status_code == 200

            # Send invalid seq=3 (negative amount) BEFORE seq=2 -> must fail 400 immediately!
            bad3 = _transfer_event("S-INV", seq=3, amount=-100)
            r_bad = await client.post("/decide", json=bad3)
            assert r_bad.status_code == 400 and r_bad.json() == {"error": "INVALID_FIELD"}

            # Unknown account on out-of-order seq=3 -> must fail 400 immediately and NOT park!
            bad_acct = _transfer_event("S-INV", seq=3, amount=100)
            bad_acct["account_id"] = "A-NOPE"
            r_bad_acct = await client.post("/decide", json=bad_acct)
            assert r_bad_acct.status_code == 400 and r_bad_acct.json() == {"error": "UNKNOWN_ACCOUNT"}

            seqr = app.state.ordering.get_sequencer("S-INV")
            assert seqr is not None
            assert seqr.pending == {}

            # Valid seq=2 and seq=3 succeed cleanly
            assert (await client.post("/decide", json=_transfer_event("S-INV", seq=2, amount=1000))).status_code == 200
            r3 = await client.post("/decide", json=_transfer_event("S-INV", seq=3, amount=1000))
            assert r3.status_code == 200 and r3.json()["balance_after"] == 3000

    asyncio.run(_run())


# Ended sessions can be evicted after retention TTL without affecting active sessions
def test_ended_session_eviction() -> None:
    async def _run() -> None:
        app = create_app(retention_seconds=0.05)
        async with _make_async_client(app) as client:
            assert (await client.post("/decide", json=_start_event("S-OLD"))).status_code == 200
            assert (await client.post("/decide", json=_end_event("S-OLD", seq=2))).status_code == 200
            await asyncio.sleep(0.08)

            # Starting a new session prunes S-OLD
            assert (await client.post("/decide", json=_start_event("S-NEW"))).status_code == 200
            assert app.state.store.get("S-OLD") is None
            assert app.state.store.get("S-NEW") is not None

    asyncio.run(_run())
