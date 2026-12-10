from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import create_app


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(round((pct / 100.0) * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def _make_start(sid: str, balance: int) -> dict[str, Any]:
    return {
        "session_id": sid,
        "seq": 1,
        "type": "SESSION_START",
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": 5,
            "gap_timeout_ms": 1500,
            "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": balance}],
            "rules": {
                "version": "R-LOAD",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [
                    {
                        "id": "R-ATO-02",
                        "priority": 10,
                        "enabled": True,
                        "text": (
                            "If the customer's SIM was swapped 60 minutes ago or less, "
                            "and it's a transfer to a payee they have never paid before, "
                            "and on top of both of those either the amount is 50000 Taka or more "
                            "or the account has already sent 1 or more outgoing payments "
                            "(transfers, MFS cash-outs, card payments or bill payments) in the "
                            "10 minutes before this one, then decline it as an account takeover, "
                            "freeze the account, and don't check any further rules."
                        ),
                    }
                ],
            },
        },
    }


def _make_transfer(sid: str, seq: int, amount: int) -> dict[str, Any]:
    mm, ss = divmod(seq, 60)
    ts = f"2026-12-10T22:{mm:02d}:{ss:02d}+06:00"
    return {
        "session_id": sid,
        "seq": seq,
        "type": "TRANSFER",
        "ts": ts,
        "received_at": ts,
        "customer": {
            "id": "C-1",
            "segment": "SALARIED",
            "age_band": "26-35",
            "account_age_days": 900,
            "last_active_days": 1,
            "avg_monthly_out": 30000,
            "home_geo": "Dhaka",
        },
        "account_id": "A-1",
        "amount": amount,
        "rail": "NPSB",
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {
            "account_id": "X-1",
            "bank": "Other Bank",
            "name": "Vendor",
            "first_seen": None,
        },
    }


def _make_end(sid: str, seq: int) -> dict[str, Any]:
    return {
        "session_id": sid,
        "seq": seq,
        "type": "SESSION_END",
        "ts": "2026-12-10T23:59:00+06:00",
        "received_at": "2026-12-10T23:59:00+06:00",
    }


async def run_load_test(
    *,
    base_url: str | None = None,
    sessions: int = 20,
    burst_size: int = 30,
    session_stagger_ms: int = 0,
) -> dict[str, Any]:
    latencies: list[float] = []
    status_counts: dict[int, int] = {}
    server_errors = 0
    overdrafts = 0

    if base_url:
        client_cm = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=8.0,
            limits=httpx.Limits(max_connections=1000, max_keepalive_connections=1000),
        )
    else:
        app = create_app()
        client_cm = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")

    t_all = time.perf_counter()

    async with client_cm as client:
        async def timed_post(ev: dict[str, Any]) -> httpx.Response:
            nonlocal server_errors
            t0 = time.perf_counter()
            r = await client.post("/decide", json=ev)
            latencies.append(time.perf_counter() - t0)
            status_counts[r.status_code] = status_counts.get(r.status_code, 0) + 1
            if r.status_code >= 500:
                server_errors += 1
            return r

        async def run_one_session(idx: int) -> None:
            nonlocal overdrafts
            if session_stagger_ms > 0:
                await asyncio.sleep((idx * session_stagger_ms) / 1000.0)
            sid = f"S-LOAD-{int(t_all * 1000)}-{idx:02d}"
            # Opening balance covers only 10 of the 30 withdrawals of 1000 Taka
            r_start = await timed_post(_make_start(sid, balance=10000))
            assert r_start.status_code == 200

            # Burst of `burst_size` concurrent requests (with local OOO pair swaps)
            seqs = list(range(2, 2 + burst_size))
            burst_order: list[int] = []
            for j in range(0, len(seqs), 2):
                if j + 1 < len(seqs):
                    burst_order.extend([seqs[j + 1], seqs[j]])
                else:
                    burst_order.append(seqs[j])
            resps = await asyncio.gather(*(timed_post(_make_transfer(sid, s, 1000)) for s in burst_order))

            approved = 0
            declined = 0
            for r in resps:
                assert r.status_code == 200
                body = r.json()
                if body["balance_after"] < 0:
                    overdrafts += 1
                if body["decision"] == "APPROVE":
                    approved += 1
                elif body["decision"] == "DECLINE":
                    declined += 1
            assert approved == 10 and declined == burst_size - 10

            r_end = await timed_post(_make_end(sid, 2 + burst_size))
            assert r_end.status_code == 200

        await asyncio.gather(*(run_one_session(i) for i in range(sessions)))

    wall_s = time.perf_counter() - t_all
    latencies.sort()
    summary = {
        "sessions": sessions,
        "burst_size": burst_size,
        "total_requests": len(latencies),
        "wall_seconds": round(wall_s, 3),
        "p50_ms": round(_percentile(latencies, 50) * 1000, 2),
        "p95_ms": round(_percentile(latencies, 95) * 1000, 2),
        "p99_ms": round(_percentile(latencies, 99) * 1000, 2),
        "max_ms": round((latencies[-1] if latencies else 0.0) * 1000, 2),
        "server_errors": server_errors,
        "overdrafts": overdrafts,
        "status_counts": status_counts,
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Night Watch burst load test.")
    parser.add_argument("--url", type=str, default=None, help="Target base URL (omit for in-process).")
    parser.add_argument("--sessions", type=int, default=20, help="Number of concurrent sessions.")
    parser.add_argument("--burst", type=int, default=30, help="Concurrent withdrawals per session.")
    parser.add_argument("--session-stagger-ms", type=int, default=0, help="Optional stagger between sessions.")
    args = parser.parse_args()

    summary = asyncio.run(
        run_load_test(
            base_url=args.url,
            sessions=args.sessions,
            burst_size=args.burst,
            session_stagger_ms=args.session_stagger_ms,
        )
    )
    print(f"\n=== Load Test Summary ({summary['sessions']} sessions x {summary['burst_size']} bursts) ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    ok = summary["server_errors"] == 0 and summary["overdrafts"] == 0 and summary["p99_ms"] < 2000.0
    print(f"Result: {'PASS' if ok else 'FAIL'}\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
