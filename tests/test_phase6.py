from __future__ import annotations

import asyncio

from tests.gen_night import run_differential_suite, run_messy_delivery_differential
from tests.load_test import run_load_test
from tests.replay import DEFAULT_NIGHT_0, replay_night


def test_replay_harness_night_0_100_percent() -> None:
    report = asyncio.run(replay_night(DEFAULT_NIGHT_0, base_url=None, stagger_ms=40))
    assert report.all_passed, "Night 0 replay diffs:\n" + "\n".join(report.diffs)


def test_differential_1000_random_nights_and_messy_delivery() -> None:
    stats = run_differential_suite(num_nights=1000)
    assert stats["nights"] == 1000
    assert stats["events"] > 10000
    asyncio.run(run_messy_delivery_differential(num_nights=25))


def test_load_20_sessions_x_30_bursts() -> None:
    summary = asyncio.run(run_load_test(base_url=None, sessions=20, burst_size=30))
    assert summary["server_errors"] == 0
    assert summary["overdrafts"] == 0
    assert summary["p99_ms"] < 2000.0
