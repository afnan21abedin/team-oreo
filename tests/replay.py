from __future__ import annotations

import argparse
import asyncio
import copy
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import create_app

DEFAULT_NIGHT_0 = ROOT / "problem_set" / "Night_Watch_Night_0.json"

ALL_DIMENSIONS: tuple[str, ...] = (
    "Facts & features",
    "Rule engine",
    "Concurrency",
    "Out-of-order handling",
    "Consequences (Taka)",
    "Ledger",
    "Idempotency",
    "Validation",
    "Isolation",
)


@dataclass
class CheckResult:
    seq: int
    field: str
    dimension: str
    passed: bool
    expected: Any
    actual: Any


@dataclass
class ReplayReport:
    night: str
    checks: list[CheckResult] = field(default_factory=list)
    diffs: list[str] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return all(c.passed for c in self.checks)


def _compare_delivery(
    delivery: dict[str, Any],
    actual_status: int,
    actual_body: Any,
    in_ooo_wave: bool,
) -> tuple[list[CheckResult], list[str]]:
    seq = delivery["event"]["seq"]
    expected_status = delivery["status"]
    expected_body = delivery["body"]
    checks: list[CheckResult] = []
    diffs: list[str] = []

    def record(field_name: str, dim: str, exp: Any, act: Any) -> None:
        ok = exp == act
        checks.append(CheckResult(seq, field_name, dim, ok, exp, act))
        if not ok:
            diffs.append(f"  seq={seq} [{dim}] {field_name}: expected={exp!r}, actual={act!r}")

    status_dim = "Out-of-order handling" if in_ooo_wave else (
        "Validation" if expected_status in (400, 409) else "Rule engine"
    )
    record("http_status", status_dim, expected_status, actual_status)

    if not isinstance(actual_body, dict):
        record("body", "Validation", expected_body, actual_body)
        return checks, diffs

    if expected_status != 200:
        record("error", "Validation", expected_body.get("error"), actual_body.get("error"))
        return checks, diffs

    # Core response fields
    dec_dim = "Out-of-order handling" if in_ooo_wave else "Rule engine"
    record("decision", dec_dim, expected_body.get("decision"), actual_body.get("decision"))
    record("reason_codes", "Rule engine", expected_body.get("reason_codes"), actual_body.get("reason_codes"))
    record("matched_rules", "Rule engine", expected_body.get("matched_rules"), actual_body.get("matched_rules"))
    record("actions", "Ledger", expected_body.get("actions"), actual_body.get("actions"))

    if "balance_after" in expected_body:
        record("balance_after", "Ledger", expected_body["balance_after"], actual_body.get("balance_after"))

    if "facts" in expected_body:
        exp_facts = expected_body["facts"]
        act_facts = actual_body.get("facts") if isinstance(actual_body.get("facts"), dict) else {}
        for k, exp_v in exp_facts.items():
            record(f"facts.{k}", "Facts & features", exp_v, act_facts.get(k, "<MISSING>"))
        extra_keys = sorted(set(act_facts.keys()) - set(exp_facts.keys()))
        if extra_keys:
            record("facts.<extra>", "Facts & features", [], extra_keys)

    if "explanation" in expected_body:
        has_exp = isinstance(actual_body.get("explanation"), str) and len(actual_body["explanation"]) > 0
        record("explanation(present)", "Rule engine", True, has_exp)

    return checks, diffs


async def replay_night(
    night_path: Path,
    *,
    base_url: str | None = None,
    stagger_ms: int = 40,
) -> ReplayReport:
    data = json.loads(night_path.read_text(encoding="utf-8"))
    deliveries: list[dict[str, Any]] = data["deliveries"]
    waves_meta: list[dict[str, Any]] = data.get("waves", [])
    report = ReplayReport(night=data.get("night", night_path.name))

    if base_url:
        client_cm = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=8.0)
    else:
        app = create_app()
        client_cm = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")

    async with client_cm as client:
        # Health pre-check
        h = await client.get("/health")
        if h.status_code != 200 or h.json() != {"status": "ok"}:
            report.checks.append(
                CheckResult(0, "/health", "Validation", False, {"status": "ok"}, h.text)
            )
            report.diffs.append(f"  /health failed: status={h.status_code} body={h.text}")
            return report

        idx = 0
        n = len(deliveries)
        while idx < n:
            d = deliveries[idx]
            wave = d.get("wave", "seq")
            if wave == "ooo" and "block" in d:
                block_id = d["block"]
                block_items: list[dict[str, Any]] = []
                while (
                    idx < n
                    and deliveries[idx].get("wave") == "ooo"
                    and deliveries[idx].get("block") == block_id
                ):
                    block_items.append(deliveries[idx])
                    idx += 1

                by_seq = {item["event"]["seq"]: item for item in block_items}
                order = (
                    waves_meta[block_id]["order"]
                    if block_id < len(waves_meta) and "order" in waves_meta[block_id]
                    else [item["event"]["seq"] for item in block_items]
                )

                async def _send_ooo(seq_num: int, pos: int) -> tuple[int, httpx.Response]:
                    if pos > 0 and stagger_ms > 0:
                        await asyncio.sleep((pos * min(stagger_ms, 100)) / 1000.0)
                    ev = copy.deepcopy(by_seq[seq_num]["event"])
                    resp = await client.post("/decide", json=ev)
                    return seq_num, resp

                results = await asyncio.gather(
                    *(_send_ooo(s, pos) for pos, s in enumerate(order))
                )
                resp_by_seq = dict(results)
                for item in block_items:
                    s = item["event"]["seq"]
                    r = resp_by_seq[s]
                    body = r.json() if "application/json" in r.headers.get("content-type", "") else r.text
                    checks, diffs = _compare_delivery(item, r.status_code, body, in_ooo_wave=True)
                    report.checks.extend(checks)
                    report.diffs.extend(diffs)
            else:
                ev = copy.deepcopy(d["event"])
                r = await client.post("/decide", json=ev)
                body = r.json() if "application/json" in r.headers.get("content-type", "") else r.text
                checks, diffs = _compare_delivery(d, r.status_code, body, in_ooo_wave=False)
                report.checks.extend(checks)
                report.diffs.extend(diffs)
                idx += 1

    return report


def print_report(report: ReplayReport) -> None:
    print(f"\n=== Night Watch Replay Report: {report.night} ===")
    if report.diffs:
        print("\nPer-field diffs:")
        for line in report.diffs:
            print(line)
    else:
        print("\nPer-field diffs: NONE (100% exact match)")

    print("\nDimension Breakdown:")
    print(f"{'Dimension':<26} {'Passed':>8} {'Total':>8} {'Status':>10}")
    print("-" * 56)
    total_passed = 0
    total_checks = 0
    for dim in ALL_DIMENSIONS:
        dim_checks = [c for c in report.checks if c.dimension == dim]
        passed = sum(1 for c in dim_checks if c.passed)
        total = len(dim_checks)
        total_passed += passed
        total_checks += total
        status = "N/A" if total == 0 else ("PASS" if passed == total else "FAIL")
        print(f"{dim:<26} {passed:>8} {total:>8} {status:>10}")
    print("-" * 56)
    overall = "PASS" if report.all_passed else "FAIL"
    print(f"{'TOTAL':<26} {total_passed:>8} {total_checks:>8} {overall:>10}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay a Night Watch night JSON against a service.")
    parser.add_argument("--file", type=Path, default=DEFAULT_NIGHT_0, help="Path to night JSON file.")
    parser.add_argument("--url", type=str, default=None, help="Deployed or local base URL (omit for in-process).")
    parser.add_argument("--stagger-ms", type=int, default=40, help="Stagger inside OOO waves (<=100ms).")
    args = parser.parse_args()

    report = asyncio.run(replay_night(args.file, base_url=args.url, stagger_ms=args.stagger_ms))
    print_report(report)
    return 0 if report.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
