from __future__ import annotations

import argparse
import asyncio
import copy
import json
import random
import sys
import unicodedata
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import create_app
from app.rules.compiler import clear_compiler_cache
from app.session import SessionStore

DHAKA = timezone(timedelta(hours=6))

# ---------------------------------------------------------------------------
# Independent, simple, brute-force reference oracle (no shared app/ logic!)
# ---------------------------------------------------------------------------

_REF_MONEY_IN = {"SALARY_CREDIT", "REMITTANCE_IN"}
_REF_MONEY_OUT = {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
_REF_OUTGOING = _REF_MONEY_OUT

_REF_BUILTIN = {
    "account.balance",
    "txn.hour",
    "txn.geo_is_home",
    "txn.amount_pct_of_monthly_avg",
    "counterparty.is_new",
    "counterparty.first_seen_days",
    "counterparty.confirmed_fraud",
    "counterparty.mins_since_beneficiary_add",
}

_REF_FEATURES = {
    "f.agents_90m",
    "f.bills_20m",
    "f.card_30m",
    "f.card_cnt_5m",
    "f.card_count_10m",
    "f.card_max_120m",
    "f.card_max_30m",
    "f.card_txn_15m",
    "f.cash_count_60m",
    "f.cash_max_45m",
    "f.cashouts_10m",
    "f.cp_senders_30m",
    "f.cust_amt_60m",
    "f.dev_big_60m",
    "f.dev_fail_30m",
    "f.dev_people_60m",
    "f.devices_60m",
    "f.failed_25m",
    "f.failed_logins_20m",
    "f.failed_logins_30m",
    "f.failed_logins_45m",
    "f.failed_logins_60m",
    "f.last_memo",
    "f.last_out_memo",
    "f.last_reset_method",
    "f.mins_since_device_change",
    "f.mins_since_fail",
    "f.mins_since_login",
    "f.mins_since_out",
    "f.mins_since_reset",
    "f.mins_since_sim_swap",
    "f.new_device",
    "f.out_cnt_60m",
    "f.out_count_10m",
    "f.out_count_15m",
    "f.out_count_20m",
    "f.out_count_25m",
    "f.out_count_30m",
    "f.out_new_sum_90m",
    "f.out_sum_30m_inc",
    "f.out_sum_15m",
    "f.out_sum_30m",
    "f.out_sum_60m",
    "f.out_sum_90m",
    "f.payers_60m",
    "f.senders_15m",
    "f.senders_to_cp_60m",
    "f.small_card_10m",
    "f.tr_max_60m",
}


def _ref_ts(ts: str) -> int:
    return int(datetime.fromisoformat(ts).timestamp())


def _ref_type(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, str):
        return "str"
    return "other"


def _ref_eq(a: Any, b: Any) -> bool:
    return _ref_type(a) == _ref_type(b) and a == b


def _ref_event_path(ev: dict[str, Any], path: str) -> Any:
    cur: Any = ev
    for part in path.split(".")[1:]:
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
        if cur is None:
            return None
    return None if isinstance(cur, (dict, list)) else cur


class ReferenceOracle:
    """Obviously-correct, linear-scan reference bank for differential testing."""

    def __init__(self, compiled_map: dict[str, dict[str, Any]]) -> None:
        self.compiled_map = compiled_map
        self.balances: dict[str, int] = {}
        self.frozen: set[str] = set()
        self.holds: dict[int, dict[str, Any]] = {}
        self.hold_cap: int = 0
        self.hold_counts: dict[str, int] = {}
        self.fraud_payees: set[str] = set()
        self.history: list[dict[str, Any]] = []
        self.by_seq: dict[int, dict[str, Any]] = {}
        self.ruleset: dict[str, Any] = {"default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []}

    def _compute_feature(self, ev: dict[str, Any], name: str) -> Any:
        if name not in _REF_FEATURES:
            return None
        t = _ref_ts(ev["ts"])
        acc = ev.get("account_id")
        cid = (ev.get("customer") or {}).get("id")
        card = ev.get("card_id")
        dev = ev.get("device_id")
        cp = (ev.get("counterparty") or {}).get("account_id")

        def in_win(past: dict[str, Any], mins: int) -> bool:
            pt = _ref_ts(past["ts"])
            return (t - mins * 60) <= pt <= t

        def distinct_count(items: list[Any]) -> int:
            return len({(_ref_type(v), v) for v in items if v is not None})

        # Windowed & unbounded brute-force linear scans over self.history
        if name == "f.agents_90m":
            if acc is None:
                return None
            pool = [p for p in self.history if p["type"] == "MFS_CASHOUT" and p.get("account_id") == acc and in_win(p, 90)]
            if ev["type"] == "MFS_CASHOUT":
                pool.append(ev)
            return distinct_count([p.get("agent_id") for p in pool])
        if name == "f.bills_20m":
            if acc is None:
                return None
            return sum(1 for p in self.history if p["type"] == "BILL_PAY" and p.get("account_id") == acc and in_win(p, 20))
        if name in ("f.card_cnt_5m", "f.card_count_10m", "f.card_txn_15m", "f.card_30m"):
            if card is None:
                return None
            w = {"f.card_cnt_5m": 5, "f.card_count_10m": 10, "f.card_txn_15m": 15, "f.card_30m": 30}[name]
            return sum(1 for p in self.history if p["type"] == "CARD_TXN" and p.get("card_id") == card and in_win(p, w))
        if name == "f.card_max_120m":
            if card is None:
                return None
            vals = [p["amount"] for p in self.history if p["type"] == "CARD_TXN" and p.get("card_id") == card and in_win(p, 120)]
            if ev["type"] == "CARD_TXN":
                vals.append(ev["amount"])
            return max(vals) if vals else None
        if name == "f.card_max_30m":
            if card is None:
                return None
            vals = [p["amount"] for p in self.history if p["type"] == "CARD_TXN" and p.get("card_id") == card and in_win(p, 30)]
            return max(vals) if vals else None
        if name == "f.cash_count_60m":
            if cid is None:
                return None
            return sum(1 for p in self.history if p["type"] == "MFS_CASHOUT" and (p.get("customer") or {}).get("id") == cid and in_win(p, 60))
        if name == "f.cash_max_45m":
            if acc is None:
                return None
            vals = [p["amount"] for p in self.history if p["type"] == "MFS_CASHOUT" and p.get("account_id") == acc and in_win(p, 45)]
            return max(vals) if vals else None
        if name == "f.cashouts_10m":
            if acc is None:
                return None
            return sum(1 for p in self.history if p["type"] == "MFS_CASHOUT" and p.get("account_id") == acc and in_win(p, 10))
        if name in ("f.cp_senders_30m", "f.senders_15m", "f.senders_to_cp_60m", "f.payers_60m"):
            if cp is None:
                return None
            w = {"f.cp_senders_30m": 30, "f.senders_15m": 15, "f.senders_to_cp_60m": 60, "f.payers_60m": 60}[name]
            inc = name != "f.payers_60m"
            pool = [p for p in self.history if p["type"] == "TRANSFER" and (p.get("counterparty") or {}).get("account_id") == cp and in_win(p, w)]
            if inc and ev["type"] == "TRANSFER":
                pool.append(ev)
            return distinct_count([p.get("account_id") for p in pool])
        if name == "f.cust_amt_60m":
            if cid is None:
                return None
            return sum(p["amount"] for p in self.history if p["type"] in ("TRANSFER", "LOGIN") and (p.get("customer") or {}).get("id") == cid and in_win(p, 60) and "amount" in p and p["amount"] is not None)
        if name == "f.dev_big_60m":
            if dev is None:
                return None
            return sum(1 for p in self.history if p["type"] in ("TRANSFER", "MFS_CASHOUT") and p.get("device_id") == dev and p["amount"] >= 10000 and in_win(p, 60))
        if name == "f.dev_fail_30m":
            if dev is None:
                return None
            return sum(1 for p in self.history if p["type"] == "LOGIN" and p.get("device_id") == dev and p.get("success") is False and in_win(p, 30))
        if name == "f.dev_people_60m":
            if dev is None:
                return None
            pool = [p for p in self.history if p["type"] in ("LOGIN", "TRANSFER") and p.get("device_id") == dev and in_win(p, 60)]
            return distinct_count([(p.get("customer") or {}).get("id") for p in pool])
        if name == "f.devices_60m":
            if cid is None:
                return None
            pool = [p for p in self.history if p["type"] == "LOGIN" and (p.get("customer") or {}).get("id") == cid and in_win(p, 60)]
            return distinct_count([p.get("device_id") for p in pool])
        if name in ("f.failed_25m", "f.failed_logins_20m", "f.failed_logins_30m", "f.failed_logins_45m", "f.failed_logins_60m"):
            if cid is None:
                return None
            w = {"f.failed_25m": 25, "f.failed_logins_20m": 20, "f.failed_logins_30m": 30, "f.failed_logins_45m": 45, "f.failed_logins_60m": 60}[name]
            return sum(1 for p in self.history if p["type"] == "LOGIN" and (p.get("customer") or {}).get("id") == cid and p.get("success") is False and in_win(p, w))
        if name == "f.last_memo":
            if acc is None:
                return None
            pool = [p for p in self.history if p["type"] == "TRANSFER" and p.get("account_id") == acc]
            return pool[-1].get("memo") if pool else None
        if name == "f.last_out_memo":
            if acc is None:
                return None
            pool = [p for p in self.history if p["type"] in ("TRANSFER", "MFS_CASHOUT") and p.get("account_id") == acc]
            return pool[-1].get("memo") if pool else None
        if name == "f.last_reset_method":
            if cid is None:
                return None
            pool = [p for p in self.history if p["type"] == "PASSWORD_RESET" and (p.get("customer") or {}).get("id") == cid]
            return pool[-1].get("method") if pool else None
        if name == "f.new_device":
            if cid is None:
                return None
            pool = [p for p in self.history if p["type"] == "DEVICE_CHANGE" and (p.get("customer") or {}).get("id") == cid]
            return pool[-1].get("new_device_id") if pool else None
        if name == "f.mins_since_device_change":
            if cid is None:
                return None
            pool = [p for p in self.history if p["type"] == "DEVICE_CHANGE" and (p.get("customer") or {}).get("id") == cid]
            return (t - _ref_ts(pool[-1]["ts"])) // 60 if pool else None
        if name == "f.mins_since_fail":
            if cid is None:
                return None
            pool = [p for p in self.history if p["type"] == "LOGIN" and (p.get("customer") or {}).get("id") == cid and p.get("success") is False]
            return (t - _ref_ts(pool[-1]["ts"])) // 60 if pool else None
        if name == "f.mins_since_login":
            if cid is None:
                return None
            pool = [p for p in self.history if p["type"] == "LOGIN" and (p.get("customer") or {}).get("id") == cid and p.get("success") is True]
            return (t - _ref_ts(pool[-1]["ts"])) // 60 if pool else None
        if name == "f.mins_since_out":
            if acc is None:
                return None
            pool = [p for p in self.history if p["type"] in _REF_OUTGOING and p.get("account_id") == acc]
            return (t - _ref_ts(pool[-1]["ts"])) // 60 if pool else None
        if name == "f.mins_since_reset":
            if cid is None:
                return None
            pool = [p for p in self.history if p["type"] == "PASSWORD_RESET" and (p.get("customer") or {}).get("id") == cid]
            return (t - _ref_ts(pool[-1]["ts"])) // 60 if pool else None
        if name == "f.mins_since_sim_swap":
            if cid is None:
                return None
            pool = [p for p in self.history if p["type"] == "SIM_SWAP" and (p.get("customer") or {}).get("id") == cid]
            return (t - _ref_ts(pool[-1]["ts"])) // 60 if pool else None
        if name in ("f.out_cnt_60m", "f.out_count_10m", "f.out_count_15m", "f.out_count_20m", "f.out_count_25m", "f.out_count_30m"):
            if acc is None:
                return None
            w = {"f.out_cnt_60m": 60, "f.out_count_10m": 10, "f.out_count_15m": 15, "f.out_count_20m": 20, "f.out_count_25m": 25, "f.out_count_30m": 30}[name]
            return sum(1 for p in self.history if p["type"] in _REF_OUTGOING and p.get("account_id") == acc and in_win(p, w))
        if name == "f.out_new_sum_90m":
            if acc is None:
                return None
            return sum(p["amount"] for p in self.history if p["type"] == "TRANSFER" and p.get("account_id") == acc and (p.get("counterparty") or {}).get("first_seen") is None and in_win(p, 90))
        if name in ("f.out_sum_15m", "f.out_sum_30m", "f.out_sum_60m", "f.out_sum_90m", "f.out_sum_30m_inc"):
            if acc is None:
                return None
            w = {"f.out_sum_15m": 15, "f.out_sum_30m": 30, "f.out_sum_60m": 60, "f.out_sum_90m": 90, "f.out_sum_30m_inc": 30}[name]
            total = sum(p["amount"] for p in self.history if p["type"] in _REF_OUTGOING and p.get("account_id") == acc and in_win(p, w))
            if name == "f.out_sum_30m_inc" and ev["type"] in _REF_OUTGOING:
                total += ev["amount"]
            return total
        if name == "f.small_card_10m":
            if card is None:
                return None
            return sum(1 for p in self.history if p["type"] == "CARD_TXN" and p.get("card_id") == card and p["amount"] <= 100 and in_win(p, 10))
        if name == "f.tr_max_60m":
            if acc is None:
                return None
            vals = [p["amount"] for p in self.history if p["type"] == "TRANSFER" and p.get("account_id") == acc and in_win(p, 60)]
            return max(vals) if vals else None
        return None

    def _compute_builtin(self, ev: dict[str, Any], name: str) -> Any:
        et = ev["type"]
        if name == "account.balance":
            return self.balances[ev["account_id"]] if et in _REF_MONEY_OUT else None
        if name == "txn.hour":
            return int(ev["ts"][11:13]) if et in _REF_MONEY_OUT else None
        if name == "txn.geo_is_home":
            return (ev["geo"] == ev["customer"]["home_geo"]) if (et in _REF_MONEY_OUT and "geo" in ev) else None
        if name == "txn.amount_pct_of_monthly_avg":
            if et not in _REF_MONEY_OUT:
                return None
            return (ev["amount"] * 100) // max(1, ev["customer"]["avg_monthly_out"])
        if et != "TRANSFER":
            return None
        cp = ev["counterparty"]
        if name == "counterparty.is_new":
            return cp["first_seen"] is None
        if name == "counterparty.first_seen_days":
            if cp["first_seen"] is None:
                return None
            return (date.fromisoformat(ev["ts"][:10]) - date.fromisoformat(cp["first_seen"])).days
        if name == "counterparty.confirmed_fraud":
            return cp["account_id"] in self.fraud_payees
        if name == "counterparty.mins_since_beneficiary_add":
            cid = ev["customer"]["id"]
            cp_id = cp["account_id"]
            pool = [
                p for p in self.history
                if p["type"] == "BENEFICIARY_ADD"
                and p["customer"]["id"] == cid
                and p["beneficiary"]["account_id"] == cp_id
            ]
            if not pool:
                return None
            return (_ref_ts(ev["ts"]) - _ref_ts(pool[-1]["ts"])) // 60
        return None

    def _get_fact(self, ev: dict[str, Any], name: str) -> Any:
        if name.startswith("event."):
            return _ref_event_path(ev, name)
        if name in _REF_BUILTIN:
            return self._compute_builtin(ev, name)
        if name in _REF_FEATURES:
            return self._compute_feature(ev, name)
        return None

    def _eval_cond(self, ev: dict[str, Any], cond: dict[str, Any]) -> bool:
        if "all" in cond:
            return all(self._eval_cond(ev, c) for c in cond["all"])
        if "any" in cond:
            return any(self._eval_cond(ev, c) for c in cond["any"])
        if "not" in cond:
            return not self._eval_cond(ev, cond["not"])
        val = self._get_fact(ev, cond["fact"])
        op = cond["op"]
        target = cond.get("value")
        if op == "is_missing":
            return val is None
        if val is None:
            return False
        if op == "eq":
            return _ref_eq(val, target)
        if op == "neq":
            return _ref_type(val) == _ref_type(target) and val != target
        if op in ("gt", "gte", "lt", "lte"):
            if _ref_type(val) != "int" or _ref_type(target) != "int":
                return False
            return {"gt": val > target, "gte": val >= target, "lt": val < target, "lte": val <= target}[op]
        if op in ("in", "not_in"):
            if not isinstance(target, list) or _ref_type(val) not in ("str", "int", "bool"):
                return False
            hit = any(_ref_eq(val, x) for x in target)
            return hit if op == "in" else not hit
        if op == "contains_any":
            if _ref_type(val) != "str" or not isinstance(target, list) or not target:
                return False
            nf = unicodedata.normalize("NFC", val).lower()
            return any(_ref_type(x) == "str" and unicodedata.normalize("NFC", x).lower() in nf for x in target)
        return False

    def _collect_facts(self, cond: dict[str, Any], out: list[str]) -> None:
        if "all" in cond:
            for c in cond["all"]:
                self._collect_facts(c, out)
        elif "any" in cond:
            for c in cond["any"]:
                self._collect_facts(c, out)
        elif "not" in cond:
            self._collect_facts(cond["not"], out)
        else:
            f = cond["fact"]
            if (f in _REF_BUILTIN or f in _REF_FEATURES) and f not in out:
                out.append(f)

    def apply(self, ev: dict[str, Any]) -> dict[str, Any]:
        et = ev["type"]
        seq = ev["seq"]
        if et == "SESSION_START":
            cfg = ev["config"]
            self.balances = {a["account_id"]: int(a["balance"]) for a in cfg["accounts"]}
            self.hold_cap = int(cfg["hold_capacity_per_hour"])
            self.ruleset = cfg["rules"]
            self.history.append(ev)
            self.by_seq[seq] = ev
            return {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}

        if et == "RULES_UPDATE":
            self.ruleset = ev["rules"]
            self.history.append(ev)
            self.by_seq[seq] = ev
            return {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}

        if et == "ANALYST_VERDICT":
            ref_seq = ev["ref_seq"]
            verdict = ev["verdict"]
            ref_ev = self.by_seq.get(ref_seq)
            if verdict == "FRAUD" and ref_ev is not None and ref_ev["type"] == "TRANSFER":
                self.fraud_payees.add(ref_ev["counterparty"]["account_id"])
            h = self.holds.get(ref_seq)
            if h is not None and h["status"] == "OPEN":
                if verdict == "FRAUD":
                    h["status"] = "RELEASED"
                    self.balances[h["account_id"]] += h["amount"]
                else:
                    h["status"] = "CAPTURED"
                    if h["rail"] == "INTERNAL":
                        self.balances[h["cp"]] += h["amount"]
            self.history.append(ev)
            self.by_seq[seq] = ev
            return {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}

        if et in _REF_MONEY_IN:
            acc = ev["account_id"]
            self.balances[acc] += ev["amount"]
            self.history.append(ev)
            self.by_seq[seq] = ev
            return {
                "decision": "APPROVE",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
                "balance_after": self.balances[acc],
            }

        if et in _REF_MONEY_OUT:
            acc = ev["account_id"]
            amt = ev["amount"]
            if acc in self.frozen:
                resp = {
                    "decision": "DECLINE",
                    "reason_codes": ["ACCOUNT_FROZEN"],
                    "matched_rules": [],
                    "actions": [],
                    "balance_after": self.balances[acc],
                }
                self.history.append(ev)
                self.by_seq[seq] = ev
                return resp
            if self.balances[acc] < amt:
                resp = {
                    "decision": "DECLINE",
                    "reason_codes": ["INSUFFICIENT_FUNDS"],
                    "matched_rules": [],
                    "actions": [],
                    "balance_after": self.balances[acc],
                }
                self.history.append(ev)
                self.by_seq[seq] = ev
                return resp

            # Step 4: rules
            enabled = sorted(
                [r for r in self.ruleset["rules"] if r["enabled"]],
                key=lambda r: (r["priority"], r["id"]),
            )
            fact_names: list[str] = []
            for r in enabled:
                self._collect_facts(self.compiled_map[r["text"]]["when"], fact_names)
            facts = {fn: self._get_fact(ev, fn) for fn in fact_names}

            matched: list[tuple[str, dict[str, Any]]] = []
            for r in enabled:
                comp = self.compiled_map[r["text"]]
                if self._eval_cond(ev, comp["when"]):
                    matched.append((r["id"], comp))
                    if comp["stop"]:
                        break

            if not matched:
                dec = self.ruleset["default"]["decision"]
                reasons = [self.ruleset["default"]["reason"]]
                matched_ids: list[str] = []
                should_freeze = False
            else:
                sev = {"APPROVE": 1, "HOLD": 2, "DECLINE": 3}
                matched_ids = [rid for rid, _ in matched]
                dec = max((c["then"]["decision"] for _, c in matched), key=lambda d: sev[d])
                reasons = []
                for _, c in matched:
                    rc = c["then"]["reason"]
                    if rc != "NONE" and rc not in reasons:
                        reasons.append(rc)
                if not reasons:
                    reasons = ["NONE"]
                should_freeze = dec == "DECLINE" and any(
                    c["then"]["decision"] == "DECLINE" and c["then"].get("freeze", False)
                    for _, c in matched
                )

            # Step 5: hold capacity
            hour_k = ev["ts"][:13]
            if dec == "HOLD":
                if self.hold_counts.get(hour_k, 0) >= self.hold_cap:
                    dec = "APPROVE"
                    reasons = ["HOLD_CAPACITY_EXCEEDED"]
                else:
                    self.hold_counts[hour_k] = self.hold_counts.get(hour_k, 0) + 1

            # Step 6: freeze
            actions: list[dict[str, str]] = []
            if dec == "DECLINE" and should_freeze:
                actions = [{"type": "FREEZE", "account_id": acc}]
                self.frozen.add(acc)

            # Step 7: apply money effect
            if dec == "APPROVE":
                self.balances[acc] -= amt
                if et == "TRANSFER" and ev["rail"] == "INTERNAL":
                    self.balances[ev["counterparty"]["account_id"]] += amt
            elif dec == "HOLD":
                self.balances[acc] -= amt
                self.holds[seq] = {
                    "status": "OPEN",
                    "account_id": acc,
                    "amount": amt,
                    "rail": ev.get("rail"),
                    "cp": ev["counterparty"]["account_id"] if et == "TRANSFER" else None,
                }

            self.history.append(ev)
            self.by_seq[seq] = ev
            return {
                "decision": dec,
                "reason_codes": reasons,
                "matched_rules": matched_ids,
                "actions": actions,
                "balance_after": self.balances[acc],
                "facts": facts,
            }

        # Other non-money events
        self.history.append(ev)
        self.by_seq[seq] = ev
        return {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}


# ---------------------------------------------------------------------------
# Random Night Generator (all 14+ event types, nested rulesets, messy delivery)
# ---------------------------------------------------------------------------

def _rand_leaf(rng: random.Random) -> dict[str, Any]:
    choices = [
        {"fact": "event.amount", "op": rng.choice(["gte", "gt", "lte", "lt"]), "value": rng.choice([100, 1500, 5000, 12000])},
        {"fact": "event.rail", "op": rng.choice(["eq", "neq", "in", "not_in"]), "value": "NPSB" if rng.random() < 0.5 else ["RTGS", "INTERNAL"]},
        {"fact": "event.memo", "op": "contains_any", "value": rng.choice([["cash", "bonus"], ["জরুরি", "urgent"], []])},
        {"fact": "event.memo", "op": "is_missing", "value": None},
        {"fact": "account.balance", "op": "gte", "value": rng.choice([1000, 10000])},
        {"fact": "txn.hour", "op": "in", "value": [22, 23, 0, 1]},
        {"fact": "txn.geo_is_home", "op": "eq", "value": rng.choice([True, False])},
        {"fact": "txn.amount_pct_of_monthly_avg", "op": "gte", "value": rng.choice([25, 80])},
        {"fact": "counterparty.is_new", "op": "eq", "value": rng.choice([True, False, 1])},
        {"fact": "counterparty.first_seen_days", "op": "lte", "value": 30},
        {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
        {"fact": "counterparty.mins_since_beneficiary_add", "op": "lte", "value": 30},
        {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
        {"fact": "f.failed_logins_45m", "op": "gte", "value": 1},
        {"fact": "f.out_count_10m", "op": "gte", "value": 1},
        {"fact": "f.out_sum_30m_inc", "op": "gte", "value": 5000},
        {"fact": "f.agents_90m", "op": "gte", "value": 1},
        {"fact": "f.card_max_120m", "op": "gte", "value": 1000},
        {"fact": "f.small_card_10m", "op": "gte", "value": 1},
        {"fact": "f.cp_senders_30m", "op": "gte", "value": 2},
        {"fact": "f.senders_15m", "op": "gte", "value": 1},
        {"fact": "f.dev_big_60m", "op": "gte", "value": 1},
        {"fact": "f.last_memo", "op": "contains_any", "value": ["bonus"]},
        {"fact": "f.mins_since_login", "op": "lte", "value": 30},
        {"fact": "undefined.risk_score", "op": "gte", "value": 50},
    ]
    leaf = copy.deepcopy(rng.choice(choices))
    if leaf["op"] in ("eq", "neq") and isinstance(leaf["value"], list):
        leaf["value"] = leaf["value"][0]
    if leaf["op"] in ("in", "not_in") and not isinstance(leaf["value"], list):
        leaf["value"] = [leaf["value"]]
    return leaf


def _rand_cond(rng: random.Random, depth: int = 0) -> dict[str, Any]:
    if depth >= 2 or rng.random() < 0.45:
        return _rand_leaf(rng)
    kind = rng.choice(["all", "any", "not"])
    if kind == "not":
        return {"not": _rand_cond(rng, depth + 1)}
    size = rng.randint(1, 3)
    return {kind: [_rand_cond(rng, depth + 1) for _ in range(size)]}


def _rand_ruleset(
    rng: random.Random,
    version: str,
    compiled_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    rules = []
    num_rules = rng.randint(1, 4)
    for i in range(num_rules):
        dec = rng.choice(["APPROVE", "HOLD", "DECLINE"])
        reason = rng.choice(
            ["ACCOUNT_TAKEOVER", "MULE_ACTIVITY", "SOCIAL_ENGINEERING_SCAM", "CARD_TESTING", "DORMANT_REACTIVATION", "NONE"]
        )
        freeze = (dec == "DECLINE") and (rng.random() < 0.25)
        stop = rng.random() < 0.5
        compiled = {
            "when": _rand_cond(rng),
            "then": {"decision": dec, "reason": reason, "freeze": freeze},
            "stop": stop,
        }
        text_key = f"SYNTH-{version}-{i}-{rng.randint(1, 10**9)}"
        compiled_map[text_key] = compiled
        rules.append(
            {
                "id": f"R-{version}-{i}",
                "priority": rng.choice([10, 10, 20, 30]),
                "enabled": rng.random() < 0.85,
                "text": text_key,
            }
        )
    return {
        "version": version,
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": rules,
    }


def generate_night(
    seed: int,
    num_events: int = 18,
    gap_timeout_ms: int = 1500,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    rng = random.Random(seed)
    sid = f"S-GEN-{seed}"
    compiled_map: dict[str, dict[str, Any]] = {}

    customers = [
        {
            "id": f"C-{i}",
            "segment": rng.choice(["SALARIED", "STUDENT", "BUSINESS", "ELDERLY", "GENERAL"]),
            "age_band": rng.choice(["18-25", "26-35", "36-45", "46-59", "60+"]),
            "account_age_days": rng.randint(10, 2000),
            "last_active_days": rng.randint(0, 400),
            "avg_monthly_out": rng.choice([0, 5000, 20000, 50000]),
            "home_geo": rng.choice(["Dhaka", "Rajshahi", "Chattogram"]),
        }
        for i in (1, 2, 3)
    ]
    accounts = [
        {"account_id": f"A-{i}", "customer_id": f"C-{i}", "balance": rng.randint(5000, 30000)}
        for i in (1, 2, 3)
    ]

    t = datetime(2026, 12, 10, 22, 0, 0, tzinfo=DHAKA)
    fmt = lambda dt: dt.strftime("%Y-%m-%dT%H:%M:%S+06:00")

    events: list[dict[str, Any]] = [
        {
            "session_id": sid,
            "seq": 1,
            "type": "SESSION_START",
            "ts": fmt(t),
            "received_at": fmt(t),
            "config": {
                "night_start": fmt(t),
                "night_end": "2026-12-11T04:00:00+06:00",
                "hold_capacity_per_hour": rng.randint(1, 4),
                "gap_timeout_ms": gap_timeout_ms,
                "accounts": accounts,
                "rules": _rand_ruleset(rng, "R-1", compiled_map),
            },
        }
    ]

    # Ensure every event type gets exercised across the random suite
    pool_types = [
        "LOGIN",
        "SIM_SWAP",
        "DEVICE_CHANGE",
        "PASSWORD_RESET",
        "BENEFICIARY_ADD",
        "SALARY_CREDIT",
        "REMITTANCE_IN",
        "TRANSFER",
        "TRANSFER",
        "MFS_CASHOUT",
        "CARD_TXN",
        "BILL_PAY",
        "ANALYST_VERDICT",
        "RULES_UPDATE",
    ]
    money_seqs: list[int] = []
    rule_ver = 1

    for seq in range(2, num_events):
        t += timedelta(seconds=rng.randint(15, 600))
        ts = fmt(t)
        et = rng.choice(pool_types)
        idx = rng.choice([0, 1, 2])
        cust = customers[idx]
        acc_id = accounts[idx]["account_id"]

        ev: dict[str, Any] = {
            "session_id": sid,
            "seq": seq,
            "type": et,
            "ts": ts,
            "received_at": ts,
        }
        if et == "LOGIN":
            ev.update({"customer": cust, "device_id": rng.choice(["D-1", "D-2"]), "geo": rng.choice(["Dhaka", "Rajshahi"]), "success": rng.choice([True, False])})
        elif et == "SIM_SWAP":
            ev["customer"] = cust
        elif et == "DEVICE_CHANGE":
            ev.update({"customer": cust, "old_device_id": "D-1", "new_device_id": "D-2"})
        elif et == "PASSWORD_RESET":
            ev.update({"customer": cust, "device_id": "D-1", "method": rng.choice(["SMS_OTP", "CALL_CENTER"])})
        elif et == "BENEFICIARY_ADD":
            ev.update({"customer": cust, "beneficiary": {"account_id": rng.choice(["X-1", "X-2"]), "bank": "Bank X", "name": "Payee"}})
        elif et == "SALARY_CREDIT":
            ev.update({"customer": cust, "account_id": acc_id, "amount": rng.randint(500, 8000), "source": "Employer"})
            money_seqs.append(seq)
        elif et == "REMITTANCE_IN":
            ev.update({"customer": cust, "account_id": acc_id, "amount": rng.randint(500, 8000), "source_country": "MY"})
            money_seqs.append(seq)
        elif et == "TRANSFER":
            rail = rng.choice(["NPSB", "BEFTN", "RTGS", "INTERNAL"])
            if rail == "INTERNAL":
                other_accs = [a["account_id"] for a in accounts if a["account_id"] != acc_id]
                cp_id = rng.choice(other_accs)
            else:
                cp_id = rng.choice(["X-1", "X-2", "X-3"])
            ev.update(
                {
                    "customer": cust,
                    "account_id": acc_id,
                    "amount": rng.choice([100, 1500, 5000, 12000]),
                    "rail": rail,
                    "device_id": rng.choice(["D-1", "D-2"]),
                    "geo": rng.choice(["Dhaka", "Rajshahi"]),
                    "counterparty": {
                        "account_id": cp_id,
                        "bank": "Byte City Bank" if rail == "INTERNAL" else "Other Bank",
                        "name": "Payee",
                        "first_seen": rng.choice([None, "2026-11-25", "2025-05-01"]),
                    },
                    "memo": rng.choice([None, "invest bonus", "জরুরি cash", ""]),
                }
            )
            money_seqs.append(seq)
        elif et == "MFS_CASHOUT":
            ev.update(
                {
                    "customer": cust,
                    "account_id": acc_id,
                    "amount": rng.choice([500, 2000, 10000]),
                    "agent_id": rng.choice(["AG-1", "AG-2"]),
                    "geo": rng.choice(["Dhaka", "Rajshahi"]),
                    "memo": rng.choice([None, "cash"]),
                }
            )
            money_seqs.append(seq)
        elif et == "CARD_TXN":
            ev.update(
                {
                    "customer": cust,
                    "account_id": acc_id,
                    "amount": rng.choice([50, 100, 2500]),
                    "card_id": f"CARD-{idx + 1}",
                    "merchant": {"id": "M-1", "category": "GROCERY", "country": rng.choice(["BD", "SG"])},
                    "entry_mode": rng.choice(["ONLINE", "POS"]),
                }
            )
            money_seqs.append(seq)
        elif et == "BILL_PAY":
            ev.update({"customer": cust, "account_id": acc_id, "amount": rng.randint(100, 3000), "biller_category": "ELECTRICITY"})
            money_seqs.append(seq)
        elif et == "ANALYST_VERDICT":
            ref = rng.choice(money_seqs) if money_seqs else 1
            ev.update({"ref_seq": ref, "verdict": rng.choice(["FRAUD", "LEGIT"])})
        elif et == "RULES_UPDATE":
            rule_ver += 1
            ev["rules"] = _rand_ruleset(rng, f"R-{rule_ver}", compiled_map)

        events.append(ev)

    t += timedelta(seconds=60)
    events.append(
        {
            "session_id": sid,
            "seq": num_events,
            "type": "SESSION_END",
            "ts": fmt(t),
            "received_at": fmt(t),
        }
    )
    return events, compiled_map


def run_differential_suite(num_nights: int = 1000) -> dict[str, int]:
    """Run num_nights random nights comparing SessionStore vs ReferenceOracle."""
    events_checked = 0
    for seed in range(num_nights):
        clear_compiler_cache()
        events, compiled_map = generate_night(seed, num_events=18)
        translator = lambda text, _t, cm=compiled_map: json.dumps(cm[text])

        # Run 1 + Oracle
        store1 = SessionStore(llm_translator=translator, use_fast_path=False)
        oracle = ReferenceOracle(compiled_map)
        run1_outputs: list[dict[str, Any]] = []

        for ev in events:
            status, actual = store1.handle_event(copy.deepcopy(ev))
            assert status == 200
            expected = oracle.apply(copy.deepcopy(ev))

            for k in ("decision", "reason_codes", "matched_rules", "actions"):
                assert actual[k] == expected[k], f"seed={seed} seq={ev['seq']} {k}: {actual[k]} != {expected[k]}"
            if "balance_after" in expected:
                assert actual["balance_after"] == expected["balance_after"], (
                    f"seed={seed} seq={ev['seq']} balance_after: {actual['balance_after']} != {expected['balance_after']}"
                )
                assert actual["balance_after"] >= 0, f"Negative balance on seed={seed} seq={ev['seq']}"
            if "facts" in expected:
                assert actual["facts"] == expected["facts"], (
                    f"seed={seed} seq={ev['seq']} facts: {actual['facts']} != {expected['facts']}"
                )

            # Verify no account ever went negative
            sess = store1.get(ev["session_id"])
            assert sess is not None
            for aid, acct in sess.ledger.accounts.items():
                assert acct.balance == oracle.balances[aid] >= 0

            run1_outputs.append(actual)
            events_checked += 1

        # Determinism check on every 20th night: fresh second run must produce identical responses
        if seed % 20 == 0:
            clear_compiler_cache()
            store2 = SessionStore(llm_translator=translator, use_fast_path=False)
            run2_outputs = [store2.handle_event(copy.deepcopy(ev))[1] for ev in events]
            assert run2_outputs == run1_outputs, f"Non-deterministic output on seed={seed}"

    return {"nights": num_nights, "events": events_checked}


async def run_messy_delivery_differential(num_nights: int = 25) -> None:
    """Test out-of-order swaps, duplicates, drops, and late copies against ReferenceOracle."""
    for seed in range(num_nights):
        clear_compiler_cache()
        rng = random.Random(10_000 + seed)
        events, compiled_map = generate_night(10_000 + seed, num_events=12, gap_timeout_ms=30)
        translator = lambda text, _t, cm=compiled_map: json.dumps(cm[text])
        store = SessionStore(llm_translator=translator, use_fast_path=False)
        app = create_app(store=store)
        oracle = ReferenceOracle(compiled_map)

        # Pick 1 seq in [3..8] to drop, and 1 adjacent pair to swap out of order
        drop_seq = rng.randint(3, 7)
        swap_seq = drop_seq + 2  # swap (swap_seq, swap_seq+1)
        expected_by_seq: dict[int, dict[str, Any]] = {}
        for ev in events:
            if ev["seq"] == drop_seq:
                continue
            expected_by_seq[ev["seq"]] = oracle.apply(copy.deepcopy(ev))

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            first_responses: dict[int, dict[str, Any]] = {}
            i = 0
            while i < len(events):
                ev = events[i]
                s = ev["seq"]
                if s == drop_seq:
                    i += 1
                    continue
                if s == swap_seq and i + 1 < len(events):
                    ev_a, ev_b = events[i], events[i + 1]
                    rb, ra = await asyncio.gather(
                        client.post("/decide", json=copy.deepcopy(ev_b)),
                        client.post("/decide", json=copy.deepcopy(ev_a)),
                    )
                    assert ra.status_code == 200 and rb.status_code == 200
                    first_responses[ev_a["seq"]] = ra.json()
                    first_responses[ev_b["seq"]] = rb.json()
                    i += 2
                    continue

                r = await client.post("/decide", json=copy.deepcopy(ev))
                assert r.status_code == 200
                first_responses[s] = r.json()
                i += 1

            # Verify every processed event matches oracle
            for s, exp in expected_by_seq.items():
                act = first_responses[s]
                for k in ("decision", "reason_codes", "matched_rules", "actions"):
                    assert act[k] == exp[k], f"messy seed={seed} seq={s} {k}"
                if "balance_after" in exp:
                    assert act["balance_after"] == exp["balance_after"]
                if "facts" in exp:
                    assert act["facts"] == exp["facts"]

            # Late copy of dropped seq -> 409 STALE_SEQ
            dropped_ev = events[drop_seq - 1]
            r_stale = await client.post("/decide", json=copy.deepcopy(dropped_ev))
            assert r_stale.status_code == 409 and r_stale.json() == {"error": "STALE_SEQ"}

            # Duplicate of an earlier processed event -> EXACT first response
            dup_seq = 2
            r_dup = await client.post("/decide", json=copy.deepcopy(events[dup_seq - 1]))
            assert r_dup.status_code == 200
            assert r_dup.json() == first_responses[dup_seq]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run differential tests over random nights.")
    parser.add_argument("--nights", type=int, default=1000, help="Number of random nights to verify.")
    parser.add_argument("--messy", type=int, default=25, help="Number of messy async nights to verify.")
    args = parser.parse_args()

    stats = run_differential_suite(args.nights)
    asyncio.run(run_messy_delivery_differential(args.messy))
    print(
        f"PASS: {stats['nights']} random nights ({stats['events']} events) "
        f"+ {args.messy} messy async nights matched independent ReferenceOracle with 0 discrepancies."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
