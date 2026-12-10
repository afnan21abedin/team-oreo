from __future__ import annotations

from datetime import date, datetime
from typing import Any, TYPE_CHECKING

from app.models import MONEY_OUT_TYPES

if TYPE_CHECKING:
    from app.session import Session


def resolve_event_field(event: dict[str, Any], fact_name: str) -> Any:
    """Resolve an `event.<path>` reference against the current event.

    Returns None when the path is absent or null. Empty string "" is preserved.
    """
    if not fact_name.startswith("event."):
        return None
    parts = fact_name.split(".")[1:]
    if not parts:
        return None

    cur: Any = event
    for part in parts:
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
        if cur is None:
            return None

    if isinstance(cur, (dict, list)):
        return None
    return cur


def _whole_minutes_between(earlier_ts: str, current_ts: str) -> int:
    dt_earlier = datetime.fromisoformat(earlier_ts)
    dt_current = datetime.fromisoformat(current_ts)
    delta = dt_current - dt_earlier
    total_seconds = delta.days * 86400 + delta.seconds
    return total_seconds // 60


def compute_builtin_fact(
    session: "Session",
    event: dict[str, Any],
    fact_name: str,
) -> Any:
    """Compute one of the 8 built-in facts defined in Rule Language §1.5 & §2."""
    event_type = event.get("type")
    is_money_out = event_type in MONEY_OUT_TYPES

    if fact_name == "account.balance":
        if not is_money_out:
            return None
        account_id = event.get("account_id")
        if not isinstance(account_id, str) or not session.ledger.has_account(account_id):
            return None
        return session.ledger.available_balance(account_id)

    if fact_name == "txn.hour":
        if not is_money_out:
            return None
        ts = event.get("ts")
        if not isinstance(ts, str) or len(ts) < 13:
            return None
        return int(ts[11:13])

    if fact_name == "txn.geo_is_home":
        if not is_money_out:
            return None
        geo = event.get("geo")
        customer = event.get("customer")
        if geo is None or not isinstance(customer, dict):
            return None
        home_geo = customer.get("home_geo")
        if home_geo is None:
            return None
        return geo == home_geo

    if fact_name == "txn.amount_pct_of_monthly_avg":
        if not is_money_out:
            return None
        amount = event.get("amount")
        customer = event.get("customer")
        if not isinstance(amount, int) or isinstance(amount, bool) or not isinstance(customer, dict):
            return None
        avg_out = customer.get("avg_monthly_out")
        if not isinstance(avg_out, int) or isinstance(avg_out, bool):
            return None
        denom = avg_out if avg_out > 1 else 1
        return (amount * 100) // denom

    if event_type != "TRANSFER":
        return None

    cp = event.get("counterparty")
    if not isinstance(cp, dict):
        return None

    if fact_name == "counterparty.is_new":
        return cp.get("first_seen") is None

    if fact_name == "counterparty.first_seen_days":
        first_seen = cp.get("first_seen")
        ts = event.get("ts")
        if first_seen is None or not isinstance(first_seen, str) or not isinstance(ts, str):
            return None
        event_date = date.fromisoformat(ts[:10])
        first_date = date.fromisoformat(first_seen)
        return (event_date - first_date).days

    if fact_name == "counterparty.confirmed_fraud":
        cp_account_id = cp.get("account_id")
        if not isinstance(cp_account_id, str):
            return None
        return cp_account_id in session.ledger.confirmed_fraud_payees

    if fact_name == "counterparty.mins_since_beneficiary_add":
        customer = event.get("customer")
        cp_account_id = cp.get("account_id")
        ts = event.get("ts")
        if (
            not isinstance(customer, dict)
            or not isinstance(customer.get("id"), str)
            or not isinstance(cp_account_id, str)
            or not isinstance(ts, str)
        ):
            return None
        cust_id = customer["id"]
        # Walk earlier history backwards to find the latest matching BENEFICIARY_ADD.
        for past in reversed(session.event_log):
            if past.get("type") != "BENEFICIARY_ADD":
                continue
            past_cust = past.get("customer")
            past_ben = past.get("beneficiary")
            if (
                isinstance(past_cust, dict)
                and past_cust.get("id") == cust_id
                and isinstance(past_ben, dict)
                and past_ben.get("account_id") == cp_account_id
            ):
                return _whole_minutes_between(past["ts"], ts)
        return None

    return None
