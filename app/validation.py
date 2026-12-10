from __future__ import annotations

import json
import re
from datetime import date, datetime
from typing import Any

from app.models import (
    ALL_EVENT_TYPES,
    ApiError,
    VALID_AGE_BANDS,
    VALID_ENTRY_MODES,
    VALID_RAILS,
    VALID_SEGMENTS,
    VALID_VERDICTS,
)

# Timestamps are always YYYY-MM-DDTHH:MM:SS+06:00 (whole seconds, Dhaka time).
TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+06:00$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

ENVELOPE_REQUIRED: tuple[str, ...] = (
    "session_id",
    "seq",
    "type",
    "ts",
    "received_at",
)

# Per-type required fields besides the envelope.
REQUIRED_FIELDS_BY_TYPE: dict[str, tuple[str, ...]] = {
    "SESSION_START": ("config",),
    "SESSION_END": (),
    "RULES_UPDATE": ("rules",),
    "ANALYST_VERDICT": ("ref_seq", "verdict"),
    "BENEFICIARY_ADD": ("customer", "beneficiary"),
    "BILL_PAY": ("customer", "account_id", "amount", "biller_category"),
    "CARD_TXN": (
        "customer",
        "account_id",
        "amount",
        "card_id",
        "merchant",
        "entry_mode",
    ),
    "DEVICE_CHANGE": ("customer", "old_device_id", "new_device_id"),
    "LOGIN": ("customer", "device_id", "geo", "success"),
    "MFS_CASHOUT": ("customer", "account_id", "amount", "agent_id", "geo"),
    "PASSWORD_RESET": ("customer", "device_id", "method"),
    "REMITTANCE_IN": ("customer", "account_id", "amount", "source_country"),
    "SALARY_CREDIT": ("customer", "account_id", "amount", "source"),
    "SIM_SWAP": ("customer",),
    "TRANSFER": (
        "customer",
        "account_id",
        "amount",
        "rail",
        "device_id",
        "geo",
        "counterparty",
    ),
}

# Nested block required keys. Keys listed in nullable_keys must be present,
# while their value may be None.
CUSTOMER_REQUIRED: tuple[str, ...] = (
    "id",
    "segment",
    "age_band",
    "account_age_days",
    "last_active_days",
    "avg_monthly_out",
    "home_geo",
)
COUNTERPARTY_REQUIRED: tuple[str, ...] = ("account_id", "bank", "name")
COUNTERPARTY_KEY_ONLY: tuple[str, ...] = ("first_seen",)
MERCHANT_REQUIRED: tuple[str, ...] = ("id", "category", "country")
BENEFICIARY_REQUIRED: tuple[str, ...] = ("account_id", "bank", "name")
CONFIG_REQUIRED: tuple[str, ...] = (
    "night_start",
    "night_end",
    "hold_capacity_per_hour",
    "gap_timeout_ms",
    "accounts",
    "rules",
)
CONFIG_ACCOUNT_REQUIRED: tuple[str, ...] = ("account_id", "customer_id", "balance")


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_valid_ts(value: Any) -> bool:
    if not isinstance(value, str) or not TS_RE.match(value):
        return False
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def _is_valid_date(value: Any) -> bool:
    if not isinstance(value, str) or not DATE_RE.match(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _require_non_null_keys(obj: dict[str, Any], keys: tuple[str, ...]) -> None:
    for key in keys:
        if key not in obj or obj[key] is None:
            raise ApiError(400, "MISSING_FIELD")


def _check_missing_in_nested(event: dict[str, Any], event_type: str) -> None:
    """Check missing/null keys inside required nested dict blocks before type errors."""
    if "customer" in REQUIRED_FIELDS_BY_TYPE[event_type]:
        cust = event["customer"]
        if isinstance(cust, dict):
            _require_non_null_keys(cust, CUSTOMER_REQUIRED)

    if "counterparty" in REQUIRED_FIELDS_BY_TYPE[event_type]:
        cp = event["counterparty"]
        if isinstance(cp, dict):
            _require_non_null_keys(cp, COUNTERPARTY_REQUIRED)
            for key in COUNTERPARTY_KEY_ONLY:
                if key not in cp:
                    raise ApiError(400, "MISSING_FIELD")

    if "merchant" in REQUIRED_FIELDS_BY_TYPE[event_type]:
        merch = event["merchant"]
        if isinstance(merch, dict):
            _require_non_null_keys(merch, MERCHANT_REQUIRED)

    if "beneficiary" in REQUIRED_FIELDS_BY_TYPE[event_type]:
        ben = event["beneficiary"]
        if isinstance(ben, dict):
            _require_non_null_keys(ben, BENEFICIARY_REQUIRED)

    if event_type == "SESSION_START":
        cfg = event["config"]
        if isinstance(cfg, dict):
            _require_non_null_keys(cfg, CONFIG_REQUIRED)
            accounts = cfg["accounts"]
            if isinstance(accounts, list):
                for acct in accounts:
                    if isinstance(acct, dict):
                        _require_non_null_keys(acct, CONFIG_ACCOUNT_REQUIRED)


def _validate_customer(cust: Any) -> None:
    if not isinstance(cust, dict):
        raise ApiError(400, "INVALID_FIELD")
    if not isinstance(cust["id"], str) or not cust["id"]:
        raise ApiError(400, "INVALID_FIELD")
    if not isinstance(cust["segment"], str) or cust["segment"] not in VALID_SEGMENTS:
        raise ApiError(400, "INVALID_FIELD")
    if not isinstance(cust["age_band"], str) or cust["age_band"] not in VALID_AGE_BANDS:
        raise ApiError(400, "INVALID_FIELD")
    if not _is_strict_int(cust["account_age_days"]) or cust["account_age_days"] < 0:
        raise ApiError(400, "INVALID_FIELD")
    if not _is_strict_int(cust["last_active_days"]) or cust["last_active_days"] < 0:
        raise ApiError(400, "INVALID_FIELD")
    if not _is_strict_int(cust["avg_monthly_out"]) or cust["avg_monthly_out"] < 0:
        raise ApiError(400, "INVALID_FIELD")
    if not isinstance(cust["home_geo"], str):
        raise ApiError(400, "INVALID_FIELD")


def _validate_counterparty(cp: Any) -> None:
    if not isinstance(cp, dict):
        raise ApiError(400, "INVALID_FIELD")
    for key in ("account_id", "bank", "name"):
        if not isinstance(cp[key], str):
            raise ApiError(400, "INVALID_FIELD")
    first_seen = cp["first_seen"]
    if first_seen is not None and not _is_valid_date(first_seen):
        raise ApiError(400, "INVALID_FIELD")


def _validate_merchant(merch: Any) -> None:
    if not isinstance(merch, dict):
        raise ApiError(400, "INVALID_FIELD")
    for key in ("id", "category", "country"):
        if not isinstance(merch[key], str):
            raise ApiError(400, "INVALID_FIELD")


def _validate_beneficiary(ben: Any) -> None:
    if not isinstance(ben, dict):
        raise ApiError(400, "INVALID_FIELD")
    for key in ("account_id", "bank", "name"):
        if not isinstance(ben[key], str):
            raise ApiError(400, "INVALID_FIELD")


def _validate_config(cfg: Any) -> None:
    if not isinstance(cfg, dict):
        raise ApiError(400, "INVALID_FIELD")
    if not _is_valid_ts(cfg["night_start"]) or not _is_valid_ts(cfg["night_end"]):
        raise ApiError(400, "INVALID_FIELD")
    if not _is_strict_int(cfg["hold_capacity_per_hour"]) or cfg["hold_capacity_per_hour"] < 0:
        raise ApiError(400, "INVALID_FIELD")
    if not _is_strict_int(cfg["gap_timeout_ms"]) or cfg["gap_timeout_ms"] < 0:
        raise ApiError(400, "INVALID_FIELD")
    if not isinstance(cfg["accounts"], list):
        raise ApiError(400, "INVALID_FIELD")
    for acct in cfg["accounts"]:
        if not isinstance(acct, dict):
            raise ApiError(400, "INVALID_FIELD")
        if not isinstance(acct["account_id"], str) or not acct["account_id"]:
            raise ApiError(400, "INVALID_FIELD")
        if not isinstance(acct["customer_id"], str) or not acct["customer_id"]:
            raise ApiError(400, "INVALID_FIELD")
        if not _is_strict_int(acct["balance"]) or acct["balance"] < 0:
            raise ApiError(400, "INVALID_FIELD")
    if not isinstance(cfg["rules"], dict):
        raise ApiError(400, "INVALID_FIELD")


def _reject_json_constant(_value: str) -> None:
    raise ValueError("Non-standard JSON constant")


def parse_raw_json_object(raw_body: bytes) -> dict[str, Any]:
    """Parse raw request bytes strictly as a JSON object."""
    if not raw_body:
        raise ApiError(400, "MALFORMED_JSON")
    try:
        parsed = json.loads(
            raw_body.decode("utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, ValueError):
        raise ApiError(400, "MALFORMED_JSON")
    if not isinstance(parsed, dict):
        raise ApiError(400, "MALFORMED_JSON")
    return parsed


def validate_event(event: dict[str, Any]) -> None:
    """Validate an event dict strictly in spec order.

    Order: UNKNOWN_TYPE -> MISSING_FIELD -> INVALID_FIELD.
    (MALFORMED_JSON is enforced prior to calling validate_event.)
    """
    # 1. Check type first so unknown event types return UNKNOWN_TYPE.
    if "type" not in event or event["type"] is None:
        raise ApiError(400, "MISSING_FIELD")
    event_type = event["type"]
    if not isinstance(event_type, str) or event_type not in ALL_EVENT_TYPES:
        raise ApiError(400, "UNKNOWN_TYPE")

    # 2. Check all required envelope + type-specific + nested keys for MISSING_FIELD.
    _require_non_null_keys(event, ENVELOPE_REQUIRED)
    type_required = REQUIRED_FIELDS_BY_TYPE[event_type]
    _require_non_null_keys(event, type_required)
    _check_missing_in_nested(event, event_type)

    # 3. Validate envelope field types and formats.
    if not isinstance(event["session_id"], str) or not event["session_id"]:
        raise ApiError(400, "INVALID_FIELD")
    if not _is_strict_int(event["seq"]) or event["seq"] <= 0:
        raise ApiError(400, "INVALID_FIELD")
    if not _is_valid_ts(event["ts"]) or not _is_valid_ts(event["received_at"]):
        raise ApiError(400, "INVALID_FIELD")

    # 4. Validate type-specific fields and nested blocks.
    if "customer" in type_required:
        _validate_customer(event["customer"])
    if "account_id" in type_required:
        if not isinstance(event["account_id"], str) or not event["account_id"]:
            raise ApiError(400, "INVALID_FIELD")
    if "amount" in type_required:
        if not _is_strict_int(event["amount"]) or event["amount"] <= 0:
            raise ApiError(400, "INVALID_FIELD")

    if event_type == "SESSION_START":
        _validate_config(event["config"])
    elif event_type == "RULES_UPDATE":
        if not isinstance(event["rules"], dict):
            raise ApiError(400, "INVALID_FIELD")
    elif event_type == "ANALYST_VERDICT":
        if not _is_strict_int(event["ref_seq"]) or event["ref_seq"] <= 0:
            raise ApiError(400, "INVALID_FIELD")
        if not isinstance(event["verdict"], str) or event["verdict"] not in VALID_VERDICTS:
            raise ApiError(400, "INVALID_FIELD")
    elif event_type == "BENEFICIARY_ADD":
        _validate_beneficiary(event["beneficiary"])
    elif event_type == "BILL_PAY":
        if not isinstance(event["biller_category"], str):
            raise ApiError(400, "INVALID_FIELD")
    elif event_type == "CARD_TXN":
        if not isinstance(event["card_id"], str):
            raise ApiError(400, "INVALID_FIELD")
        _validate_merchant(event["merchant"])
        if (
            not isinstance(event["entry_mode"], str)
            or event["entry_mode"] not in VALID_ENTRY_MODES
        ):
            raise ApiError(400, "INVALID_FIELD")
    elif event_type == "DEVICE_CHANGE":
        if not isinstance(event["old_device_id"], str) or not isinstance(
            event["new_device_id"], str
        ):
            raise ApiError(400, "INVALID_FIELD")
    elif event_type == "LOGIN":
        if not isinstance(event["device_id"], str) or not isinstance(event["geo"], str):
            raise ApiError(400, "INVALID_FIELD")
        if not isinstance(event["success"], bool):
            raise ApiError(400, "INVALID_FIELD")
    elif event_type == "MFS_CASHOUT":
        if not isinstance(event["agent_id"], str) or not isinstance(event["geo"], str):
            raise ApiError(400, "INVALID_FIELD")
        if "memo" in event and event["memo"] is not None and not isinstance(event["memo"], str):
            raise ApiError(400, "INVALID_FIELD")
    elif event_type == "PASSWORD_RESET":
        if not isinstance(event["device_id"], str) or not isinstance(event["method"], str):
            raise ApiError(400, "INVALID_FIELD")
    elif event_type == "REMITTANCE_IN":
        if not isinstance(event["source_country"], str):
            raise ApiError(400, "INVALID_FIELD")
    elif event_type == "SALARY_CREDIT":
        if not isinstance(event["source"], str):
            raise ApiError(400, "INVALID_FIELD")
    elif event_type == "TRANSFER":
        if not isinstance(event["rail"], str) or event["rail"] not in VALID_RAILS:
            raise ApiError(400, "INVALID_FIELD")
        if not isinstance(event["device_id"], str) or not isinstance(event["geo"], str):
            raise ApiError(400, "INVALID_FIELD")
        _validate_counterparty(event["counterparty"])
        if "memo" in event and event["memo"] is not None and not isinstance(event["memo"], str):
            raise ApiError(400, "INVALID_FIELD")
