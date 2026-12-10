from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, TYPE_CHECKING

from app.models import MONEY_IN_TYPES

if TYPE_CHECKING:
    from app.session import Session


@dataclass
class RuleEvalResult:
    decision: str  # APPROVE | HOLD | DECLINE
    reason_codes: list[str]
    matched_rules: list[str] = field(default_factory=list)
    should_freeze: bool = False
    facts: dict[str, Any] = field(default_factory=dict)


RuleEvaluator = Callable[["Session", dict[str, Any]], RuleEvalResult]


def default_rule_stub(session: "Session", _event: dict[str, Any]) -> RuleEvalResult:
    """Phase 2 stub: returns the ruleset's default decision (APPROVE/NONE)."""
    default_cfg = (session.ruleset or {}).get("default") or {}
    decision = default_cfg.get("decision", "APPROVE")
    reason = default_cfg.get("reason", "NONE")
    return RuleEvalResult(
        decision=decision,
        reason_codes=[reason],
        matched_rules=[],
        should_freeze=False,
        facts={},
    )


def _format_fact_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def build_explanation(
    decision: str,
    reason_codes: list[str],
    matched_rules: list[str],
    facts: dict[str, Any] | None = None,
    detail: str | None = None,
) -> str:
    if detail:
        return detail
    reasons = ", ".join(reason_codes)
    if matched_rules:
        rules_str = ", ".join(matched_rules)
        base = f"{decision} by {rules_str} ({reasons})"
    else:
        base = f"{decision} ({reasons})"
    if facts:
        facts_str = ", ".join(f"{k}={_format_fact_value(v)}" for k, v in facts.items())
        return f"{base}; facts: {facts_str}."
    return f"{base}."


def run_money_pipeline(
    session: "Session",
    event: dict[str, Any],
    rule_evaluator: RuleEvaluator = default_rule_stub,
) -> dict[str, Any]:
    """Execute the exact 7-step Night Watch decision pipeline for a valid money event."""
    ledger = session.ledger
    event_type: str = event["type"]
    account_id: str = event["account_id"]
    amount: int = event["amount"]
    ts: str = event["ts"]

    # Step 1: Money coming in (SALARY_CREDIT, REMITTANCE_IN).
    # Always credited, even into a frozen account. No rules.
    if event_type in MONEY_IN_TYPES:
        balance_after = ledger.credit(account_id, amount)
        return {
            "decision": "APPROVE",
            "reason_codes": ["NONE"],
            "matched_rules": [],
            "actions": [],
            "balance_after": balance_after,
            "explanation": build_explanation(
                "APPROVE",
                ["NONE"],
                [],
                detail=f"APPROVE incoming {event_type} of {amount} Taka to {account_id}.",
            ),
        }

    # Step 2: Frozen account check.
    if ledger.is_frozen(account_id):
        balance_after = ledger.available_balance(account_id)
        return {
            "decision": "DECLINE",
            "reason_codes": ["ACCOUNT_FROZEN"],
            "matched_rules": [],
            "actions": [],
            "balance_after": balance_after,
            "explanation": build_explanation(
                "DECLINE",
                ["ACCOUNT_FROZEN"],
                [],
                detail=f"DECLINE {event_type} of {amount} Taka: account {account_id} is frozen.",
            ),
        }

    # Step 3: Available funds check.
    if ledger.available_balance(account_id) < amount:
        balance_after = ledger.available_balance(account_id)
        return {
            "decision": "DECLINE",
            "reason_codes": ["INSUFFICIENT_FUNDS"],
            "matched_rules": [],
            "actions": [],
            "balance_after": balance_after,
            "explanation": build_explanation(
                "DECLINE",
                ["INSUFFICIENT_FUNDS"],
                [],
                detail=(
                    f"DECLINE {event_type} of {amount} Taka: "
                    f"available balance {balance_after} is insufficient."
                ),
            ),
        }

    # Step 4: Rule engine evaluation.
    eval_result = rule_evaluator(session, event)
    decision = eval_result.decision
    reason_codes = list(eval_result.reason_codes)
    matched_rules = list(eval_result.matched_rules)
    facts = dict(eval_result.facts)

    # Step 5: Hold capacity (per Dhaka-clock hour; never refunded).
    if decision == "HOLD":
        if not ledger.has_hold_capacity(ts):
            decision = "APPROVE"
            reason_codes = ["HOLD_CAPACITY_EXCEEDED"]
        else:
            ledger.consume_hold_capacity(ts)

    # Step 6: Freeze action (only when final decision is DECLINE and a matched
    # DECLINE rule requested freeze: true).
    actions: list[dict[str, str]] = []
    if decision == "DECLINE" and eval_result.should_freeze:
        actions = [{"type": "FREEZE", "account_id": account_id}]
        ledger.freeze_account(account_id)

    # Step 7: Apply money effect and set balance_after.
    if decision == "APPROVE":
        balance_after = ledger.apply_approved_outflow(event)
    elif decision == "HOLD":
        balance_after = ledger.reserve_hold(event)
    else:
        # DECLINE changes nothing.
        balance_after = ledger.available_balance(account_id)

    return {
        "decision": decision,
        "reason_codes": reason_codes,
        "matched_rules": matched_rules,
        "actions": actions,
        "balance_after": balance_after,
        "facts": facts,
        "explanation": build_explanation(decision, reason_codes, matched_rules, facts),
    }
