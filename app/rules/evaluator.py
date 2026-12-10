from __future__ import annotations

import unicodedata
from typing import Any, Callable, TYPE_CHECKING

from app.features.provider import FeatureProvider, NullFeatureProvider
from app.pipeline import RuleEvalResult
from app.rules.builtins import compute_builtin_fact, resolve_event_field
from app.rules.compiler import CompiledRule, CompiledRuleset
from app.rules.keywords import BUILTIN_FACTS, EVENT_FIELDS, KNOWN_FEATURES, REPORTABLE_FACTS

if TYPE_CHECKING:
    from app.session import Session

_DECISION_SEVERITY: dict[str, int] = {
    "APPROVE": 1,
    "HOLD": 2,
    "DECLINE": 3,
}


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, str):
        return "str"
    return "other"


def _strict_equals(a: Any, b: Any) -> bool:
    return _json_type(a) == _json_type(b) and a == b


def eval_leaf(fact_value: Any, op: str, value: Any) -> bool:
    """Evaluate one leaf condition under strict Rule Language §1.4 semantics.

    For every operator EXCEPT `is_missing`, returns False if fact_value is missing/null
    or has a type incompatible with the operator/value (including `neq` and `not_in`).
    """
    if op == "is_missing":
        return fact_value is None

    if fact_value is None:
        return False

    if op == "eq":
        return _strict_equals(fact_value, value)

    if op == "neq":
        # Type mismatch -> False (NOT True), per Rule Language §1.4.
        if _json_type(fact_value) != _json_type(value):
            return False
        return fact_value != value

    if op in ("gt", "gte", "lt", "lte"):
        if _json_type(fact_value) != "int" or _json_type(value) != "int":
            return False
        if op == "gt":
            return fact_value > value
        if op == "gte":
            return fact_value >= value
        if op == "lt":
            return fact_value < value
        return fact_value <= value

    if op in ("in", "not_in"):
        if not isinstance(value, list):
            return False
        if _json_type(fact_value) not in ("str", "int", "bool"):
            return False
        found = any(_strict_equals(fact_value, elem) for elem in value)
        return found if op == "in" else not found

    if op == "contains_any":
        if _json_type(fact_value) != "str" or not isinstance(value, list):
            return False
        if not value:
            return False
        norm_fact = unicodedata.normalize("NFC", fact_value).lower()
        for elem in value:
            if _json_type(elem) != "str":
                continue
            norm_elem = unicodedata.normalize("NFC", elem).lower()
            if norm_elem in norm_fact:
                return True
        return False

    return False


def eval_condition(
    condition: dict[str, Any],
    get_fact: Callable[[str], Any],
) -> bool:
    """Recursively evaluate a compiled condition tree to a strict Python bool."""
    if "all" in condition:
        return all(eval_condition(child, get_fact) for child in condition["all"])
    if "any" in condition:
        return any(eval_condition(child, get_fact) for child in condition["any"])
    if "not" in condition:
        return not eval_condition(condition["not"], get_fact)
    fact_name = condition["fact"]
    return eval_leaf(get_fact(fact_name), condition["op"], condition.get("value"))


def _walk_condition_facts(condition: dict[str, Any], out: list[str], seen: set[str]) -> None:
    if "all" in condition:
        for child in condition["all"]:
            _walk_condition_facts(child, out, seen)
    elif "any" in condition:
        for child in condition["any"]:
            _walk_condition_facts(child, out, seen)
    elif "not" in condition:
        _walk_condition_facts(condition["not"], out, seen)
    else:
        fact = condition["fact"]
        if fact not in seen:
            seen.add(fact)
            out.append(fact)


def collect_reportable_facts(ruleset: CompiledRuleset) -> list[str]:
    """Collect ordered unique built-in facts and known features read by enabled rules.

    Excludes `event.*` fields, disabled rules, and undefined fact names outside §2.
    """
    ordered_all: list[str] = []
    seen: set[str] = set()
    for rule in ruleset.rules:
        if not rule.enabled:
            continue
        _walk_condition_facts(rule.when, ordered_all, seen)
    return [name for name in ordered_all if name in REPORTABLE_FACTS]


def combine(
    matched: list[CompiledRule],
    default_decision: str,
    default_reason: str,
) -> tuple[str, list[str], list[str], bool]:
    """Combine outcomes from all matched rules into (decision, reason_codes, matched_ids, should_freeze).

    ASSUMPTION (flagged for review — not explicitly stated in Problem Statement §8-§10):
    When multiple rules match (because earlier matched rules had stop=False):
    1. Decision uses strictest severity precedence: DECLINE > HOLD > APPROVE.
       (Supported by Problem Statement §10.2 step 6: "The final decision is DECLINE
       and any matched DECLINE rule has freeze: true", implying multiple rules with
       different outcomes can match simultaneously.)
    2. matched_rules lists matched rule IDs in evaluation order.
    3. reason_codes preserves evaluation order of matched rules' non-NONE reason codes
       (deduplicated preserving first occurrence), falling back to ["NONE"] if all
       matched rules had reason "NONE".
    4. should_freeze is True iff final decision is DECLINE and any matched DECLINE
       rule has freeze=True.
    """
    if not matched:
        return default_decision, [default_reason], [], False

    matched_ids = [rule.id for rule in matched]
    final_decision = max(matched, key=lambda r: _DECISION_SEVERITY[r.decision]).decision

    reasons: list[str] = []
    for rule in matched:
        if rule.reason != "NONE" and rule.reason not in reasons:
            reasons.append(rule.reason)
    if not reasons:
        reasons = ["NONE"]

    should_freeze = final_decision == "DECLINE" and any(
        rule.decision == "DECLINE" and rule.freeze for rule in matched
    )
    return final_decision, reasons, matched_ids, should_freeze


def evaluate_ruleset(
    session: "Session",
    event: dict[str, Any],
    feature_provider: FeatureProvider | None = None,
) -> RuleEvalResult:
    """Evaluate the session's live CompiledRuleset for one money-out event."""
    ruleset = session.compiled_ruleset
    if ruleset is None:
        default_cfg = (session.ruleset or {}).get("default") or {}
        return RuleEvalResult(
            decision=default_cfg.get("decision", "APPROVE"),
            reason_codes=[default_cfg.get("reason", "NONE")],
            matched_rules=[],
            should_freeze=False,
            facts={},
        )

    provider = feature_provider or NullFeatureProvider()

    # Memoize per-fact lookup within this single event evaluation.
    fact_cache: dict[str, Any] = {}

    def get_fact(fact_name: str) -> Any:
        if fact_name in fact_cache:
            return fact_cache[fact_name]
        if fact_name in EVENT_FIELDS or fact_name.startswith("event."):
            val = resolve_event_field(event, fact_name) if fact_name in EVENT_FIELDS else None
        elif fact_name in BUILTIN_FACTS:
            val = compute_builtin_fact(session, event, fact_name)
        elif fact_name in KNOWN_FEATURES:
            val = provider.compute(session, event, fact_name)
        else:
            # Undefined keyword outside §2 always counts as missing (Rule Language §1.5 & §1.6.5).
            val = None
        fact_cache[fact_name] = val
        return val

    # Compute every reportable fact read by ANY enabled rule of the live ruleset
    # (even if an earlier stop=True rule short-circuits evaluation).
    reportable_names = collect_reportable_facts(ruleset)
    facts_out: dict[str, Any] = {name: get_fact(name) for name in reportable_names}

    # Evaluate enabled rules in priority ascending, id code-point ascending order.
    ordered_rules = sorted(
        (r for r in ruleset.rules if r.enabled),
        key=lambda r: (r.priority, r.id),
    )

    matched: list[CompiledRule] = []
    for rule in ordered_rules:
        if eval_condition(rule.when, get_fact):
            matched.append(rule)
            if rule.stop:
                break

    decision, reason_codes, matched_ids, should_freeze = combine(
        matched,
        ruleset.default_decision,
        ruleset.default_reason,
    )
    return RuleEvalResult(
        decision=decision,
        reason_codes=reason_codes,
        matched_rules=matched_ids,
        should_freeze=should_freeze,
        facts=facts_out,
    )
