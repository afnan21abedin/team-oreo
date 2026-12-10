from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any

import pytest

from app.rules.builtins import compute_builtin_fact, resolve_event_field
from app.rules.compiler import (
    CompilationError,
    CompiledRule,
    CompiledRuleset,
    clear_compiler_cache,
    compile_rule_text,
    compile_ruleset,
)
from app.rules.evaluator import combine, eval_condition, eval_leaf, evaluate_ruleset
from app.session import SessionStore

NIGHT_0_PATH = Path(__file__).resolve().parent.parent / "problem_set" / "Night_Watch_Night_0.json"


@pytest.fixture(autouse=True)
def _reset_cache() -> None:
    clear_compiler_cache()


def _cust(cid: str = "C-1", avg_out: int = 30000, home_geo: str = "Rajshahi") -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 1000,
        "last_active_days": 1,
        "avg_monthly_out": avg_out,
        "home_geo": home_geo,
    }


def _start_ev(
    session_id: str = "S-1",
    rules: list[dict[str, Any]] | None = None,
    balance: int = 80000,
    default_decision: str = "APPROVE",
    default_reason: str = "NONE",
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
            "gap_timeout_ms": 1500,
            "accounts": [
                {"account_id": "A-1", "customer_id": "C-1", "balance": balance},
            ],
            "rules": {
                "version": "R-1",
                "default": {"decision": default_decision, "reason": default_reason},
                "rules": rules or [],
            },
        },
    }


def _transfer_ev(
    seq: int = 2,
    amount: int = 15000,
    ts: str = "2026-12-10T23:20:00+06:00",
    geo: str = "Dhaka",
    home_geo: str = "Rajshahi",
    avg_out: int = 30000,
    first_seen: str | None = None,
    cp_id: str = "X-771",
    memo: str | None = "invest bonus",
) -> dict[str, Any]:
    return {
        "session_id": "S-1",
        "seq": seq,
        "type": "TRANSFER",
        "ts": ts,
        "received_at": ts,
        "customer": _cust(avg_out=avg_out, home_geo=home_geo),
        "account_id": "A-1",
        "amount": amount,
        "rail": "NPSB",
        "device_id": "D-1",
        "geo": geo,
        "counterparty": {
            "account_id": cp_id,
            "bank": "Eastern Bank",
            "name": "Rakib Traders",
            "first_seen": first_seen,
        },
        "memo": memo,
    }


# ---------------------------------------------------------------------------
# Part B: Evaluator leaf, type strictness, Bangla/NFC, logic, priority & stop
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("fact_val", "op", "target", "expected"),
    [
        # eq strict types
        (True, "eq", True, True),
        (False, "eq", False, True),
        (True, "eq", 1, False),
        (False, "eq", 0, False),
        (7000, "eq", "7000", False),
        ("7000", "eq", 7000, False),
        ("Dhaka", "eq", "Dhaka", True),
        ("Dhaka", "eq", "dhaka", False),
        ("Dhaka", "eq", "Dhaka ", False),
        (None, "eq", None, False),
        # neq strict types + missing
        ("Dhaka", "neq", "Rajshahi", True),
        ("Dhaka", "neq", "Dhaka", False),
        (None, "neq", "Dhaka", False),
        (True, "neq", 1, False),
        ("7000", "neq", 7000, False),
        # numeric boundaries + >32-bit + type rejections
        (10, "gt", 10, False),
        (11, "gt", 10, True),
        (10, "gte", 10, True),
        (10, "lt", 10, False),
        (9, "lt", 10, True),
        (10, "lte", 10, True),
        (10_000_000_000_000, "gt", 2**32, True),
        (True, "gt", 0, False),
        (False, "lte", 1, False),
        ("100", "gte", 50, False),
        (None, "lt", 50, False),
        # in / not_in strict types + empty list
        ("BD", "in", ["BD", "MY"], True),
        ("US", "in", ["BD", "MY"], False),
        ("US", "not_in", ["BD", "MY"], True),
        ("BD", "not_in", ["BD", "MY"], False),
        ("BD", "in", [], False),
        ("BD", "not_in", [], True),
        (None, "not_in", [], False),
        (True, "in", [1, "true"], False),
        (True, "not_in", [1, "true"], True),
        (1, "in", [True, "1"], False),
        # is_missing
        (None, "is_missing", None, True),
        ("", "is_missing", None, False),
        (0, "is_missing", None, False),
        (False, "is_missing", None, False),
    ],
)
def test_leaf_operator_matrix(fact_val: Any, op: str, target: Any, expected: bool) -> None:
    assert eval_leaf(fact_val, op, target) is expected


def test_leaf_eq_strict_types() -> None:
    assert eval_leaf(True, "eq", True) is True
    assert eval_leaf(True, "eq", 1) is False          # bool is NOT int
    assert eval_leaf(False, "eq", 0) is False         # bool is NOT int
    assert eval_leaf(7000, "eq", "7000") is False     # int is NOT str
    assert eval_leaf("Dhaka", "eq", "Dhaka") is True
    assert eval_leaf("Dhaka", "eq", "dhaka") is False # case-sensitive
    assert eval_leaf("Dhaka", "eq", "Dhaka ") is False # no trimming
    assert eval_leaf(None, "eq", None) is False       # missing/null is always False


def test_leaf_neq_strict_types_and_missing() -> None:
    assert eval_leaf("Dhaka", "neq", "Rajshahi") is True
    assert eval_leaf("Dhaka", "neq", "Dhaka") is False
    assert eval_leaf(None, "neq", "Dhaka") is False   # missing -> False
    assert eval_leaf(True, "neq", 1) is False         # type mismatch -> False
    assert eval_leaf("7000", "neq", 7000) is False    # type mismatch -> False


def test_not_flips_missing_and_type_mismatch_to_true() -> None:
    facts = {"counterparty.is_new": True, "missing.fact": None}
    lookup = lambda k: facts.get(k)

    # neq on missing is False -> surrounding not turns it True
    assert eval_condition({"not": {"fact": "missing.fact", "op": "neq", "value": "X"}}, lookup) is True
    # not_in on missing is False -> surrounding not turns it True
    assert eval_condition({"not": {"fact": "missing.fact", "op": "not_in", "value": ["BD"]}}, lookup) is True
    # eq with mismatched type (bool vs 1) is False -> surrounding not turns it True
    assert eval_condition({"not": {"fact": "counterparty.is_new", "op": "eq", "value": 1}}, lookup) is True


def test_numeric_operators_boundaries_and_big_ints() -> None:
    assert eval_leaf(10, "gt", 10) is False
    assert eval_leaf(11, "gt", 10) is True
    assert eval_leaf(10, "gte", 10) is True
    assert eval_leaf(10, "lt", 10) is False
    assert eval_leaf(9, "lt", 10) is True
    assert eval_leaf(10, "lte", 10) is True
    # Exceeding 32-bit integers
    big = 10_000_000_000_000
    assert eval_leaf(big, "gt", 2**32) is True
    assert eval_leaf(big, "lte", big) is True


def test_numeric_operators_reject_bool_str_and_missing() -> None:
    for op in ("gt", "gte", "lt", "lte"):
        assert eval_leaf(True, op, 0) is False
        assert eval_leaf(False, op, 1) is False
        assert eval_leaf(1, op, True) is False
        assert eval_leaf("100", op, 50) is False
        assert eval_leaf(None, op, 50) is False


def test_in_and_not_in_strict_and_empty_array() -> None:
    assert eval_leaf("BD", "in", ["BD", "MY"]) is True
    assert eval_leaf("US", "in", ["BD", "MY"]) is False
    assert eval_leaf("US", "not_in", ["BD", "MY"]) is True
    assert eval_leaf("BD", "not_in", ["BD", "MY"]) is False

    # Empty array semantics
    assert eval_leaf("BD", "in", []) is False
    assert eval_leaf("BD", "not_in", []) is True
    assert eval_leaf(None, "not_in", []) is False  # missing is STILL False

    # Strict types inside list: True != 1, "1" != 1
    assert eval_leaf(True, "in", [1, "true"]) is False
    assert eval_leaf(True, "not_in", [1, "true"]) is True
    assert eval_leaf(1, "in", [True, "1"]) is False


def test_contains_any_case_bangla_nfc_and_empty_string() -> None:
    # Case-insensitive ASCII
    assert eval_leaf("Urgent Cash Out", "contains_any", ["cash"]) is True
    assert eval_leaf("Regular transfer", "contains_any", ["cash", "crypto"]) is False
    assert eval_leaf("Regular transfer", "contains_any", []) is False

    # Empty-string element matches any present string (including "")
    assert eval_leaf("hello", "contains_any", [""]) is True
    assert eval_leaf("", "contains_any", [""]) is True
    assert eval_leaf(None, "contains_any", [""]) is False
    assert eval_leaf(12345, "contains_any", ["123"]) is False

    # Unicode NFC normalization: Latin e+combining acute vs precomposed é
    decomposed = "cafe\u0301 bonus"
    composed = "CAF\u00c9"
    assert eval_leaf(decomposed, "contains_any", [composed]) is True

    # Bangla Unicode NFC normalization: য় (U+09DF) vs য + ় (U+09AF U+09BC)
    bangla_decomposed = "জরুরি টাক\u09be পাঠা\u09af\u09bc"
    bangla_composed = unicodedata.normalize("NFC", "পাঠা\u09df")
    assert eval_leaf(bangla_decomposed, "contains_any", [bangla_composed]) is True


def test_is_missing_semantics() -> None:
    assert eval_leaf(None, "is_missing", None) is True
    assert eval_leaf("", "is_missing", None) is False     # empty string is present
    assert eval_leaf(0, "is_missing", None) is False
    assert eval_leaf(False, "is_missing", None) is False


def test_empty_all_and_empty_any() -> None:
    noop = lambda _k: None
    assert eval_condition({"all": []}, noop) is True
    assert eval_condition({"any": []}, noop) is False
    assert eval_condition({"not": {"any": []}}, noop) is True
    assert eval_condition({"not": {"all": []}}, noop) is False


def test_priority_ordering_and_codepoint_tie_breaking() -> None:
    store = SessionStore()
    store.handle_event(_start_ev())
    session = store.get("S-1")
    assert session is not None

    # Same priority=10 -> tie break by id code-point: "R-10" < "R-2" < "R-A" < "R-a"
    session.compiled_ruleset = CompiledRuleset(
        version="R-test",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule("R-a", 10, True, {"all": []}, "HOLD", "MULE_ACTIVITY", False, False),
            CompiledRule("R-2", 10, True, {"all": []}, "HOLD", "CARD_TESTING", False, False),
            CompiledRule("R-10", 10, True, {"all": []}, "HOLD", "ACCOUNT_TAKEOVER", False, False),
            CompiledRule("R-0", 5, True, {"all": []}, "APPROVE", "NONE", False, False),
        ),
    )

    res = evaluate_ruleset(session, _transfer_ev())
    assert res.matched_rules == ["R-0", "R-10", "R-2", "R-a"]
    assert res.decision == "HOLD"
    assert res.reason_codes == ["ACCOUNT_TAKEOVER", "CARD_TESTING", "MULE_ACTIVITY"]


def test_disabled_rule_skipped_and_facts_excluded() -> None:
    store = SessionStore()
    store.handle_event(_start_ev())
    session = store.get("S-1")
    assert session is not None

    session.compiled_ruleset = CompiledRuleset(
        version="R-test",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule(
                "R-DISABLED",
                1,
                False,
                {"fact": "txn.hour", "op": "gte", "value": 0},
                "DECLINE",
                "ACCOUNT_TAKEOVER",
                True,
                True,
            ),
            CompiledRule(
                "R-ACTIVE",
                10,
                True,
                {"all": [
                    {"fact": "event.amount", "op": "gte", "value": 1000},
                    {"fact": "counterparty.is_new", "op": "eq", "value": True},
                    {"fact": "undefined.risk_score", "op": "gte", "value": 90},
                ]},
                "HOLD",
                "MULE_ACTIVITY",
                False,
                False,
            ),
        ),
    )

    res = evaluate_ruleset(session, _transfer_ev())
    # Disabled rule skipped; active rule fails because undefined.risk_score is missing
    assert res.decision == "APPROVE"
    assert res.matched_rules == []
    # Only enabled rule's known built-in/feature facts reported; no event.*, no disabled, no undefined
    assert res.facts == {"counterparty.is_new": True}


def test_stop_semantics_match_vs_non_match_and_facts_collection() -> None:
    store = SessionStore()
    store.handle_event(_start_ev())
    session = store.get("S-1")
    assert session is not None

    # Non-matching stop=True rule has NO effect; matching stop=True rule stops later rules
    session.compiled_ruleset = CompiledRuleset(
        version="R-test",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule(
                "R-1-MISS-STOP",
                10,
                True,
                {"fact": "event.amount", "op": "gte", "value": 999999},
                "DECLINE",
                "ACCOUNT_TAKEOVER",
                True,
                True,
            ),
            CompiledRule(
                "R-2-HIT-STOP",
                20,
                True,
                {"fact": "counterparty.is_new", "op": "eq", "value": True},
                "HOLD",
                "SOCIAL_ENGINEERING_SCAM",
                False,
                True,
            ),
            CompiledRule(
                "R-3-AFTER-STOP",
                30,
                True,
                {"fact": "txn.hour", "op": "gte", "value": 0},
                "DECLINE",
                "MULE_ACTIVITY",
                True,
                False,
            ),
        ),
    )

    res = evaluate_ruleset(session, _transfer_ev())
    assert res.matched_rules == ["R-2-HIT-STOP"]
    assert res.decision == "HOLD"
    assert res.reason_codes == ["SOCIAL_ENGINEERING_SCAM"]
    assert res.should_freeze is False
    # Per §8.2, facts includes every built-in/feature fact read by ANY enabled rule in live ruleset
    assert res.facts == {"counterparty.is_new": True, "txn.hour": 23}


def test_combine_decision_precedence_and_freeze() -> None:
    r_approve = CompiledRule("R-1", 10, True, {"all": []}, "APPROVE", "NONE", False, False)
    r_hold = CompiledRule("R-2", 20, True, {"all": []}, "HOLD", "MULE_ACTIVITY", False, False)
    r_dec_nofreeze = CompiledRule("R-3", 30, True, {"all": []}, "DECLINE", "ACCOUNT_TAKEOVER", False, False)
    r_dec_freeze = CompiledRule("R-4", 40, True, {"all": []}, "DECLINE", "ACCOUNT_TAKEOVER", True, False)

    assert combine([], "APPROVE", "NONE") == ("APPROVE", ["NONE"], [], False)
    assert combine([r_approve], "DECLINE", "MULE_ACTIVITY") == ("APPROVE", ["NONE"], ["R-1"], False)
    assert combine([r_approve, r_hold], "APPROVE", "NONE") == ("HOLD", ["MULE_ACTIVITY"], ["R-1", "R-2"], False)
    assert combine([r_hold, r_dec_nofreeze], "APPROVE", "NONE") == (
        "DECLINE",
        ["MULE_ACTIVITY", "ACCOUNT_TAKEOVER"],
        ["R-2", "R-3"],
        False,
    )
    assert combine([r_hold, r_dec_nofreeze, r_dec_freeze], "APPROVE", "NONE") == (
        "DECLINE",
        ["MULE_ACTIVITY", "ACCOUNT_TAKEOVER"],
        ["R-2", "R-3", "R-4"],
        True,
    )


# ---------------------------------------------------------------------------
# Built-in facts & event.* field lookup tests
# ---------------------------------------------------------------------------

def test_builtin_facts_money_out_and_transfer() -> None:
    store = SessionStore()
    store.handle_event(_start_ev(balance=80000))
    # Add beneficiary at 23:05:30 -> transfer at 23:20:00 is 14m30s -> floor 14 mins
    store.handle_event(
        {
            "session_id": "S-1",
            "seq": 2,
            "type": "BENEFICIARY_ADD",
            "ts": "2026-12-10T23:05:30+06:00",
            "received_at": "2026-12-10T23:05:30+06:00",
            "customer": _cust(),
            "beneficiary": {"account_id": "X-771", "bank": "Eastern Bank", "name": "Rakib"},
        }
    )
    session = store.get("S-1")
    assert session is not None

    ev = _transfer_ev(
        seq=3,
        amount=15000,
        ts="2026-12-10T23:20:00+06:00",
        geo="Dhaka",
        home_geo="Rajshahi",
        avg_out=30000,
        first_seen="2026-12-01",
    )
    assert compute_builtin_fact(session, ev, "account.balance") == 80000
    assert compute_builtin_fact(session, ev, "txn.hour") == 23
    assert compute_builtin_fact(session, ev, "txn.geo_is_home") is False
    assert compute_builtin_fact(session, ev, "txn.amount_pct_of_monthly_avg") == 50
    assert compute_builtin_fact(session, ev, "counterparty.is_new") is False
    assert compute_builtin_fact(session, ev, "counterparty.first_seen_days") == 9
    assert compute_builtin_fact(session, ev, "counterparty.confirmed_fraud") is False
    assert compute_builtin_fact(session, ev, "counterparty.mins_since_beneficiary_add") == 14

    # avg_monthly_out == 0 uses max(1, 0) = 1 (integer math, no division by zero)
    ev_zero = _transfer_ev(seq=4, amount=500, avg_out=0, geo="Rajshahi", home_geo="Rajshahi", first_seen=None)
    assert compute_builtin_fact(session, ev_zero, "txn.amount_pct_of_monthly_avg") == 50000
    assert compute_builtin_fact(session, ev_zero, "txn.geo_is_home") is True
    assert compute_builtin_fact(session, ev_zero, "counterparty.is_new") is True
    assert compute_builtin_fact(session, ev_zero, "counterparty.first_seen_days") is None


def test_builtin_facts_missing_on_non_applicable_event_types() -> None:
    store = SessionStore()
    store.handle_event(_start_ev())
    session = store.get("S-1")
    assert session is not None

    card_ev = {
        "session_id": "S-1",
        "seq": 2,
        "type": "CARD_TXN",
        "ts": "2026-12-11T00:15:00+06:00",
        "received_at": "2026-12-11T00:15:00+06:00",
        "customer": _cust(),
        "account_id": "A-1",
        "amount": 1000,
        "card_id": "CARD-1",
        "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
        "entry_mode": "ONLINE",
    }
    assert compute_builtin_fact(session, card_ev, "txn.hour") == 0
    assert compute_builtin_fact(session, card_ev, "txn.geo_is_home") is None
    assert compute_builtin_fact(session, card_ev, "counterparty.is_new") is None
    assert compute_builtin_fact(session, card_ev, "counterparty.confirmed_fraud") is None
    assert compute_builtin_fact(session, card_ev, "counterparty.mins_since_beneficiary_add") is None


def test_builtin_confirmed_fraud_after_verdict() -> None:
    store = SessionStore()
    store.handle_event(_start_ev())
    store.handle_event(_transfer_ev(seq=2, amount=1000, cp_id="X-BAD"))
    store.handle_event(
        {
            "session_id": "S-1",
            "seq": 3,
            "type": "ANALYST_VERDICT",
            "ts": "2026-12-10T23:25:00+06:00",
            "received_at": "2026-12-10T23:25:00+06:00",
            "ref_seq": 2,
            "verdict": "FRAUD",
        }
    )
    session = store.get("S-1")
    assert session is not None
    assert compute_builtin_fact(session, _transfer_ev(seq=4, cp_id="X-BAD"), "counterparty.confirmed_fraud") is True
    assert compute_builtin_fact(session, _transfer_ev(seq=4, cp_id="X-OK"), "counterparty.confirmed_fraud") is False


def test_resolve_event_field_paths() -> None:
    ev = _transfer_ev(memo="")
    assert resolve_event_field(ev, "event.amount") == 15000
    assert resolve_event_field(ev, "event.customer.segment") == "SALARIED"
    assert resolve_event_field(ev, "event.memo") == ""               # empty string is present
    assert resolve_event_field(ev, "event.counterparty.first_seen") is None
    assert resolve_event_field(ev, "event.merchant.category") is None


# ---------------------------------------------------------------------------
# Part A: Compiler tests (Night 0 P-03 exact match, cache, retry, 422)
# ---------------------------------------------------------------------------

def test_night_0_p03_rules_compile_to_exact_spec_json() -> None:
    night0 = json.loads(NIGHT_0_PATH.read_text(encoding="utf-8"))
    r1_raw = night0["deliveries"][0]["event"]["config"]["rules"]
    r2_raw = night0["deliveries"][4]["event"]["rules"]

    expected_r_ato_02 = {
        "id": "R-ATO-02",
        "when": {
            "all": [
                {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                {"fact": "counterparty.is_new", "op": "eq", "value": True},
                {
                    "any": [
                        {"fact": "event.amount", "op": "gte", "value": 50000},
                        {"fact": "f.out_count_10m", "op": "gte", "value": 1},
                    ]
                },
            ]
        },
        "then": {
            "decision": "DECLINE",
            "reason": "ACCOUNT_TAKEOVER",
            "freeze": True,
        },
        "stop": True,
    }
    expected_r_ato_03 = {
        "id": "R-ATO-03",
        "when": {
            "all": [
                {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
                {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
            ]
        },
        "then": {
            "decision": "HOLD",
            "reason": "ACCOUNT_TAKEOVER",
        },
        "stop": False,
    }

    c1 = compile_ruleset(r1_raw)
    assert [r.to_canonical_dict() for r in c1.rules] == [expected_r_ato_02]

    c2 = compile_ruleset(r2_raw)
    assert [r.to_canonical_dict() for r in c2.rules] == [expected_r_ato_02, expected_r_ato_03]


def test_compiler_cache_and_retry_on_invalid_json() -> None:
    calls = 0

    def flaky_llm(_text: str, _timeout: float) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            return "NOT VALID JSON {"
        return json.dumps(
            {
                "when": {"fact": "event.rail", "op": "eq", "value": "RTGS"},
                "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
                "stop": False,
            }
        )

    text = "Hold it as mule activity when sent by RTGS and keep checking the rest."
    first = compile_rule_text(text, llm_translator=flaky_llm, use_fast_path=False)
    assert calls == 2
    assert first["then"]["decision"] == "HOLD"

    # Second call with identical text must hit sha256 cache (zero extra LLM calls)
    second = compile_rule_text(text, llm_translator=flaky_llm, use_fast_path=False)
    assert calls == 2
    assert second == first


def test_compiler_rejects_invalid_schema_after_retry() -> None:
    def bad_llm(_text: str, _timeout: float) -> str:
        # freeze=True on HOLD is invalid per §1.2
        return json.dumps(
            {
                "when": {"fact": "event.amount", "op": "gt", "value": 100},
                "then": {"decision": "HOLD", "reason": "NONE", "freeze": True},
                "stop": False,
            }
        )

    with pytest.raises(CompilationError):
        compile_rule_text("Some unusual rule", llm_translator=bad_llm, use_fast_path=False)


def test_compiler_undefined_window_maps_to_undefined_fact() -> None:
    # 12 minutes is NOT in the keyword table (only 10, 15, 20, 25, 30, 60 exist)
    text = (
        "If the account has already sent 2 or more outgoing payments "
        "(transfers, MFS cash-outs, card payments or bill payments) in the 12 minutes before this one, "
        "then decline it as mule activity, and don't check any further rules."
    )
    compiled = compile_rule_text(text)
    assert compiled["when"]["fact"].startswith("undefined.")


def test_422_on_session_start_keeps_session_with_default_rules() -> None:
    def always_fail(_text: str, _timeout: float) -> str:
        return "broken"

    store = SessionStore(llm_translator=always_fail, use_fast_path=False)
    start = _start_ev(
        rules=[{"id": "R-BAD", "priority": 10, "enabled": True, "text": "unparseable text"}],
        default_decision="HOLD",
        default_reason="NONE",
    )

    status, body = store.handle_event(start)
    assert status == 422
    assert body == {"error": "COMPILATION_FAILED"}

    # Session still exists with accounts and empty rules; seq 1 response stored as 422
    session = store.get("S-1")
    assert session is not None
    assert session.responses_by_seq[1] == (422, {"error": "COMPILATION_FAILED"})

    # Subsequent money event uses ruleset's default (HOLD / NONE)
    s2, b2 = store.handle_event(_transfer_ev(seq=2, amount=5000))
    assert s2 == 200
    assert b2["decision"] == "HOLD"
    assert b2["reason_codes"] == ["NONE"]
    assert b2["matched_rules"] == []
    assert b2["balance_after"] == 75000


def test_422_on_rules_update_preserves_previous_ruleset() -> None:
    def translator(text: str, _timeout: float) -> str:
        if "GOOD" in text:
            return json.dumps(
                {
                    "when": {"fact": "counterparty.is_new", "op": "eq", "value": True},
                    "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
                    "stop": True,
                }
            )
        return "invalid json"

    store = SessionStore(llm_translator=translator, use_fast_path=False)
    s1, _ = store.handle_event(
        _start_ev(rules=[{"id": "R-GOOD", "priority": 10, "enabled": True, "text": "GOOD rule"}])
    )
    assert s1 == 200

    # Bad RULES_UPDATE returns 422 and consumes seq 2, keeping R-GOOD active
    s2, b2 = store.handle_event(
        {
            "session_id": "S-1",
            "seq": 2,
            "type": "RULES_UPDATE",
            "ts": "2026-12-10T22:10:00+06:00",
            "received_at": "2026-12-10T22:10:00+06:00",
            "rules": {
                "version": "R-2",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [{"id": "R-FAIL", "priority": 10, "enabled": True, "text": "BAD rule"}],
            },
        }
    )
    assert s2 == 422
    assert b2 == {"error": "COMPILATION_FAILED"}

    # Transfer at seq 3 still evaluates R-GOOD -> HOLD ACCOUNT_TAKEOVER
    s3, b3 = store.handle_event(_transfer_ev(seq=3, amount=5000, first_seen=None))
    assert s3 == 200
    assert b3["decision"] == "HOLD"
    assert b3["matched_rules"] == ["R-GOOD"]
    assert b3["reason_codes"] == ["ACCOUNT_TAKEOVER"]
    assert b3["facts"] == {"counterparty.is_new": True}


def test_end_to_end_pipeline_decline_and_freeze_from_compiled_rule() -> None:
    def translator(_text: str, _timeout: float) -> str:
        return json.dumps(
            {
                "when": {
                    "all": [
                        {"fact": "event.amount", "op": "gte", "value": 10000},
                        {"fact": "txn.geo_is_home", "op": "eq", "value": False},
                    ]
                },
                "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
                "stop": True,
            }
        )

    store = SessionStore(llm_translator=translator, use_fast_path=False)
    assert store.handle_event(
        _start_ev(rules=[{"id": "R-FREEZE", "priority": 10, "enabled": True, "text": "freeze rule"}])
    )[0] == 200

    status, resp = store.handle_event(_transfer_ev(seq=2, amount=15000, geo="Dhaka", home_geo="Rajshahi"))
    assert status == 200
    assert resp["decision"] == "DECLINE"
    assert resp["reason_codes"] == ["ACCOUNT_TAKEOVER"]
    assert resp["matched_rules"] == ["R-FREEZE"]
    assert resp["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
    assert resp["balance_after"] == 80000
    assert resp["facts"] == {"txn.geo_is_home": False}
