from __future__ import annotations

import os
from typing import Any

import pytest

from app.rules.compiler import clear_compiler_cache, compile_rule_text
from app.rules.evaluator import eval_condition
from app.rules.keywords import BUILTIN_FACTS, EVENT_FIELDS, KNOWN_FEATURES

ALL_DEFINED_KEYWORDS = EVENT_FIELDS | BUILTIN_FACTS | KNOWN_FEATURES

# 40 hand-written §1.7 English rules covering varied phrasings, grouping, operators,
# strict type traps, enum shorthands, Bangla/NFC strings, and undefined facts.
COMPILER_40_CASES: list[tuple[str, str, dict[str, Any]]] = [
    # 1. Night 0 R-1 R-ATO-02 (condition-first, on top of both, either...or, freeze, stop)
    (
        "C01_night0_r1_ato02",
        "If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer to a payee they have never paid before, and on top of both of those either the amount is 50000 Taka or more or the account has already sent 1 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 10 minutes before this one, then decline it as an account takeover, freeze the account, and don't check any further rules.",
        {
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
            "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
            "stop": True,
        },
    ),
    # 2. Night 0 R-2 R-ATO-02 (outcome-first, three things come together)
    (
        "C02_night0_r2_ato02",
        "Decline it as an account takeover and freeze the account when three things come together: the customer's latest SIM swap was 60 minutes ago or less, it's a transfer to a payee this customer has never paid before, and either the amount is at least 50000 Taka or this account already made at least 1 outgoing payment (a transfer, MFS cash-out, card payment or bill payment) in the 10 minutes before this one. Once that matches, don't check any further rules.",
        {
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
            "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
            "stop": True,
        },
    ),
    # 3. Night 0 R-2 R-ATO-03 (condition-first, hold, continue)
    (
        "C03_night0_r2_ato03",
        "If the customer has failed to log in 2 or more times in the 45 minutes before this event, and their SIM was swapped 60 minutes ago or less, hold it for the analysts as an account takeover, and keep checking the rest.",
        {
            "when": {
                "all": [
                    {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
                    {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                ]
            },
            "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
            "stop": False,
        },
    ),
    # 4. Elderly customer + Bangla memo contains_any
    (
        "C04_elderly_scam_bangla_memo",
        'If the customer is an elderly customer, and the memo contains any of these, ignoring case: "জরুরি", "lottery", "police", then hold it for the analysts as a social engineering scam, and keep checking the rest.',
        {
            "when": {
                "all": [
                    {"fact": "event.customer.segment", "op": "eq", "value": "ELDERLY"},
                    {"fact": "event.memo", "op": "contains_any", "value": ["জরুরি", "lottery", "police"]},
                ]
            },
            "then": {"decision": "HOLD", "reason": "SOCIAL_ENGINEERING_SCAM", "freeze": False},
            "stop": False,
        },
    ),
    # 5. Aged 60 or more -> "60+"
    (
        "C05_age_band_60_plus",
        "Hold it as a social engineering scam when both the customer is aged 60 or more and the amount is more than 25000 Taka, and keep checking the rest.",
        {
            "when": {
                "all": [
                    {"fact": "event.customer.age_band", "op": "eq", "value": "60+"},
                    {"fact": "event.amount", "op": "gt", "value": 25000},
                ]
            },
            "then": {"decision": "HOLD", "reason": "SOCIAL_ENGINEERING_SCAM", "freeze": False},
            "stop": False,
        },
    ),
    # 6. Single-element not_in ("is none of these: \"BD\"")
    (
        "C06_merchant_country_none_of_single",
        'If the merchant\'s country is none of these: "BD", then hold it for the analysts as card testing, and keep checking the rest.',
        {
            "when": {"fact": "event.merchant.country", "op": "not_in", "value": ["BD"]},
            "then": {"decision": "HOLD", "reason": "CARD_TESTING", "freeze": False},
            "stop": False,
        },
    ),
    # 7. neq with "is something other than"
    (
        "C07_neq_something_other_than",
        'Decline it as card testing when the merchant\'s country is something other than "BD", and don\'t check any further rules.',
        {
            "when": {"fact": "event.merchant.country", "op": "neq", "value": "BD"},
            "then": {"decision": "DECLINE", "reason": "CARD_TESTING", "freeze": False},
            "stop": True,
        },
    ),
    # 8. Strict type trap: bool fact compared to the number 1
    (
        "C08_type_trap_number_1",
        "If whether the payee is new equals the number 1, then decline it as an account takeover, and don't check any further rules.",
        {
            "when": {"fact": "counterparty.is_new", "op": "eq", "value": 1},
            "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
            "stop": True,
        },
    ),
    # 9. Strict type trap: numeric fact compared to the string "7000"
    (
        "C09_type_trap_string_7000",
        'If the amount equals the string "7000", then hold it as mule activity, and keep checking the rest.',
        {
            "when": {"fact": "event.amount", "op": "eq", "value": "7000"},
            "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
            "stop": False,
        },
    ),
    # 10. neq with string type trap
    (
        "C10_neq_string_type_trap",
        'If the amount is not equal to the string "7000", then approve it with no fraud reason, and keep checking the rest.',
        {
            "when": {"fact": "event.amount", "op": "neq", "value": "7000"},
            "then": {"decision": "APPROVE", "reason": "NONE", "freeze": False},
            "stop": False,
        },
    ),
    # 11. Confirmed fraudster payee -> decline + freeze + stop
    (
        "C11_confirmed_fraud_payee",
        "Decline it as mule activity and freeze the account when the payee is a confirmed fraudster. Once that matches, don't check any further rules.",
        {
            "when": {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
            "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": True},
            "stop": True,
        },
    ),
    # 12. RTGS rail shorthand
    (
        "C12_rail_rtgs",
        "If sent by RTGS, and the amount is at least 100000 Taka, then hold it for the analysts as mule activity, and keep checking the rest.",
        {
            "when": {
                "all": [
                    {"fact": "event.rail", "op": "eq", "value": "RTGS"},
                    {"fact": "event.amount", "op": "gte", "value": 100000},
                ]
            },
            "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
            "stop": False,
        },
    ),
    # 13. Internal transfer shorthand
    (
        "C13_internal_transfer",
        "Hold it as mule activity when both it is an internal transfer and the amount is more than 20000 Taka, and keep checking the rest.",
        {
            "when": {
                "all": [
                    {"fact": "event.rail", "op": "eq", "value": "INTERNAL"},
                    {"fact": "event.amount", "op": "gt", "value": 20000},
                ]
            },
            "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
            "stop": False,
        },
    ),
    # 14. is_missing on memo
    (
        "C14_memo_is_missing",
        "If the memo is missing or null, and the amount is at least 40000 Taka, then hold it as mule activity, and keep checking the rest.",
        {
            "when": {
                "all": [
                    {"fact": "event.memo", "op": "is_missing", "value": None},
                    {"fact": "event.amount", "op": "gte", "value": 40000},
                ]
            },
            "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
            "stop": False,
        },
    ),
    # 15. "it is not the case that" wrapping a single leaf
    (
        "C15_not_single_leaf",
        "If it is not the case that the event is in the customer's home city, then hold it as an account takeover, and keep checking the rest.",
        {
            "when": {"not": {"fact": "txn.geo_is_home", "op": "eq", "value": True}},
            "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
            "stop": False,
        },
    ),
    # 16. "it is not the case that" wrapping a compound group
    (
        "C16_not_compound_group",
        "Decline it as an account takeover when it is not the case that both the event is in the customer's home city and the amount is less than 5000 Taka, and don't check any further rules.",
        {
            "when": {
                "not": {
                    "all": [
                        {"fact": "txn.geo_is_home", "op": "eq", "value": True},
                        {"fact": "event.amount", "op": "lt", "value": 5000},
                    ]
                }
            },
            "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
            "stop": True,
        },
    ),
    # 17. Empty list "one of an empty list of values"
    (
        "C17_empty_in_list",
        "If the rail is one of an empty list of values, which is never true, then decline it as mule activity, and don't check any further rules.",
        {
            "when": {"fact": "event.rail", "op": "in", "value": []},
            "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": False},
            "stop": True,
        },
    ),
    # 18. Empty condition group "all of an empty list of conditions"
    (
        "C18_empty_all_conditions",
        "Approve it with no fraud reason when all of an empty list of conditions are met, which is always true, and keep checking the rest.",
        {
            "when": {"all": []},
            "then": {"decision": "APPROVE", "reason": "NONE", "freeze": False},
            "stop": False,
        },
    ),
    # 19. Dormant reactivation: last_active_days + amount_pct_of_monthly_avg
    (
        "C19_dormant_reactivation",
        "If the customer was last active 180 days or more, and the amount as a percentage of the customer's monthly average is 200 or more, then decline it as a dormant reactivation, freeze the account, and don't check any further rules.",
        {
            "when": {
                "all": [
                    {"fact": "event.customer.last_active_days", "op": "gte", "value": 180},
                    {"fact": "txn.amount_pct_of_monthly_avg", "op": "gte", "value": 200},
                ]
            },
            "then": {"decision": "DECLINE", "reason": "DORMANT_REACTIVATION", "freeze": True},
            "stop": True,
        },
    ),
    # 20. Card testing: online card payment + small_card_10m
    (
        "C20_card_testing_small",
        "Decline it as card testing when both it is an online card payment and the card had 3 or more small card payments in the 10 minutes before this one, and don't check any further rules.",
        {
            "when": {
                "all": [
                    {"fact": "event.entry_mode", "op": "eq", "value": "ONLINE"},
                    {"fact": "f.small_card_10m", "op": "gte", "value": 3},
                ]
            },
            "then": {"decision": "DECLINE", "reason": "CARD_TESTING", "freeze": False},
            "stop": True,
        },
    ),
    # 21. Card count 5m window (f.card_cnt_5m)
    (
        "C21_card_cnt_5m",
        "If this card had at least 4 earlier card payments in the 5 minutes before this event, then hold it for the analysts as card testing, and keep checking the rest.",
        {
            "when": {"fact": "f.card_cnt_5m", "op": "gte", "value": 4},
            "then": {"decision": "HOLD", "reason": "CARD_TESTING", "freeze": False},
            "stop": False,
        },
    ),
    # 22. Card count 15m window (f.card_txn_15m)
    (
        "C22_card_txn_15m",
        "If this card had more than 5 earlier card payments in the 15 minutes before this event, then decline it as card testing, and don't check any further rules.",
        {
            "when": {"fact": "f.card_txn_15m", "op": "gt", "value": 5},
            "then": {"decision": "DECLINE", "reason": "CARD_TESTING", "freeze": False},
            "stop": True,
        },
    ),
    # 23. Outgoing count 60m (f.out_cnt_60m)
    (
        "C23_out_cnt_60m",
        "If the account has already sent 6 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 60 minutes before this one, then hold it as mule activity, and keep checking the rest.",
        {
            "when": {"fact": "f.out_cnt_60m", "op": "gte", "value": 6},
            "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
            "stop": False,
        },
    ),
    # 24. Outgoing sum 30m inclusive (f.out_sum_30m_inc)
    (
        "C24_out_sum_30m_inc",
        "If the total outgoing payments (transfers, MFS cash-outs, card payments or bill payments) from this account in the 30 minutes before this event including this event is 100000 Taka or more, then hold it as mule activity, and keep checking the rest.",
        {
            "when": {"fact": "f.out_sum_30m_inc", "op": "gte", "value": 100000},
            "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
            "stop": False,
        },
    ),
    # 25. Outgoing sum 90m exclusive (f.out_sum_90m)
    (
        "C25_out_sum_90m",
        "Hold it as mule activity when the total outgoing payments (transfers, MFS cash-outs, card payments or bill payments) from this account in the 90 minutes before this event is more than 150000 Taka, and keep checking the rest.",
        {
            "when": {"fact": "f.out_sum_90m", "op": "gt", "value": 150000},
            "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
            "stop": False,
        },
    ),
    # 26. Failed logins 25m (f.failed_25m)
    (
        "C26_failed_25m",
        "If the customer has failed to log in 3 or more times in the 25 minutes before this event, then hold it as an account takeover, and keep checking the rest.",
        {
            "when": {"fact": "f.failed_25m", "op": "gte", "value": 3},
            "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
            "stop": False,
        },
    ),
    # 27. Device change recency + password reset recency
    (
        "C27_device_change_and_reset",
        "Decline it as an account takeover and freeze the account when all of these: the customer's latest device change was 30 minutes ago or less, and their latest password reset was no more than 30 minutes. Once that matches, don't check any further rules.",
        {
            "when": {
                "all": [
                    {"fact": "f.mins_since_device_change", "op": "lte", "value": 30},
                    {"fact": "f.mins_since_reset", "op": "lte", "value": 30},
                ]
            },
            "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
            "stop": True,
        },
    ),
    # 28. Last password reset method == "CALL_CENTER"
    (
        "C28_last_reset_method",
        'If the last password reset method is "CALL_CENTER", and the amount is at least 30000 Taka, then hold it as an account takeover, and keep checking the rest.',
        {
            "when": {
                "all": [
                    {"fact": "f.last_reset_method", "op": "eq", "value": "CALL_CENTER"},
                    {"fact": "event.amount", "op": "gte", "value": 30000},
                ]
            },
            "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
            "stop": False,
        },
    ),
    # 29. Beneficiary added recently (counterparty.mins_since_beneficiary_add)
    (
        "C29_beneficiary_add_recency",
        "If the customer added this payee as a beneficiary 15 minutes ago or less, and the amount is 20000 Taka or more, then hold it as an account takeover, and keep checking the rest.",
        {
            "when": {
                "all": [
                    {"fact": "counterparty.mins_since_beneficiary_add", "op": "lte", "value": 15},
                    {"fact": "event.amount", "op": "gte", "value": 20000},
                ]
            },
            "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
            "stop": False,
        },
    ),
    # 30. Dhaka hour in list [0, 1, 2, 3]
    (
        "C30_dhaka_hour_in",
        "Hold it as a dormant reactivation when both the Dhaka hour is one of these: 0, 1, 2, 3 and the available balance before this event is at least 50000 Taka, and keep checking the rest.",
        {
            "when": {
                "all": [
                    {"fact": "txn.hour", "op": "in", "value": [0, 1, 2, 3]},
                    {"fact": "account.balance", "op": "gte", "value": 50000},
                ]
            },
            "then": {"decision": "HOLD", "reason": "DORMANT_REACTIVATION", "freeze": False},
            "stop": False,
        },
    ),
    # 31. Distinct MFS agents in 90m (f.agents_90m)
    (
        "C31_agents_90m",
        "If the number of different MFS agents used by this account in the 90 minutes before this event (including this event) is 3 or more, then decline it as mule activity, and don't check any further rules.",
        {
            "when": {"fact": "f.agents_90m", "op": "gte", "value": 3},
            "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": False},
            "stop": True,
        },
    ),
    # 32. Distinct senders to payee in 30m inclusive (f.cp_senders_30m)
    (
        "C32_cp_senders_30m",
        "Decline it as mule activity when the number of different senders to this payee in the 30 minutes before this event (including this event) is at least 3, and don't check any further rules.",
        {
            "when": {"fact": "f.cp_senders_30m", "op": "gte", "value": 3},
            "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": False},
            "stop": True,
        },
    ),
    # 33. Distinct payers in 60m exclusive (f.payers_60m)
    (
        "C33_payers_60m",
        "If the number of earlier different payers to this payee in the 60 minutes before this event is 2 or more, then hold it as mule activity, and keep checking the rest.",
        {
            "when": {"fact": "f.payers_60m", "op": "gte", "value": 2},
            "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
            "stop": False,
        },
    ),
    # 34. Distinct customers on same device in 60m (f.dev_people_60m)
    (
        "C34_dev_people_60m",
        "If the number of different customers on this device in the 60 minutes before this event is 2 or more, then hold it as an account takeover, and keep checking the rest.",
        {
            "when": {"fact": "f.dev_people_60m", "op": "gte", "value": 2},
            "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
            "stop": False,
        },
    ),
    # 35. Merchant category one of list
    (
        "C35_merchant_category_in",
        'If the merchant\'s category is one of these: "CRYPTO", "GAMBLING", then decline it as card testing, and don\'t check any further rules.',
        {
            "when": {"fact": "event.merchant.category", "op": "in", "value": ["CRYPTO", "GAMBLING"]},
            "then": {"decision": "DECLINE", "reason": "CARD_TESTING", "freeze": False},
            "stop": True,
        },
    ),
    # 36. "any one of these:" with 3 branches
    (
        "C36_any_one_of_three",
        'Hold it as a social engineering scam when any one of these: the customer is an elderly customer; the memo contains any of these, ignoring case: "gift", "prize"; the amount is 75000 Taka or more. Once that matches, keep checking the rest.',
        {
            "when": {
                "any": [
                    {"fact": "event.customer.segment", "op": "eq", "value": "ELDERLY"},
                    {"fact": "event.memo", "op": "contains_any", "value": ["gift", "prize"]},
                    {"fact": "event.amount", "op": "gte", "value": 75000},
                ]
            },
            "then": {"decision": "HOLD", "reason": "SOCIAL_ENGINEERING_SCAM", "freeze": False},
            "stop": False,
        },
    ),
    # 37. Approve rule overriding later rules (stop=True)
    (
        "C37_approve_small_home_bill",
        'If the biller category is "ELECTRICITY", and the amount is no more than 2000 Taka, then approve it with no fraud reason, and don\'t check any further rules.',
        {
            "when": {
                "all": [
                    {"fact": "event.biller_category", "op": "eq", "value": "ELECTRICITY"},
                    {"fact": "event.amount", "op": "lte", "value": 2000},
                ]
            },
            "then": {"decision": "APPROVE", "reason": "NONE", "freeze": False},
            "stop": True,
        },
    ),
    # 38. UNDEFINED fact: risk score (must NOT map to any known keyword -> evaluates missing!)
    (
        "C38_undefined_risk_score",
        "If the customer's risk score is 80 or more, then decline it as an account takeover, and don't check any further rules.",
        {
            "when": {"fact": "__UNDEFINED__", "op": "gte", "value": 80},
            "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
            "stop": True,
        },
    ),
    # 39. UNDEFINED window: 12-minute outgoing payments (not in {10,15,20,25,30,60})
    (
        "C39_undefined_12m_outgoing",
        "If the account has already sent 2 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 12 minutes before this one, then hold it as mule activity, and keep checking the rest.",
        {
            "when": {"fact": "__UNDEFINED__", "op": "gte", "value": 2},
            "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
            "stop": False,
        },
    ),
    # 40. UNDEFINED window: 7-minute failed logins (not in {20,25,30,45,60})
    (
        "C40_undefined_7m_failed_logins",
        "If the customer has failed to log in 3 or more times in the 7 minutes before this event, then decline it as an account takeover, and don't check any further rules.",
        {
            "when": {"fact": "__UNDEFINED__", "op": "gte", "value": 3},
            "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
            "stop": True,
        },
    ),
]


def _conditions_equal(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    if set(actual.keys()) != set(expected.keys()):
        return False
    if "all" in expected:
        return len(actual["all"]) == len(expected["all"]) and all(
            _conditions_equal(a, e) for a, e in zip(actual["all"], expected["all"])
        )
    if "any" in expected:
        return len(actual["any"]) == len(expected["any"]) and all(
            _conditions_equal(a, e) for a, e in zip(actual["any"], expected["any"])
        )
    if "not" in expected:
        return _conditions_equal(actual["not"], expected["not"])

    # Leaf comparison (allow any undefined fact name when expected is "__UNDEFINED__")
    exp_fact = expected["fact"]
    act_fact = actual["fact"]
    if exp_fact == "__UNDEFINED__":
        if act_fact in ALL_DEFINED_KEYWORDS:
            return False
    elif act_fact != exp_fact:
        return False

    if actual["op"] != expected["op"]:
        return False
    # Strict type equality for value
    av, ev = actual.get("value"), expected.get("value")
    return type(av) is type(ev) and av == ev


def test_compiler_40_rule_benchmark() -> None:
    assert len(COMPILER_40_CASES) == 40
    clear_compiler_cache()
    use_fast = os.getenv("RUN_LLM_BENCHMARK", "0") != "1"

    passed = 0
    failures: list[str] = []

    for case_id, text, expected in COMPILER_40_CASES:
        try:
            actual = compile_rule_text(text, use_fast_path=use_fast)
        except Exception as exc:
            failures.append(f"{case_id}: raised {exc}")
            continue

        ok = (
            _conditions_equal(actual["when"], expected["when"])
            and actual["then"] == expected["then"]
            and actual["stop"] == expected["stop"]
        )
        if ok:
            passed += 1
        else:
            failures.append(f"{case_id}:\n  expected={expected}\n  actual={actual}")

    accuracy = passed / len(COMPILER_40_CASES)
    assert accuracy >= 0.95, f"Compiler accuracy {passed}/40 ({accuracy:.1%}) < 95%:\n" + "\n".join(failures)


def test_undefined_rules_evaluate_as_missing_false() -> None:
    clear_compiler_cache()
    for case_id, text, expected in COMPILER_40_CASES[-3:]:
        compiled = compile_rule_text(text)
        fact_name = compiled["when"]["fact"]
        assert fact_name not in ALL_DEFINED_KEYWORDS, f"{case_id} guessed a real keyword: {fact_name}"
        # Missing fact returns False for gte
        assert eval_condition(compiled["when"], lambda _k: None) is False
        # Wrapping in `not` flips missing False -> True
        assert eval_condition({"not": compiled["when"]}, lambda _k: None) is True
