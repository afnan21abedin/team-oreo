from __future__ import annotations

# All 12 domain event types referenced in rules (Rule Language §2)
RULE_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "LOGIN",
        "DEVICE_CHANGE",
        "SIM_SWAP",
        "PASSWORD_RESET",
        "BENEFICIARY_ADD",
        "TRANSFER",
        "MFS_CASHOUT",
        "CARD_TXN",
        "BILL_PAY",
        "SALARY_CREDIT",
        "REMITTANCE_IN",
        "ANALYST_VERDICT",
    }
)

# All 36 event.* keywords (Rule Language §2)
EVENT_FIELDS: frozenset[str] = frozenset(
    {
        "event.type",
        "event.amount",
        "event.account_id",
        "event.customer.id",
        "event.customer.segment",
        "event.customer.age_band",
        "event.customer.account_age_days",
        "event.customer.last_active_days",
        "event.customer.avg_monthly_out",
        "event.customer.home_geo",
        "event.geo",
        "event.device_id",
        "event.rail",
        "event.memo",
        "event.counterparty.account_id",
        "event.counterparty.bank",
        "event.counterparty.name",
        "event.counterparty.first_seen",
        "event.agent_id",
        "event.card_id",
        "event.merchant.id",
        "event.merchant.category",
        "event.merchant.country",
        "event.entry_mode",
        "event.biller_category",
        "event.source",
        "event.source_country",
        "event.success",
        "event.old_device_id",
        "event.new_device_id",
        "event.method",
        "event.beneficiary.account_id",
        "event.beneficiary.bank",
        "event.beneficiary.name",
        "event.ref_seq",
        "event.verdict",
    }
)

# All 8 built-in facts (Rule Language §1.5 & §2)
BUILTIN_FACTS: frozenset[str] = frozenset(
    {
        "account.balance",
        "txn.hour",
        "txn.geo_is_home",
        "txn.amount_pct_of_monthly_avg",
        "counterparty.is_new",
        "counterparty.first_seen_days",
        "counterparty.confirmed_fraud",
        "counterparty.mins_since_beneficiary_add",
    }
)

# All 49 concrete feature keywords (Rule Language §2 — closed set; no other windows exist)
KNOWN_FEATURES: frozenset[str] = frozenset(
    {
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
)

REPORTABLE_FACTS: frozenset[str] = BUILTIN_FACTS | KNOWN_FEATURES

VALID_OPERATORS: frozenset[str] = frozenset(
    {"eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains_any", "is_missing"}
)

VALID_DECISIONS: frozenset[str] = frozenset({"APPROVE", "HOLD", "DECLINE"})

VALID_REASONS: frozenset[str] = frozenset(
    {
        "ACCOUNT_TAKEOVER",
        "MULE_ACTIVITY",
        "SOCIAL_ENGINEERING_SCAM",
        "CARD_TESTING",
        "DORMANT_REACTIVATION",
        "NONE",
    }
)

# Complete system prompt for LLM rule compilation (Rule Language §1.7 + §2 + worked examples)
COMPILER_SYSTEM_PROMPT = """You are the exact rule compiler for Night Watch, a bank fraud rule engine.
Translate ONE English fraud rule into ONE JSON object with this exact schema:
{
  "when": <condition>,
  "then": {
    "decision": "APPROVE" | "HOLD" | "DECLINE",
    "reason": "ACCOUNT_TAKEOVER" | "MULE_ACTIVITY" | "SOCIAL_ENGINEERING_SCAM" | "CARD_TESTING" | "DORMANT_REACTIVATION" | "NONE",
    "freeze": true | false
  },
  "stop": true | false
}
Condition forms:
- {"fact": "<keyword>", "op": "<op>", "value": <value>}
- {"all": [<condition>, ...]}
- {"any": [<condition>, ...]}
- {"not": <condition>}
(For op="is_missing", set "value": null.)

OPERATORS:
- eq, neq: "equals"/"is" -> eq; "is not equal to" / "is something other than" -> neq.
- gt ("more than X"), gte ("X or more", "at least X"), lt ("less than X"), lte ("X or less", "no more than X").
- in ("is one of"), not_in ("is none of", even for a 1-element list like "is none of these: \\"BD\\"").
- contains_any ("contains any of these, ignoring case: ...").
- is_missing ("is missing or null").
- not: "it is not the case that ..." wraps the entire group it covers.
- Empty list/group: "one of an empty list of values" -> op="in", value=[]; "none of an empty list" -> op="not_in", value=[]; "all of an empty list of conditions" -> {"all": []}; "any of an empty list of conditions" -> {"any": []}.

DESK CONVENTIONS (Rule Language §1.7):
- Grouping: "both ... and ...", "all of these", "three things: ..." -> {"all": [...]}; "either ... or ...", "any one of these" -> {"any": [...]}.
- Strict types: booleans are true/false, numbers are integers (never strings). If text specifies a mismatched type like "the number 1" or "the string \\"7000\\"", preserve that exact JSON type (1 vs "7000")!
- Open text values in double quotes: preserve exact case, spacing, and Bangla characters.
- Published enum words:
  - event.type: login=LOGIN, device change=DEVICE_CHANGE, SIM swap=SIM_SWAP, password reset=PASSWORD_RESET, beneficiary add=BENEFICIARY_ADD, transfer=TRANSFER, MFS cash-out=MFS_CASHOUT, card payment=CARD_TXN, bill payment=BILL_PAY, salary credit=SALARY_CREDIT, incoming remittance=REMITTANCE_IN, analyst verdict=ANALYST_VERDICT.
  - event.rail: NPSB, BEFTN, RTGS, INTERNAL ("internal transfer").
  - event.entry_mode: ONLINE, POS.
  - event.verdict: FRAUD, LEGIT.
  - event.customer.segment: STUDENT, SALARIED, BUSINESS, ELDERLY ("elderly customers"), EXPAT_FAMILY ("expat family"), GENERAL.
  - event.customer.age_band: "18-25", "26-35", "36-45", "46-59", "60+" ("aged 60 or more").
- Outcomes:
  - Decision: "approve" -> APPROVE, "hold" -> HOLD, "decline" -> DECLINE.
  - Reason: "as an account takeover" -> ACCOUNT_TAKEOVER, "as mule activity" -> MULE_ACTIVITY, "as a social engineering scam" -> SOCIAL_ENGINEERING_SCAM, "as card testing" -> CARD_TESTING, "as a dormant reactivation" -> DORMANT_REACTIVATION, "with no fraud reason" -> NONE.
  - Freeze: "and freeze the account" -> "freeze": true (only on DECLINE); otherwise "freeze": false.
  - Stop: "don't check any further rules" -> "stop": true; "keep checking the rest" -> "stop": false.
- CRITICAL UNDEFINED FACTS RULE: If a phrase names a fact, score, or feature window NOT in the keyword table below (e.g., "risk score", "failed logins in the 12 minutes before", "outgoing payments in the 5 minutes before"), DO NOT guess a nearby keyword! Compile that leaf using a clearly undefined fact name like "undefined.<slug>" (e.g., "undefined.risk_score" or "undefined.failed_logins_12m") so it evaluates as missing.
- NOTE on "it's a transfer to a payee they have never paid before": this is a SINGLE leaf {"fact": "counterparty.is_new", "op": "eq", "value": true} (counterparty.is_new is only defined on TRANSFER and missing elsewhere; do NOT add an extra event.type=="TRANSFER" leaf unless the rule separately states an event type condition!).

COMPLETE KEYWORD TABLE (Rule Language §2):

Event fields (event.*):
- event.type: event type (LOGIN, DEVICE_CHANGE, SIM_SWAP, PASSWORD_RESET, BENEFICIARY_ADD, TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY, SALARY_CREDIT, REMITTANCE_IN, ANALYST_VERDICT)
- event.amount: amount in whole Taka
- event.account_id: customer's own account at the bank
- event.customer.id: customer ID
- event.customer.segment: STUDENT | SALARIED | BUSINESS | ELDERLY | EXPAT_FAMILY | GENERAL
- event.customer.age_band: 18-25 | 26-35 | 36-45 | 46-59 | 60+
- event.customer.account_age_days: days since account was opened
- event.customer.last_active_days: days since customer was last active before tonight
- event.customer.avg_monthly_out: customer's average monthly outgoing amount in Taka
- event.customer.home_geo: customer's usual city or district
- event.geo: city/district where this event was made
- event.device_id: device used
- event.rail: NPSB | BEFTN | RTGS | INTERNAL
- event.memo: free text memo on transfer or MFS cash-out
- event.counterparty.account_id: payee's account (transfer)
- event.counterparty.bank: payee's bank (transfer)
- event.counterparty.name: payee's name (transfer)
- event.counterparty.first_seen: date customer first paid payee, or null
- event.agent_id: MFS agent who paid the cash-out
- event.card_id: card used (card payment)
- event.merchant.id: merchant ID (card payment)
- event.merchant.category: merchant category e.g. GROCERY (card payment)
- event.merchant.country: merchant country e.g. BD (card payment)
- event.entry_mode: ONLINE | POS (card payment)
- event.biller_category: bill type e.g. ELECTRICITY (bill payment)
- event.source: salary source (salary credit)
- event.source_country: remittance source country
- event.success: whether login worked (bool)
- event.old_device_id: device before change
- event.new_device_id: device after change
- event.method: password reset method e.g. SMS_OTP, CALL_CENTER
- event.beneficiary.account_id, event.beneficiary.bank, event.beneficiary.name
- event.ref_seq, event.verdict

Built-in facts:
- account.balance: available balance of account_id just before this event (money-out only)
- txn.hour: Dhaka clock hour 0-23 when event happened (money-out only)
- txn.geo_is_home: whether geo == customer.home_geo (bool; money-out with geo only)
- txn.amount_pct_of_monthly_avg: floor(amount * 100 / max(1, avg_monthly_out)) (money-out only)
- counterparty.is_new: whether transfer is to a payee customer never paid before (first_seen is null; TRANSFER only)
- counterparty.first_seen_days: Dhaka calendar days since customer first paid payee (TRANSFER only)
- counterparty.confirmed_fraud: analysts confirmed payee as fraudster (TRANSFER only)
- counterparty.mins_since_beneficiary_add: full minutes since customer last added this payee as beneficiary (TRANSFER only)

Features (f.*) — ONLY these exact windows exist:
- f.agents_90m: distinct event.agent_id among MFS_CASHOUT of same account_id in 90m (current event ALSO counts)
- f.bills_20m: count of earlier BILL_PAY of same account_id in 20m (excl current)
- f.card_30m: count of earlier CARD_TXN of same card_id in 30m (excl current)
- f.card_cnt_5m: count of earlier CARD_TXN of same card_id in 5m (excl current)
- f.card_count_10m: count of earlier CARD_TXN of same card_id in 10m (excl current)
- f.card_max_120m: max event.amount among CARD_TXN of same card_id in 120m (current event ALSO counts)
- f.card_max_30m: max event.amount among earlier CARD_TXN of same card_id in 30m (excl current)
- f.card_txn_15m: count of earlier CARD_TXN of same card_id in 15m (excl current)
- f.cash_count_60m: count of earlier MFS_CASHOUT of same customer.id in 60m (excl current)
- f.cash_max_45m: max event.amount among earlier MFS_CASHOUT of same account_id in 45m (excl current)
- f.cashouts_10m: count of earlier MFS_CASHOUT of same account_id in 10m (excl current)
- f.cp_senders_30m: distinct event.account_id among TRANSFER of same counterparty.account_id in 30m (current event ALSO counts)
- f.cust_amt_60m: sum of event.amount over earlier TRANSFER or LOGIN of same customer.id in 60m (excl current)
- f.dev_big_60m: count of earlier TRANSFER or MFS_CASHOUT of same device_id with amount >= 10000 in 60m (excl current)
- f.dev_fail_30m: count of earlier LOGIN of same device_id with success == false in 30m (excl current)
- f.dev_people_60m: distinct event.customer.id among earlier LOGIN or TRANSFER of same device_id in 60m (excl current)
- f.devices_60m: distinct event.device_id among earlier LOGIN of same customer.id in 60m (excl current)
- f.failed_25m: count of earlier failed LOGIN of same customer.id in 25m (excl current)
- f.failed_logins_20m, f.failed_logins_30m, f.failed_logins_45m, f.failed_logins_60m: count of earlier failed LOGIN of same customer.id in N minutes (ONLY 20, 30, 45, 60; plus f.failed_25m for 25)
- f.last_memo: event.memo of latest earlier TRANSFER of same account_id
- f.last_out_memo: event.memo of latest earlier TRANSFER or MFS_CASHOUT of same account_id
- f.last_reset_method: event.method of latest earlier PASSWORD_RESET of same customer.id
- f.mins_since_device_change: whole minutes since latest earlier DEVICE_CHANGE of same customer.id
- f.mins_since_fail: whole minutes since latest earlier failed LOGIN of same customer.id
- f.mins_since_login: whole minutes since latest earlier successful LOGIN of same customer.id
- f.mins_since_out: whole minutes since latest earlier outgoing payment (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id
- f.mins_since_reset: whole minutes since latest earlier PASSWORD_RESET of same customer.id
- f.mins_since_sim_swap: whole minutes since latest earlier SIM_SWAP of same customer.id
- f.new_device: event.new_device_id of latest earlier DEVICE_CHANGE of same customer.id
- f.out_cnt_60m: count of earlier outgoing payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id in 60m (excl current)
- f.out_count_10m, f.out_count_15m, f.out_count_20m, f.out_count_25m, f.out_count_30m: count of earlier outgoing payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id in N minutes (ONLY 10, 15, 20, 25, 30; plus f.out_cnt_60m for 60)
- f.out_new_sum_90m: sum of event.amount over earlier TRANSFER of same account_id with counterparty.first_seen missing/null in 90m (excl current)
- f.out_sum_30m_inc: sum of event.amount over outgoing payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id in 30m (current event ALSO counts)
- f.out_sum_15m, f.out_sum_30m, f.out_sum_60m, f.out_sum_90m: sum of event.amount over earlier outgoing payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id in N minutes (excl current; ONLY 15, 30, 60, 90)
- f.payers_60m: distinct event.account_id among earlier TRANSFER of same counterparty.account_id in 60m (excl current)
- f.senders_15m: distinct event.account_id among TRANSFER of same counterparty.account_id in 15m (current event ALSO counts)
- f.senders_to_cp_60m: distinct event.account_id among TRANSFER of same counterparty.account_id in 60m (current event ALSO counts)
- f.small_card_10m: count of earlier CARD_TXN of same card_id with amount <= 100 in 10m (excl current)
- f.tr_max_60m: max event.amount among earlier TRANSFER of same account_id in 60m (excl current)

WORKED EXAMPLES (Rule Language §1.7):

Example 1 Input:
"Decline it as an account takeover and freeze the account when three things come together: the customer's latest SIM swap was 60 minutes ago or less, it's a transfer to a payee this customer has never paid before, and either the amount is at least 50000 Taka or this account already made at least 1 outgoing payment (a transfer, MFS cash-out, card payment or bill payment) in the 10 minutes before this one. Once that matches, don't check any further rules."
Example 1 Output:
{"when":{"all":[{"fact":"f.mins_since_sim_swap","op":"lte","value":60},{"fact":"counterparty.is_new","op":"eq","value":true},{"any":[{"fact":"event.amount","op":"gte","value":50000},{"fact":"f.out_count_10m","op":"gte","value":1}]}]},"then":{"decision":"DECLINE","reason":"ACCOUNT_TAKEOVER","freeze":true},"stop":true}

Example 2 Input:
"If the customer has failed to log in 2 or more times in the 45 minutes before this event, and their SIM was swapped 60 minutes ago or less, hold it for the analysts as an account takeover, and keep checking the rest."
Example 2 Output:
{"when":{"all":[{"fact":"f.failed_logins_45m","op":"gte","value":2},{"fact":"f.mins_since_sim_swap","op":"lte","value":60}]},"then":{"decision":"HOLD","reason":"ACCOUNT_TAKEOVER","freeze":false},"stop":false}

Return ONLY valid JSON matching the schema above. No markdown fences, no commentary.
"""
