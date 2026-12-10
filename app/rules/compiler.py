from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable

import httpx

from app.rules.keywords import (
    COMPILER_SYSTEM_PROMPT,
    VALID_DECISIONS,
    VALID_OPERATORS,
    VALID_REASONS,
)


class CompilationError(Exception):
    """Raised when a ruleset cannot be compiled into valid rules."""


@dataclass(frozen=True)
class CompiledRule:
    id: str
    priority: int
    enabled: bool
    when: dict[str, Any]
    decision: str
    reason: str
    freeze: bool
    stop: bool

    def to_canonical_dict(self) -> dict[str, Any]:
        then_obj: dict[str, Any] = {
            "decision": self.decision,
            "reason": self.reason,
        }
        if self.freeze:
            then_obj["freeze"] = True
        return {
            "id": self.id,
            "when": self.when,
            "then": then_obj,
            "stop": self.stop,
        }


@dataclass(frozen=True)
class CompiledRuleset:
    version: str
    default_decision: str
    default_reason: str
    rules: tuple[CompiledRule, ...]


# Callable signature for injectable LLM backend: (rule_text, timeout_seconds) -> raw_json_text
LLMTranslator = Callable[[str, float], str]

_CACHE_LOCK = threading.Lock()
_RULE_CACHE: dict[str, dict[str, Any]] = {}


def clear_compiler_cache() -> None:
    with _CACHE_LOCK:
        _RULE_CACHE.clear()


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_condition(node: Any, depth: int = 0) -> dict[str, Any]:
    if depth > 6 or not isinstance(node, dict):
        raise CompilationError("Invalid condition node or nesting depth exceeded")

    keys = set(node.keys())
    if keys == {"all"}:
        children = node["all"]
        if not isinstance(children, list):
            raise CompilationError("'all' must be a list")
        return {"all": [_validate_condition(c, depth + 1) for c in children]}

    if keys == {"any"}:
        children = node["any"]
        if not isinstance(children, list):
            raise CompilationError("'any' must be a list")
        return {"any": [_validate_condition(c, depth + 1) for c in children]}

    if keys == {"not"}:
        return {"not": _validate_condition(node["not"], depth + 1)}

    if "fact" in node and "op" in node and keys.issubset({"fact", "op", "value"}):
        fact = node["fact"]
        op = node["op"]
        if not isinstance(fact, str) or not fact.strip():
            raise CompilationError("Leaf 'fact' must be a non-empty string")
        if not isinstance(op, str) or op not in VALID_OPERATORS:
            raise CompilationError(f"Unknown operator: {op!r}")

        value = node.get("value")
        if op == "is_missing":
            return {"fact": fact, "op": op, "value": None}
        if "value" not in node:
            raise CompilationError(f"Operator {op!r} requires 'value'")
        if op in {"gt", "gte", "lt", "lte"}:
            if not _is_strict_int(value):
                raise CompilationError(f"Operator {op!r} requires integer value")
        elif op in {"in", "not_in"}:
            if not isinstance(value, list):
                raise CompilationError(f"Operator {op!r} requires list value")
            for item in value:
                if item is not None and not isinstance(item, (str, int, bool)):
                    raise CompilationError("List element must be scalar JSON")
        elif op == "contains_any":
            if not isinstance(value, list) or not all(isinstance(s, str) for s in value):
                raise CompilationError("contains_any requires list of strings")
        elif op in {"eq", "neq"}:
            if value is not None and not isinstance(value, (str, int, bool)):
                raise CompilationError(f"Operator {op!r} requires scalar JSON value")

        return {"fact": fact, "op": op, "value": value}

    raise CompilationError(f"Unrecognized condition structure: {sorted(keys)}")


def validate_compiled_payload(data: Any) -> dict[str, Any]:
    """Strictly validate one compiled rule JSON object {when, then, stop}."""
    if not isinstance(data, dict):
        raise CompilationError("Compiled rule must be a JSON object")

    if "when" not in data or "then" not in data or "stop" not in data:
        raise CompilationError("Compiled rule missing required keys (when, then, stop)")

    when = _validate_condition(data["when"], depth=0)

    then = data["then"]
    if not isinstance(then, dict):
        raise CompilationError("'then' must be an object")

    decision = then.get("decision")
    reason = then.get("reason")
    freeze = then.get("freeze", False)

    if not isinstance(decision, str) or decision not in VALID_DECISIONS:
        raise CompilationError(f"Invalid decision: {decision!r}")
    if not isinstance(reason, str) or reason not in VALID_REASONS:
        raise CompilationError(f"Invalid reason: {reason!r}")
    if not isinstance(freeze, bool):
        raise CompilationError("'freeze' must be a boolean")
    if freeze and decision != "DECLINE":
        raise CompilationError("'freeze' is only valid on DECLINE rules")

    stop = data["stop"]
    if not isinstance(stop, bool):
        raise CompilationError("'stop' must be a boolean")

    return {
        "when": when,
        "then": {"decision": decision, "reason": reason, "freeze": freeze},
        "stop": stop,
    }


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        # Fallback: extract outermost {...} block if model added prose
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise CompilationError(f"Invalid JSON from LLM: {exc}") from exc
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc2:
            raise CompilationError(f"Invalid JSON from LLM: {exc2}") from exc2
    if not isinstance(parsed, dict):
        raise CompilationError("LLM output was not a JSON object")
    return parsed


# ---------------------------------------------------------------------------
# Deterministic fast-path for regular desk sentences (§1.7)
# Only returns a compiled payload when 100% of the sentence is parsed cleanly;
# otherwise returns None so the LLM handles it.
# ---------------------------------------------------------------------------

_REASON_MAP: dict[str, str] = {
    "as an account takeover": "ACCOUNT_TAKEOVER",
    "as account takeover": "ACCOUNT_TAKEOVER",
    "as mule activity": "MULE_ACTIVITY",
    "as a social engineering scam": "SOCIAL_ENGINEERING_SCAM",
    "as social engineering scam": "SOCIAL_ENGINEERING_SCAM",
    "as card testing": "CARD_TESTING",
    "as a dormant reactivation": "DORMANT_REACTIVATION",
    "as dormant reactivation": "DORMANT_REACTIVATION",
    "with no fraud reason": "NONE",
}

_VALID_OUT_COUNT_WINDOWS: dict[int, str] = {
    10: "f.out_count_10m",
    15: "f.out_count_15m",
    20: "f.out_count_20m",
    25: "f.out_count_25m",
    30: "f.out_count_30m",
    60: "f.out_cnt_60m",
}

_VALID_FAILED_LOGIN_WINDOWS: dict[int, str] = {
    20: "f.failed_logins_20m",
    25: "f.failed_25m",
    30: "f.failed_logins_30m",
    45: "f.failed_logins_45m",
    60: "f.failed_logins_60m",
}


def _parse_numeric_bound(expr: str) -> tuple[str, int] | None:
    s = expr.strip()
    unit = r"(?:Taka|minutes|times|days)"
    m = re.fullmatch(rf"(-?\d+)(?:\s+{unit})?\s+or\s+more(?:\s+{unit})?", s, re.I)
    if m:
        return "gte", int(m.group(1))
    m = re.fullmatch(rf"at\s+least\s+(-?\d+)(?:\s+{unit})?", s, re.I)
    if m:
        return "gte", int(m.group(1))
    m = re.fullmatch(rf"(-?\d+)(?:\s+{unit})?\s+(?:ago\s+)?or\s+less(?:\s+{unit})?", s, re.I)
    if m:
        return "lte", int(m.group(1))
    m = re.fullmatch(rf"no\s+more\s+than\s+(-?\d+)(?:\s+{unit})?", s, re.I)
    if m:
        return "lte", int(m.group(1))
    m = re.fullmatch(rf"more\s+than\s+(-?\d+)(?:\s+{unit})?", s, re.I)
    if m:
        return "gt", int(m.group(1))
    m = re.fullmatch(rf"less\s+than\s+(-?\d+)(?:\s+{unit})?", s, re.I)
    if m:
        return "lt", int(m.group(1))
    return None


def _parse_atomic_clause(clause: str) -> dict[str, Any] | None:
    s = clause.strip().rstrip(".,;")
    s = re.sub(r"^(?:and|or)\s+", "", s, flags=re.I).strip()

    # 1. SIM swap recency: f.mins_since_sim_swap
    m = re.fullmatch(
        r"(?:the\s+customer'?s\s+(?:latest\s+)?|their\s+(?:latest\s+)?)SIM\s+(?:was\s+swapped|swap\s+was)\s+(.+)",
        s,
        re.I,
    )
    if m:
        bound = _parse_numeric_bound(m.group(1))
        if bound:
            return {"fact": "f.mins_since_sim_swap", "op": bound[0], "value": bound[1]}

    # 2. New payee transfer: counterparty.is_new == true
    if re.fullmatch(
        r"it'?s\s+a\s+transfer\s+to\s+a\s+payee\s+(?:they\s+have|this\s+customer\s+has|the\s+customer\s+has)\s+never\s+paid\s+before",
        s,
        re.I,
    ):
        return {"fact": "counterparty.is_new", "op": "eq", "value": True}

    # 3. Amount comparison: event.amount
    m = re.fullmatch(r"(?:the\s+)?amount\s+is\s+(.+)", s, re.I)
    if m:
        bound = _parse_numeric_bound(m.group(1))
        if bound:
            return {"fact": "event.amount", "op": bound[0], "value": bound[1]}

    # 4. Outgoing payment count in window: f.out_count_{N}m / f.out_cnt_60m
    m = re.fullmatch(
        r"(?:the|this)\s+account\s+(?:has\s+already\s+sent|already\s+made)\s+(.+?)\s+outgoing\s+payments?\s*\([^)]+\)\s+in\s+the\s+(\d+)\s+minutes\s+before\s+this\s+(?:one|event)",
        s,
        re.I,
    )
    if m:
        bound = _parse_numeric_bound(m.group(1))
        window = int(m.group(2))
        if bound:
            fact = _VALID_OUT_COUNT_WINDOWS.get(window, f"undefined.out_count_{window}m")
            return {"fact": fact, "op": bound[0], "value": bound[1]}

    # 5. Failed logins in window: f.failed_logins_{N}m / f.failed_25m
    m = re.fullmatch(
        r"(?:the\s+customer|they)\s+has\s+failed\s+to\s+log\s+in\s+(.+?)\s+in\s+the\s+(\d+)\s+minutes\s+before\s+this\s+(?:one|event)",
        s,
        re.I,
    )
    if m:
        bound = _parse_numeric_bound(m.group(1))
        window = int(m.group(2))
        if bound:
            fact = _VALID_FAILED_LOGIN_WINDOWS.get(window, f"undefined.failed_logins_{window}m")
            return {"fact": fact, "op": bound[0], "value": bound[1]}

    return None


def _parse_condition_clause(cond_text: str) -> dict[str, Any] | None:
    s = cond_text.strip().rstrip(".,;")

    # Strip leading "three things come together:" / "all of these:"
    m_list = re.match(
        r"^(?:(?:two|three|four|five|\d+)\s+things\s+come\s+together|all\s+of\s+these)\s*:\s*(.+)$",
        s,
        re.I,
    )
    if m_list:
        s = m_list.group(1).strip()

    # Check "either X or Y" at this level (avoid splitting on "or more" / "or less"
    # and ignore "or" inside parenthetical lists like "(transfers, ... or bill payments)")
    if re.match(r"^either\s+", s, re.I):
        inner = re.sub(r"^either\s+", "", s, count=1, flags=re.I)
        depth = 0
        split_idx: int | None = None
        i = 0
        while i < len(inner):
            ch = inner[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif depth == 0:
                m_or = re.match(r"\s+or\s+(?!(?:more|less)\b)", inner[i:], re.I)
                if m_or:
                    split_idx = i
                    sep_len = m_or.end()
                    break
            i += 1
        if split_idx is not None:
            left = _parse_atomic_clause(inner[:split_idx])
            right = _parse_atomic_clause(inner[split_idx + sep_len :])
            if left and right:
                return {"any": [left, right]}
        return None

    # Handle "... and on top of both of those <tail>"
    m_ontop = re.match(r"^(.+?),\s*and\s+on\s+top\s+of\s+both\s+of\s+those\s+(.+)$", s, re.I)
    if m_ontop:
        head_cond = _parse_condition_clause(m_ontop.group(1))
        tail_cond = _parse_condition_clause(m_ontop.group(2))
        if head_cond and tail_cond:
            children = head_cond["all"] if list(head_cond.keys()) == ["all"] else [head_cond]
            return {"all": [*children, tail_cond]}
        return None

    # Split comma-separated conjunctions outside parentheses
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())

    if len(parts) > 1:
        parsed_children: list[dict[str, Any]] = []
        for part in parts:
            cleaned = re.sub(r"^and\s+", "", part, flags=re.I).strip()
            child = _parse_condition_clause(cleaned)
            if child is None:
                return None
            parsed_children.append(child)
        return {"all": parsed_children}

    return _parse_atomic_clause(s)


def _parse_outcome_fragment(outcome_text: str) -> tuple[str, str, bool] | None:
    s = outcome_text.strip().rstrip(".,;")
    m_dec = re.search(r"\b(approve|hold|decline)\s+it\b", s, re.I)
    if not m_dec:
        return None
    decision = m_dec.group(1).upper()

    reason: str | None = None
    lower = s.lower()
    for phrase, code in _REASON_MAP.items():
        if phrase in lower:
            reason = code
            break
    if reason is None:
        return None

    freeze = "freeze the account" in lower
    if freeze and decision != "DECLINE":
        return None
    return decision, reason, freeze


def try_fast_compile(text: str) -> dict[str, Any] | None:
    """Deterministic fast-path parser for regular §1.7 rule shapes.

    Returns a validated {when, then, stop} dict on exact match, else None.
    """
    raw = text.strip()
    lower = raw.lower()

    # Determine stop flag (always explicitly stated per §1.7)
    if "don't check any further rules" in lower:
        stop = True
    elif "keep checking the rest" in lower:
        stop = False
    else:
        return None

    # Strip trailing stop sentence / clause cleanly
    body = re.sub(
        r"(?:\.\s*Once\s+that\s+matches,\s*|,\s*and\s+|\s+and\s+)"
        r"(?:don't\s+check\s+any\s+further\s+rules|keep\s+checking\s+the\s+rest)\.?\s*$",
        "",
        raw,
        flags=re.I,
    ).strip()

    cond_text: str | None = None
    outcome_text: str | None = None

    # Pattern A: "If <cond>, [then] <outcome>"
    if re.match(r"^If\s+", body, re.I):
        m_out = re.search(
            r",\s*(?:then\s+)?((?:approve|hold|decline)\s+it\b.+)$",
            body,
            re.I,
        )
        if m_out:
            cond_text = body[3 : m_out.start()].strip()
            outcome_text = m_out.group(1).strip()
    else:
        # Pattern B: "<outcome> when <cond>"
        m_when = re.search(r"\s+when\s+(.+)$", body, re.I)
        if m_when:
            outcome_text = body[: m_when.start()].strip()
            cond_text = m_when.group(1).strip()

    if not cond_text or not outcome_text:
        return None

    parsed_outcome = _parse_outcome_fragment(outcome_text)
    if parsed_outcome is None:
        return None
    decision, reason, freeze = parsed_outcome

    when = _parse_condition_clause(cond_text)
    if when is None:
        return None

    return validate_compiled_payload(
        {
            "when": when,
            "then": {"decision": decision, "reason": reason, "freeze": freeze},
            "stop": stop,
        }
    )


# ---------------------------------------------------------------------------
# Multi-provider LLM client (pure httpx, temperature=0, JSON output)
# ---------------------------------------------------------------------------

def _call_llm_api(prompt_text: str, timeout_seconds: float, retry_hint: str | None = None) -> str:
    """Call configured LLM API synchronously via httpx within timeout_seconds."""
    user_msg = f"Rule text:\n{prompt_text}"
    if retry_hint:
        user_msg += f"\n\nPrevious output was invalid ({retry_hint}). Return ONLY valid JSON matching the schema."

    provider = os.getenv("NIGHT_WATCH_LLM_PROVIDER", "").strip().lower()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()

    # Auto-detect provider from standard env vars if not explicitly set
    if not provider:
        if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
            provider = "gemini"
        elif os.getenv("OPENAI_API_KEY") or api_key:
            provider = "openai"
        elif os.getenv("GROQ_API_KEY"):
            provider = "groq"
        elif os.getenv("OPENROUTER_API_KEY"):
            provider = "openrouter"
        elif os.getenv("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        else:
            raise CompilationError("No LLM API key configured in environment")

    timeout = max(0.5, timeout_seconds)

    if provider == "gemini":
        key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
        if not key:
            raise CompilationError("Missing GEMINI_API_KEY")
        gemini_model = model or "gemini-2.5-flash"
        url = (
            base_url
            or f"https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": COMPILER_SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
            },
        }
        resp = httpx.post(url, params={"key": key}, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]

    if provider == "anthropic":
        key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        if not key:
            raise CompilationError("Missing ANTHROPIC_API_KEY")
        url = base_url or "https://api.anthropic.com/v1/messages"
        anth_model = model or "claude-3-5-haiku-latest"
        resp = httpx.post(
            url,
            headers={
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": anth_model,
                "max_tokens": 1024,
                "temperature": 0,
                "system": COMPILER_SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": user_msg}],
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["content"][0]["text"]

    # OpenAI-compatible (openai, groq, openrouter, custom LLM_BASE_URL)
    if provider == "groq":
        key = api_key or os.getenv("GROQ_API_KEY", "")
        url = base_url or "https://api.groq.com/openai/v1/chat/completions"
        oai_model = model or "llama-3.3-70b-versatile"
    elif provider == "openrouter":
        key = api_key or os.getenv("OPENROUTER_API_KEY", "")
        url = base_url or "https://openrouter.ai/api/v1/chat/completions"
        oai_model = model or "openai/gpt-4o-mini"
    else:
        key = api_key or os.getenv("OPENAI_API_KEY", "")
        url = base_url or "https://api.openai.com/v1/chat/completions"
        oai_model = model or "gpt-4o-mini"

    if not key:
        raise CompilationError(f"Missing API key for provider {provider!r}")

    resp = httpx.post(
        url,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        json={
            "model": oai_model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": COMPILER_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def compile_rule_text(
    text: str,
    *,
    llm_translator: LLMTranslator | None = None,
    deadline: float | None = None,
    use_fast_path: bool = True,
) -> dict[str, Any]:
    """Compile a single English rule text to a validated {when, then, stop} dict.

    Uses sha256(text) cache, optional deterministic fast-path, then LLM with 1 retry.
    """
    digest = _text_hash(text)
    with _CACHE_LOCK:
        cached = _RULE_CACHE.get(digest)
        if cached is not None:
            return cached

    if use_fast_path and os.getenv("NIGHT_WATCH_LLM_ONLY", "0") != "1":
        fast = try_fast_compile(text)
        if fast is not None:
            with _CACHE_LOCK:
                _RULE_CACHE[digest] = fast
            return fast

    last_error: str | None = None
    for attempt in range(2):
        remaining = 4.5 if deadline is None else deadline - time.monotonic()
        if remaining <= 0.15:
            raise CompilationError("Compilation budget exceeded")
        try:
            if llm_translator is not None:
                raw_out = llm_translator(text, remaining)
            else:
                raw_out = _call_llm_api(text, remaining, retry_hint=last_error)
            parsed = _extract_json_object(raw_out)
            validated = validate_compiled_payload(parsed)
            with _CACHE_LOCK:
                _RULE_CACHE[digest] = validated
            return validated
        except Exception as exc:
            last_error = str(exc)
            if attempt == 1:
                raise CompilationError(f"Failed to compile rule after retry: {exc}") from exc

    raise CompilationError("Failed to compile rule")


def compile_ruleset(
    raw_ruleset: dict[str, Any],
    *,
    llm_translator: LLMTranslator | None = None,
    budget_seconds: float = 5.0,
    use_fast_path: bool = True,
) -> CompiledRuleset:
    """Compile all enabled rules of a ruleset concurrently within budget_seconds."""
    version = str(raw_ruleset.get("version", ""))
    default_obj = raw_ruleset.get("default") or {}
    default_decision = default_obj.get("decision", "APPROVE")
    default_reason = default_obj.get("reason", "NONE")
    raw_rules = raw_ruleset.get("rules") or []

    if default_decision not in VALID_DECISIONS or default_reason not in VALID_REASONS:
        raise CompilationError("Invalid ruleset default decision or reason")

    enabled_rules = [r for r in raw_rules if r.get("enabled", True)]
    if not enabled_rules:
        return CompiledRuleset(
            version=version,
            default_decision=default_decision,
            default_reason=default_reason,
            rules=(),
        )

    deadline = time.monotonic() + budget_seconds
    compiled_by_id: dict[str, CompiledRule] = {}

    def _compile_one(rule_obj: dict[str, Any]) -> CompiledRule:
        payload = compile_rule_text(
            rule_obj["text"],
            llm_translator=llm_translator,
            deadline=deadline,
            use_fast_path=use_fast_path,
        )
        return CompiledRule(
            id=rule_obj["id"],
            priority=rule_obj["priority"],
            enabled=True,
            when=payload["when"],
            decision=payload["then"]["decision"],
            reason=payload["then"]["reason"],
            freeze=payload["then"]["freeze"],
            stop=payload["stop"],
        )

    if len(enabled_rules) == 1:
        cr = _compile_one(enabled_rules[0])
        compiled_by_id[cr.id] = cr
    else:
        max_workers = min(8, len(enabled_rules))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_compile_one, r): r["id"] for r in enabled_rules}
            try:
                for fut in as_completed(futures, timeout=max(0.2, deadline - time.monotonic())):
                    cr = fut.result()
                    compiled_by_id[cr.id] = cr
            except Exception as exc:
                for f in futures:
                    f.cancel()
                raise CompilationError(f"Ruleset compilation failed: {exc}") from exc

    # Sort once at compile time: priority ascending, tie-break by id code-point order.
    ordered = tuple(
        sorted(compiled_by_id.values(), key=lambda r: (r.priority, r.id))
    )
    return CompiledRuleset(
        version=version,
        default_decision=default_decision,
        default_reason=default_reason,
        rules=ordered,
    )
