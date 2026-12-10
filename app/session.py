from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.features.engine import FeatureEngine, HistoryIndex
from app.features.provider import FeatureProvider
from app.ledger import AccountState, Ledger
from app.models import ApiError, MONEY_TYPES, ack_response
from app.pipeline import RuleEvaluator, run_money_pipeline
from app.rules.compiler import (
    CompilationError,
    CompiledRuleset,
    LLMTranslator,
    compile_ruleset,
)
from app.rules.evaluator import evaluate_ruleset


@dataclass
class Session:
    session_id: str
    config: dict[str, Any]
    ledger: Ledger
    event_log: list[dict[str, Any]] = field(default_factory=list)
    events_by_seq: dict[int, dict[str, Any]] = field(default_factory=dict)
    responses_by_seq: dict[int, tuple[int, dict[str, Any]]] = field(default_factory=dict)
    ruleset: dict[str, Any] | None = None
    compiled_ruleset: CompiledRuleset | None = None
    history_index: HistoryIndex = field(default_factory=HistoryIndex)

    def record_event(self, event: dict[str, Any]) -> None:
        self.event_log.append(event)
        self.events_by_seq[event["seq"]] = event
        self.history_index.sync_from_log(self.event_log)

    @property
    def accounts(self) -> dict[str, AccountState]:
        return self.ledger.accounts


def _empty_compiled_ruleset(raw_ruleset: dict[str, Any]) -> CompiledRuleset:
    default_obj = raw_ruleset.get("default") or {}
    return CompiledRuleset(
        version=str(raw_ruleset.get("version", "")),
        default_decision=str(default_obj.get("decision", "APPROVE")),
        default_reason=str(default_obj.get("reason", "NONE")),
        rules=(),
    )


class SessionStore:
    """In-memory per-session state container (single worker process)."""

    def __init__(
        self,
        rule_evaluator: RuleEvaluator | None = None,
        feature_provider: FeatureProvider | None = None,
        llm_translator: LLMTranslator | None = None,
        use_fast_path: bool = True,
    ) -> None:
        self._sessions: dict[str, Session] = {}
        self.feature_provider: FeatureProvider = feature_provider or FeatureEngine()
        self.llm_translator: LLMTranslator | None = llm_translator
        self.use_fast_path: bool = use_fast_path
        self.rule_evaluator: RuleEvaluator = rule_evaluator or self._default_evaluate

    def _default_evaluate(self, session: Session, event: dict[str, Any]):
        return evaluate_ruleset(session, event, feature_provider=self.feature_provider)

    def clear(self) -> None:
        self._sessions.clear()

    def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)

    def handle_event(self, event: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Dispatch a validated event into its session's compiler, ledger, and pipeline."""
        session_id: str = event["session_id"]
        seq: int = event["seq"]
        event_type: str = event["type"]

        if event_type == "SESSION_START":
            cfg = event["config"]
            raw_rules = cfg["rules"]
            ledger = Ledger(
                accounts_cfg=cfg["accounts"],
                hold_capacity_per_hour=cfg["hold_capacity_per_hour"],
            )
            try:
                compiled = compile_ruleset(
                    raw_rules,
                    llm_translator=self.llm_translator,
                    use_fast_path=self.use_fast_path,
                )
                status, resp = 200, ack_response()
            except CompilationError:
                # Per Rule Language §1.8: night still exists with config+accounts and no rules.
                compiled = _empty_compiled_ruleset(raw_rules)
                status, resp = 422, {"error": "COMPILATION_FAILED"}

            session = Session(
                session_id=session_id,
                config=cfg,
                ledger=ledger,
                ruleset=raw_rules,
                compiled_ruleset=compiled,
            )
            self._sessions[session_id] = session
            session.record_event(event)
            session.responses_by_seq[seq] = (status, resp)
            return status, resp

        session = self._sessions.get(session_id)
        if session is None:
            raise ApiError(400, "UNKNOWN_SESSION")

        if event_type in MONEY_TYPES:
            account_id = event["account_id"]
            if not session.ledger.has_account(account_id):
                raise ApiError(400, "UNKNOWN_ACCOUNT")
            if event_type == "TRANSFER" and event["rail"] == "INTERNAL":
                cp_id = event["counterparty"]["account_id"]
                if not session.ledger.has_account(cp_id):
                    raise ApiError(400, "UNKNOWN_ACCOUNT")

            resp = run_money_pipeline(session, event, rule_evaluator=self.rule_evaluator)
            session.record_event(event)
            session.responses_by_seq[seq] = (200, resp)
            return 200, resp

        if event_type == "RULES_UPDATE":
            raw_rules = event["rules"]
            try:
                compiled = compile_ruleset(
                    raw_rules,
                    llm_translator=self.llm_translator,
                    use_fast_path=self.use_fast_path,
                )
                session.ruleset = raw_rules
                session.compiled_ruleset = compiled
                status, resp = 200, ack_response()
            except CompilationError:
                # Per Rule Language §1.8: previous ruleset stays in force; seq still consumed.
                status, resp = 422, {"error": "COMPILATION_FAILED"}

            session.record_event(event)
            session.responses_by_seq[seq] = (status, resp)
            return status, resp

        if event_type == "ANALYST_VERDICT":
            session.ledger.apply_analyst_verdict(
                ref_seq=event["ref_seq"],
                verdict=event["verdict"],
                events_by_seq=session.events_by_seq,
            )

        session.record_event(event)
        resp = ack_response()
        session.responses_by_seq[seq] = (200, resp)
        return 200, resp
