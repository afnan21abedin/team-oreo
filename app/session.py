from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.ledger import AccountState, Ledger
from app.models import ApiError, MONEY_TYPES, ack_response
from app.pipeline import RuleEvaluator, default_rule_stub, run_money_pipeline


@dataclass
class Session:
    session_id: str
    config: dict[str, Any]
    ledger: Ledger
    event_log: list[dict[str, Any]] = field(default_factory=list)
    events_by_seq: dict[int, dict[str, Any]] = field(default_factory=dict)
    responses_by_seq: dict[int, tuple[int, dict[str, Any]]] = field(default_factory=dict)
    ruleset: dict[str, Any] | None = None

    @property
    def accounts(self) -> dict[str, AccountState]:
        return self.ledger.accounts


class SessionStore:
    """In-memory per-session state container (single worker process)."""

    def __init__(self, rule_evaluator: RuleEvaluator = default_rule_stub) -> None:
        self._sessions: dict[str, Session] = {}
        self.rule_evaluator: RuleEvaluator = rule_evaluator

    def clear(self) -> None:
        self._sessions.clear()

    def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)

    def handle_event(self, event: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Dispatch a validated event into its session's ledger and decision pipeline."""
        session_id: str = event["session_id"]
        seq: int = event["seq"]
        event_type: str = event["type"]

        if event_type == "SESSION_START":
            cfg = event["config"]
            ledger = Ledger(
                accounts_cfg=cfg["accounts"],
                hold_capacity_per_hour=cfg["hold_capacity_per_hour"],
            )
            session = Session(
                session_id=session_id,
                config=cfg,
                ledger=ledger,
                ruleset=cfg["rules"],
            )
            self._sessions[session_id] = session
            session.event_log.append(event)
            session.events_by_seq[seq] = event
            resp = ack_response()
            session.responses_by_seq[seq] = (200, resp)
            return 200, resp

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
            session.event_log.append(event)
            session.events_by_seq[seq] = event
            session.responses_by_seq[seq] = (200, resp)
            return 200, resp

        if event_type == "RULES_UPDATE":
            session.ruleset = event["rules"]
        elif event_type == "ANALYST_VERDICT":
            session.ledger.apply_analyst_verdict(
                ref_seq=event["ref_seq"],
                verdict=event["verdict"],
                events_by_seq=session.events_by_seq,
            )

        session.event_log.append(event)
        session.events_by_seq[seq] = event
        resp = ack_response()
        session.responses_by_seq[seq] = (200, resp)
        return 200, resp
