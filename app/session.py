from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.models import ApiError, MONEY_TYPES, ack_response


@dataclass
class AccountState:
    account_id: str
    customer_id: str
    balance: int
    frozen: bool = False


@dataclass
class Session:
    session_id: str
    config: dict[str, Any]
    accounts: dict[str, AccountState]
    event_log: list[dict[str, Any]] = field(default_factory=list)
    responses_by_seq: dict[int, tuple[int, dict[str, Any]]] = field(default_factory=dict)
    ruleset: dict[str, Any] | None = None


class SessionStore:
    """In-memory per-session state container (single worker process)."""

    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}

    def clear(self) -> None:
        self._sessions.clear()

    def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)

    def handle_event(self, event: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Phase 1 dispatcher: session lifecycle, account checks, ACK & money stub."""
        session_id: str = event["session_id"]
        seq: int = event["seq"]
        event_type: str = event["type"]

        if event_type == "SESSION_START":
            cfg = event["config"]
            accounts = {
                a["account_id"]: AccountState(
                    account_id=a["account_id"],
                    customer_id=a["customer_id"],
                    balance=a["balance"],
                )
                for a in cfg["accounts"]
            }
            session = Session(
                session_id=session_id,
                config=cfg,
                accounts=accounts,
                ruleset=cfg["rules"],
            )
            self._sessions[session_id] = session
            session.event_log.append(event)
            resp = ack_response()
            session.responses_by_seq[seq] = (200, resp)
            return 200, resp

        session = self._sessions.get(session_id)
        if session is None:
            raise ApiError(400, "UNKNOWN_SESSION")

        if event_type in MONEY_TYPES:
            account_id = event["account_id"]
            if account_id not in session.accounts:
                raise ApiError(400, "UNKNOWN_ACCOUNT")
            if event_type == "TRANSFER" and event["rail"] == "INTERNAL":
                cp_id = event["counterparty"]["account_id"]
                if cp_id not in session.accounts:
                    raise ApiError(400, "UNKNOWN_ACCOUNT")

            # Phase 1 temporary stub: NO money mutations, NO rules yet.
            session.event_log.append(event)
            resp: dict[str, Any] = {
                "decision": "APPROVE",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
                "balance_after": session.accounts[account_id].balance,
                "explanation": "Phase 1 stub approval (money logic and rules not enabled yet).",
            }
            session.responses_by_seq[seq] = (200, resp)
            return 200, resp

        # All other valid non-money events: store placeholder rules on RULES_UPDATE,
        # record in event_log, and return exact plain ACK.
        if event_type == "RULES_UPDATE":
            session.ruleset = event["rules"]

        session.event_log.append(event)
        resp = ack_response()
        session.responses_by_seq[seq] = (200, resp)
        return 200, resp
