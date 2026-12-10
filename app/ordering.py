from __future__ import annotations

import asyncio
import copy
import json
import time
from dataclasses import dataclass
from typing import Any

from app.models import ApiError, MONEY_TYPES
from app.session import Session, SessionStore

DEFAULT_GAP_TIMEOUT_MS = 1500
MAX_WAIT_BUDGET_SECONDS = 7.2
SESSION_RETENTION_SECONDS = 1800.0  # 30 min after SESSION_END


def payload_fingerprint(event: dict[str, Any]) -> str:
    """Canonical JSON fingerprint of an event payload (ignoring received_at)."""
    canonical = {k: v for k, v in event.items() if k != "received_at"}
    return json.dumps(
        canonical,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


@dataclass
class PendingSlot:
    seq: int
    fingerprint: str
    event: dict[str, Any]
    future: asyncio.Future[tuple[int, dict[str, Any]]]


class SessionSequencer:
    """Per-session async sequencer enforcing strict seq order, gap timeout, and idempotency."""

    def __init__(self, session_id: str, gap_timeout_ms: int = DEFAULT_GAP_TIMEOUT_MS) -> None:
        self.session_id: str = session_id
        self.gap_timeout_ms: int = gap_timeout_ms
        self.lock: asyncio.Lock = asyncio.Lock()
        self.next_expected: int = 1
        self.pending: dict[int, PendingSlot] = {}
        self.given_up: set[int] = set()
        self.processed_fingerprints: dict[int, str] = {}
        self.responses_by_seq: dict[int, tuple[int, dict[str, Any]]] = {}
        self._gap_timer: asyncio.TimerHandle | None = None
        self._gap_task: asyncio.Task[None] | None = None
        self.ended_at: float | None = None

    def _cancel_gap_timer(self) -> None:
        if self._gap_timer is not None:
            self._gap_timer.cancel()
            self._gap_timer = None

    def _schedule_gap_timer(self, store: SessionStore) -> None:
        self._cancel_gap_timer()
        if not self.pending:
            return
        loop = asyncio.get_running_loop()
        delay_s = max(0.001, self.gap_timeout_ms / 1000.0)

        def _fire() -> None:
            self._gap_timer = None
            self._gap_task = loop.create_task(self._on_gap_timeout(store))

        self._gap_timer = loop.call_later(delay_s, _fire)

    async def _execute_event(
        self,
        store: SessionStore,
        event: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        """Execute one in-order event; offload LLM compilation off the event loop."""
        event_type = event["type"]
        if event_type in ("SESSION_START", "RULES_UPDATE"):
            status, body = await asyncio.to_thread(store.handle_event, event)
        else:
            status, body = store.handle_event(event)

        if event_type == "SESSION_START":
            cfg_gap = event["config"].get("gap_timeout_ms")
            if isinstance(cfg_gap, int) and not isinstance(cfg_gap, bool) and cfg_gap >= 0:
                self.gap_timeout_ms = cfg_gap
        elif event_type == "SESSION_END":
            self.ended_at = time.monotonic()

        return status, copy.deepcopy(body)

    async def _process_and_store(
        self,
        store: SessionStore,
        event: dict[str, Any],
        fp: str,
    ) -> tuple[int, dict[str, Any]]:
        seq: int = event["seq"]
        status, body = await self._execute_event(store, event)
        self.processed_fingerprints[seq] = fp
        self.responses_by_seq[seq] = (status, body)
        self.next_expected = max(self.next_expected, seq + 1)
        return status, copy.deepcopy(body)

    async def _drain_ready(self, store: SessionStore) -> None:
        """Process consecutive buffered events starting at next_expected (lock must be held)."""
        while self.next_expected in self.pending:
            slot = self.pending.pop(self.next_expected)
            try:
                result = await self._process_and_store(store, slot.event, slot.fingerprint)
            except Exception as exc:
                if not slot.future.done():
                    slot.future.set_exception(exc)
            else:
                if not slot.future.done():
                    slot.future.set_result(result)

        if self.pending:
            self._schedule_gap_timer(store)
        else:
            self._cancel_gap_timer()

    async def _advance_past_gap_and_drain(
        self,
        store: SessionStore,
        target_seq: int | None = None,
    ) -> None:
        """Give up missing seqs before the next buffered event (or target_seq) and drain."""
        if not self.pending:
            self._cancel_gap_timer()
            return

        if target_seq is None:
            min_pending = min(self.pending.keys())
            if min_pending > self.next_expected:
                for missing_seq in range(self.next_expected, min_pending):
                    self.given_up.add(missing_seq)
                self.next_expected = min_pending
            await self._drain_ready(store)
            return

        # Forced safety drain (near 8s request cap): advance through every gap up to target_seq.
        while self.next_expected <= target_seq and self.pending:
            if self.next_expected not in self.pending:
                next_avail = min(s for s in self.pending if s >= self.next_expected)
                for missing_seq in range(self.next_expected, next_avail):
                    self.given_up.add(missing_seq)
                self.next_expected = next_avail
            await self._drain_ready(store)

    async def _on_gap_timeout(self, store: SessionStore) -> None:
        async with self.lock:
            await self._advance_past_gap_and_drain(store)

    async def submit(
        self,
        store: SessionStore,
        event: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        """Accept a validated event, enforce ordering/idempotency, and return (status, body)."""
        seq: int = event["seq"]
        event_type: str = event["type"]
        fp = payload_fingerprint(event)

        wait_future: asyncio.Future[tuple[int, dict[str, Any]]] | None = None

        async with self.lock:
            # 1. Duplicate of an already processed seq (including 422 COMPILATION_FAILED).
            if seq in self.responses_by_seq:
                if self.processed_fingerprints[seq] != fp:
                    raise ApiError(409, "PAYLOAD_MISMATCH")
                status, stored_body = self.responses_by_seq[seq]
                return status, copy.deepcopy(stored_body)

            # 2. Late arrival of a previously given-up seq (or seq behind watermark never processed).
            if seq in self.given_up or seq < self.next_expected:
                raise ApiError(409, "STALE_SEQ")

            # 3. Validate account existence before taking a slot in the buffer (400 changes no state).
            if event_type != "SESSION_START":
                session = store.get(self.session_id)
                if session is None:
                    raise ApiError(400, "UNKNOWN_SESSION")
                if event_type in MONEY_TYPES:
                    _check_accounts_exist(session, event)

            # 4. Duplicate of an event currently parked in the out-of-order buffer.
            if seq in self.pending:
                slot = self.pending[seq]
                if slot.fingerprint != fp:
                    raise ApiError(409, "PAYLOAD_MISMATCH")
                wait_future = slot.future

            # 5. In-order arrival: process immediately and drain consecutive buffered events.
            elif seq == self.next_expected:
                self._cancel_gap_timer()
                result = await self._process_and_store(store, event, fp)
                await self._drain_ready(store)
                return result

            # 6. Out-of-order arrival (seq > next_expected): park on Future and start gap timer.
            else:
                loop = asyncio.get_running_loop()
                fut: asyncio.Future[tuple[int, dict[str, Any]]] = loop.create_future()
                self.pending[seq] = PendingSlot(
                    seq=seq,
                    fingerprint=fp,
                    event=event,
                    future=fut,
                )
                if self._gap_timer is None:
                    self._schedule_gap_timer(store)
                wait_future = fut

        # Wait outside the session lock so missing seqs and other events can arrive!
        assert wait_future is not None
        try:
            status, body = await asyncio.wait_for(
                asyncio.shield(wait_future),
                timeout=MAX_WAIT_BUDGET_SECONDS,
            )
            return status, copy.deepcopy(body)
        except asyncio.TimeoutError:
            # Safety net inside the 8s HTTP budget: force-drain up to this seq.
            async with self.lock:
                if seq in self.responses_by_seq:
                    status, stored_body = self.responses_by_seq[seq]
                    return status, copy.deepcopy(stored_body)
                await self._advance_past_gap_and_drain(store, target_seq=seq)
                if seq in self.responses_by_seq:
                    status, stored_body = self.responses_by_seq[seq]
                    return status, copy.deepcopy(stored_body)
            raise ApiError(409, "STALE_SEQ")


def _check_accounts_exist(session: Session, event: dict[str, Any]) -> None:
    account_id = event["account_id"]
    if not session.ledger.has_account(account_id):
        raise ApiError(400, "UNKNOWN_ACCOUNT")
    if event["type"] == "TRANSFER" and event["rail"] == "INTERNAL":
        cp_id = event["counterparty"]["account_id"]
        if not session.ledger.has_account(cp_id):
            raise ApiError(400, "UNKNOWN_ACCOUNT")


class OrderingManager:
    """Manages isolated per-session sequencers with bounded memory retention."""

    def __init__(
        self,
        store: SessionStore,
        retention_seconds: float = SESSION_RETENTION_SECONDS,
    ) -> None:
        self.store: SessionStore = store
        self.retention_seconds: float = retention_seconds
        self._sequencers: dict[str, SessionSequencer] = {}

    def get_sequencer(self, session_id: str) -> SessionSequencer | None:
        return self._sequencers.get(session_id)

    def _prune_expired_sessions(self) -> None:
        now = time.monotonic()
        expired = [
            sid
            for sid, seqr in self._sequencers.items()
            if seqr.ended_at is not None
            and not seqr.pending
            and (now - seqr.ended_at) >= self.retention_seconds
        ]
        for sid in expired:
            seqr = self._sequencers.pop(sid, None)
            if seqr is not None:
                seqr._cancel_gap_timer()
            self.store._sessions.pop(sid, None)

    async def dispatch(self, event: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        session_id: str = event["session_id"]
        event_type: str = event["type"]

        seqr = self._sequencers.get(session_id)
        if seqr is None:
            if event_type != "SESSION_START":
                raise ApiError(400, "UNKNOWN_SESSION")
            self._prune_expired_sessions()
            gap_ms = event["config"].get("gap_timeout_ms", DEFAULT_GAP_TIMEOUT_MS)
            seqr = SessionSequencer(session_id=session_id, gap_timeout_ms=gap_ms)
            self._sequencers[session_id] = seqr

        return await seqr.submit(self.store, event)
