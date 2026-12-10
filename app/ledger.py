from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class AccountState:
    account_id: str
    customer_id: str
    balance: int  # Available balance = opening + credits - approved debits - open holds
    frozen: bool = False


@dataclass
class HoldRecord:
    seq: int
    account_id: str
    amount: int
    event_type: str
    rail: str | None = None
    counterparty_account_id: str | None = None
    status: str = "OPEN"  # OPEN | RELEASED | CAPTURED


class Ledger:
    """In-memory integer-only banking ledger for one Night Watch session."""

    def __init__(
        self,
        accounts_cfg: list[dict[str, Any]],
        hold_capacity_per_hour: int,
    ) -> None:
        self.accounts: dict[str, AccountState] = {
            a["account_id"]: AccountState(
                account_id=a["account_id"],
                customer_id=a["customer_id"],
                balance=int(a["balance"]),
            )
            for a in accounts_cfg
        }
        self.hold_capacity_per_hour: int = int(hold_capacity_per_hour)
        self.holds: dict[int, HoldRecord] = {}
        self.hold_counts_by_hour: dict[str, int] = {}
        self.confirmed_fraud_payees: set[str] = set()

    @staticmethod
    def dhaka_hour_key(ts: str) -> str:
        """Return YYYY-MM-DDTHH in Dhaka time (+06:00) from a validated timestamp."""
        return ts[:13]

    def has_account(self, account_id: str) -> bool:
        return account_id in self.accounts

    def available_balance(self, account_id: str) -> int:
        return self.accounts[account_id].balance

    def is_frozen(self, account_id: str) -> bool:
        return self.accounts[account_id].frozen

    def freeze_account(self, account_id: str) -> None:
        self.accounts[account_id].frozen = True

    def credit(self, account_id: str, amount: int) -> int:
        acct = self.accounts[account_id]
        acct.balance += amount
        return acct.balance

    def debit(self, account_id: str, amount: int) -> int:
        acct = self.accounts[account_id]
        acct.balance -= amount
        return acct.balance

    def has_hold_capacity(self, ts: str) -> bool:
        hour_key = self.dhaka_hour_key(ts)
        return self.hold_counts_by_hour.get(hour_key, 0) < self.hold_capacity_per_hour

    def consume_hold_capacity(self, ts: str) -> None:
        hour_key = self.dhaka_hour_key(ts)
        self.hold_counts_by_hour[hour_key] = self.hold_counts_by_hour.get(hour_key, 0) + 1

    def reserve_hold(self, event: dict[str, Any]) -> int:
        seq: int = event["seq"]
        account_id: str = event["account_id"]
        amount: int = event["amount"]
        event_type: str = event["type"]
        rail: str | None = event.get("rail")
        cp_id: str | None = (
            event["counterparty"]["account_id"] if event_type == "TRANSFER" else None
        )

        new_balance = self.debit(account_id, amount)
        self.holds[seq] = HoldRecord(
            seq=seq,
            account_id=account_id,
            amount=amount,
            event_type=event_type,
            rail=rail,
            counterparty_account_id=cp_id,
            status="OPEN",
        )
        return new_balance

    def apply_approved_outflow(self, event: dict[str, Any]) -> int:
        account_id: str = event["account_id"]
        amount: int = event["amount"]
        new_balance = self.debit(account_id, amount)
        if event["type"] == "TRANSFER" and event["rail"] == "INTERNAL":
            cp_id: str = event["counterparty"]["account_id"]
            self.credit(cp_id, amount)
        return new_balance

    def apply_analyst_verdict(
        self,
        ref_seq: int,
        verdict: str,
        events_by_seq: dict[int, dict[str, Any]],
    ) -> None:
        """Apply an ANALYST_VERDICT to open holds and confirmed fraud payees."""
        ref_event = events_by_seq.get(ref_seq)

        # A FRAUD verdict on any processed TRANSFER marks its payee as confirmed fraud,
        # regardless of what decision that transfer originally received.
        if verdict == "FRAUD" and ref_event is not None and ref_event["type"] == "TRANSFER":
            cp_id = ref_event["counterparty"]["account_id"]
            self.confirmed_fraud_payees.add(cp_id)

        # Money effect only applies if ref_seq was a HOLD and is still OPEN.
        hold = self.holds.get(ref_seq)
        if hold is None or hold.status != "OPEN":
            return

        if verdict == "FRAUD":
            hold.status = "RELEASED"
            self.credit(hold.account_id, hold.amount)
        elif verdict == "LEGIT":
            hold.status = "CAPTURED"
            if hold.rail == "INTERNAL" and hold.counterparty_account_id is not None:
                self.credit(hold.counterparty_account_id, hold.amount)
