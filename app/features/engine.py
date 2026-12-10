from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Literal, TYPE_CHECKING

from app.rules.builtins import resolve_event_field

if TYPE_CHECKING:
    from app.session import Session

OUTGOING_TYPES: tuple[str, ...] = ("TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY")

KeyName = Literal[
    "account_id",
    "customer.id",
    "card_id",
    "device_id",
    "counterparty.account_id",
]

Aggregation = Literal[
    "count",
    "sum",
    "max",
    "distinct",
    "latest",
    "minutes_since",
]


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    event_types: tuple[str, ...]
    key: KeyName
    aggregation: Aggregation
    window_minutes: int | None = None
    include_current: bool = False
    filter_fn: Callable[[dict[str, Any]], bool] | None = None
    value_field: str | None = None
    empty_value: Any = 0


def parse_ts_seconds(ts: str) -> int:
    """Parse validated YYYY-MM-DDTHH:MM:SS+06:00 timestamp to exact integer epoch seconds."""
    return int(datetime.fromisoformat(ts).timestamp())


def extract_key(event: dict[str, Any], key_name: KeyName) -> Any:
    if key_name == "account_id":
        return event.get("account_id")
    if key_name == "customer.id":
        cust = event.get("customer")
        return cust.get("id") if isinstance(cust, dict) else None
    if key_name == "card_id":
        return event.get("card_id")
    if key_name == "device_id":
        return event.get("device_id")
    if key_name == "counterparty.account_id":
        cp = event.get("counterparty")
        return cp.get("account_id") if isinstance(cp, dict) else None
    return None


def _strict_int_val(event: dict[str, Any], field: str) -> int | None:
    val = resolve_event_field(event, field)
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return None


def _typed_key(val: Any) -> tuple[str, Any]:
    if isinstance(val, bool):
        return ("bool", val)
    if isinstance(val, int):
        return ("int", val)
    if isinstance(val, str):
        return ("str", val)
    return (type(val).__name__, val)


# Filter helpers
def _is_failed_login(ev: dict[str, Any]) -> bool:
    return ev.get("success") is False


def _is_success_login(ev: dict[str, Any]) -> bool:
    return ev.get("success") is True


def _amount_gte_10000(ev: dict[str, Any]) -> bool:
    amt = ev.get("amount")
    return isinstance(amt, int) and not isinstance(amt, bool) and amt >= 10000


def _amount_lte_100(ev: dict[str, Any]) -> bool:
    amt = ev.get("amount")
    return isinstance(amt, int) and not isinstance(amt, bool) and amt <= 100


def _cp_first_seen_missing(ev: dict[str, Any]) -> bool:
    cp = ev.get("counterparty")
    if not isinstance(cp, dict):
        return True
    return cp.get("first_seen") is None


def _build_feature_registry() -> dict[str, FeatureSpec]:
    specs: list[FeatureSpec] = [
        # --- Single / irregular named features ---
        FeatureSpec(
            name="f.agents_90m",
            event_types=("MFS_CASHOUT",),
            key="account_id",
            aggregation="distinct",
            window_minutes=90,
            include_current=True,
            value_field="event.agent_id",
            empty_value=0,
        ),
        FeatureSpec(
            name="f.bills_20m",
            event_types=("BILL_PAY",),
            key="account_id",
            aggregation="count",
            window_minutes=20,
            include_current=False,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.card_30m",
            event_types=("CARD_TXN",),
            key="card_id",
            aggregation="count",
            window_minutes=30,
            include_current=False,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.card_cnt_5m",
            event_types=("CARD_TXN",),
            key="card_id",
            aggregation="count",
            window_minutes=5,
            include_current=False,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.card_count_10m",
            event_types=("CARD_TXN",),
            key="card_id",
            aggregation="count",
            window_minutes=10,
            include_current=False,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.card_max_120m",
            event_types=("CARD_TXN",),
            key="card_id",
            aggregation="max",
            window_minutes=120,
            include_current=True,
            value_field="event.amount",
            empty_value=None,
        ),
        FeatureSpec(
            name="f.card_max_30m",
            event_types=("CARD_TXN",),
            key="card_id",
            aggregation="max",
            window_minutes=30,
            include_current=False,
            value_field="event.amount",
            empty_value=None,
        ),
        FeatureSpec(
            name="f.card_txn_15m",
            event_types=("CARD_TXN",),
            key="card_id",
            aggregation="count",
            window_minutes=15,
            include_current=False,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.cash_count_60m",
            event_types=("MFS_CASHOUT",),
            key="customer.id",
            aggregation="count",
            window_minutes=60,
            include_current=False,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.cash_max_45m",
            event_types=("MFS_CASHOUT",),
            key="account_id",
            aggregation="max",
            window_minutes=45,
            include_current=False,
            value_field="event.amount",
            empty_value=None,
        ),
        FeatureSpec(
            name="f.cashouts_10m",
            event_types=("MFS_CASHOUT",),
            key="account_id",
            aggregation="count",
            window_minutes=10,
            include_current=False,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.cp_senders_30m",
            event_types=("TRANSFER",),
            key="counterparty.account_id",
            aggregation="distinct",
            window_minutes=30,
            include_current=True,
            value_field="event.account_id",
            empty_value=0,
        ),
        FeatureSpec(
            name="f.cust_amt_60m",
            event_types=("TRANSFER", "LOGIN"),
            key="customer.id",
            aggregation="sum",
            window_minutes=60,
            include_current=False,
            value_field="event.amount",
            empty_value=0,
        ),
        FeatureSpec(
            name="f.dev_big_60m",
            event_types=("TRANSFER", "MFS_CASHOUT"),
            key="device_id",
            aggregation="count",
            window_minutes=60,
            include_current=False,
            filter_fn=_amount_gte_10000,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.dev_fail_30m",
            event_types=("LOGIN",),
            key="device_id",
            aggregation="count",
            window_minutes=30,
            include_current=False,
            filter_fn=_is_failed_login,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.dev_people_60m",
            event_types=("LOGIN", "TRANSFER"),
            key="device_id",
            aggregation="distinct",
            window_minutes=60,
            include_current=False,
            value_field="event.customer.id",
            empty_value=0,
        ),
        FeatureSpec(
            name="f.devices_60m",
            event_types=("LOGIN",),
            key="customer.id",
            aggregation="distinct",
            window_minutes=60,
            include_current=False,
            value_field="event.device_id",
            empty_value=0,
        ),
        FeatureSpec(
            name="f.failed_25m",
            event_types=("LOGIN",),
            key="customer.id",
            aggregation="count",
            window_minutes=25,
            include_current=False,
            filter_fn=_is_failed_login,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.last_memo",
            event_types=("TRANSFER",),
            key="account_id",
            aggregation="latest",
            window_minutes=None,
            include_current=False,
            value_field="event.memo",
            empty_value=None,
        ),
        FeatureSpec(
            name="f.last_out_memo",
            event_types=("TRANSFER", "MFS_CASHOUT"),
            key="account_id",
            aggregation="latest",
            window_minutes=None,
            include_current=False,
            value_field="event.memo",
            empty_value=None,
        ),
        FeatureSpec(
            name="f.last_reset_method",
            event_types=("PASSWORD_RESET",),
            key="customer.id",
            aggregation="latest",
            window_minutes=None,
            include_current=False,
            value_field="event.method",
            empty_value=None,
        ),
        FeatureSpec(
            name="f.mins_since_device_change",
            event_types=("DEVICE_CHANGE",),
            key="customer.id",
            aggregation="minutes_since",
            window_minutes=None,
            include_current=False,
            empty_value=None,
        ),
        FeatureSpec(
            name="f.mins_since_fail",
            event_types=("LOGIN",),
            key="customer.id",
            aggregation="minutes_since",
            window_minutes=None,
            include_current=False,
            filter_fn=_is_failed_login,
            empty_value=None,
        ),
        FeatureSpec(
            name="f.mins_since_login",
            event_types=("LOGIN",),
            key="customer.id",
            aggregation="minutes_since",
            window_minutes=None,
            include_current=False,
            filter_fn=_is_success_login,
            empty_value=None,
        ),
        FeatureSpec(
            name="f.mins_since_out",
            event_types=OUTGOING_TYPES,
            key="account_id",
            aggregation="minutes_since",
            window_minutes=None,
            include_current=False,
            empty_value=None,
        ),
        FeatureSpec(
            name="f.mins_since_reset",
            event_types=("PASSWORD_RESET",),
            key="customer.id",
            aggregation="minutes_since",
            window_minutes=None,
            include_current=False,
            empty_value=None,
        ),
        FeatureSpec(
            name="f.mins_since_sim_swap",
            event_types=("SIM_SWAP",),
            key="customer.id",
            aggregation="minutes_since",
            window_minutes=None,
            include_current=False,
            empty_value=None,
        ),
        FeatureSpec(
            name="f.new_device",
            event_types=("DEVICE_CHANGE",),
            key="customer.id",
            aggregation="latest",
            window_minutes=None,
            include_current=False,
            value_field="event.new_device_id",
            empty_value=None,
        ),
        FeatureSpec(
            name="f.out_cnt_60m",
            event_types=OUTGOING_TYPES,
            key="account_id",
            aggregation="count",
            window_minutes=60,
            include_current=False,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.out_new_sum_90m",
            event_types=("TRANSFER",),
            key="account_id",
            aggregation="sum",
            window_minutes=90,
            include_current=False,
            filter_fn=_cp_first_seen_missing,
            value_field="event.amount",
            empty_value=0,
        ),
        FeatureSpec(
            name="f.out_sum_30m_inc",
            event_types=OUTGOING_TYPES,
            key="account_id",
            aggregation="sum",
            window_minutes=30,
            include_current=True,
            value_field="event.amount",
            empty_value=0,
        ),
        FeatureSpec(
            name="f.payers_60m",
            event_types=("TRANSFER",),
            key="counterparty.account_id",
            aggregation="distinct",
            window_minutes=60,
            include_current=False,
            value_field="event.account_id",
            empty_value=0,
        ),
        FeatureSpec(
            name="f.senders_15m",
            event_types=("TRANSFER",),
            key="counterparty.account_id",
            aggregation="distinct",
            window_minutes=15,
            include_current=True,
            value_field="event.account_id",
            empty_value=0,
        ),
        FeatureSpec(
            name="f.senders_to_cp_60m",
            event_types=("TRANSFER",),
            key="counterparty.account_id",
            aggregation="distinct",
            window_minutes=60,
            include_current=True,
            value_field="event.account_id",
            empty_value=0,
        ),
        FeatureSpec(
            name="f.small_card_10m",
            event_types=("CARD_TXN",),
            key="card_id",
            aggregation="count",
            window_minutes=10,
            include_current=False,
            filter_fn=_amount_lte_100,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.tr_max_60m",
            event_types=("TRANSFER",),
            key="account_id",
            aggregation="max",
            window_minutes=60,
            include_current=False,
            value_field="event.amount",
            empty_value=None,
        ),
    ]

    # Parameterised families from Rule Language §2
    for n in (20, 30, 45, 60):
        specs.append(
            FeatureSpec(
                name=f"f.failed_logins_{n}m",
                event_types=("LOGIN",),
                key="customer.id",
                aggregation="count",
                window_minutes=n,
                include_current=False,
                filter_fn=_is_failed_login,
                empty_value=0,
            )
        )

    for n in (10, 15, 20, 25, 30):
        specs.append(
            FeatureSpec(
                name=f"f.out_count_{n}m",
                event_types=OUTGOING_TYPES,
                key="account_id",
                aggregation="count",
                window_minutes=n,
                include_current=False,
                empty_value=0,
            )
        )

    for n in (15, 30, 60, 90):
        specs.append(
            FeatureSpec(
                name=f"f.out_sum_{n}m",
                event_types=OUTGOING_TYPES,
                key="account_id",
                aggregation="sum",
                window_minutes=n,
                include_current=False,
                value_field="event.amount",
                empty_value=0,
            )
        )

    return {spec.name: spec for spec in specs}


FEATURE_REGISTRY: dict[str, FeatureSpec] = _build_feature_registry()

_ALL_KEY_NAMES: tuple[KeyName, ...] = (
    "account_id",
    "customer.id",
    "card_id",
    "device_id",
    "counterparty.account_id",
)


class HistoryIndex:
    """Per-session index of processed events by (event_type, key_name, key_value).

    Events are appended in strictly increasing seq/ts order, allowing O(log n + k)
    window slices via bisect.
    """

    def __init__(self) -> None:
        # (event_type, key_name, typed_key) -> (ts_seconds_list, event_list)
        self._buckets: dict[
            tuple[str, KeyName, tuple[str, Any]],
            tuple[list[int], list[dict[str, Any]]],
        ] = {}
        self.synced_len: int = 0

    def append(self, event: dict[str, Any]) -> None:
        event_type = event.get("type")
        ts = event.get("ts")
        if not isinstance(event_type, str) or not isinstance(ts, str):
            return
        ts_sec = parse_ts_seconds(ts)
        for key_name in _ALL_KEY_NAMES:
            key_val = extract_key(event, key_name)
            if key_val is None:
                continue
            bucket_key = (event_type, key_name, _typed_key(key_val))
            bucket = self._buckets.get(bucket_key)
            if bucket is None:
                self._buckets[bucket_key] = ([ts_sec], [event])
            else:
                ts_list, ev_list = bucket
                # Fast path: monotonic append (normal seq order).
                if ts_sec >= ts_list[-1]:
                    ts_list.append(ts_sec)
                    ev_list.append(event)
                else:
                    idx = bisect_right(ts_list, ts_sec)
                    ts_list.insert(idx, ts_sec)
                    ev_list.insert(idx, event)

    def sync_from_log(self, event_log: list[dict[str, Any]]) -> None:
        while self.synced_len < len(event_log):
            self.append(event_log[self.synced_len])
            self.synced_len += 1

    def query_window(
        self,
        event_types: tuple[str, ...],
        key_name: KeyName,
        key_val: Any,
        start_sec: int,
        end_sec: int,
    ) -> list[dict[str, Any]]:
        """Return all indexed events in [start_sec, end_sec] inclusive."""
        tkey = _typed_key(key_val)
        matched: list[dict[str, Any]] = []
        for et in event_types:
            bucket = self._buckets.get((et, key_name, tkey))
            if bucket is None:
                continue
            ts_list, ev_list = bucket
            lo = bisect_left(ts_list, start_sec)
            hi = bisect_right(ts_list, end_sec)
            if lo < hi:
                matched.extend(ev_list[lo:hi])
        return matched

    def query_latest(
        self,
        event_types: tuple[str, ...],
        key_name: KeyName,
        key_val: Any,
        end_sec: int,
        filter_fn: Callable[[dict[str, Any]], bool] | None = None,
    ) -> tuple[int, dict[str, Any]] | None:
        """Return (ts_sec, event) of the latest qualifying event with ts <= end_sec."""
        tkey = _typed_key(key_val)
        best: tuple[int, int, dict[str, Any]] | None = None  # (ts_sec, seq, event)
        for et in event_types:
            bucket = self._buckets.get((et, key_name, tkey))
            if bucket is None:
                continue
            ts_list, ev_list = bucket
            hi = bisect_right(ts_list, end_sec)
            for idx in range(hi - 1, -1, -1):
                ev = ev_list[idx]
                if filter_fn is not None and not filter_fn(ev):
                    continue
                ev_ts = ts_list[idx]
                ev_seq = ev.get("seq", 0)
                if best is None or (ev_ts, ev_seq) > (best[0], best[1]):
                    best = (ev_ts, ev_seq, ev)
                break  # Earlier entries in this bucket have smaller ts
        if best is None:
            return None
        return best[0], best[2]


class FeatureEngine:
    """Declarative, lazy, bisect-indexed FeatureProvider for all 49 Night Watch features."""

    def compute(
        self,
        session: "Session",
        event: dict[str, Any],
        feature_name: str,
    ) -> Any:
        spec = FEATURE_REGISTRY.get(feature_name)
        if spec is None:
            # Any f.* name not in the keyword table is missing and never computed.
            return None

        key_val = extract_key(event, spec.key)
        if key_val is None:
            # Rule Language §1.6 item 3: missing key on current event -> feature is missing.
            return None

        ts = event.get("ts")
        if not isinstance(ts, str):
            return None
        now_sec = parse_ts_seconds(ts)

        index = session.history_index
        index.sync_from_log(session.event_log)

        if spec.aggregation == "latest":
            res = index.query_latest(
                spec.event_types,
                spec.key,
                key_val,
                now_sec,
                filter_fn=spec.filter_fn,
            )
            if res is None or spec.value_field is None:
                return spec.empty_value
            _, latest_ev = res
            return resolve_event_field(latest_ev, spec.value_field)

        if spec.aggregation == "minutes_since":
            res = index.query_latest(
                spec.event_types,
                spec.key,
                key_val,
                now_sec,
                filter_fn=spec.filter_fn,
            )
            if res is None:
                return spec.empty_value
            prev_sec, _ = res
            return (now_sec - prev_sec) // 60

        # Windowed aggregations: [now_sec - W*60, now_sec] inclusive on both ends.
        assert spec.window_minutes is not None
        start_sec = now_sec - spec.window_minutes * 60
        candidates = index.query_window(
            spec.event_types,
            spec.key,
            key_val,
            start_sec,
            now_sec,
        )

        if spec.filter_fn is not None:
            candidates = [ev for ev in candidates if spec.filter_fn(ev)]

        if spec.include_current and event.get("type") in spec.event_types:
            if spec.filter_fn is None or spec.filter_fn(event):
                candidates.append(event)

        if spec.aggregation == "count":
            return len(candidates)

        if spec.aggregation == "sum":
            assert spec.value_field is not None
            total = 0
            for ev in candidates:
                val = _strict_int_val(ev, spec.value_field)
                if val is not None:
                    total += val
            return total

        if spec.aggregation == "max":
            assert spec.value_field is not None
            best_val: int | None = None
            for ev in candidates:
                val = _strict_int_val(ev, spec.value_field)
                if val is not None and (best_val is None or val > best_val):
                    best_val = val
            return best_val if best_val is not None else spec.empty_value

        if spec.aggregation == "distinct":
            assert spec.value_field is not None
            distinct_vals: set[tuple[str, Any]] = set()
            for ev in candidates:
                val = resolve_event_field(ev, spec.value_field)
                if val is not None:
                    distinct_vals.add(_typed_key(val))
            return len(distinct_vals)

        return spec.empty_value
