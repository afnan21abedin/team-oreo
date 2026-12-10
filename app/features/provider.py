from __future__ import annotations

from typing import Any, Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from app.session import Session


class FeatureProvider(Protocol):
    """Interface for computing historical f.* features for an event."""

    def compute(self, session: "Session", event: dict[str, Any], feature_name: str) -> Any:
        ...


class NullFeatureProvider:
    """Phase 3 placeholder provider: returns None for every f.* feature."""

    def compute(self, session: "Session", event: dict[str, Any], feature_name: str) -> Any:
        return None
