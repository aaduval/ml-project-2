"""Shared synthetic-data builders for tests."""

from datetime import UTC, datetime


def ts(iso: str) -> int:
    """Parse an ISO date or datetime (UTC assumed) to int epoch seconds."""
    text = iso.replace("Z", "+00:00")
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp())
