"""Shared synthetic-data builders for tests."""

from datetime import UTC, datetime


def ts(iso: str) -> int:
    """Parse an ISO date or datetime (UTC assumed) to int epoch seconds."""
    text = iso.replace("Z", "+00:00")
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp())


STREAM_WIDTHS: dict[str, int] = {
    "lfSpectrogram": 801,
    "vlfSpectrogram": 200,
    "lfAzimuth": 180,
    "vlfAzimuth": 180,
    "lfElevation": 45,
    "vlfElevation": 45,
}


def _values(sec_idx: int, width: int, salt: int) -> list[int]:
    """Deterministic small ints (-100..99) derived from the second index."""
    return [((sec_idx * 7 + i * 3 + salt) % 200) - 100 for i in range(width)]


def historic_payload(start_ts: int, n: int, **overrides: list) -> dict:
    """Historic-API payload with n consecutive seconds in every stream."""
    payload: dict = {
        name: [
            {"startTime": (start_ts + k) * 1000, "values": _values(start_ts + k, width, j)}
            for k in range(n)
        ]
        for j, (name, width) in enumerate(STREAM_WIDTHS.items())
    }
    payload.update(overrides)
    return payload


def last_record(ts: int) -> dict:
    """A single /last record whose dateTime has fractional seconds."""
    iso = datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%dT%H:%M:%S") + ".022Z"
    rec: dict = {"dateTime": iso}
    for j, (name, width) in enumerate(STREAM_WIDTHS.items()):
        rec[name] = [{"startTime": ts * 1000, "values": _values(ts, width, j)}]
    return rec
