"""Shared synthetic-data builders for tests."""

import email.message
import io
import json
import urllib.error
import urllib.request
from datetime import UTC, datetime
from typing import Self

import numpy as np
import pandas as pd

from acras.config import Station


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
    """A flat /last record: dateTime with fractional seconds, one int list per stream."""
    iso = datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%dT%H:%M:%S") + ".022Z"
    rec: dict = {"dateTime": iso}
    for j, (name, width) in enumerate(STREAM_WIDTHS.items()):
        rec[name] = _values(ts, width, j)
    return rec


class _FakeResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class FakeOpener:
    """Stand-in for urllib.request.urlopen: replays (status, json, headers) in order."""

    def __init__(self, responses: list[tuple[int, dict | list, dict[str, str]]]) -> None:
        self._responses = list(responses)
        self.requests: list[urllib.request.Request] = []

    def __call__(self, req: urllib.request.Request, timeout: float | None = None) -> _FakeResponse:
        self.requests.append(req)
        code, body, headers = self._responses.pop(0)
        if code >= 400:
            msg = email.message.Message()
            for k, v in headers.items():
                msg[k] = v
            raise urllib.error.HTTPError(
                req.full_url, code, "error", msg, io.BytesIO(json.dumps(body).encode())
            )
        return _FakeResponse(json.dumps(body).encode())


KM_PER_DEG_LAT = 111.2
KM_PER_DEG_LON_EQ = 111.32


def straight_track(
    station: Station,
    closest_km: float,
    alt_m: float,
    speed_ms: float,
    t_closest: float,
    duration_s: float,
    cls: str = "PROP",
    icao24: str = "abc123",
) -> pd.DataFrame:
    """Aircraft flying due east, 1 point/s; at t_closest it is closest_km due south of station.

    alt_m is absolute (above sea level) and may be NaN. Flat-earth conversion.
    """
    ts_arr = np.arange(t_closest - duration_s / 2, t_closest + duration_s / 2 + 1e-9, 1.0)
    lat = station.lat - closest_km / KM_PER_DEG_LAT
    km_per_deg_lon = KM_PER_DEG_LON_EQ * np.cos(np.radians(lat))
    lon = station.lon + speed_ms * (ts_arr - t_closest) / 1000.0 / km_per_deg_lon
    return pd.DataFrame(
        {
            "icao24": icao24,
            "ts": ts_arr,
            "lat": lat,
            "lon": lon,
            "alt_m": float(alt_m),
            "on_ground": False,
            "cls": cls,
        }
    )
