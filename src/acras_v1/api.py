"""Serial ACRAS API client: one request at a time, 429-aware, key kept out of errors."""

import email.utils
import http.client
import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from acras_v1.config import CFG
from acras_v1.sound import SoundBlock, concat, empty, parse_sonic_payload

log = logging.getLogger(__name__)

HOUR_S = 3600
DAY_S = 86400
_DEFAULT_RETRY_AFTER_S = 5.0
_NET_BACKOFF_S = 5
_MAX_BACKOFF_S = 300
_MIN_WAIT_S = 1.0
_RETRY_HTTP = frozenset({500, 502, 503, 504})
_AUTH_HTTP = frozenset({401, 403})
_TIMEOUT_S = 120
_HTTP_TOO_MANY = 429


class AuthError(RuntimeError):
    """The API rejected the key (HTTP 401/403); retrying or continuing is pointless."""


def _retry_after_s(value: str | None) -> float:
    """Seconds from a Retry-After header (number or HTTP-date); default 5, at least 1."""
    if not value:
        return _DEFAULT_RETRY_AFTER_S
    try:
        wait = float(value)
    except ValueError:
        try:
            wait = (email.utils.parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds()
        except (TypeError, ValueError):
            return _DEFAULT_RETRY_AFTER_S
    return max(wait, _MIN_WAIT_S)


class ApiClient:
    def __init__(
        self,
        key: str,
        base: str = CFG.api_base,
        opener: Callable[..., Any] = urllib.request.urlopen,
        sleep: Callable[[float], None] = time.sleep,
        max_tries: int = 60,
    ) -> None:
        self._key = key
        self._base = base if base.endswith("/") else base + "/"
        self._opener = opener
        self._sleep = sleep
        self._max_tries = max_tries

    def __repr__(self) -> str:
        return f"ApiClient(base={self._base!r})"

    def get_json(self, path: str, params: dict[str, str]) -> Any:
        url = self._base + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"X-API-Key": self._key})
        where = f"{path} {params.get('from')}"
        cause = "no attempt"
        for attempt in range(1, self._max_tries + 1):
            try:
                with self._opener(req, timeout=_TIMEOUT_S) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as e:
                code = e.code
                headers = e.headers
                e.close()
                if code in _AUTH_HTTP:
                    raise AuthError(f"{where}: HTTP {code} (check the API key)") from None
                if code == _HTTP_TOO_MANY:
                    wait = _retry_after_s(headers.get("Retry-After") if headers else None)
                elif code in _RETRY_HTTP:
                    wait = min(_NET_BACKOFF_S * attempt, _MAX_BACKOFF_S)
                else:
                    raise RuntimeError(f"{where}: HTTP {code}") from None
                cause = f"HTTP {code}"
            except (OSError, http.client.HTTPException, json.JSONDecodeError) as e:
                wait = min(_NET_BACKOFF_S * attempt, _MAX_BACKOFF_S)
                cause = type(e).__name__
            log.warning(
                "%s: %s, retry %d/%d in %.0fs", where, cause, attempt, self._max_tries, wait
            )
            self._sleep(wait)
        raise RuntimeError(
            f"{where}: gave up after {self._max_tries} tries (last cause: {cause})"
        )


def iso(ts: int) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def chunks(start_ts: int, end_ts: int, max_s: int) -> list[tuple[int, int]]:
    """Split [start_ts, end_ts) into consecutive pieces of at most max_s seconds."""
    return [(s, min(s + max_s, end_ts)) for s in range(start_ts, end_ts, max_s)]


def _window(a: int, b: int) -> dict[str, str]:
    return {"from": iso(a), "to": iso(b)}


def _fetch_list(
    client: Any, path: str, extra: dict[str, str], start_ts: int, end_ts: int, max_s: int
) -> list[dict]:
    out: list[dict] = []
    for a, b in chunks(start_ts, end_ts, max_s):
        out.extend(client.get_json(path, {**extra, **_window(a, b)}))
    return out


def fetch_flights(client: Any, start_ts: int, end_ts: int) -> list[dict]:
    return _fetch_list(
        client, "flight-data/historic", {"zoneId": CFG.zone_id}, start_ts, end_ts, HOUR_S
    )


def fetch_meteo(client: Any, start_ts: int, end_ts: int) -> list[dict]:
    return _fetch_list(
        client, "meteo-data/historic", {"zoneId": CFG.zone_id}, start_ts, end_ts, DAY_S
    )


def fetch_sonic(client: Any, station: str, start_ts: int, end_ts: int) -> SoundBlock:
    blocks = [
        parse_sonic_payload(
            client.get_json("sonic-data/historic", {"stationName": station, **_window(a, b)}),
            station,
        )
        for a, b in chunks(start_ts, end_ts, HOUR_S)
    ]
    return concat(blocks) if blocks else empty(station)
