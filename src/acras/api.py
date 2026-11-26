"""Serial ACRAS API client: one request at a time, 429-aware, key kept out of errors."""

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from acras.config import CFG
from acras.sound import SoundBlock, concat, empty, parse_sonic_payload

log = logging.getLogger(__name__)

HOUR_S = 3600
DAY_S = 86400
_DEFAULT_RETRY_AFTER_S = 5.0
_NET_BACKOFF_S = 5
_TIMEOUT_S = 120
_HTTP_TOO_MANY = 429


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
        for attempt in range(1, self._max_tries + 1):
            try:
                with self._opener(req, timeout=_TIMEOUT_S) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as e:
                if e.code != _HTTP_TOO_MANY:
                    raise RuntimeError(f"{path} {params.get('from')}: HTTP {e.code}") from None
                wait = float(e.headers.get("Retry-After") or _DEFAULT_RETRY_AFTER_S)
                log.info("%s: HTTP 429, retry in %.0fs (try %d)", path, wait, attempt)
                self._sleep(wait)
            except (urllib.error.URLError, TimeoutError):
                log.info("%s: network error, retry (try %d)", path, attempt)
                self._sleep(_NET_BACKOFF_S * attempt)
        raise RuntimeError(f"{path} {params.get('from')}: gave up after {self._max_tries} tries")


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
