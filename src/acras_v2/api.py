"""ACRAS REST client and immutable raw cache.

Every successful reply is stored gzip-compressed exactly as received, one file per request. A request whose file
exists is never sent again, so downloads resume after an interruption. The REST API allows at most 60 requests per
minute: the client paces its calls and pauses after an HTTP 429.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
from dotenv import dotenv_values

from acras_v2.config import API_BASE, RAW, ROOT, ZONE_NAME

log = logging.getLogger(__name__)

USER_AGENT = "ml-acras-detector/0.1"


class ApiError(RuntimeError):
    pass


def load_api_key() -> str:
    key = os.environ.get("ACRAS_API_KEY") or dotenv_values(ROOT / ".env").get("ACRAS_API_KEY")
    if not key:
        raise ApiError("ACRAS_API_KEY not set (environment or .env)")
    return key.strip()


def iso(t: datetime) -> str:
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def day_start(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=UTC)


class SharedPacer:
    """Spaces request starts by at least min_interval_s across all processes of this machine that use the same
    file. The API seems to enforce a minimum spacing between requests (two processes pacing independently got 429
    replies at a combined rate far below 60 per minute), so concurrent downloads must share one pacer."""

    def __init__(self, path: Path, min_interval_s: float) -> None:
        self.stamp = path
        self.lock = path.with_name(path.name + ".lock")
        self.min_interval_s = min_interval_s
        path.parent.mkdir(parents=True, exist_ok=True)

    def wait(self) -> None:
        while True:
            try:
                os.mkdir(self.lock)  # atomic: only one process holds the lock
                break
            except FileExistsError:
                try:
                    if time.time() - os.path.getmtime(self.lock) > 30:  # stale lock of a killed process
                        os.rmdir(self.lock)
                except OSError:
                    pass
                time.sleep(0.02)
        try:
            last = float(self.stamp.read_text()) if self.stamp.exists() else 0.0
            wait = last + self.min_interval_s - time.time()
            if wait > 0:
                time.sleep(wait)
            self.stamp.write_text(repr(time.time()))
        finally:
            os.rmdir(self.lock)


class AcrasClient:
    """Paced GET requests on the REST API, with retries."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = API_BASE,
        min_interval_s: float = 1.1,
        timeout_s: float = 60.0,
        max_retries: int = 8,
        shared_pacer: Path | None = None,
    ) -> None:
        self._http = httpx.Client(
            base_url=base_url,
            headers={"X-API-Key": api_key or load_api_key(), "User-Agent": USER_AGENT, "Accept": "application/json"},
            timeout=timeout_s,
        )
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self._last_start = 0.0
        self._shared = SharedPacer(shared_pacer, min_interval_s) if shared_pacer else None
        self.n_requests = 0
        self.bytes_received = 0

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> AcrasClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _pace(self) -> None:
        if self._shared is not None:
            self._shared.wait()
            return
        wait = self._last_start + self.min_interval_s - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_start = time.monotonic()

    def get(self, path: str, params: dict | None = None) -> bytes:
        """Return the body of a 200 reply; retry on 429, 5xx and network errors."""
        for attempt in range(self.max_retries + 1):
            self._pace()
            try:
                r = self._http.get(path, params=params)
            except httpx.TransportError as exc:
                wait = min(120.0, 5.0 * 2**attempt)
                log.warning("network error on %s %s: %s; retry in %.0f s", path, params, exc, wait)
                time.sleep(wait)
                continue
            self.n_requests += 1
            if r.status_code == 200:
                self.bytes_received += len(r.content)
                return r.content
            if r.status_code == 429:
                log.warning("429 on %s; pausing 61 s", path)
                time.sleep(61.0)
                continue
            if r.status_code >= 500:
                wait = min(120.0, 5.0 * 2**attempt)
                log.warning("HTTP %s on %s %s; retry in %.0f s", r.status_code, path, params, wait)
                time.sleep(wait)
                continue
            raise ApiError(f"HTTP {r.status_code} on {path} {params}: {r.text[:200]}")
        raise ApiError(f"retries exhausted on {path} {params}")


@dataclass(frozen=True)
class RawCache:
    """Immutable cache of raw API replies under data/v2/raw/."""

    root: Path = RAW

    def registry(self, name: str) -> Path:
        return self.root / "registry" / f"{name}.json.gz"

    def flights(self, day: date, hour: int) -> Path:
        return self.root / "flights" / day.isoformat() / f"{hour:02d}.json.gz"

    def meteo(self, day: date) -> Path:
        return self.root / "meteo" / f"{day.isoformat()}.json.gz"

    def sonic(self, station: str, day: date, hour: int) -> Path:
        return self.root / "sonic" / station / day.isoformat() / f"{hour:02d}.json.gz"

    @staticmethod
    def write(path: Path, body: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(gzip.compress(body, compresslevel=1))  # level 6 cost 0.7 s per SONIC hour, level 1 0.14 s
        os.replace(tmp, path)  # atomic: a file either exists complete or not at all

    @staticmethod
    def read_json(path: Path):
        return json.loads(gzip.decompress(path.read_bytes()))


def fetch(client: AcrasClient, path_on_disk: Path, endpoint: str, params: dict | None = None) -> Path:
    if not path_on_disk.exists():
        RawCache.write(path_on_disk, client.get(endpoint, params))
    return path_on_disk


def fetch_registry(client: AcrasClient, cache: RawCache, refresh: bool = False) -> None:
    for name, endpoint in (("station-registry", "/api/station-registry"), ("zones", "/api/zones")):
        p = cache.registry(name)
        if refresh and p.exists():
            p.unlink()
        fetch(client, p, endpoint)


def stations(cache: RawCache | None = None) -> dict[str, dict]:
    """Station name -> registry entry (id, latitude, longitude, altitude, ...), from the cached registry."""
    cache = cache or RawCache()
    return {s["name"]: s for s in RawCache.read_json(cache.registry("station-registry"))}


def zone(cache: RawCache | None = None, name: str = ZONE_NAME) -> dict:
    cache = cache or RawCache()
    zones = RawCache.read_json(cache.registry("zones"))
    for z in zones:
        if z["name"] == name:
            return z
    raise ApiError(f"zone {name!r} not in the registry")


def fetch_flights_hour(client: AcrasClient, cache: RawCache, zone_id: str, day: date, hour: int) -> Path:
    t = day_start(day) + timedelta(hours=hour)
    params = {"from": iso(t), "to": iso(t + timedelta(hours=1)), "zoneId": zone_id}
    return fetch(client, cache.flights(day, hour), "/api/flight-data/historic", params)


def fetch_meteo_day(client: AcrasClient, cache: RawCache, zone_id: str, day: date) -> Path:
    t = day_start(day)
    params = {"from": iso(t), "to": iso(t + timedelta(days=1)), "zoneId": zone_id}
    return fetch(client, cache.meteo(day), "/api/meteo-data/historic", params)


def fetch_sonic_hour(client: AcrasClient, cache: RawCache, station: str, day: date, hour: int) -> Path:
    t = day_start(day) + timedelta(hours=hour)
    params = {"from": iso(t), "to": iso(t + timedelta(hours=1)), "stationName": station}
    return fetch(client, cache.sonic(station, day, hour), "/api/sonic-data/historic", params)
