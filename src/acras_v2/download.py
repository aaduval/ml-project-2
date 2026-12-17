"""Download stages: registry, meteo and flights for the whole period, SONIC for chosen days."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta

import pandas as pd

from acras_v2.api import (
    AcrasClient,
    ApiError,
    RawCache,
    fetch_flights_hour,
    fetch_meteo_day,
    fetch_registry,
    fetch_sonic_hour,
    stations,
    zone,
)
from acras_v2.config import FIRST_DAY

log = logging.getLogger(__name__)


def all_days(first: date = FIRST_DAY, last: date | None = None) -> list[date]:
    last = last or (datetime.now(UTC).date() - timedelta(days=1))
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


class Progress:
    def __init__(self, total: int, label: str, every: int = 50) -> None:
        self.total, self.label, self.every = total, label, every
        self.done = 0
        self.t0 = time.monotonic()

    def step(self, note: str = "") -> None:
        self.done += 1
        if self.done % self.every == 0 or self.done == self.total:
            el = time.monotonic() - self.t0
            eta = el / self.done * (self.total - self.done)
            log.info(
                "%s: %d/%d (%s) elapsed %.1f min, eta %.1f min",
                self.label,
                self.done,
                self.total,
                note,
                el / 60,
                eta / 60,
            )


def download_registry(client: AcrasClient, cache: RawCache, refresh: bool = False) -> None:
    fetch_registry(client, cache, refresh=refresh)
    log.info("registry: stations %s, zone %s", list(stations(cache)), zone(cache)["name"])


def download_meteo(client: AcrasClient, cache: RawCache, days: Iterable[date]) -> None:
    days = list(days)
    z = zone(cache)["id"]
    p = Progress(len(days), "meteo", every=25)
    for d in days:
        fetch_meteo_day(client, cache, z, d)
        p.step(d.isoformat())


def download_flights(
    client: AcrasClient, cache: RawCache, days: Iterable[date], hours: Iterable[int] = range(24)
) -> None:
    days, hours = list(days), list(hours)
    z = zone(cache)["id"]
    p = Progress(len(days) * len(hours), "flights", every=240)
    for d in days:
        for h in hours:
            fetch_flights_hour(client, cache, z, d, h)
            p.step(d.isoformat())


def download_sonic(client: AcrasClient, cache: RawCache, days: Iterable[date], station_names: list[str]) -> None:
    days = list(days)
    p = Progress(len(days) * 24 * len(station_names), "sonic", every=48)
    for d in days:
        for name in station_names:
            for h in range(24):
                fetch_sonic_hour(client, cache, name, d, h)
                p.step(f"{name} {d}")


def download_hours(
    client: AcrasClient, cache: RawCache, hours: pd.DataFrame, max_gb: float | None = None, max_failures: int = 5
) -> int:
    """SONIC of the given station-hours (extra.station_hours), in order; hours already in the cache are skipped. Stops
    once max_gb were received, or after max_failures failed hours in a row. Returns the number of failed hours: running
    the command again tries them again."""
    todo = [
        (r.station, date.fromisoformat(r.day), int(r.hour))
        for r in hours.itertuples()
        if not cache.sonic(r.station, date.fromisoformat(r.day), int(r.hour)).exists()
    ]
    log.info("extra hours: %d wanted, %d already here", len(hours), len(hours) - len(todo))
    p = Progress(len(todo), "extra hours", every=25)
    failed = in_a_row = 0
    for station, d, h in todo:
        if max_gb is not None and client.bytes_received >= max_gb * 1e9:
            log.info("stopped: %.1f GB received, limit %.1f GB", client.bytes_received / 1e9, max_gb)
            break
        try:
            fetch_sonic_hour(client, cache, station, d, h)
            in_a_row = 0
        except ApiError as exc:
            log.warning("%s %s %02d h failed: %s", station, d, h, exc)
            failed, in_a_row = failed + 1, in_a_row + 1
            if in_a_row >= max_failures:
                raise
        p.step(f"{station} {d}, {client.bytes_received / 1e9:.1f} GB received")
    return failed
