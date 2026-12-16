"""The extra hours: which passages may be added, which hours they need, and a download that can stop and resume."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from acras_v2 import extra
from acras_v2.api import ApiError, RawCache
from acras_v2.download import download_hours

SPLIT = {"train": ["2026-01-01"], "test": ["2026-01-10"]}


def passage(day, hms, seconds=60, station="ACRAS1-8", engine="turboprop"):
    t = int(np.datetime64(f"{day}T{hms}", "s").astype(int))
    return {"station": station, "day": day, "start_t": t, "end_t": t + seconds - 1, "engine": engine}


def test_only_days_away_from_the_test_days_with_a_recording_station():
    days = ["2026-01-01", "2026-01-08", "2026-01-09", "2026-01-10", "2026-01-11", "2026-01-12", "2026-01-13"]
    p = pd.DataFrame([passage(d, "12:30:00") for d in days])
    cov = pd.DataFrame({"day": days, "ACRAS1-8": [True] * 6 + [False]})
    assert extra.extra_passages(p, SPLIT, cov)["day"].tolist() == ["2026-01-08", "2026-01-12"]
    assert extra.extra_passages(p, SPLIT, cov, with_noon_gaps=True)["day"].tolist() == ["2026-01-08", "2026-01-12",
                                                                                    "2026-01-13"]  # fmt: skip


def test_hours_include_the_ten_minutes_before_and_pistons_come_first():
    p = pd.DataFrame(
        [
            passage("2026-01-20", "12:30:00"),  # hour 12 only
            passage("2026-01-21", "12:09:59"),  # the background needs 11:59:59
            passage("2026-01-22", "00:05:00"),  # the hour before is on the previous day
            passage("2026-01-23", "09:30:00", engine="piston"),
        ]
    )
    h = extra.station_hours(p)
    got = set(h[["day", "hour"]].itertuples(index=False, name=None))
    assert got == {("2026-01-20", 12), ("2026-01-21", 11), ("2026-01-21", 12), ("2026-01-21", 23), ("2026-01-22", 0),
                   ("2026-01-23", 9)}  # fmt: skip
    assert h.loc[0, ["day", "piston"]].tolist() == ["2026-01-23", True] and not h["piston"][1:].any()


class FakeClient:
    def __init__(self, fail=()):
        self.bytes_received, self.asked, self.fail = 0, [], set(fail)

    def get(self, path, params=None):
        self.asked.append(params["from"])
        if len(self.asked) in self.fail:
            raise ApiError("HTTP 400")
        self.bytes_received += 10**9
        return b"[]"


def hours(n):
    return pd.DataFrame({"station": "ACRAS1-8", "day": "2026-01-20", "hour": range(n), "piston": True})


def test_download_stops_at_the_limit_and_resumes(tmp_path):
    cache, client = RawCache(tmp_path), FakeClient()
    download_hours(client, cache, hours(6), max_gb=2)
    assert len(client.asked) == 2
    again = FakeClient()
    assert download_hours(again, cache, hours(6)) == 0
    assert len(again.asked) == 4  # the two first hours are not asked again
    assert cache.sonic("ACRAS1-8", date(2026, 1, 20), 5).exists()


def test_one_failed_hour_does_not_stop_the_download_but_many_do(tmp_path):
    cache = RawCache(tmp_path / "a")
    assert download_hours(FakeClient(fail=[2]), cache, hours(4)) == 1
    assert not cache.sonic("ACRAS1-8", date(2026, 1, 20), 1).exists()
    with pytest.raises(ApiError):
        download_hours(FakeClient(fail=range(1, 99)), RawCache(tmp_path / "b"), hours(8), max_failures=3)


def test_helicopter_seconds_become_passes_and_hours():
    t = np.array([100, 101, 102, 150, 400, 401])  # a gap of 48 s is the same pass, 250 s is a new one
    start, end = extra.intervals(t, merge_s=60)
    assert start.tolist() == [100, 400] and end.tolist() == [150, 401]
    assert extra.intervals(np.array([], dtype=np.int64))[0].size == 0
    day0 = int(pd.Timestamp("2026-03-10", tz="UTC").timestamp())
    passes = pd.DataFrame(
        {"station": "ACRAS1-8", "start_t": [day0 + 3600 + 300], "end_t": [day0 + 3600 + 400], "day": "2026-03-10"}
    ).assign(engine="helicopter")
    hours = extra.station_hours(passes)
    assert hours["hour"].tolist() == [0, 1] and not hours["piston"].any()  # 10 min before reaches the hour before


def test_the_type_tables_have_their_command(monkeypatch):
    from acras_v2 import aircraft_types, cli

    called = []
    monkeypatch.setattr(aircraft_types, "download_tables", lambda: called.append(True))
    cli.main(["download", "tables"])
    assert called == [True]
