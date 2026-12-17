import pandas as pd
import pytest
from helpers import MIDNIGHT, T0, FakeClient, flight_row, tracks_for, ts

from acras_v1.api import AuthError
from acras_v1.config import CFG
from acras_v1.flights import (
    build_passes,
    download_flights,
    load_tracks,
    reduce_flight_batch,
)


def test_reduce_dedupes_cross_source():
    r = [
        flight_row(source="OPENSKY", pos="2026-07-18T10:00:00Z"),
        flight_row(source="ADSB_RECEIVER", pos="2026-07-18T10:00:00Z"),
    ]
    assert len(reduce_flight_batch(r, CFG)) == 1


def test_reduce_drops_far_points_and_falls_back_to_baro():
    r = [flight_row(km_east=2, geo=None, baro=900.0), flight_row(km_east=20)]
    out = reduce_flight_batch(r, CFG)
    assert len(out) == 1 and out["alt_m"].iloc[0] == 900.0


def test_reduce_handles_mixed_timestamp_formats_and_null_position():
    r = [
        flight_row(pos="2026-07-18T10:00:00.123Z"),
        flight_row(pos="2026-07-18T10:00:05Z"),
        {**flight_row(), "latitude": None},
    ]
    out = reduce_flight_batch(r, CFG)
    assert len(out) == 2 and out["ts"].dtype == float


def test_reduce_empty():
    out = reduce_flight_batch([], CFG)
    assert out.empty and "icao24" in out.columns


def test_download_resumes(tmp_cfg):
    c = FakeClient(hours=3)
    download_flights(c, T0, T0 + 3 * 3600, tmp_cfg)
    c2 = FakeClient(hours=3)
    assert download_flights(c2, T0, T0 + 3 * 3600, tmp_cfg) == (0, 0) and c2.calls == 0


def test_failed_hour_is_isolated_then_resumed_no_duplicates(tmp_cfg, caplog):
    got = download_flights(FakeClient(hours=3, fail_at=1), T0, T0 + 3 * 3600, tmp_cfg)
    assert got == (2, 1) and "simulated network failure" in caplog.text
    c = FakeClient(hours=3)
    assert download_flights(c, T0, T0 + 3 * 3600, tmp_cfg) == (1, 0) and c.calls == 1
    t = load_tracks(tmp_cfg, T0, T0 + 3 * 3600)
    assert len(t) == 9 and not t.duplicated(["icao24", "ts"]).any()


def test_empty_hour_is_marked_done(tmp_cfg):
    class Empty:
        calls = 0

        def get_json(self, path, params):
            self.calls += 1
            return []

    assert download_flights(Empty(), T0, T0 + 3600, tmp_cfg) == (1, 0)
    assert download_flights(Empty(), T0, T0 + 3600, tmp_cfg) == (0, 0)
    assert load_tracks(tmp_cfg, T0, T0 + 3600).empty


def test_build_passes_splits_on_gap():
    tr = tracks_for([(0, 60), (700, 760)])
    assert (build_passes(tr, CFG)["station"] == "ACRAS1-8").sum() == 2


def test_pass_across_midnight_single_row():
    tr = tracks_for([(MIDNIGHT - 30, MIDNIGHT + 30)])
    p = build_passes(tr, CFG)
    assert (p["station"] == "ACRAS1-8").sum() == 1


def test_pass_min_slant_and_elevation():
    p = build_passes(tracks_for([(0, 120)], closest_km=1.0, alt_m=1460.8), CFG).query(
        "station == 'ACRAS1-8'"
    )
    assert p["min_slant_km"].iloc[0] == pytest.approx(1.414, abs=0.05)
    assert p["elev_at_min_deg"].iloc[0] == pytest.approx(45, abs=2)
    assert bool(p["airborne"].iloc[0])
    assert p["pass_id"].iloc[0] == f"ACRAS1-8|abc123|{int(p['start_ts'].iloc[0])}"


def test_build_passes_empty():
    assert build_passes(tracks_for([(0, 60)]).iloc[0:0], CFG).empty
    assert isinstance(build_passes(tracks_for([(0, 60)]).iloc[0:0], CFG), pd.DataFrame)


def test_cli_download_and_build_passes(tmp_cfg):
    import argparse

    from acras_v1 import cli

    args = argparse.Namespace(start="2026-07-18", end="2026-07-19")
    from acras_v1.flights import passes_path

    cli._cmd_download_flights(args, tmp_cfg, client=FakeClient(hours=24))
    assert cli._cmd_build_passes(argparse.Namespace(), tmp_cfg) == 0
    assert not pd.read_parquet(passes_path(tmp_cfg)).empty


def test_auth_error_propagates_from_flights(tmp_cfg):
    class Denied:
        def get_json(self, path, params):
            raise AuthError("denied")

    with pytest.raises(AuthError):
        download_flights(Denied(), T0, T0 + 3600, tmp_cfg)
    assert not (tmp_cfg.data_dir() / "raw" / "flights" / "_done.txt").exists()


def test_cli_download_flights_exit_code_on_failure(tmp_cfg):
    import argparse

    from acras_v1 import cli

    args = argparse.Namespace(start="2026-07-18", end="2026-07-19")
    rc = cli._cmd_download_flights(args, tmp_cfg, client=FakeClient(hours=24, fail_at=3))
    assert rc == 1
    assert cli._cmd_download_flights(args, tmp_cfg, client=FakeClient(hours=24)) == 0


class _RowsClient:
    """Fake client returning the given (iso time, type code) points in the requested hour."""

    def __init__(self, points, icao24="abc123"):
        self.points, self.icao24 = points, icao24

    def get_json(self, path, params):
        lo, hi = ts(params["from"]), ts(params["to"])
        return [
            flight_row(pos=p, type_code=t, icao24=self.icao24, km_east=1.0)
            for p, t in self.points
            if lo <= ts(p) < hi
        ]


def test_type_resolved_across_hour_files_gives_one_prop_pass(tmp_cfg):
    points = [
        ("2026-07-18T23:59:30Z", None),
        ("2026-07-18T23:59:50Z", None),
        ("2026-07-19T00:00:10Z", "PC12"),
        ("2026-07-19T00:00:30Z", "PC12"),
    ]
    start = ts("2026-07-18T23:00:00Z")
    assert download_flights(_RowsClient(points), start, start + 2 * 3600, tmp_cfg) == (2, 0)
    tracks = load_tracks(tmp_cfg, start, start + 2 * 3600)
    assert set(tracks["cls"]) == {"PROP"} and set(tracks["type_code"]) == {"PC12"}
    p = build_passes(tracks, tmp_cfg)
    assert len(p[p["station"] == "ACRAS1-8"]) == 1
    assert p["cls"].eq("PROP").all() and p["type_code"].eq("PC12").all()


def test_type_resolution_most_frequent_then_smallest(tmp_cfg):
    base = ts("2026-07-18T10:00:00Z")
    pts = [(f"2026-07-18T10:00:{s:02d}Z", c) for s, c in enumerate(["C172", "PC12", "PC12", "C172", None])]
    download_flights(_RowsClient(pts), base, base + 3600, tmp_cfg)
    t = load_tracks(tmp_cfg, base, base + 3600)
    assert set(t["type_code"]) == {"C172"}  # 2-2 tie -> lexicographically smallest
    pts = pts[:3]
    other = tmp_cfg.data_dir() / "raw"
    import shutil

    shutil.rmtree(other)
    download_flights(_RowsClient(pts), base, base + 3600, tmp_cfg)
    assert set(load_tracks(tmp_cfg, base, base + 3600)["type_code"]) == {"PC12"}


@pytest.mark.parametrize("start,end", [(T0 + 1, T0 + 3600), (T0, T0 + 3601)])
def test_download_flights_rejects_unaligned_bounds(tmp_cfg, start, end):
    with pytest.raises(ValueError, match="multiple of 3600"):
        download_flights(FakeClient(hours=1), start, end, tmp_cfg)


def test_icao24_is_normalised():
    rows = [
        flight_row(icao24=" ABC123 ", pos="2026-07-18T10:00:00Z"),
        flight_row(icao24="abc123", pos="2026-07-18T10:00:00Z"),
    ]
    out = reduce_flight_batch(rows, CFG)
    assert out["icao24"].tolist() == ["abc123"]


@pytest.mark.parametrize("bad", ["2026-07-18T10:00:00", "2026-07-18T00:00:00Z", "nope"])
def test_cli_rejects_non_date_arguments(bad, capsys):
    from acras_v1.cli import main

    with pytest.raises(SystemExit) as e:
        main(["download-flights", "--start", bad, "--end", "2026-07-20"])
    assert e.value.code == 2 and "YYYY-MM-DD" in capsys.readouterr().err


def test_main_exits_1_on_auth_error(monkeypatch, caplog):
    from acras_v1 import cli

    def boom(args, cfg, client=None):
        raise AuthError("HTTP 401")

    monkeypatch.setattr(cli, "_cmd_download_flights", boom)
    assert cli.main(["download-flights", "--start", "2026-07-18", "--end", "2026-07-19"]) == 1
    assert "HTTP 401" in caplog.text
