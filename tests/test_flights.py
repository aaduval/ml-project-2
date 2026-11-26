import pandas as pd
import pytest
from helpers import MIDNIGHT, T0, FakeClient, flight_row, tracks_for

from acras.api import AuthError
from acras.config import CFG
from acras.flights import (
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

    from acras import cli

    args = argparse.Namespace(start="2026-07-18", end="2026-07-19")
    from acras.flights import passes_path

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

    from acras import cli

    args = argparse.Namespace(start="2026-07-18", end="2026-07-19")
    rc = cli._cmd_download_flights(args, tmp_cfg, client=FakeClient(hours=24, fail_at=3))
    assert rc == 1
    assert cli._cmd_download_flights(args, tmp_cfg, client=FakeClient(hours=24)) == 0
