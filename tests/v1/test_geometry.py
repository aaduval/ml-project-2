import numpy as np
import pandas as pd
import pytest
from helpers import straight_track

from acras_v1.config import CFG
from acras_v1.geometry import (
    apparent_geometry,
    interpolate_tracks,
    speed_of_sound,
    station_geometry,
)

APP_COLS = [
    "icao24", "seg", "ts_sound", "slant_km", "azimuth_deg", "elevation_deg", "on_ground", "cls",
]


def test_bearings_and_elevation():
    st = CFG.stations["ACRAS1-8"]
    north = station_geometry(np.array([st.lat + 1 / 111.2]), np.array([st.lon]), np.array([st.alt_m]), st)
    east = station_geometry(np.array([st.lat]), np.array([st.lon + 1 / 76.7]), np.array([st.alt_m]), st)
    up = station_geometry(np.array([st.lat]), np.array([st.lon]), np.array([st.alt_m + 1000]), st)
    assert north.azimuth_deg[0] == pytest.approx(0, abs=0.5)
    assert east.azimuth_deg[0] == pytest.approx(90, abs=0.5)
    assert up.elevation_deg[0] == pytest.approx(90, abs=0.1) and up.slant_km[0] == pytest.approx(1.0, abs=1e-3)


def test_azimuth_in_range_for_west_and_south():
    st = CFG.stations["ACRAS1-8"]
    g = station_geometry(
        np.array([st.lat - 0.01, st.lat]), np.array([st.lon, st.lon - 0.01]),
        np.array([st.alt_m, st.alt_m]), st,
    )
    assert g.azimuth_deg[0] == pytest.approx(180, abs=0.5)
    assert g.azimuth_deg[1] == pytest.approx(270, abs=0.5)


def test_null_altitude_uses_horizontal():
    st = CFG.stations["ACRAS1-8"]
    g = station_geometry(np.array([st.lat]), np.array([st.lon + 1 / 76.7]), np.array([np.nan]), st)
    assert g.slant_km[0] == pytest.approx(g.horiz_km[0]) and np.isnan(g.elevation_deg[0])


def test_speed_of_sound():
    assert speed_of_sound(20.0) == pytest.approx(343.2, abs=0.1)


def test_straight_track_closest_point_is_due_south():
    st = CFG.stations["ACRAS1-8"]
    trk = straight_track(st, closest_km=2.0, alt_m=1000, speed_ms=60, t_closest=100, duration_s=60)
    assert trk["ts"].iloc[0] == 70 and trk["ts"].iloc[-1] == 130 and len(trk) == 61
    g = station_geometry(trk["lat"].to_numpy(), trk["lon"].to_numpy(), trk["alt_m"].to_numpy(), st)
    i = int(np.argmin(g.horiz_km))
    assert trk["ts"].iloc[i] == 100
    assert g.horiz_km[i] == pytest.approx(2.0, abs=0.01)
    assert g.azimuth_deg[i] == pytest.approx(180, abs=0.5)
    assert g.azimuth_deg[0] > 180 > g.azimuth_deg[-1] or g.azimuth_deg[0] < 180 < g.azimuth_deg[-1]
    # flies east: longitude increases, ~60 m/s
    assert trk["lon"].is_monotonic_increasing
    assert not trk["on_ground"].any() and (trk["cls"] == "PROP").all()


def test_interpolation_does_not_bridge_gaps():
    pts = pd.concat([straight_track(CFG.stations["ACRAS1-8"], 2, 1000, 60, 0, 60),
                     straight_track(CFG.stations["ACRAS1-8"], 2, 1000, 60, 500, 60)])
    out = interpolate_tracks(pts.iloc[::5], gap_s=120)
    assert out["seg"].nunique() == 2 and not out["ts"].between(40, 460, inclusive="neither").any()


def test_interpolation_handles_nan_altitude_and_keeps_columns():
    st = CFG.stations["ACRAS1-8"]
    trk = straight_track(st, 2, np.nan, 60, 0, 60, cls="HELI", icao24="zzz")
    out = interpolate_tracks(trk.iloc[::7], gap_s=120)
    assert out["alt_m"].isna().all()
    assert (out["cls"] == "HELI").all() and (out["icao24"] == "zzz").all()
    assert not out["on_ground"].any()
    assert (out["ts"] % 1 == 0).all() and out["ts"].is_monotonic_increasing


def test_interpolation_empty():
    out = interpolate_tracks(straight_track(CFG.stations["ACRAS1-8"], 2, 1, 1, 0, 10).iloc[:0], 120)
    assert out.empty and "seg" in out.columns


def test_apparent_delay_for_hovering_source():
    st = CFG.stations["ACRAS1-8"]
    trk = straight_track(st, closest_km=3.4320, alt_m=st.alt_m, speed_ms=0.0, t_closest=1000, duration_s=60)
    app = apparent_geometry(interpolate_tracks(trk, 120), st, temp_c=20.0, delta_s=-2.0)
    assert app["ts_sound"].min() == trk["ts"].min() + 10 - 2  # 3.432 km / 343.2 m/s = 10 s


def test_apparent_geometry_columns_and_values():
    st = CFG.stations["ACRAS1-8"]
    trk = straight_track(st, 2.0, st.alt_m + 500, 60, 1000, 120)
    app = apparent_geometry(interpolate_tracks(trk, 120), st, 10.0, 0.0)
    assert list(app.columns) == APP_COLS
    assert app["ts_sound"].dtype == np.int64
    assert app["ts_sound"].is_monotonic_increasing and app["ts_sound"].is_unique
    assert app["azimuth_deg"].between(0, 360, inclusive="left").all()
    assert app["slant_km"].min() == pytest.approx(np.hypot(2.0, 0.5), abs=0.02)


def test_apparent_geometry_empty():
    st = CFG.stations["ACRAS1-8"]
    empty = interpolate_tracks(straight_track(st, 2, 1, 1, 0, 10).iloc[:0], 120)
    app = apparent_geometry(empty, st, 10.0, 0.0)
    assert app.empty and list(app.columns) == APP_COLS


def test_apparent_geometry_azimuth_wraps_across_north():
    st = CFG.stations["ACRAS1-8"]
    # aircraft 2 km due north, flying east: azimuth crosses 0 -> small values and ~359 coexist
    trk = straight_track(st, -2.0, st.alt_m + 100, 100, 1000, 120)
    app = apparent_geometry(interpolate_tracks(trk, 120), st, 10.0, 0.0)
    assert app["azimuth_deg"].between(0, 360, inclusive="left").all()
    az = app["azimuth_deg"].to_numpy()
    assert (az > 350).any() and (az < 10).any()  # crosses north
    step = np.abs((np.diff(az) + 180) % 360 - 180)  # circular step
    assert step.max() < 20  # no interpolation across the wrap through 180 deg
