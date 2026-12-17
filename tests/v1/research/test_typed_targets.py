import math
import os
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest
from helpers import NOON, ST1, random_windows, straight_track, ts, write_tracks

from acras_v1.aircraft_types import AircraftClass
from acras_v1.config import CFG
from acras_v1.dataset import WindowSet
from acras_v1.evaluate import truth_passes
from acras_v1.flights import build_passes, passes_path
from acras_v1.geometry import interpolate_tracks
from acras_v1.labels import Label, build_labels, labels_path, load_labels
from acras_v1.research import targets
from acras_v1.research.targets import CLASSES, as_target, single_class, typed_targets

ST2 = CFG.stations["ACRAS2-8"]
DAY1, DAY2 = date(2026, 1, 13), date(2026, 1, 14)
H10, H12, H14, H16 = (ts(DAY1.isoformat()) + h * 3600 for h in (10, 12, 14, 16))


def aircraft(station, km, above_m, t_cpa, type_code, cls, icao, speed=30.0, dur=300.0, **kw):
    trk = straight_track(station, km, station.alt_m + above_m, speed, t_cpa, dur, cls=cls,
                         icao24=icao)
    return trk.assign(type_code=type_code, callsign="TEST1", **kw)


@pytest.fixture
def geo_cfg(tmp_cfg):
    """Tracks, passes and labels built by `acras-v1 label` code for two days at both stations.

    DAY1 at ACRAS1-8: 10:00 a JET 1 km out (nearest) with a HELI 2.5 km out, both in their
    cores; 12:00 a JET on the ground 1 km out; 14:00 a PROP 4 km out at ~8.5 deg (under the
    15 deg cut); 16:00 a PROP 1 km out at ~45 deg. DAY1 11:00 a HELI near ACRAS2-8 only, DAY2
    11:00 a HELI near ACRAS1-8 only (each > 3 km from the other station).
    """
    d2 = ts(DAY2.isoformat()) + 11 * 3600
    trk = pd.concat([
        aircraft(ST1, 1.0, 500, H10, "A320", "JET", "j00001"),
        aircraft(ST1, 2.5, 300, H10, "EC45", "HELI", "h00001"),
        aircraft(ST1, 1.0, 0, H12, "A320", "JET", "j00002", on_ground=True),
        aircraft(ST1, 4.0, 600, H14, "C172", "PROP", "p00001"),
        aircraft(ST1, 1.0, 1000, H16, "C172", "PROP", "p00002"),
        aircraft(ST2, 1.0, 300, H10 + 3600, "EC45", "HELI", "h00002", speed=20.0, dur=60.0),
        aircraft(ST1, 1.0, 300, d2, "EC45", "HELI", "h00003", speed=20.0, dur=60.0),
    ], ignore_index=True)
    write_tracks(tmp_cfg, trk)
    passes_path(tmp_cfg).parent.mkdir(parents=True, exist_ok=True)
    build_passes(trk, tmp_cfg).to_parquet(passes_path(tmp_cfg), index=False)
    build_labels(tmp_cfg, {st: [DAY1, DAY2] for st in tmp_cfg.stations})
    return tmp_cfg


def windows_at(cfg, ends: list[tuple[str, int]]) -> WindowSet:
    """Windows ending at each (station, second), with the stored labels of those seconds."""
    station = np.array([s for s, _ in ends])
    end = np.array([t for _, t in ends], dtype=np.int64)
    label = np.array([load_labels(cfg, s, pd.Timestamp(t, unit="s").date())
                      .set_index("ts").loc[t, "label"] for s, t in ends], dtype=np.int8)
    n = len(ends)
    return WindowSet(x=random_windows(n), y=(label == Label.PROP).astype(np.int8), label=label,
                     station=station, ts=end, week=np.full(n, "2026-01-12"),
                     group=np.zeros(n, np.int8))


def test_presence_is_multi_label_from_every_aircraft_in_its_class_core(geo_cfg):
    ws = windows_at(geo_cfg, [("ACRAS1-8", H10), ("ACRAS1-8", H12), ("ACRAS1-8", H14),
                              ("ACRAS1-8", H16), ("ACRAS1-8", H10 - 1800)])
    p = typed_targets(ws, geo_cfg)
    assert p.dtype == bool and p.shape == (5, 3)
    assert ws.label.tolist() == [Label.OTHER, Label.UNSURE, Label.UNSURE, Label.PROP, Label.NONE]
    assert p.tolist() == [
        [False, True, True],  # the nearer JET does not hide the HELI in its 3 km core
        [False, False, False],  # an aircraft on the ground is never present
        [False, False, False],  # a PROP under the elevation cut is not a PROP
        [True, False, False],
        [False, False, False],
    ]


def test_presence_joins_each_station_and_day(geo_cfg):
    d1, d2 = H10 + 3600, ts(DAY2.isoformat()) + 11 * 3600
    ws = windows_at(geo_cfg, [("ACRAS2-8", d1), ("ACRAS1-8", d1), ("ACRAS1-8", d2),
                              ("ACRAS2-8", d2)])
    assert typed_targets(ws, geo_cfg)[:, 2].tolist() == [True, False, True, False]


def test_presence_refuses_windows_whose_label_disagrees(geo_cfg):
    ws = windows_at(geo_cfg, [("ACRAS1-8", H16), ("ACRAS1-8", H10)])
    for k, lab in ((0, Label.OTHER), (1, Label.PROP), (1, Label.NONE)):
        label = ws.label.copy()
        label[k] = lab  # the window was cut from labels of another build
        with pytest.raises(ValueError, match="ACRAS1-8 2026-01-13: 1 window labels disagree"):
            typed_targets(replace(ws, label=label), geo_cfg)


def test_presence_is_cached_per_station_day_outside_data(geo_cfg, monkeypatch):
    ws = windows_at(geo_cfg, [("ACRAS1-8", H10), ("ACRAS2-8", H10 + 3600)])
    first = typed_targets(ws, geo_cfg)
    cached = sorted(targets.presence_dir(geo_cfg).glob("*/*/*.npz"))
    assert [(p.parent.name, p.stem) for p in cached] == [("ACRAS1-8", "2026-01-13"),
                                                         ("ACRAS2-8", "2026-01-13")]

    def boom(*a):
        raise AssertionError("recomputed a cached station-day")

    monkeypatch.setattr(targets, "_presence_days", boom)
    assert np.array_equal(typed_targets(ws, geo_cfg), first)
    path = labels_path(geo_cfg, "ACRAS1-8", DAY1)  # a relabel changes the data fingerprint
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1))
    with pytest.raises(AssertionError, match="recomputed"):
        typed_targets(ws, geo_cfg)
    with pytest.raises(ValueError, match="never go under data"):
        typed_targets(ws, geo_cfg, cache_dir=geo_cfg.data_dir() / "interim" / "presence")


def test_single_class_precedence_is_prop_heli_jet_none():
    present = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1], [1, 1, 1]],
                       dtype=bool)
    assert [CLASSES[c] for c in single_class(present)] == \
        ["NONE", "PROP", "JET", "HELI", "HELI", "PROP"]


def _truth(passes, trk, cfg):
    return truth_passes(passes, interpolate_tracks(trk, cfg.pass_gap_s), ST1, cfg.default_temp_c,
                        cfg.delay_offset_s[ST1.name], cfg)


def low_heli_and_far_prop(heli_above_m=300):
    """A HELI 2 km out at `heli_above_m` over the station (300 m: elevation ~8.5 deg, under the
    15 deg cut) and a PROP closest at 7 km (arrival inside 10 km, outside the 5 km HELI arrival
    radius)."""
    heli = straight_track(ST1, 2.0, ST1.alt_m + heli_above_m, 40, NOON, 600, cls="HELI",
                          icao24="h00001")
    prop = straight_track(ST1, 7.0, 1500, 60, NOON + 3600, 900, icao24="p00001")
    trk = pd.concat([heli.assign(type_code="EC45"), prop.assign(type_code="P28A")],
                    ignore_index=True).assign(callsign="TEST1")
    return build_passes(trk, CFG), trk


def test_as_target_prop_is_the_identity():
    passes, trk = low_heli_and_far_prop()
    p2, cfg2 = as_target(passes, CFG, AircraftClass.PROP)
    pd.testing.assert_frame_equal(_truth(p2, trk, cfg2), _truth(passes, trk, CFG))


@pytest.mark.parametrize("above_m", [300, -150])  # -150: a heli below the station (lake)
def test_as_target_heli_scores_the_heli_core_without_elevation_cut(above_m):
    passes, trk = low_heli_and_far_prop(above_m)
    plain = _truth(passes, trk, CFG).set_index("pass_id")
    p2, cfg2 = as_target(passes, CFG, AircraftClass.HELI)
    view = _truth(p2, trk, cfg2).set_index("pass_id")
    heli = passes.loc[passes["cls"] == "HELI", "pass_id"].iloc[0]
    prop = passes.loc[passes["cls"] == "PROP", "pass_id"].iloc[0]
    assert (view.loc[heli, "elev_at_min_deg"] < 0) == (above_m < 0)
    assert not plain.loc[heli, "core"]  # never core in the headline truth
    assert view.loc[heli, "cls"] == "PROP" and view.loc[heli, "core"]  # target in PROP's place
    assert view.loc[prop, "cls"] == "HELI" and not view.loc[prop, "core"]
    # each class keeps its own arrival interval: PROP within 10 km, HELI within 5 km
    for pid in (heli, prop):
        assert view.loc[pid, ["arr_start", "arr_end"]].tolist() == \
            plain.loc[pid, ["arr_start", "arr_end"]].tolist()


def test_as_target_jet_core_is_5_km_with_no_elevation_cut():
    _, cfg2 = as_target(pd.DataFrame({"cls": []}), CFG, AircraftClass.JET)
    assert cfg2.core_km["PROP"] == CFG.core_km["JET"] == 5.0
    assert cfg2.elev_cutoff_deg == -math.inf
    assert cfg2.truth_prop_outer_km == CFG.outer_km["JET"]
    assert cfg2.outer_km["JET"] == CFG.truth_prop_outer_km
