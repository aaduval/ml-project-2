from datetime import date

import numpy as np
import pandas as pd
import pytest
from helpers import NOON, ST1, random_windows, straight_track, ts

from acras.aircraft_types import AircraftClass
from acras.config import CFG
from acras.dataset import WindowSet
from acras.evaluate import truth_passes
from acras.flights import build_passes
from acras.geometry import interpolate_tracks
from acras.labels import Label, save_labels
from acras.research.targets import as_target, typed_targets

DAY = date(2026, 1, 13)
DAY0 = ts(DAY.isoformat())
# (label, nearest_cls, nearest_km) at the end of each window -> expected typed target
CASES = [
    (Label.NONE, "", np.nan, 0),
    (Label.PROP, "PROP", 2.0, 1),
    (Label.OTHER, "JET", 4.9, 2),
    (Label.OTHER, "HELI", 2.5, 3),
    (Label.OTHER, "JET", 6.0, -1),  # nearest jet outside the 5 km JET core
    (Label.OTHER, "HELI", 4.0, -1),  # nearest heli outside the 3 km HELI core
    (Label.OTHER, "GROUND", 1.0, -1),
    (Label.OTHER, "UNKNOWN", 1.0, -1),
]


def labelled_windows(cfg, station="ACRAS1-8", stored_label=None) -> WindowSet:
    """One window per CASES row ending at 10:00 + 30 s * i, labels written for the day."""
    n = len(CASES)
    end = DAY0 + 10 * 3600 + 30 * np.arange(n, dtype=np.int64)
    rows = end - DAY0
    label = np.full(86_400, int(Label.NONE), dtype=np.int8)
    nearest_cls = np.full(86_400, "", dtype=object)
    nearest_km = np.full(86_400, np.nan)
    label[rows] = [int(c[0]) for c in CASES]
    nearest_cls[rows] = [c[1] for c in CASES]
    nearest_km[rows] = [c[2] for c in CASES]
    lab = pd.DataFrame({"ts": DAY0 + np.arange(86_400, dtype=np.int64), "label": label,
                        "prop_icao": None, "nearest_km": nearest_km, "nearest_cls": nearest_cls})
    save_labels(cfg, station, DAY, lab)
    label = np.array([int(c[0]) for c in CASES], dtype=np.int8)
    if stored_label is not None:
        label = stored_label
    return WindowSet(
        x=random_windows(n), y=(label == Label.PROP).astype(np.int8), label=label,
        station=np.full(n, station), ts=end, week=np.full(n, "2026-01-12"),
        group=np.zeros(n, np.int8),
    )


def test_typed_targets_map_label_and_nearest_class(tmp_cfg):
    ws = labelled_windows(tmp_cfg)
    t = typed_targets(ws, tmp_cfg)
    assert t.dtype == np.int8 and t.tolist() == [c[3] for c in CASES]


def test_typed_targets_join_each_station_and_day(tmp_cfg):
    a, b = labelled_windows(tmp_cfg, "ACRAS1-8"), labelled_windows(tmp_cfg, "ACRAS2-8")
    rest = ("y", "label", "station", "ts", "week", "group")
    both = WindowSet(x=random_windows(2 * len(CASES)),
                     **{f: np.concatenate([getattr(a, f), getattr(b, f)]) for f in rest})
    assert typed_targets(both, tmp_cfg).tolist() == [c[3] for c in CASES] * 2


def test_typed_targets_refuse_labels_from_another_build(tmp_cfg):
    stored = np.array([int(c[0]) for c in CASES], dtype=np.int8)
    stored[1] = Label.OTHER  # the window was cut when this second was OTHER
    with pytest.raises(ValueError, match="ACRAS1-8 2026-01-13"):
        typed_targets(labelled_windows(tmp_cfg, stored_label=stored), tmp_cfg)


def _truth(passes, trk, cfg):
    return truth_passes(passes, interpolate_tracks(trk, cfg.pass_gap_s), ST1, cfg.default_temp_c,
                        cfg.delay_offset_s[ST1.name], cfg)


def low_heli_and_far_prop():
    """A HELI 2 km out at 300 m above the station (elevation ~8.5 deg, under the 15 deg cut) and
    a PROP closest at 7 km (arrival inside 10 km, outside the 5 km HELI arrival radius)."""
    heli = straight_track(ST1, 2.0, ST1.alt_m + 300, 40, NOON, 600, cls="HELI", icao24="h00001")
    prop = straight_track(ST1, 7.0, 1500, 60, NOON + 3600, 900, icao24="p00001")
    trk = pd.concat([heli.assign(type_code="EC45"), prop.assign(type_code="P28A")],
                    ignore_index=True).assign(callsign="TEST1")
    return build_passes(trk, CFG), trk



def test_as_target_prop_is_the_identity():
    passes, trk = low_heli_and_far_prop()
    p2, cfg2 = as_target(passes, CFG, AircraftClass.PROP)
    pd.testing.assert_frame_equal(_truth(p2, trk, cfg2), _truth(passes, trk, CFG))


def test_as_target_heli_scores_the_heli_core_without_elevation_cut():
    passes, trk = low_heli_and_far_prop()
    plain = _truth(passes, trk, CFG).set_index("pass_id")
    p2, cfg2 = as_target(passes, CFG, AircraftClass.HELI)
    view = _truth(p2, trk, cfg2).set_index("pass_id")
    heli = passes.loc[passes["cls"] == "HELI", "pass_id"].iloc[0]
    prop = passes.loc[passes["cls"] == "PROP", "pass_id"].iloc[0]
    assert not plain.loc[heli, "core"]  # never core in the headline truth
    assert view.loc[heli, "cls"] == "PROP" and view.loc[heli, "core"]  # target in PROP's place
    assert view.loc[prop, "cls"] == "HELI" and not view.loc[prop, "core"]
    # each class keeps its own arrival interval: PROP within 10 km, HELI within 5 km
    for pid in (heli, prop):
        assert view.loc[pid, ["arr_start", "arr_end"]].tolist() == \
            plain.loc[pid, ["arr_start", "arr_end"]].tolist()


def test_as_target_jet_core_is_5_km():
    _, cfg2 = as_target(pd.DataFrame({"cls": []}), CFG, AircraftClass.JET)
    assert cfg2.core_km["PROP"] == CFG.core_km["JET"] == 5.0
    assert cfg2.elev_cutoff_deg == 0.0
    assert cfg2.truth_prop_outer_km == CFG.outer_km["JET"]
    assert cfg2.outer_km["JET"] == CFG.truth_prop_outer_km
