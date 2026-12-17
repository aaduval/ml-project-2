import json
import logging
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest
from helpers import (
    DAY,
    DAY_TS,
    NOON,
    ST1,
    mark_flights_done,
    straight_track,
    write_tracks,
)

from acras_v1.config import CFG, all_study_days
from acras_v1.geometry import apparent_geometry, interpolate_tracks
from acras_v1.labels import (
    Label,
    apply_audibility,
    classes_from_passes,
    label_station_day,
    labels_path,
    load_delta,
    load_labels,
    save_labels,
)

LABEL_COLS = ["ts", "label", "prop_icao", "nearest_km", "nearest_cls"]


def lab(*tracks, cfg=CFG, **kw):
    t = interpolate_tracks(pd.concat(tracks), CFG.pass_gap_s)
    return label_station_day(ST1, DAY, t, 20.0, 0.0, cfg, **kw).set_index("ts")["label"]


def _labels_one_pass() -> pd.DataFrame:
    trk = interpolate_tracks(straight_track(ST1, 1.0, 1500, 60, NOON, 300), 120)
    return label_station_day(ST1, DAY, trk, 20.0, 0.0, CFG)


def test_prop_overhead_core_margin_and_none():
    L = lab(straight_track(ST1, closest_km=0.0, alt_m=ST1.alt_m + 1000, speed_ms=60, t_closest=NOON, duration_s=600))
    assert L[NOON + 3] == Label.PROP            # ~1 km away, ~3 s delay
    assert L[NOON - 3600] == Label.NONE
    assert (L.loc[NOON - 200: NOON + 200] == Label.UNSURE).any()   # margin band exists


def test_prop_and_jet_together_is_unsure():
    L = lab(straight_track(ST1, 1.0, 1500, 60, NOON, 600), straight_track(ST1, 1.5, 1500, 70, NOON, 600, cls="JET", icao24="j1"))
    assert L[NOON + 3] == Label.UNSURE


def test_jet_with_untyped_aircraft_near_is_unsure():
    jet = straight_track(ST1, 1.0, 1500, 70, NOON, 600, cls="JET", icao24="j1")
    assert lab(jet)[NOON + 4] == Label.OTHER                       # JET alone in core
    untyped = straight_track(ST1, 6.0, 1500, 60, NOON, 600, cls="UNKNOWN", icao24="u1")
    assert lab(jet, untyped)[NOON + 4] == Label.UNSURE              # R26: may be a prop


def test_jet_with_other_class_aircraft_near_is_unsure():
    jet = straight_track(ST1, 1.0, 1500, 70, NOON, 600, cls="JET", icao24="j1")
    gyro = straight_track(ST1, 6.0, 1500, 60, NOON, 600, cls="OTHER", icao24="g1")
    assert lab(jet)[NOON + 4] == Label.OTHER
    assert lab(jet, gyro)[NOON + 4] == Label.UNSURE  # e.g. a gyroplane: may be a prop


@pytest.mark.parametrize(
    ("cls", "km", "label"),
    [
        ("PROP", 4.0, Label.PROP), ("PROP", 6.0, Label.UNSURE), ("PROP", 8.0, Label.NONE),
        ("JET", 4.0, Label.OTHER), ("JET", 6.0, Label.UNSURE), ("JET", 8.0, Label.UNSURE),
        ("HELI", 2.0, Label.OTHER), ("HELI", 4.0, Label.UNSURE), ("HELI", 6.0, Label.NONE),
        ("HELI", 8.0, Label.NONE), ("UNKNOWN", 4.0, Label.UNSURE), ("OTHER", 4.0, Label.UNSURE),
    ],
)
def test_per_class_core_and_outer_radius(cls, km, label):
    """R43 cores: PROP/JET 5 km, HELI 3 km; outer: PROP 7, HELI 5, JET 10 km."""
    assert lab(_pass_at(km, cls))[NOON + round(km * 1000 / 343)] == label   # closest approach heard


def _pass_at(km: float, cls: str) -> pd.DataFrame:
    """Track whose closest approach is `km` slant at 30° elevation (above the cut-off)."""
    elev = np.radians(30.0)
    return straight_track(ST1, km * np.cos(elev), ST1.alt_m + 1000 * km * np.sin(elev), 60, NOON, 600, cls=cls)


@pytest.mark.parametrize(("cls", "label"), [("PROP", Label.PROP), ("JET", Label.OTHER), ("HELI", Label.OTHER)])
def test_core_edge_is_inclusive(cls, label):
    """A second exactly at its class's core radius is inside: slant <= core_km.

    A nominal 5.0 / 3.0 km track lands at 4.99998 / 3.00005 km in the geometry, so the edge is
    set to the computed closest approach; margins off, since that one second is the whole run.
    """
    trk = _pass_at(CFG.core_km[cls], cls)
    app = apparent_geometry(interpolate_tracks(trk, CFG.pass_gap_s), ST1, 20.0, 0.0)
    cpa = app.loc[app["slant_km"].idxmin()]
    edge = float(cpa["slant_km"])
    assert abs(edge - CFG.core_km[cls]) < 1e-3
    on_edge = replace(CFG, margin_s=0, core_km={**CFG.core_km, cls: edge})
    assert lab(trk, cfg=on_edge)[int(cpa["ts_sound"])] == label
    just_inside_edge = replace(on_edge, core_km={**CFG.core_km, cls: np.nextafter(edge, 0.0)})
    assert lab(trk, cfg=just_inside_edge)[int(cpa["ts_sound"])] == Label.UNSURE


def test_low_elevation_prop_is_unsure():
    assert lab(straight_track(ST1, 2.0, ST1.alt_m + 200, 60, NOON, 300))[NOON + 6] == Label.UNSURE


@pytest.mark.parametrize(
    ("cls", "alt_m"),
    [("UNKNOWN", np.nan), ("PROP", np.nan), ("UNKNOWN", 1500.0)],
    ids=["unknown-null-alt", "prop-null-alt", "unknown-valid-alt"],
)
def test_unknown_type_null_altitude_is_unsure(cls, alt_m):
    t = straight_track(ST1, 2.0, alt_m, 60, NOON, 300, cls=cls)
    assert lab(t)[NOON + 6] == Label.UNSURE


def test_ground_radius():
    t = straight_track(ST1, 4.0, ST1.alt_m, 5, NOON, 300, cls="JET").assign(on_ground=True)
    assert lab(t)[NOON + 12] == Label.UNSURE
    assert lab(t.assign(lat=t["lat"] - 3 / 111.2))[NOON + 21] == Label.NONE   # now ~7 km


def test_sweep_vetoes_none():
    sweep = np.zeros(86_400, bool); sweep[3600] = True
    assert lab(straight_track(ST1, 0, 2000, 60, NOON, 60), sweep=sweep)[DAY_TS + 3600] == Label.UNSURE


def test_sweep_only_vetoes_none():
    trk = straight_track(ST1, 0.0, ST1.alt_m + 1000, 60, NOON, 600)
    plain, swept = lab(trk), lab(trk, sweep=np.ones(86_400, bool))
    assert (swept[plain == Label.PROP] == Label.PROP).all()
    assert (swept[plain == Label.NONE] == Label.UNSURE).all() and not (swept == Label.NONE).any()


def test_sweep_must_cover_the_day():
    with pytest.raises(ValueError, match="86400"):
        lab(straight_track(ST1, 0, 2000, 60, NOON, 60), sweep=np.zeros(10, bool))


def test_labels_use_previous_day_tracks():
    L = lab(straight_track(ST1, 1.0, 1500, 60, DAY_TS - 5, 60))
    assert L[DAY_TS + 2] != Label.NONE


def test_margin_band_is_margin_s_wide():
    trk = straight_track(ST1, 0.0, ST1.alt_m + 1000, 60, NOON, 600)
    base, marg = lab(trk, cfg=replace(CFG, margin_s=0)), lab(trk)
    for label in (Label.PROP, Label.NONE):
        assert (marg == label).sum() == (base == label).sum() - 2 * CFG.margin_s
    assert ((marg == base) | (marg == Label.UNSURE)).all()   # margins only add UNSURE


def test_excluded_hour_is_unsure_and_no_tracks_is_none():
    empty = interpolate_tracks(straight_track(ST1, 2, 1000, 60, 0, 10).iloc[:0], CFG.pass_gap_s)
    L = label_station_day(ST1, date(2026, 10, 25), empty, 20.0, 0.0, CFG)["label"].to_numpy()
    assert (L[3600:7200] == Label.UNSURE).all()            # 2026-10-25T01:00Z is a missing hour
    assert (np.delete(L, np.s_[3600:7200]) == Label.NONE).all()


def test_label_frame_schema():
    trk = interpolate_tracks(straight_track(ST1, 0.0, ST1.alt_m + 1000, 60, NOON, 600), CFG.pass_gap_s)
    L = label_station_day(ST1, DAY, trk, 20.0, 0.0, CFG)
    assert list(L.columns) == LABEL_COLS and len(L) == 86_400
    assert L["ts"].dtype == np.int64 and L["label"].dtype == np.int8
    assert L["ts"].iloc[0] == DAY_TS and (np.diff(L["ts"]) == 1).all()
    prop = L["label"] == Label.PROP
    assert prop.any() and (L.loc[prop, "prop_icao"] == "abc123").all()
    row = L.set_index("ts")
    assert row.loc[NOON + 3, "nearest_km"] == pytest.approx(1.0, abs=0.05)
    assert row.loc[NOON + 3, "nearest_cls"] == "PROP"
    far = row.loc[NOON - 3600]
    assert pd.isna(far["prop_icao"]) and np.isnan(far["nearest_km"]) and far["nearest_cls"] == ""


def test_apply_audibility():
    L = label_station_day(ST1, DAY, interpolate_tracks(straight_track(ST1, 1.0, 1500, 60, NOON, 300), 120), 20.0, 0.0, CFG)
    out = apply_audibility(L, pd.DataFrame({"icao24": ["abc123"], "start_ts": [NOON - 300], "end_ts": [NOON + 300]}))
    was_prop = (L["label"] == Label.PROP).to_numpy()
    assert was_prop.any() and (out["label"].to_numpy()[was_prop] == Label.UNSURE).all()


def test_apply_audibility_filters_by_station_and_time():
    L = _labels_one_pass()
    before = L.copy()
    rows = pd.DataFrame(
        {
            "station": ["ACRAS2-8", "ACRAS1-8"],
            "pass_id": ["p2", "p1"],
            "icao24": ["abc123", "abc123"],
            "start_ts": [NOON - 300, NOON + 3600],
            "end_ts": [NOON + 300, NOON + 4000],
        }
    )
    pd.testing.assert_frame_equal(apply_audibility(L, rows, station="ACRAS1-8"), L)
    hit = apply_audibility(L, rows.assign(station="ACRAS1-8", start_ts=NOON - 300), station="ACRAS1-8")
    was_prop = L["label"] == Label.PROP
    assert was_prop.any() and (hit.loc[was_prop, "label"] == Label.UNSURE).all()
    assert (hit.loc[~was_prop, "label"] == L.loc[~was_prop, "label"]).all()   # never NONE
    with pytest.raises(ValueError, match="station"):
        apply_audibility(L, rows)
    pd.testing.assert_frame_equal(L, before)   # input untouched


def test_classes_from_passes_inside_pass_only():
    trk = pd.concat(
        [
            straight_track(ST1, 1.0, 1500, 60, NOON, 300, cls="UNKNOWN"),
            straight_track(ST1, 2.0, 1500, 60, NOON, 300, cls="UNKNOWN", icao24="zzz"),
        ]
    )
    t = interpolate_tracks(trk, CFG.pass_gap_s)
    passes = pd.DataFrame(
        {
            "pass_id": ["a", "b"],
            "station": ["ACRAS1-8", "ACRAS2-8"],
            "icao24": ["abc123", "abc123"],
            "cls": ["PROP", "JET"],
            "start_ts": [NOON - 100, NOON - 150],
            "end_ts": [NOON + 100, NOON + 150],
        }
    )
    out = classes_from_passes(t, passes, "ACRAS1-8")
    inside = (t["icao24"] == "abc123") & t["ts"].between(NOON - 100, NOON + 100)
    assert (out.loc[inside, "cls"] == "PROP").all() and (out.loc[~inside, "cls"] == "UNKNOWN").all()
    pd.testing.assert_frame_equal(out.drop(columns="cls"), t.drop(columns="cls"))
    assert (t["cls"] == "UNKNOWN").all()   # input untouched


def test_load_delta_falls_back_to_config(tmp_cfg):
    assert load_delta(tmp_cfg) == tmp_cfg.delay_offset_s


def test_load_delta_reads_calibration(tmp_cfg):
    path = tmp_cfg.data_dir() / "interim" / "calibration.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"delta_s": {"ACRAS1-8": -1.5, "ACRAS2-8": None}, "n_passes": {"ACRAS1-8": 12}}))
    assert load_delta(tmp_cfg) == {"ACRAS1-8": -1.5, "ACRAS2-8": tmp_cfg.delay_offset_s["ACRAS2-8"]}


def test_save_and_load_labels_round_trip(tmp_cfg):
    L = _labels_one_pass()
    path = save_labels(tmp_cfg, "ACRAS1-8", DAY, L)
    assert path == labels_path(tmp_cfg, "ACRAS1-8", DAY)
    assert path == tmp_cfg.data_dir() / "interim" / "labels" / "ACRAS1-8" / "2026-07-18.parquet"
    pd.testing.assert_frame_equal(load_labels(tmp_cfg, "ACRAS1-8", DAY), L)
    with pytest.raises(FileNotFoundError, match="acras-v1 label"):
        load_labels(tmp_cfg, "ACRAS2-8", DAY)


# --- CLI ---------------------------------------------------------------------


def _week_cfg(cfg):
    """One summer study week (2026-07-13 .. 07-19) so the CLI test labels 2 x 7 station-days."""
    return replace(cfg, study_weeks_summer=("2026-07-13",), study_weeks_winter=())


def _write_stage_inputs(cfg) -> None:
    """A track with no type code (load_tracks resolves it to UNKNOWN); only ACRAS1-8's pass says PROP."""
    from acras_v1.flights import build_passes, load_tracks, passes_path

    write_tracks(cfg, straight_track(ST1, 1.0, 1500, 60, NOON, 300))
    mark_flights_done(cfg, all_study_days(cfg))
    passes = build_passes(load_tracks(cfg, NOON - 600, NOON + 600), cfg)
    passes = passes.assign(cls=np.where(passes["station"] == ST1.name, "PROP", passes["cls"]))
    passes_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    passes.to_parquet(passes_path(cfg), index=False)


def _closest_ts(labels: pd.DataFrame) -> int:
    """Sound second of closest approach (smallest nearest_km)."""
    return int(labels["ts"].to_numpy()[np.nanargmin(labels["nearest_km"].to_numpy())])


def test_label_cli_stages_out_of_order(tmp_cfg, caplog):
    from acras_v1.cli import _cmd_label

    cfg = _week_cfg(tmp_cfg)
    assert _cmd_label(None, cfg) == 1 and "download-flights" in caplog.text
    caplog.clear()
    mark_flights_done(cfg, all_study_days(cfg))
    assert _cmd_label(None, cfg) == 1 and "build-passes" in caplog.text


def test_label_cli_refuses_incomplete_flights(tmp_cfg, caplog):
    from acras_v1.cli import _cmd_label

    cfg = _week_cfg(tmp_cfg)
    _write_stage_inputs(cfg)
    done = cfg.data_dir() / "raw" / "flights" / "_done.txt"
    done.write_text("\n".join(done.read_text().splitlines()[:-1]) + "\n")  # last hour of 07-19 missing
    assert _cmd_label(None, cfg) == 1 and "2026-07-19" in caplog.text
    assert not labels_path(cfg, "ACRAS1-8", DAY).exists()


def test_label_cli_end_to_end(tmp_cfg, caplog):
    from acras_v1.cli import _cmd_label

    caplog.set_level(logging.INFO)
    cfg = _week_cfg(tmp_cfg)
    _write_stage_inputs(cfg)
    assert _cmd_label(None, cfg) == 0
    assert all(labels_path(cfg, st, d).exists() for st in cfg.stations for d in all_study_days(cfg))
    st1, st2 = load_labels(cfg, "ACRAS1-8", DAY), load_labels(cfg, "ACRAS2-8", DAY)
    assert (st1["label"] == Label.PROP).any()                      # class from ACRAS1-8's pass
    assert not (st2["label"] == Label.PROP).any() and (st2["label"] == Label.UNSURE).any()

    interim = cfg.data_dir() / "interim"
    shift = 5.0
    delta = {**cfg.delay_offset_s, "ACRAS1-8": cfg.delay_offset_s["ACRAS1-8"] + shift}
    (interim / "calibration.json").write_text(json.dumps({"delta_s": delta}))
    pd.DataFrame(
        {"station": ["ACRAS1-8"], "pass_id": ["p"], "icao24": ["abc123"],
         "start_ts": [NOON - 300], "end_ts": [NOON + 300]}
    ).to_parquet(interim / "inaudible.parquet", index=False)
    assert _cmd_label(None, cfg) == 0
    again = load_labels(cfg, "ACRAS1-8", DAY)
    assert _closest_ts(again) == _closest_ts(st1) + shift           # calibrated delta used
    assert not (again["label"] == Label.PROP).any()                 # inaudible pass -> UNSURE
    assert (again["label"] == Label.NONE).sum() == (st1["label"] == Label.NONE).sum()
    assert "PROP" in caplog.text


def test_label_command_is_registered(monkeypatch, tmp_path, caplog):
    from acras_v1.cli import main

    monkeypatch.setenv("ACRAS_DATA_DIR", str(tmp_path))
    assert main(["label"]) == 1 and "download-flights" in caplog.text
