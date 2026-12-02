import json
from dataclasses import replace

import numpy as np
import pandas as pd
from helpers import (
    DAY,
    NOON,
    ST1,
    block_following,
    block_with_peak,
    mark_flights_done,
    random_block,
    straight_track,
    write_tracks,
)

from acras.calibrate import (
    PassAgreement,
    calibrate,
    fit_delta,
    is_audible,
    measured_direction,
    pass_agreement,
)
from acras.config import CFG
from acras.geometry import apparent_geometry, interpolate_tracks


def _track(closest_km, alt_above, speed, dur=400):
    return interpolate_tracks(
        straight_track(ST1, closest_km, ST1.alt_m + alt_above, speed, NOON, dur), 120
    )


def test_measured_direction_bins():
    m = measured_direction(block_with_peak(az_bin=45, el_bin=10))
    assert m["az_deg"].iloc[0] == 90 and m["el_deg"].iloc[0] == 20


def test_fit_delta_recovers_offset():
    trk = _track(1.0, 800, 60)
    blk = block_following(trk, ST1, delta_s=-2.0, temp_c=20.0)
    assert fit_delta([(trk, blk)], ST1, 20.0, CFG) == -2.0


def test_random_directions_not_audible():
    trk = _track(1.0, 800, 60)
    app = apparent_geometry(trk, ST1, 20.0, -2.0)
    assert not is_audible(pass_agreement(app, measured_direction(random_block(trk)), CFG), CFG)


def test_overhead_pass_audible_by_elevation_and_level():
    trk = _track(0.0, 600, 50)
    blk = block_following(trk, ST1, delta_s=0.0, temp_c=20.0, az_noise=True, level_rise_db=20)
    app = apparent_geometry(trk, ST1, 20.0, 0.0)
    assert is_audible(pass_agreement(app, measured_direction(blk), CFG), CFG)


def test_overhead_without_level_rise_not_audible():
    trk = _track(0.0, 600, 50)
    blk = block_following(trk, ST1, delta_s=0.0, temp_c=20.0, az_noise=True)
    agr = pass_agreement(apparent_geometry(trk, ST1, 20.0, 0.0), measured_direction(blk), CFG)
    assert agr.n_agree < CFG.audible_min_seconds


def test_following_pass_is_audible_and_threshold_is_inclusive():
    trk = _track(1.0, 800, 60)
    blk = block_following(trk, ST1, delta_s=-2.0, temp_c=20.0)
    agr = pass_agreement(apparent_geometry(trk, ST1, 20.0, -2.0), measured_direction(blk), CFG)
    assert agr.n_seconds >= agr.n_agree >= CFG.audible_min_seconds
    assert is_audible(agr, CFG)
    assert is_audible(PassAgreement(10, CFG.audible_min_seconds, 0.0, 0.0), CFG)
    assert not is_audible(PassAgreement(10, CFG.audible_min_seconds - 1, 0.0, 0.0), CFG)


def _store(cfg, block, station="ACRAS1-8"):
    from acras.download import SoundSlot, _slot_path
    from acras.sound import save_sound

    slot = SoundSlot(station, int(block.t[0]), int(block.t[-1]) + 1, "prop")
    path = _slot_path(cfg, slot)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_sound(block, path)


_MUTE_AT_4_KM = (3.5, 2000)  # closest approach 4.0 km slant at 30° elevation


def _mute_track(closest_km: float = 1.0, alt_above: float = 800):
    return straight_track(ST1, closest_km, ST1.alt_m + alt_above, 60, NOON + 3600, 400, icao24="bbb222")


def _two_pass_setup(cfg, mute_at=(1.0, 800)):
    from acras.flights import build_passes, load_tracks, passes_path

    audible = straight_track(ST1, 1.0, ST1.alt_m + 800, 60, NOON, 400, icao24="aaa111")
    mute = _mute_track(*mute_at)
    write_tracks(cfg, pd.concat([audible, mute]).assign(callsign="X", type_code="C172"))
    mark_flights_done(cfg, [DAY])
    passes = build_passes(load_tracks(cfg, 0, 2**40), cfg).assign(cls="PROP")
    passes_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    passes.to_parquet(passes_path(cfg), index=False)
    t_a = interpolate_tracks(audible, 120)
    t_m = interpolate_tracks(mute, 120)
    _store(cfg, block_following(t_a, ST1, -2.0, cfg.default_temp_c))
    _store(cfg, random_block(t_m))
    return passes


def test_calibrate_writes_delta_and_inaudible(tmp_cfg):
    from acras.labels import load_delta

    _two_pass_setup(tmp_cfg)
    result = calibrate(tmp_cfg)
    assert result["delta_s"]["ACRAS1-8"] == -2.0
    assert result["n_passes"]["ACRAS1-8"] == 2
    assert load_delta(tmp_cfg)["ACRAS1-8"] == -2.0
    assert json.loads((tmp_cfg.data_dir() / "interim" / "calibration.json").read_text()) == result
    inaud = pd.read_parquet(tmp_cfg.data_dir() / "interim" / "inaudible.parquet")
    assert list(inaud.columns) == ["station", "pass_id", "icao24", "start_ts", "end_ts"]
    assert list(inaud["icao24"]) == ["bbb222"]
    row = inaud.iloc[0]
    assert row.start_ts > NOON + 3600 - 200 and row.end_ts < NOON + 3600 + 300  # sound time


_WIDE_CORE = {"PROP": 9.0, "JET": 9.0, "HELI": 9.0}


def test_delay_fit_counts_only_seconds_within_calib_km():
    trk = _track(*_MUTE_AT_4_KM, 60)                             # no second within 3 km
    blk = block_following(trk, ST1, delta_s=3.0, temp_c=20.0)
    configured = CFG.delay_offset_s["ACRAS1-8"]
    assert fit_delta([(trk, blk)], ST1, 20.0, CFG) == configured   # no evidence: fallback
    assert fit_delta([(trk, blk)], ST1, 20.0, replace(CFG, core_km=_WIDE_CORE)) == configured
    assert fit_delta([(trk, blk)], ST1, 20.0, replace(CFG, calib_km=5.0)) == 3.0


def test_audibility_window_is_the_prop_core_beyond_calib_km_and_calib_km_inside():
    trk = _track(*_MUTE_AT_4_KM, 60)                             # never within 3 km
    app = apparent_geometry(trk, ST1, 20.0, -2.0)
    meas = measured_direction(block_following(trk, ST1, delta_s=-2.0, temp_c=20.0))
    assert is_audible(pass_agreement(app, meas, CFG), CFG)        # its seconds within 5 km
    narrow = replace(CFG, core_km={**CFG.core_km, "PROP": 3.0})
    assert pass_agreement(app, meas, narrow).n_seconds == 0
    near = _track(1.0, 800, 60)                                   # within 3 km: 3 km window kept
    app, meas = apparent_geometry(near, ST1, 20.0, -2.0), measured_direction(random_block(near))
    assert pass_agreement(app, meas, replace(CFG, core_km=_WIDE_CORE)) == pass_agreement(app, meas, CFG)
    assert pass_agreement(app, meas, replace(CFG, calib_km=5.0)).n_seconds > pass_agreement(app, meas, CFG).n_seconds


def test_mute_prop_pass_at_4_km_is_flagged_while_the_fit_keeps_3_km(tmp_cfg):
    from acras.labels import Label, apply_audibility, inaudible_path, label_station_day

    _two_pass_setup(tmp_cfg, mute_at=_MUTE_AT_4_KM)
    result = calibrate(tmp_cfg)
    assert result["n_passes"]["ACRAS1-8"] == 1 and result["delta_s"]["ACRAS1-8"] == -2.0
    inaud = pd.read_parquet(inaudible_path(tmp_cfg))
    assert list(inaud["icao24"]) == ["bbb222"]
    trk = interpolate_tracks(_mute_track(*_MUTE_AT_4_KM), 120)
    labels = label_station_day(ST1, DAY, trk, tmp_cfg.default_temp_c, -2.0, tmp_cfg)
    assert (labels["label"] == Label.PROP).any()                  # in the 5 km core, above 15°
    assert not (apply_audibility(labels, inaud, "ACRAS1-8")["label"] == Label.PROP).any()
    narrow = calibrate(replace(tmp_cfg, calib_km=0.5))             # no fit pass left
    assert narrow["n_passes"]["ACRAS1-8"] == 0
    assert list(pd.read_parquet(inaudible_path(tmp_cfg))["icao24"]) == ["bbb222"]


def test_calibration_passes_follow_calib_km_not_the_label_core(tmp_cfg):
    _two_pass_setup(tmp_cfg)
    base = calibrate(tmp_cfg)
    assert calibrate(replace(tmp_cfg, core_km=_WIDE_CORE)) == base
    assert calibrate(replace(tmp_cfg, calib_km=0.5))["n_passes"]["ACRAS1-8"] == 0


def test_calibrate_cli_requires_passes(tmp_cfg):
    import argparse

    from acras.cli import _cmd_calibrate

    assert _cmd_calibrate(argparse.Namespace(), tmp_cfg) == 1


def test_calibrate_cli_runs(tmp_cfg):
    import argparse

    from acras.cli import _cmd_calibrate

    _two_pass_setup(tmp_cfg)
    assert _cmd_calibrate(argparse.Namespace(), tmp_cfg) == 0
    assert (tmp_cfg.data_dir() / "interim" / "inaudible.parquet").exists()


def test_fit_delta_without_evidence_keeps_configured_offset(caplog):
    trk = _track(1.0, 800, 60)
    with caplog.at_level("WARNING"):
        got = fit_delta([(trk, random_block(trk))], ST1, 20.0, CFG)
    assert got == CFG.delay_offset_s["ACRAS1-8"]
    assert "ACRAS1-8" in caplog.text


def test_fit_delta_tie_prefers_configured_offset(monkeypatch):
    import acras.calibrate as cal

    monkeypatch.setattr(cal, "_grid_score", lambda *a, **k: 50.0)
    trk = _track(1.0, 800, 60)
    pair = [(trk, measured_direction(block_with_peak(0, 0)))]
    assert cal._fit_delta_meas(pair, ST1, 20.0, CFG, np.arange(-10, 11)) == (-2.0, False)
    st2 = CFG.stations["ACRAS2-8"]
    assert cal._fit_delta_meas(pair, st2, 20.0, CFG, np.arange(-10, 11)) == (-1.0, False)


def test_calibrate_records_fallback(tmp_cfg):
    result = None
    from acras.flights import build_passes, load_tracks, passes_path

    mute = straight_track(ST1, 1.0, ST1.alt_m + 800, 60, NOON, 400, icao24="bbb222")
    write_tracks(tmp_cfg, mute.assign(callsign="X", type_code="C172"))
    mark_flights_done(tmp_cfg, [DAY])
    passes = build_passes(load_tracks(tmp_cfg, 0, 2**40), tmp_cfg).assign(cls="PROP")
    passes_path(tmp_cfg).parent.mkdir(parents=True, exist_ok=True)
    passes.to_parquet(passes_path(tmp_cfg), index=False)
    _store(tmp_cfg, random_block(interpolate_tracks(mute, 120)))
    result = calibrate(tmp_cfg)
    assert result["delta_s"]["ACRAS1-8"] == tmp_cfg.delay_offset_s["ACRAS1-8"]
    assert result["fallback"]["ACRAS1-8"] is True


def test_calibrate_logs_progress(tmp_cfg, caplog, monkeypatch):
    import acras.calibrate as cal

    monkeypatch.setattr(cal, "PROGRESS_EVERY", 1)
    caplog.set_level("INFO", logger="acras.calibrate")
    _two_pass_setup(tmp_cfg)
    calibrate(tmp_cfg)
    assert "calibrate ACRAS1-8: 1/2 passes" in caplog.text
    assert "calibrate ACRAS1-8: 2/2 passes" in caplog.text
