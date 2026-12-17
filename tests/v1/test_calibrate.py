import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from helpers import (
    DAY,
    NOON,
    ST1,
    _peak_block,
    block_following,
    block_with_peak,
    mark_flights_done,
    random_block,
    straight_track,
    write_tracks,
)

from acras_v1.background import N_AZ, N_EL, NoiseMap
from acras_v1.calibrate import (
    PassAgreement,
    _evaluate,
    _merged,
    agreement_mask,
    calibrate,
    fit_delta,
    is_audible,
    measured_direction,
    pass_agreement,
)
from acras_v1.config import CFG, season_of
from acras_v1.geometry import apparent_geometry, interpolate_tracks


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


@pytest.mark.parametrize("closest_km, alt_above, speed, overhead", [
    (1.0, 800, 60, False),  # beside the station: the azimuth rule
    (0.0, 600, 50, True),  # overhead: the elevation and level rule
])
def test_agreement_mask_matches_evaluate(closest_km, alt_above, speed, overhead):
    trk = _track(closest_km, alt_above, speed)
    blk = block_following(trk, ST1, delta_s=0.0, temp_c=20.0, az_noise=overhead,
                          level_rise_db=20 if overhead else 0)
    m = _merged(apparent_geometry(trk, ST1, 20.0, 0.0), measured_direction(blk))
    mask = agreement_mask(m, CFG)
    assert mask.dtype == bool and mask.shape == (len(m),)
    assert 0 < mask.sum() == _evaluate(m, CFG)[0].n_agree
    assert agreement_mask(m.iloc[0:0], CFG).shape == (0,)


def _store(cfg, block, station="ACRAS1-8"):
    from acras_v1.download import SoundSlot, _slot_path
    from acras_v1.sound import save_sound

    slot = SoundSlot(station, int(block.t[0]), int(block.t[-1]) + 1, "prop")
    path = _slot_path(cfg, slot)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_sound(block, path)


_MUTE_AT_4_KM = (3.5, 2000)  # closest approach 4.0 km slant at 30° elevation


def _mute_track(closest_km: float = 1.0, alt_above: float = 800):
    return straight_track(ST1, closest_km, ST1.alt_m + alt_above, 60, NOON + 3600, 400, icao24="bbb222")


def _two_pass_setup(cfg, mute_at=(1.0, 800), mute=None, mute_block=random_block):
    """An audible 1 km pass at NOON and a mute pass (`mute`, else `_mute_track(*mute_at)`) an
    hour later whose sound is `mute_block(1-s track)`."""
    from acras_v1.flights import build_passes, load_tracks, passes_path

    audible = straight_track(ST1, 1.0, ST1.alt_m + 800, 60, NOON, 400, icao24="aaa111")
    mute = _mute_track(*mute_at) if mute is None else mute
    write_tracks(cfg, pd.concat([audible, mute]).assign(callsign="X", type_code="C172"))
    mark_flights_done(cfg, [DAY])
    passes = build_passes(load_tracks(cfg, 0, 2**40), cfg).assign(cls="PROP")
    passes_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    passes.to_parquet(passes_path(cfg), index=False)
    t_a = interpolate_tracks(audible, 120)
    t_m = interpolate_tracks(mute, 120)
    _store(cfg, block_following(t_a, ST1, -2.0, cfg.default_temp_c))
    _store(cfg, mute_block(t_m))
    return passes


def test_calibrate_writes_delta_and_inaudible(tmp_cfg):
    from acras_v1.labels import load_delta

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


_ELEV = np.radians(30.0)
_BG_EL_BIN = 2  # 4°: a ground source such as a road


def _pass_at(km: float, speed: float = 60) -> pd.DataFrame:
    """1-s track whose closest approach is `km` slant at 30° elevation."""
    return _track(km * np.cos(_ELEV), 1000 * km * np.sin(_ELEV), speed)


def _chance_audible_rate(km: float, seeds: range = range(1, 201)) -> float:
    """Share of seeds whose random direction peaks make a mute pass at `km` audible."""
    trk = _pass_at(km)
    app = apparent_geometry(trk, ST1, 20.0, 0.0)
    return float(np.mean([
        is_audible(pass_agreement(app, measured_direction(random_block(trk, seed=s)), CFG), CFG)
        for s in seeds
    ]))


def _background_az_bin(trk: pd.DataFrame, offset_deg: float = 20.0) -> int:
    """Azimuth bin offset_deg from the bearing of closest approach."""
    app = apparent_geometry(trk, ST1, CFG.default_temp_c, 0.0)
    az = app.loc[app["slant_km"].idxmin(), "azimuth_deg"] + offset_deg
    return round(float(az) % 360 / 2) % N_AZ


def _background_block(trk: pd.DataFrame):
    """Sound whose direction peak sits still on a background bearing 20° off closest approach."""
    t = np.arange(int(trk["ts"].min()), int(trk["ts"].max()) + 40, dtype=np.int64)
    az, el = np.full(len(t), _background_az_bin(trk)), np.full(len(t), _BG_EL_BIN)
    return _peak_block(ST1.name, t, az, el, np.zeros(len(t)))


def _background_map(trk: pd.DataFrame, season: str) -> NoiseMap:
    density = np.zeros((N_AZ, N_EL), dtype=np.float32)
    density[_background_az_bin(trk), _BG_EL_BIN] = 1.0
    return NoiseMap(ST1.name, season, density)


def test_audible_window_is_fixed_around_closest_approach():
    for km in (1.0, 3.05, 4.0):
        trk = _pass_at(km)
        app = apparent_geometry(trk, ST1, 20.0, -2.0)
        agr = pass_agreement(app, measured_direction(block_following(trk, ST1, -2.0, 20.0)), CFG)
        assert agr.n_seconds == CFG.audible_window_s and is_audible(agr, CFG)


def test_chance_audible_rate_does_not_grow_with_distance():
    near = _chance_audible_rate(1.0)
    assert _chance_audible_rate(3.05) <= near and _chance_audible_rate(4.0) <= near


def test_background_bearing_on_the_noise_map_is_not_audible():
    trk = _pass_at(4.0)
    app = apparent_geometry(trk, ST1, 20.0, 0.0)
    meas = measured_direction(_background_block(trk))
    assert is_audible(pass_agreement(app, meas, CFG), CFG)       # the road passes for the aircraft
    nm = _background_map(trk, season_of(NOON))
    assert not is_audible(pass_agreement(app, meas, CFG, nm), CFG)


def test_calibrate_drops_seconds_on_the_noise_map_of_the_season(tmp_cfg, caplog):
    from acras_v1.background import noise_map_path, save_noise_map
    from acras_v1.labels import inaudible_path

    _two_pass_setup(tmp_cfg, mute_at=_MUTE_AT_4_KM, mute_block=_background_block)
    calibrate(tmp_cfg)
    assert pd.read_parquet(inaudible_path(tmp_cfg)).empty         # no map: the road passes
    assert caplog.text.count("no noise map for ACRAS1-8 summer") == 1
    path = noise_map_path(tmp_cfg, "ACRAS1-8", "summer")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_noise_map(_background_map(interpolate_tracks(_mute_track(*_MUTE_AT_4_KM), 120), "summer"), path)
    calibrate(tmp_cfg)
    assert list(pd.read_parquet(inaudible_path(tmp_cfg))["icao24"]) == ["bbb222"]


def test_pass_whose_1s_track_enters_the_core_is_checked(tmp_cfg):
    """Raw points 60 s apart around closest approach: raw minimum 5.2 km, 1-s track 4.9 km."""
    from acras_v1.labels import inaudible_path

    full = _mute_track(4.9 * np.cos(_ELEV), 4900 * np.sin(_ELEV))
    passes = _two_pass_setup(tmp_cfg, mute=full[(full["ts"] - (NOON + 3600)).abs() > 30])
    raw_km = passes.loc[passes["pass_id"].str.startswith("ACRAS1-8|bbb222"), "min_slant_km"].iloc[0]
    assert raw_km > CFG.core_km["PROP"]
    calibrate(tmp_cfg)
    assert list(pd.read_parquet(inaudible_path(tmp_cfg))["icao24"]) == ["bbb222"]


def test_mute_prop_pass_at_4_km_is_flagged_while_the_fit_keeps_3_km(tmp_cfg):
    from acras_v1.labels import (
        Label,
        apply_audibility,
        inaudible_path,
        label_station_day,
    )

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
    _two_pass_setup(tmp_cfg, mute_at=_MUTE_AT_4_KM)               # a pass between 3 km and the core
    base = calibrate(tmp_cfg)
    assert base["n_passes"]["ACRAS1-8"] == 1
    assert calibrate(replace(tmp_cfg, core_km=_WIDE_CORE)) == base
    assert calibrate(replace(tmp_cfg, core_km={**CFG.core_km, "PROP": 1.0})) == base
    assert calibrate(replace(tmp_cfg, calib_km=0.5))["n_passes"]["ACRAS1-8"] == 0


def test_calibrate_cli_requires_passes(tmp_cfg):
    import argparse

    from acras_v1.cli import _cmd_calibrate

    assert _cmd_calibrate(argparse.Namespace(), tmp_cfg) == 1


def test_calibrate_cli_runs(tmp_cfg):
    import argparse

    from acras_v1.cli import _cmd_calibrate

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
    import acras_v1.calibrate as cal

    monkeypatch.setattr(cal, "_grid_score", lambda *a, **k: 50.0)
    trk = _track(1.0, 800, 60)
    pair = [(trk, measured_direction(block_with_peak(0, 0)))]
    assert cal._fit_delta_meas(pair, ST1, 20.0, CFG, np.arange(-10, 11)) == (-2.0, False)
    st2 = CFG.stations["ACRAS2-8"]
    assert cal._fit_delta_meas(pair, st2, 20.0, CFG, np.arange(-10, 11)) == (-1.0, False)


def test_calibrate_records_fallback(tmp_cfg):
    result = None
    from acras_v1.flights import build_passes, load_tracks, passes_path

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
    import acras_v1.calibrate as cal

    monkeypatch.setattr(cal, "PROGRESS_EVERY", 1)
    caplog.set_level("INFO", logger="acras_v1.calibrate")
    _two_pass_setup(tmp_cfg)
    calibrate(tmp_cfg)
    assert "calibrate ACRAS1-8: 1/2 passes" in caplog.text
    assert "calibrate ACRAS1-8: 2/2 passes" in caplog.text
