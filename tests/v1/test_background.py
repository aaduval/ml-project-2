import logging
from datetime import date

import numpy as np
import pandas as pd
from helpers import (
    synthetic_block,
    with_changed_tail,
)

from acras_v1.background import (
    NoiseMap,
    build_noise_map,
    load_noise_map,
    noise_density,
    preprocess,
    save_noise_map,
    sweep_mask,
)
from acras_v1.config import CFG
from acras_v1.sound import slice_time


def test_spec_shape():
    assert preprocess(synthetic_block(n=900), CFG).spec.shape == (900, 163)


def test_hum_removed_transient_kept():
    f = preprocess(synthetic_block(n=1800, tone_hz=395, burst=(1500, 1510, 200, 25)), CFG)
    col395, col200 = (395 - 35) // 5, (200 - 35) // 5
    assert abs(f.spec[1400, col395]) < 3 and f.spec[1505, col200] > 15


def test_past_only():
    a = synthetic_block(n=1200)
    b = with_changed_tail(a, from_index=1000)
    assert np.array_equal(preprocess(a, CFG).spec[:1000], preprocess(b, CFG).spec[:1000])


def test_hum_ok_needs_history():
    f = preprocess(synthetic_block(n=300), CFG)
    assert not f.hum_ok[: CFG.hum_min_history_s].any() and f.hum_ok[CFG.hum_min_history_s:].all()


def test_hum_grid_anchored_to_absolute_time():
    blk = synthetic_block(n=1800, start_ts=1_784_340_003, noise_db=5.6)  # start not on a hum_step_s boundary
    part = slice_time(blk, int(blk.t[0]) + 7, int(blk.t[-1]) + 1)
    a, b = preprocess(blk, CFG), preprocess(part, CFG)
    t_ok = part.t[0] + CFG.hum_window_s + CFG.hum_step_s
    assert np.array_equal(a.spec[a.t >= t_ok], b.spec[b.t >= t_ok])


def test_gap_seconds_are_skipped_in_history():
    blk = synthetic_block(n=900)
    keep = np.ones(900, bool)
    keep[300:400] = False
    gappy = type(blk)(blk.station, blk.t[keep], *(getattr(blk, f)[keep] for f in
                      ("lf", "vlf", "lf_az", "lf_el", "vlf_az", "vlf_el")))
    f = preprocess(gappy, CFG)
    assert f.spec.shape == (800, 163) and np.isfinite(f.spec).all() and f.hum_ok[-1]


def test_empty_block():
    f = preprocess(synthetic_block(n=0), CFG)
    assert f.spec.shape == (0, 163) and sweep_mask(f, None, CFG).shape == (0,)


def test_noise_map_peak_at_fixed_source():
    f = preprocess(synthetic_block(n=600, fixed_dir=(120, 16)), CFG)
    nm = build_noise_map([f], [np.ones(600, bool)], "ACRAS1-8", "winter")
    assert np.unravel_index(nm.density.argmax(), nm.density.shape) == (120, 16)
    assert nm.density.shape == (180, 45) and np.isclose(nm.density.sum(), 1.0)
    assert noise_density(nm, np.array([120, 0]), np.array([16, 0])).tolist() == [1.0, 0.0]


def test_noise_map_respects_masks_and_round_trips(tmp_path):
    f = preprocess(synthetic_block(n=600, fixed_dir=(120, 16)), CFG)
    nm = build_noise_map([f], [np.zeros(600, bool)], "ACRAS1-8", "winter")
    assert nm.density.sum() == 0
    nm = build_noise_map([f], [np.ones(600, bool)], "ACRAS1-8", "winter")
    save_noise_map(nm, tmp_path / "m.npz")
    back = load_noise_map(tmp_path / "m.npz")
    assert isinstance(back, NoiseMap) and (back.station, back.season) == ("ACRAS1-8", "winter")
    assert np.array_equal(back.density, nm.density)


def _fixed_map():
    f = preprocess(synthetic_block(n=600, fixed_dir=(120, 16)), CFG)
    return build_noise_map([f], [np.ones(600, bool)], "ACRAS1-8", "winter")


def test_sweep_mask():
    nm = _fixed_map()
    moving = preprocess(synthetic_block(n=600, az_ramp_deg_s=2.0, el_bin=15), CFG)
    fixed = preprocess(synthetic_block(n=600, fixed_dir=(120, 16)), CFG)
    low = preprocess(synthetic_block(n=600, az_ramp_deg_s=2.0, el_bin=2), CFG)
    assert sweep_mask(moving, nm, CFG)[300:].mean() > 0.8
    assert not sweep_mask(fixed, nm, CFG).any() and not sweep_mask(low, nm, CFG).any()


def test_sweep_without_noise_map_skips_density_test():
    moving = preprocess(synthetic_block(n=600, az_ramp_deg_s=2.0, el_bin=15), CFG)
    assert sweep_mask(moving, None, CFG)[300:].mean() > 0.8


def test_sweep_needs_a_peak_and_a_moving_azimuth():
    quiet = preprocess(synthetic_block(n=600, el_bin=15), CFG)  # no azimuth peak
    slow = preprocess(synthetic_block(n=600, az_ramp_deg_s=0.1, el_bin=15), CFG)
    fast = preprocess(synthetic_block(n=600, az_ramp_deg_s=20.0, el_bin=15), CFG)
    for f in (quiet, slow, fast):
        assert not sweep_mask(f, None, CFG).any()


# --- label wiring (R18, R28) ---------------------------------------------------


def _sound_file(cfg, block, day):
    from acras_v1.download import SoundSlot, _slot_path
    from acras_v1.sound import save_sound

    slot = SoundSlot(block.station, int(block.t[0]), int(block.t[-1]) + 1, "none")
    path = _slot_path(cfg, slot)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_sound(block, path)


def _label_setup(cfg):
    from test_labels import _week_cfg, _write_stage_inputs

    cfg = _week_cfg(cfg)
    _write_stage_inputs(cfg)
    return cfg


def test_label_uses_noise_map_sweep_veto(tmp_cfg):
    from acras_v1.background import noise_map_path
    from acras_v1.cli import _cmd_label
    from acras_v1.labels import Label, load_labels

    cfg = _label_setup(tmp_cfg)
    day = date(2026, 7, 14)  # no aircraft: all NONE without a veto
    assert _cmd_label(None, cfg) == 0
    base = load_labels(cfg, "ACRAS1-8", day)
    start = int(base["ts"].iloc[0])
    t0 = start + 8 * 3600  # sound starts 08:00
    blk = synthetic_block(n=1200, start_ts=t0, az_ramp_deg_s=2.0, el_bin=15)
    _sound_file(cfg, blk, day)
    nm = build_noise_map([preprocess(synthetic_block(n=600, fixed_dir=(120, 16)), cfg)],
                         [np.ones(600, bool)], "ACRAS1-8", "summer")
    path = noise_map_path(cfg, "ACRAS1-8", "summer")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_noise_map(nm, path)
    assert _cmd_label(None, cfg) == 0
    lab = load_labels(cfg, "ACRAS1-8", day).set_index("ts")["label"]
    m = cfg.margin_s
    assert (lab.loc[t0 + 100 : t0 + 1199] == Label.UNSURE).all()  # swept seconds
    first = t0 + cfg.sweep_window_s - 1  # the first swept second needs a full window
    assert (lab.loc[first - m : t0 + 1199] == Label.UNSURE).all()  # margin dilation, before
    assert lab.loc[first - m - 1] == Label.NONE
    assert (lab.loc[t0 + 1199 + 1 : t0 + 1199 + m] == Label.UNSURE).all()  # margin dilation, after
    assert lab.loc[t0 + 1199 + m + 1] == Label.NONE


def test_label_without_noise_maps_unchanged(tmp_cfg):
    from acras_v1.cli import _cmd_label
    from acras_v1.labels import load_labels

    cfg = _label_setup(tmp_cfg)
    assert _cmd_label(None, cfg) == 0
    first = load_labels(cfg, "ACRAS1-8", date(2026, 7, 14))
    blk = synthetic_block(n=1200, start_ts=int(first["ts"].iloc[0]) + 8 * 3600,
                          az_ramp_deg_s=2.0, el_bin=15)
    _sound_file(cfg, blk, date(2026, 7, 14))
    assert _cmd_label(None, cfg) == 0
    pd.testing.assert_frame_equal(load_labels(cfg, "ACRAS1-8", date(2026, 7, 14)), first)


# --- noise-maps CLI -------------------------------------------------------------


def test_noise_maps_cli_out_of_order(tmp_cfg, caplog):
    from acras_v1.cli import _cmd_noise_maps

    assert _cmd_noise_maps(None, tmp_cfg) == 1 and "acras-v1 label" in caplog.text


def test_noise_maps_cli_builds_maps_from_none_seconds(tmp_cfg, caplog):
    from acras_v1.background import load_noise_map, noise_map_path
    from acras_v1.cli import _cmd_label, _cmd_noise_maps

    caplog.set_level(logging.INFO)
    cfg = _label_setup(tmp_cfg)
    assert _cmd_label(None, cfg) == 0
    day = date(2026, 7, 14)
    ts0 = int(pd.read_parquet(
        cfg.data_dir() / "interim" / "labels" / "ACRAS1-8" / f"{day}.parquet")["ts"].iloc[0])
    _sound_file(cfg, synthetic_block(n=600, start_ts=ts0 + 8 * 3600, fixed_dir=(120, 16)), day)
    assert _cmd_noise_maps(None, cfg) == 0
    nm = load_noise_map(noise_map_path(cfg, "ACRAS1-8", "summer"))
    assert np.unravel_index(nm.density.argmax(), nm.density.shape) == (120, 16)
    assert not noise_map_path(cfg, "ACRAS2-8", "summer").exists()  # no sound there


def test_noise_maps_command_is_registered(monkeypatch, tmp_path, caplog):
    from acras_v1.cli import main

    monkeypatch.setenv("ACRAS_DATA_DIR", str(tmp_path))
    assert main(["noise-maps"]) == 1 and "acras-v1 label" in caplog.text


def test_sweep_provider_warns_once_per_missing_noise_map(tmp_cfg, caplog):
    from datetime import date

    from acras_v1.cli import _sweep_provider

    maps = tmp_cfg.data_dir() / "interim" / "noise_maps"
    maps.mkdir(parents=True)
    np.savez(maps / "other_summer.npz", density=np.zeros(1))
    sweep_for = _sweep_provider(tmp_cfg)
    for d in (date(2026, 1, 13), date(2026, 1, 14)):
        assert sweep_for("ACRAS2-8", d) is None
    assert sweep_for("ACRAS1-8", date(2026, 1, 13)) is None
    warned = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warned) == 2 and "ACRAS2-8" in warned[0] and "winter" in warned[0]
