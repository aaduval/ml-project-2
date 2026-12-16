from dataclasses import replace
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest
from helpers import (
    drop_seconds,
    features_with_ramp,
    labels_from_runs,
    labels_with_prop,
    one_hot_density,
    ts,
    windows_with_peak,
    write_slot,
)

from acras_v1.background import NoiseMap
from acras_v1.config import CFG, season_of
from acras_v1.dataset import (
    allocate_none,
    build_dataset,
    day_rng,
    fill_noise_density,
    fold_split,
    load_windows,
    sample_ends,
    sliding_windows,
    week_groups,
    windows_dir,
)
from acras_v1.labels import Label


def _day(t: int) -> date:
    return datetime.fromtimestamp(int(t), UTC).date()


def label_at(labels, ends):
    return labels.set_index("ts")["label"].loc[ends].to_numpy()


def test_window_uses_only_past_seconds():
    f = features_with_ramp(n=100)
    x, ok = sliding_windows(f, np.array([f.t[0] + 99]), CFG.window_s)
    assert ok[0] and x.spec[0, -1, 0] == 99 and x.spec[0, 0, 0] == 99 - CFG.window_s + 1


def test_window_with_gap_is_invalid():
    f = drop_seconds(features_with_ramp(n=100), [90])
    _, ok = sliding_windows(f, np.array([f.t[0] + 99]), CFG.window_s)
    assert not ok[0]


def test_window_needs_hum_ok_on_every_second():
    f = features_with_ramp(n=100)
    bad = f.hum_ok.copy()
    bad[85] = False  # inside the window of end 99 (80..99), not its last second
    f = replace(f, hum_ok=bad)
    _, ok = sliding_windows(f, np.array([f.t[99], f.t[84]]), CFG.window_s)
    assert not ok[0] and ok[1]


def test_window_end_without_enough_history_or_missing_end():
    f = features_with_ramp(n=100)
    _, ok = sliding_windows(f, np.array([f.t[0] + 5, f.t[0] + 500]), CFG.window_s)
    assert not ok.any()


def test_sampling_ratio_and_no_unsure():
    labels = labels_from_runs(
        [(Label.NONE, 600), (Label.UNSURE, 20), (Label.PROP, 50), (Label.OTHER, 30),
         (Label.UNSURE, 20), (Label.NONE, 400)]
    )
    feats = features_with_ramp(n=len(labels))
    ends = sample_ends(labels, feats, CFG, np.random.default_rng(0))
    lab = label_at(labels, ends)
    n_prop, n_other = (lab == Label.PROP).sum(), (lab == Label.OTHER).sum()
    assert n_prop > 0 and n_other > 0 and (lab == Label.UNSURE).sum() == 0
    assert n_other == min(CFG.other_pos_ratio * n_prop, 6) and n_other < 6 + 1
    assert (lab == Label.NONE).sum() == CFG.neg_pos_ratio * n_prop


def test_none_window_holds_only_none_seconds():
    labels = labels_with_prop(n=900, prop=(400, 460))
    ends = sample_ends(
        labels, features_with_ramp(n=900), replace(CFG, neg_pos_ratio=50), np.random.default_rng(0)
    )
    lab = labels.set_index("ts")["label"]
    none_ends = [e for e in ends if lab[e] == Label.NONE]
    assert none_ends and all(
        (lab.loc[e - CFG.window_s + 1 : e] == Label.NONE).all() for e in none_ends
    )


def test_sampled_ends_have_valid_windows():
    labels = labels_with_prop(n=900)
    f = drop_seconds(features_with_ramp(n=900), [100, 101, 102])
    ends = sample_ends(labels, f, replace(CFG, neg_pos_ratio=50), np.random.default_rng(0))
    _, ok = sliding_windows(f, ends, CFG.window_s)
    assert len(ends) and ok.all()


def test_fill_noise_density_per_station_season():
    nm = NoiseMap("ACRAS1-8", "winter", one_hot_density(az_bin=120, el_bin=16))
    x = windows_with_peak(n=2, az_bin=120, el_bin=16)
    out = fill_noise_density(
        x, np.array(["ACRAS1-8", "ACRAS2-8"]), np.full(2, ts("2026-01-14T12:00:00Z")),
        {("ACRAS1-8", "winter"): nm},
    )
    assert out.nd.shape == (2, CFG.window_s) and (out.nd[0] == 1.0).all()
    assert (out.nd[1] == 0).all() and not x.nd.any()


def test_fill_noise_density_scalar_station_and_season_key():
    nm = NoiseMap("ACRAS1-8", "summer", one_hot_density(az_bin=3, el_bin=4))
    x = windows_with_peak(n=1, az_bin=3, el_bin=4)
    t = np.array([ts("2026-01-14T12:00:00Z")])
    assert not fill_noise_density(x, "ACRAS1-8", t, {("ACRAS1-8", "summer"): nm}).nd.any()
    t = np.array([ts("2026-07-14T12:00:00Z")])
    assert (fill_noise_density(x, "ACRAS1-8", t, {("ACRAS1-8", "summer"): nm}).nd == 1).all()


def test_day_rng_per_station_day():
    def draw(st, d):
        return day_rng(CFG, st, d).integers(1 << 30)

    assert draw("ACRAS1-8", date(2026, 1, 14)) == draw("ACRAS1-8", date(2026, 1, 14))
    assert draw("ACRAS1-8", date(2026, 1, 14)) != draw("ACRAS2-8", date(2026, 1, 14))
    assert draw("ACRAS1-8", date(2026, 1, 14)) != draw("ACRAS1-8", date(2026, 1, 15))


def test_build_dataset_skips_eval_and_val_slots(tmp_cfg):
    for day, kind in [(date(2026, 1, 13), "prop"), (date(2026, 1, 14), "val"),
                      (date(2026, 2, 21), "eval")]:
        write_slot(tmp_cfg, "ACRAS1-8", day, kind)
    build_dataset(tmp_cfg)
    ws = load_windows(tmp_cfg, groups=range(tmp_cfg.n_groups))
    assert len(ws.ts) > 0 and {_day(t) for t in ws.ts} == {date(2026, 1, 13)}


def test_build_dataset_refuses_eval_day(tmp_cfg):
    write_slot(tmp_cfg, "ACRAS1-8", date(2026, 2, 21), "prop")
    with pytest.raises(RuntimeError, match="2026-02-21"):
        build_dataset(tmp_cfg)


def test_build_dataset_windows_content(tmp_cfg):
    write_slot(tmp_cfg, "ACRAS1-8", date(2026, 1, 13), "prop")
    build_dataset(tmp_cfg)
    ws = load_windows(tmp_cfg, groups=range(tmp_cfg.n_groups), stations=["ACRAS1-8"])
    n = len(ws.ts)
    assert ws.x.spec.shape == (n, CFG.window_s, 163) and ws.x.spec.dtype == np.float16
    assert ws.x.nd.shape == (n, CFG.window_s) and not ws.x.nd.any()
    assert set(ws.station) == {"ACRAS1-8"} and set(ws.week) == {"2026-01-12"}
    assert (ws.y == (ws.label == Label.PROP)).all() and ws.y.sum() > 0
    assert (ws.group == week_groups(tmp_cfg)["2026-01-12"]).all()
    assert load_windows(tmp_cfg, groups=[4]).ts.size == 0
    assert load_windows(tmp_cfg, groups=range(tmp_cfg.n_groups), stations=["ACRAS2-8"]).ts.size == 0
    # hum_ok on every second of every window: first window ends after the 60 s history
    assert (ws.ts >= ts("2026-01-13T10:00:00Z") + CFG.hum_min_history_s + CFG.window_s - 1).all()


def _set_labels(cfg, station, day, runs, n=1800):
    """Write a 1800 s prop slot from 10:00 UTC whose labels are NONE except the (label, a, b) runs."""
    from acras_v1.labels import save_labels

    write_slot(cfg, station, day, "prop", n=n)
    day0 = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp())
    label = np.full(86_400, int(Label.NONE), dtype=np.int8)
    for lab, a, b in runs:
        label[10 * 3600 + a : 10 * 3600 + b] = int(lab)
    save_labels(cfg, station, day, pd.DataFrame(
        {"ts": day0 + np.arange(86_400, dtype=np.int64), "label": label}))


def _counts(ws):
    return {k: int((ws.label == k).sum()) for k in (Label.PROP, Label.OTHER, Label.NONE)}


def test_quotas_are_per_station_week_and_decoupled(tmp_cfg):
    write_slot(tmp_cfg, "ACRAS1-8", date(2026, 1, 13), "prop")
    write_slot(tmp_cfg, "ACRAS1-8", date(2026, 1, 15), "none", prop=False)
    build_dataset(tmp_cfg)
    c = _counts(load_windows(tmp_cfg, groups=range(tmp_cfg.n_groups)))
    assert c[Label.PROP] > 0 and c[Label.NONE] == CFG.neg_pos_ratio * c[Label.PROP]
    ws = load_windows(tmp_cfg, groups=range(tmp_cfg.n_groups))
    days = [_day(t) for t in ws.ts[ws.label == Label.NONE]]
    assert date(2026, 1, 15) in days and date(2026, 1, 13) in days


def test_other_dominated_week_still_gets_none_windows(tmp_cfg, caplog):
    caplog.set_level("INFO", logger="acras_v1.dataset")
    _set_labels(tmp_cfg, "ACRAS1-8", date(2026, 1, 13),
                [(Label.PROP, 300, 360), (Label.OTHER, 400, 1100)])
    build_dataset(tmp_cfg)
    ws = load_windows(tmp_cfg, groups=range(tmp_cfg.n_groups))
    c = _counts(ws)
    assert c[Label.PROP] == 12
    assert c[Label.OTHER] == CFG.other_pos_ratio * c[Label.PROP]  # capped, 140 available
    assert c[Label.NONE] == CFG.neg_pos_ratio * c[Label.PROP]  # not eaten by OTHER
    assert "ACRAS1-8 2026-01-12: 12 PROP; OTHER 140 candidates, 24 drawn" in caplog.text


def test_none_quota_capped_by_candidates_and_week_without_prop_is_empty(tmp_cfg, caplog):
    caplog.set_level("INFO", logger="acras_v1.dataset")
    _set_labels(tmp_cfg, "ACRAS1-8", date(2026, 1, 13),
                [(Label.PROP, 300, 800), (Label.UNSURE, 820, 1700)])
    _set_labels(tmp_cfg, "ACRAS2-8", date(2026, 1, 13), [(Label.OTHER, 400, 700)])
    build_dataset(tmp_cfg)
    ws = load_windows(tmp_cfg, groups=range(tmp_cfg.n_groups))
    c = _counts(ws)
    assert c[Label.NONE] < CFG.neg_pos_ratio * c[Label.PROP]  # fewer all-NONE windows than asked
    assert set(ws.station) == {"ACRAS1-8"} and "no PROP windows" in caplog.text


def test_other_draw_is_independent_of_none_draw():
    d = date(2026, 1, 13)
    a = day_rng(CFG, "ACRAS1-8", d, "other").integers(1 << 30, size=4)
    b = day_rng(CFG, "ACRAS1-8", d).integers(1 << 30, size=4)
    assert (a == day_rng(CFG, "ACRAS1-8", d, "other").integers(1 << 30, size=4)).all()
    assert (a != b).any()


def test_build_dataset_uses_only_selected_days(tmp_cfg):
    from acras_v1.quality import quality_path

    write_slot(tmp_cfg, "ACRAS1-8", date(2026, 1, 13), "prop")
    write_slot(tmp_cfg, "ACRAS1-8", date(2026, 1, 14), "prop")
    path = quality_path(tmp_cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"station": ["ACRAS1-8"], "day": ["2026-01-14"], "fault": [True]}).to_parquet(path)
    build_dataset(tmp_cfg)
    ws = load_windows(tmp_cfg, groups=range(tmp_cfg.n_groups))
    assert len(ws.ts) and {_day(t) for t in ws.ts} == {date(2026, 1, 13)}


def test_week_file_stores_window_s_and_load_rejects_mismatch(tmp_cfg):
    write_slot(tmp_cfg, "ACRAS1-8", date(2026, 1, 13), "prop")
    build_dataset(tmp_cfg)
    path = windows_dir(tmp_cfg) / "ACRAS1-8" / "2026-01-12.npz"
    with np.load(path) as z:
        assert int(z["window_s"]) == CFG.window_s and int(z["n_features"]) == 163
    with pytest.raises(ValueError, match="window_s"):
        load_windows(replace(tmp_cfg, window_s=CFG.window_s + 5), groups=range(tmp_cfg.n_groups))


def test_build_dataset_removes_stale_week_files(tmp_cfg, caplog):
    caplog.set_level("INFO", logger="acras_v1.dataset")
    stale = windows_dir(tmp_cfg) / "ACRAS2-8" / "2026-01-12.npz"
    stale.parent.mkdir(parents=True)
    np.savez(stale, ts=np.zeros(0))
    write_slot(tmp_cfg, "ACRAS1-8", date(2026, 1, 13), "prop")
    build_dataset(tmp_cfg)
    assert not stale.exists() and (windows_dir(tmp_cfg) / "ACRAS1-8" / "2026-01-12.npz").exists()
    assert "removed stale" in caplog.text


def test_allocate_none_is_proportional_and_deterministic():
    assert allocate_none(10, [30, 10, 0]) == [8, 2, 0]
    assert allocate_none(4, [2, 2, 2]) == [2, 1, 1]  # remainder ties go to the earlier day
    assert allocate_none(2, [2, 2, 2]) == [1, 1, 0]
    assert allocate_none(0, [3, 4]) == [0, 0] and allocate_none(0, [0, 0]) == [0, 0]
    assert sum(allocate_none(7, [5, 3, 9])) == 7
    with pytest.raises(AssertionError):
        allocate_none(4, [1, 1])


def test_build_dataset_is_order_independent(tmp_cfg):
    for d in (date(2026, 1, 13), date(2026, 1, 15)):
        write_slot(tmp_cfg, "ACRAS1-8", d, "prop")
    build_dataset(tmp_cfg)
    a = load_windows(tmp_cfg, groups=range(tmp_cfg.n_groups))
    build_dataset(tmp_cfg)
    b = load_windows(tmp_cfg, groups=range(tmp_cfg.n_groups))
    assert len(a.ts) and (a.ts == b.ts).all() and (a.x.spec == b.x.spec).all()


def test_week_groups_round_robin_by_date_in_each_season():
    g = week_groups(CFG)
    assert set(g) == set(CFG.study_weeks_summer + CFG.study_weeks_winter)
    for season in (CFG.study_weeks_summer, CFG.study_weeks_winter):
        weeks = sorted(season)
        assert [g[w] for w in weeks] == [i % CFG.n_groups for i in range(len(weeks))]
    for k in range(CFG.n_groups):
        assert {season_of(ts(w)) for w, v in g.items() if v == k} == {"summer", "winter"}


def test_week_groups_need_every_group_in_both_seasons():
    with pytest.raises(ValueError, match="n_groups"):
        week_groups(replace(CFG, n_groups=len(CFG.study_weeks_summer) + 1))


def test_fold_split():
    tr, va, te = fold_split(4, 5)
    assert (va, te) == (0, 4) and sorted(tr + [va, te]) == [0, 1, 2, 3, 4]


def test_assert_not_eval():
    from acras_v1.download import assert_not_eval

    assert_not_eval([ts("2026-01-13T10:00:00Z"), date(2026, 1, 14)], CFG)
    assert_not_eval(np.array([], dtype=np.int64), CFG)
    with pytest.raises(RuntimeError, match="2026-02-21"):
        assert_not_eval(np.array([ts("2026-02-21T00:00:01Z")]), CFG)
    with pytest.raises(RuntimeError, match="2025-12-16"):
        assert_not_eval([date(2025, 12, 16)], CFG)
    rob = date.fromisoformat(CFG.robustness_days[0])  # held out as well
    with pytest.raises(RuntimeError, match=rob.isoformat()):
        assert_not_eval([rob], CFG)


def test_cli_build_dataset_needs_slots(tmp_cfg):
    import argparse

    from acras_v1.cli import _cmd_build_dataset

    assert _cmd_build_dataset(argparse.Namespace(), tmp_cfg) == 1
    write_slot(tmp_cfg, "ACRAS1-8", date(2026, 1, 13), "prop")
    assert _cmd_build_dataset(argparse.Namespace(), tmp_cfg) == 0


def _slot_across_midnight(cfg, station, day_before, day_after, n=1200):
    """A 'prop' slot from 10 min before midnight; labels only for day_after."""
    import pandas as pd
    from helpers import synthetic_block

    from acras_v1.download import SoundSlot, save_slots, slot_path
    from acras_v1.labels import save_labels
    from acras_v1.sound import save_sound

    mid = int(datetime(day_after.year, day_after.month, day_after.day, tzinfo=UTC).timestamp())
    slot = SoundSlot(station, mid - 600, mid - 600 + n, "prop")
    path = slot_path(cfg, slot)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_sound(synthetic_block(n=n, station=station, start_ts=slot.start_ts), path)
    label = np.full(86_400, int(Label.NONE), dtype=np.int8)
    label[400:460] = int(Label.PROP)
    save_labels(cfg, station, day_after, pd.DataFrame(
        {"ts": mid + np.arange(86_400, dtype=np.int64), "label": label}))
    save_slots(cfg, [slot])


def test_slot_crossing_block_boundary_builds_in_week_part_only(tmp_cfg, caplog):
    _slot_across_midnight(tmp_cfg, "ACRAS1-8", date(2026, 1, 11), date(2026, 1, 12))
    build_dataset(tmp_cfg)
    ws = load_windows(tmp_cfg, groups=range(tmp_cfg.n_groups))
    assert len(ws.ts) > 0 and {_day(t) for t in ws.ts} == {date(2026, 1, 12)}
    assert "2026-01-11" in caplog.text


def test_unstudied_day_with_labels_still_raises(tmp_cfg):
    # the day before the first study week is never a study day
    first = date.fromisoformat(min(tmp_cfg.study_weeks_summer + tmp_cfg.study_weeks_winter))
    before = date.fromordinal(first.toordinal() - 1)
    _slot_across_midnight(tmp_cfg, "ACRAS1-8", before, first)
    from acras_v1.labels import save_labels

    save_labels(tmp_cfg, "ACRAS1-8", before, __import__("pandas").DataFrame(
        {"ts": np.arange(86_400, dtype=np.int64), "label": np.zeros(86_400, np.int8)}))
    with pytest.raises(RuntimeError, match=before.isoformat()):
        build_dataset(tmp_cfg)
