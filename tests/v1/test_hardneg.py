"""Hard-negative mining (spec docs/v1_design/hard_negatives_design.md, 5.1-5.3)."""

import dataclasses
import math
from collections.abc import Iterable
from dataclasses import replace
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pytest
from helpers import SYNTH_START, features_with_ramp, labels_from_runs, spy

from acras_v1.config import CFG, Config, season_of
from acras_v1.dataset import WindowSet, day_of, fold_split, week_groups
from acras_v1.detector import ModelBundle, scoring_config
from acras_v1.evaluate import ScoredSegment
from acras_v1.labels import Label, day_start
from acras_v1.models.cv import (
    _all_stations,
    _Study,
    _take,
    _windows,
    make_model,
    score_slots,
    val_day_slots,
)
from acras_v1.models.hardneg import (
    candidate_ends,
    jet_agreeing,
    mine_hard_negatives,
    select_hard,
)

STATIONS = ("ACRAS1-8", "ACRAS2-8")


def test_select_hard_takes_highest_first_spaced_and_capped():
    ends, scores = np.array([100, 105, 110, 140, 200]), np.array([.9, .99, .5, .8, .7])
    assert select_hard(ends, scores, quota=2, window_s=20).tolist() == [105, 140]
    assert select_hard(ends, scores, quota=10, window_s=20).tolist() == [105, 140, 200]
    assert select_hard(ends, scores, quota=0, window_s=20).size == 0
    assert select_hard(np.array([100, 120]), np.array([.5, .9]), 2, 20).tolist() == [100, 120]


def test_candidates_need_none_or_other_labels_no_sweep_no_overlap():
    labels = labels_from_runs([  # offsets from SYNTH_START (a multiple of the 5 s stride)
        (Label.NONE, 300), (Label.PROP, 11), (Label.NONE, 189),  # PROP on [300, 310]
        (Label.UNSURE, 6), (Label.NONE, 94),  # UNSURE on [500, 505]
        (Label.OTHER, 20), (Label.NONE, 380),  # OTHER on [600, 619]
    ])
    f = features_with_ramp(1000)
    hum_ok = f.hum_ok.copy()
    hum_ok[400] = False  # R30: windows over second 400 are not valid
    f = replace(f, hum_ok=hum_ok)
    c = candidate_ends(labels, f, sweep_ts=np.array([SYNTH_START + 700]),
                       stored=np.array([SYNTH_START + 900]), cfg=CFG)
    assert len(c) and all(e % CFG.train_stride_s == 0 for e in c)
    rel = set((c - SYNTH_START).tolist())
    for bad in (15, 300, 310, 325, 405, 415, 500, 520, 700, 715, 885, 900, 915):
        assert bad not in rel, bad
    for good in (330, 420, 525, 615, 720, 880, 920):
        assert good in rel, good


def _app(cls: str, icao24: str, agree: Iterable[int], end: int) -> pd.DataFrame:
    """Apparent geometry of one aircraft around the window ending at `end`: azimuth 90 deg (the
    measured one) on the window's seconds `agree` (0 = its first second), 180 deg elsewhere."""
    t = np.arange(end - 60, end + 41, dtype=np.int64)
    first = end - CFG.window_s + 1
    az = np.where(np.isin(t - first, list(agree)), 90.0, 180.0)
    return pd.DataFrame({
        "icao24": icao24, "seg": 0, "ts_sound": t, "slant_km": 3.0, "azimuth_deg": az,
        "elevation_deg": 20.0, "on_ground": False, "cls": cls,
    })


def test_jet_agreeing_needs_half_the_window_on_one_tracked_jet():
    end = SYNTH_START + 1000
    t = np.arange(end - 100, end + 100, dtype=np.int64)
    meas = pd.DataFrame({"ts": t, "az_deg": 90.0, "el_deg": 20.0, "peak": 20.0, "level_db": 0.0})
    prop = _app("PROP", "p1", range(20), end)

    def agreeing(*apps: pd.DataFrame) -> list[bool]:
        return jet_agreeing(np.array([end]), pd.concat(apps, ignore_index=True), meas,
                            CFG).tolist()

    assert agreeing(_app("JET", "j1", range(10), end), prop) == [True]
    assert agreeing(_app("HELI", "h1", range(10, 20), end)) == [True]
    assert agreeing(_app("JET", "j1", range(9), end), prop) == [False]
    assert agreeing(prop) == [False]
    assert agreeing(_app("JET", "j1", range(5), end), _app("JET", "j2", range(5, 10), end)) == [
        False]  # half the window on one aircraft, not on two together
    assert jet_agreeing(np.array([end, end + 30]), _app("JET", "j1", range(20), end), meas,
                        CFG).tolist() == [True, False]


# --- mining on tiny_study ----------------------------------------------------------------------


def _mine_fold(
    cfg: Config, k: int, pool: str, drop_prop_of: str | None = None
) -> tuple[WindowSet, dict[str, Any], WindowSet]:
    """(mined, info, train) of fold k: an energy model (nothing to fit) scores the training
    groups' val days, then `mine_hard_negatives` mines them; `drop_prop_of` removes that
    station's PROP windows from the training windows first."""
    cfg = replace(cfg, hard_negatives=True, hard_neg_pool=pool)
    study = _Study.load(cfg)
    train_groups, _, _ = fold_split(k, cfg.n_groups)
    train = _windows(study, train_groups, _all_stations(cfg), {})
    if drop_prop_of is not None:
        train = _take(train, ~((train.station == drop_prop_of) & (train.y == 1)))
    b = ModelBundle(make_model("energy", cfg), "energy", {}, math.nan, scoring_config(cfg), {})
    segs = score_slots(b, val_day_slots(train_groups, cfg), cfg)
    mined, info = mine_hard_negatives(segs, train, study, cfg)
    return mined, info, train


def _val_days_of(groups: Iterable[int], cfg: Config) -> set[date]:
    by_week = week_groups(cfg)
    days = map(date.fromisoformat, cfg.val_days)
    return {d for d in days if by_week.get((d - timedelta(days=d.weekday())).isoformat())
            in set(groups)}


def _n_prop(train: WindowSet, station: str) -> int:
    return int((train.y[train.station == station] == 1).sum())


def test_mining_reads_only_training_groups_val_days(tiny_study, monkeypatch):
    checked = spy(monkeypatch, "acras_v1.models.hardneg.assert_not_eval")
    mined, info, train = _mine_fold(tiny_study, k=0, pool="all")
    train_groups, val, test = fold_split(0, tiny_study.n_groups)
    days = {day_of(int(t)) for t in mined.ts}
    assert days and days <= _val_days_of(train_groups, tiny_study)
    assert not days & _val_days_of([val, test], tiny_study)
    assert set(mined.label.tolist()) <= {Label.NONE, Label.OTHER} and not mined.y.any()
    for st in STATIONS:
        n = info["n_mined"][st]
        assert 0 < n <= round(1.0 * _n_prop(train, st))
        assert n == (mined.station == st).sum() == sum(info["labels"][st].values())
        ends = np.sort(mined.ts[mined.station == st])
        assert (np.diff(ends) >= tiny_study.window_s).all()
    assert (info["pool"], info["ratio"]) == ("all", 1.0)
    weeks = [(d - timedelta(days=d.weekday())).isoformat() for d in map(day_of, mined.ts)]
    assert mined.week.tolist() == weeks
    assert mined.group.tolist() == [week_groups(tiny_study)[w] for w in weeks]
    assert mined.x.spec.shape == (len(mined.ts), tiny_study.window_s, 163)
    assert not mined.x.nd.any() and mined.x.spec.any()
    passed = {int(t) for c in checked for t in np.asarray(c.args[0]).ravel()}
    assert set(mined.ts.tolist()) <= passed  # R41: every mined end went through assert_not_eval


def test_mined_windows_are_cut_from_the_sound_as_scoring_cuts_them(tiny_study):
    from acras_v1.background import preprocess
    from acras_v1.dataset import sliding_windows
    from acras_v1.download import load_sound
    from acras_v1.labels import day_start

    mined, _, _ = _mine_fold(tiny_study, k=0, pool="all")
    i = int(np.argmax(mined.ts))
    st, end = str(mined.station[i]), int(mined.ts[i])
    start = day_start(day_of(end))
    f = preprocess(load_sound(tiny_study, st, start - tiny_study.hum_window_s, start + 86_400),
                   tiny_study)
    x, ok = sliding_windows(f, np.array([end]), tiny_study.window_s)
    assert ok.all() and np.array_equal(x.spec[0], mined.x.spec[i])
    assert np.array_equal(x.az[0], mined.x.az[i]) and np.array_equal(x.el[0], mined.x.el[i])


def test_jet_pool_mines_nothing_without_tracked_jets(tiny_study):
    mined, info, _ = _mine_fold(tiny_study, k=0, pool="jet")  # tiny_study has PROP tracks only
    assert len(mined.ts) == 0 and mined.x.spec.shape[1:] == (tiny_study.window_s, 163)
    assert sum(info["n_mined"].values()) == 0 and info["pool"] == "jet"


def test_jet_pool_mines_where_a_jet_passes_the_sound_direction(tiny_study):
    """The val-day aircraft, classed JET by its passes, flies through the steady source's
    bearing (240 deg) for about 20 s: the jet pool mines only windows around those seconds."""
    from acras_v1.flights import passes_path

    passes = pd.read_parquet(passes_path(tiny_study))
    on_val = pd.to_datetime(passes["tmin_ts"], unit="s", utc=True).dt.strftime("%Y-%m-%d").isin(
        tiny_study.val_days)
    passes.assign(cls=np.where(on_val, "JET", passes["cls"])).to_parquet(passes_path(tiny_study))
    mined, info, _ = _mine_fold(tiny_study, k=0, pool="jet")
    assert len(mined.ts) and info["pool"] == "jet"
    jets = passes[on_val]
    near = [((jets["station"] == st) & (jets["start_ts"] <= t) & (t <= jets["end_ts"])).any()
            for st, t in zip(mined.station, mined.ts, strict=True)]
    assert all(near)


def test_mining_stops_at_eval_days(tiny_study_with_eval):
    # Its eval days lie outside the study weeks, so no val day follows one: make the Tuesday of
    # week 2025-07-21 (group 2, a training group of fold 0) an eval day. The next day is that
    # week's val day, whose hum lead-in reaches back into the eval day.
    cfg = tiny_study_with_eval
    assert week_groups(cfg)["2025-07-21"] in fold_split(0, cfg.n_groups)[0]
    assert "2025-07-23" in cfg.val_days
    cfg = replace(cfg, eval_days=(*cfg.eval_days, "2025-07-22"))
    with pytest.raises(RuntimeError, match="held-out day 2025-07-22 .eval"):
        _mine_fold(cfg, k=0, pool="all")


def test_station_without_prop_windows_mines_nothing(tiny_study, monkeypatch):
    read = spy(monkeypatch, "acras_v1.models.hardneg._day_candidates")
    mined, info, train = _mine_fold(tiny_study, k=0, pool="all", drop_prop_of="ACRAS2-8")
    assert _n_prop(train, "ACRAS2-8") == 0 and _n_prop(train, "ACRAS1-8") > 0
    assert info["n_mined"]["ACRAS2-8"] == 0 and info["n_mined"]["ACRAS1-8"] > 0
    assert set(mined.station.tolist()) == {"ACRAS1-8"}
    assert read and {c.args[0].station for c in read} == {"ACRAS1-8"}  # quota 0: never read


def test_mining_refuses_a_day_the_training_windows_do_not_cover(tiny_study):
    """Defence in depth (anti-goal): a segment on the fold's val group, or on a training group's
    day of a season the (one-season) training windows lack, is refused before anything is read."""
    cfg = replace(tiny_study, hard_negatives=True, hard_neg_pool="all")
    study = _Study.load(cfg)
    train_groups, val, _ = fold_split(0, cfg.n_groups)
    train = _windows(study, train_groups, _all_stations(cfg), {})

    def on(day: date) -> list[ScoredSegment]:
        t = np.arange(day_start(day), day_start(day) + 60, dtype=np.int64)
        return [ScoredSegment("ACRAS1-8", t, np.ones(60, np.float32), np.zeros(60, bool))]

    with pytest.raises(ValueError, match="no training windows"):
        mine_hard_negatives(on(min(_val_days_of([val], cfg))), train, study, cfg)
    summer = _take(train, np.array([season_of(int(t)) == "summer" for t in train.ts]))
    winter = [d for d in _val_days_of(train_groups, cfg) if season_of(day_start(d)) == "winter"]
    assert winter and set(summer.group.tolist()) == set(train_groups)  # only the season lacks
    with pytest.raises(ValueError, match="no training windows"):
        mine_hard_negatives(on(min(winter)), summer, study, cfg)


def test_unknown_pool_is_refused(tiny_study):
    cfg = replace(tiny_study, hard_negatives=True, hard_neg_pool="planes")
    study = _Study.load(cfg)
    train = _windows(study, [0], _all_stations(cfg), {})
    with pytest.raises(ValueError, match="hard_neg_pool"):
        mine_hard_negatives([], train, study, cfg)


def test_mined_set_concatenates_with_stored_windows(tiny_study):
    mined, _, train = _mine_fold(tiny_study, k=0, pool="all")
    for f in dataclasses.fields(WindowSet):
        if f.name != "x":
            a, b = getattr(train, f.name), getattr(mined, f.name)
            assert a.dtype.kind == b.dtype.kind and (a.dtype.kind == "U" or a.dtype == b.dtype)
    for name in ("spec", "az", "el", "nd"):
        a, b = getattr(train.x, name), getattr(mined.x, name)
        assert a.dtype == b.dtype and a.shape[1:] == b.shape[1:]
