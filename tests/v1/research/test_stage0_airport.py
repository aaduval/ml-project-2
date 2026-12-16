"""By-kind false alarms and the ACRAS2-8 airport-path slice (bearings from tracks, evaluation only)."""

import dataclasses
import logging

import numpy as np
import pandas as pd
import pytest
from helpers import write_tracks
from stage0_data import T8, row, seg

from acras_v1.config import CFG
from acras_v1.evaluate import Event
from acras_v1.flights import TRACK_COLS, passes_path
from acras_v1.research.airport import AIRPORT_PATH, airport_path_recall, pass_bearings
from acras_v1.research.attribution import fa_kinds
from acras_v1.research.paired import FoldSplit

W8 = "ACRAS2-8"
LEVEL = "ACRAS2-8 30-150"


def _point(cfg, station: str, ts: float, east_km: float, icao: str) -> dict:
    """One track point east_km due east of the station (negative: west)."""
    st = cfg.stations[station]
    lon = st.lon + east_km / (111.32 * np.cos(np.radians(st.lat)))
    return {"icao24": icao, "ts": ts, "lat": st.lat, "lon": lon, "alt_m": 1000.0,
            "on_ground": False, "cls": "PROP"}


def _store(cfg, passes: list[tuple[str, str, int, float | None]]) -> pd.DataFrame:
    """passes: (station, icao, tmin_ts, km east of the station, None for no track point).
    Writes passes.parquet and the tracks; returns the truth rows."""
    pts = [_point(cfg, st, t + 5, km, i) for st, i, t, km in passes if km is not None]
    write_tracks(cfg, pd.DataFrame(pts, columns=TRACK_COLS))
    pp = pd.DataFrame({"pass_id": [f"{st}|{i}|{t}" for st, i, t, _ in passes],
                       "tmin_ts": [float(t) for _, _, t, _ in passes]})
    passes_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    pp.to_parquet(passes_path(cfg), index=False)
    return pd.DataFrame([row(i, "PROP", t, station=st) for st, i, t, _ in passes])


def test_pass_bearing_east_of_station(tmp_cfg):
    truth = _store(tmp_cfg, [(W8, "p", T8 + 1000, 2.0)])
    assert pass_bearings(truth, tmp_cfg).iloc[0] == pytest.approx(90, abs=1)


def test_pass_without_track_point_has_no_bearing_and_leaves_the_slice(tmp_cfg, caplog):
    truth = _store(tmp_cfg, [(W8, "p", T8 + 1000, None)])
    assert np.isnan(pass_bearings(truth, tmp_cfg).iloc[0])
    scores = np.zeros(3600, dtype=np.float32)
    scores[1000:1010] = 1.0
    segs = [seg(scores, T8, W8)]
    out = airport_path_recall([FoldSplit(segs, truth, segs, truth)], tmp_cfg, None)
    assert out["n_core"].iloc[0] == 0 and np.isnan(out["recall_core"].iloc[0])
    # the station has a core pass but the slice none: tracks or passes.parquet likely missing
    [warn] = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert LEVEL in warn.getMessage() and "1 core pass" in warn.getMessage()


def test_airport_path_recall_counts_the_slice_passes_only(tmp_cfg, caplog):
    passes = [(W8, "east", T8 + 600, 2.0), (W8, "west", T8 + 1200, -2.0),
              (W8, "east_miss", T8 + 1800, 2.0), ("ACRAS1-8", "other", T8 + 600, 2.0)]
    truth = _store(tmp_cfg, passes)
    scores = np.zeros(3600, dtype=np.float32)
    for t in (600, 1200):
        scores[t:t + 10] = 1.0
    segs = [seg(scores, T8, W8), seg(scores, T8, "ACRAS1-8")]
    out = airport_path_recall([FoldSplit(segs, truth, segs, truth)], tmp_cfg, None)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert out["level"].tolist() == [LEVEL] and list(AIRPORT_PATH) == [W8]
    assert out["n_core"].iloc[0] == 2 and out["n_core_hit"].iloc[0] == 1
    assert out["recall_core"].iloc[0] == 0.5


def test_fa_kinds_counts_events_by_kind():
    truth = pd.DataFrame([row("p", "PROP", T8 + 1000, 100), row("j", "JET", T8 + 3000, 100)])
    sweep = np.zeros(9000, dtype=bool)
    sweep[5000:5010] = True
    s = dataclasses.replace(seg(np.zeros(9000)), sweep=sweep)
    events = [Event("ACRAS1-8", T8 + 1000, T8 + 1010, 1.0),  # hit
              Event("ACRAS1-8", T8 + 3000, T8 + 3010, 1.0),  # overlaps the JET
              Event("ACRAS1-8", T8 + 5000, T8 + 5010, 1.0),  # swept: untracked
              Event("ACRAS1-8", T8 + 7000, T8 + 7010, 1.0)]  # nothing
    assert fa_kinds(events, truth, [s], CFG) == {"jet_overlap": 1, "untracked": 1,
                                                 "no_aircraft": 1}
