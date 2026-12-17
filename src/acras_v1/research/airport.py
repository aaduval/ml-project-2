"""The airport-path slice (spec 1, 5.7): ACRAS2-8 propeller passes whose bearing at closest
approach lies on the Geneva airport side. Bearings come from flight tracks and define this
evaluation slice only (R36): they never reach a model."""

import logging

import numpy as np
import pandas as pd

from acras_v1.config import Config
from acras_v1.evaluate import threshold_for_far
from acras_v1.flights import load_tracks, passes_path
from acras_v1.geometry import station_geometry
from acras_v1.labels import DAY_S
from acras_v1.research.attribution import events_at
from acras_v1.research.paired import FoldSplit
from acras_v1.research.truth import is_audible, pass_table, recall_counts, with_recalls

log = logging.getLogger(__name__)

AIRPORT_PATH: dict[str, tuple[float, float]] = {"ACRAS2-8": (30.0, 150.0)}  # station: bearings
POINT_TOL_S = 60  # the track point must lie this close in time to the pass's closest approach


def pass_bearings(truth: pd.DataFrame, cfg: Config) -> pd.Series:
    """Bearing (deg, clockwise from north) from its station of the pass's aircraft at the track
    point nearest in time to the pass's `tmin_ts` (passes.parquet, by pass_id); NaN without a
    point within POINT_TOL_S. Tracks are read once per UTC day."""
    tmin = pd.read_parquet(passes_path(cfg), columns=["pass_id", "tmin_ts"]).drop_duplicates(
        "pass_id").set_index("pass_id")["tmin_ts"]
    t = truth["pass_id"].map(tmin).to_numpy(dtype=float)
    icao = truth["pass_id"].str.split("|").str[1].to_numpy(dtype=object)
    out = np.full(len(truth), np.nan)
    day = np.floor_divide(t, DAY_S)  # NaN stays NaN
    for d in np.unique(day[~np.isnan(day)]):
        lo = int(d) * DAY_S
        tracks = load_tracks(cfg, lo - POINT_TOL_S, lo + DAY_S + POINT_TOL_S)
        by_icao = dict(tuple(tracks.groupby("icao24")))
        for i in np.flatnonzero(day == d):
            g = by_icao.get(icao[i])
            if g is None:
                continue
            j = np.abs(g["ts"].to_numpy(dtype=float) - t[i]).argmin()
            if abs(g["ts"].iat[j] - t[i]) <= POINT_TOL_S:
                out[i] = station_geometry(g["lat"].iloc[[j]].to_numpy(), g["lon"].iloc[[j]].to_numpy(),
                                          g["alt_m"].iloc[[j]].to_numpy(),
                                          cfg.stations[truth["station"].iat[i]]).azimuth_deg[0]
    return pd.Series(out, index=truth.index)


def airport_path_recall(splits: list[FoldSplit], cfg: Config,
                        inaudible: pd.DataFrame | None) -> pd.DataFrame:
    """Per AIRPORT_PATH entry (level "<station> <lo>-<hi>"), pooled over the folds, each read at
    its val threshold as `station_recall`: scorable core passes of the station with bearing in
    [lo, hi], their hits and recall_core. A slice without passes has n_core 0 and NaN recall,
    logged as a warning when its station has core passes (tracks or passes.parquet missing?)."""
    pts = []
    for fs in splits:
        th = threshold_for_far(fs.val_segs, fs.val_truth, cfg.max_fa_per_hour, cfg)
        pt = pass_table(events_at(fs.segs, th, cfg), fs.truth, fs.segs, cfg,
                        is_audible(fs.truth, inaudible))
        pts.append(pt.assign(bearing=pass_bearings(pt, cfg)))
    pt = pd.concat(pts, ignore_index=True)
    rows = [{"level": f"{st} {lo:g}-{hi:g}",
             **recall_counts(pt[(pt["station"] == st) & pt["bearing"].between(lo, hi)])}
            for st, (lo, hi) in AIRPORT_PATH.items()]
    for r, st in zip(rows, AIRPORT_PATH, strict=True):
        n_station = recall_counts(pt[pt["station"] == st])["n_core"]
        if r["n_core"] == 0 and n_station:
            log.warning("%s: no core pass in the slice, while %s has %d core pass(es) in these "
                        "splits: tracks or passes.parquet may be missing", r["level"], st,
                        n_station)
    out = with_recalls(pd.DataFrame(rows))
    return out[["level", "n_core", "n_core_hit", "recall_core"]]
