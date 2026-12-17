"""Typed window targets from the label geometry, and per-class views of the evaluation truth."""

import dataclasses
import hashlib
import json
import logging
import math
import os
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from acras_v1.aircraft_types import AircraftClass
from acras_v1.config import Config
from acras_v1.dataset import WindowSet, day_of
from acras_v1.flights import passes_path
from acras_v1.geometry import apparent_geometry
from acras_v1.labels import (
    DAY_S,
    Label,
    _grid_rows,
    classes_from_passes,
    day_start,
    load_day_inputs,
    load_delta,
)
from acras_v1.research.provenance import data_fingerprint

log = logging.getLogger(__name__)

# Columns of typed_targets, and the classes of the 4-class model (positions are its codes).
TYPED = (AircraftClass.PROP, AircraftClass.JET, AircraftClass.HELI)
CLASSES = ("NONE", *TYPED)
# What each stored label says about (PROP present, JET or HELI present); UNSURE says nothing.
_LABEL_PRESENCE = {Label.NONE: (False, False), Label.PROP: (True, False),
                   Label.OTHER: (False, True)}


def presence_dir(cfg: Config) -> Path:
    """Default scratch cache of the per-second class presence: results/research/presence."""
    return cfg.results_dir() / "research" / "presence"


def _check_scratch(path: Path, cfg: Config) -> None:
    p, data, results = path.resolve(), cfg.data_dir().resolve(), cfg.results_dir().resolve()
    if p.is_relative_to(data) and not p.is_relative_to(results):
        raise ValueError(f"{path} is inside the data directory {data}: research caches are "
                         "scratch and never go under data/")


def _presence_days(
    cfg: Config, day: date, stations: list[str], passes: pd.DataFrame, delta: dict[str, float]
) -> dict[str, np.ndarray]:
    """Per station, bool [DAY_S, 3] in TYPED order: an airborne aircraft of that class is in its
    class core at that sound second (PROP also at elevation >= elev_cutoff_deg).

    These are the prop_core and other_core rows of `labels._grid_rows`, from the same tracks,
    pass classes, temperature and delay `acras-v1 label` uses, so they agree with labels of the
    same build; aircraft on the ground and other classes never count.
    """
    tracks, env = load_day_inputs(cfg, day, stations, delta)
    out = {}
    for st, (temp_c, delta_s) in env.items():
        trk = classes_from_passes(tracks, passes, st)
        app = apparent_geometry(trk, cfg.stations[st], temp_c, delta_s)
        r = _grid_rows(app, day_start(day), DAY_S, cfg)
        flags = (r["prop_core"], r["other_core"] & (r["cls"] == AircraftClass.JET),
                 r["other_core"] & (r["cls"] == AircraftClass.HELI))
        out[st] = np.stack([np.bincount(r["idx"][f], minlength=DAY_S) > 0 for f in flags], axis=1)
    return out


def _cache_root(cfg: Config, cache_dir: Path | None) -> Path:
    """cache_dir/<key>, the key changing with the data build and the core geometry."""
    root = presence_dir(cfg) if cache_dir is None else cache_dir
    _check_scratch(root, cfg)
    key = json.dumps([data_fingerprint(cfg), cfg.core_km, cfg.elev_cutoff_deg], sort_keys=True)
    return root / hashlib.sha256(key.encode()).hexdigest()[:16]


def _class_presence(
    cfg: Config, day: date, stations: list[str], root: Path
) -> dict[str, np.ndarray]:
    """`_presence_days` of each station, cached per station-day under `root`."""
    paths = {st: root / st / f"{day.isoformat()}.npz" for st in stations}
    out = {}
    for st, path in paths.items():
        if path.exists():
            with np.load(path) as z:
                out[st] = z["present"]
    if missing := [st for st in stations if st not in out]:
        fresh = _presence_days(cfg, day, missing, pd.read_parquet(passes_path(cfg)),
                               load_delta(cfg))
        for st, arr in fresh.items():
            paths[st].parent.mkdir(parents=True, exist_ok=True)
            tmp = paths[st].with_name(paths[st].stem + ".tmp.npz")
            np.savez_compressed(tmp, present=arr)
            os.replace(tmp, paths[st])
        out |= fresh
    return out


def typed_targets(ws: WindowSet, cfg: Config, cache_dir: Path | None = None) -> np.ndarray:
    """bool [n, 3] in TYPED order: which classes are present (`_presence_days`) at each window's
    end second. Multi-label: a window can be JET and HELI at once. The presence is cached per
    station-day under `cache_dir` (default `presence_dir(cfg)`; never under data/).

    Raises ValueError if a stored label disagrees with it (a PROP window needs PROP and no JET
    or HELI, an OTHER window JET or HELI and no PROP, a NONE window none of them): the windows
    and the labels, tracks or passes then come from different builds.
    """
    root = _cache_root(cfg, cache_dir)
    out = np.zeros((len(ws.ts), len(TYPED)), dtype=bool)
    keys = pd.DataFrame({"day": ws.ts // DAY_S})
    for day_n, rows_of_day in keys.groupby("day").indices.items():
        day = day_of(int(day_n) * DAY_S)
        stations = sorted(set(ws.station[rows_of_day]))
        present = _class_presence(cfg, day, stations, root)
        for st in stations:
            rows = rows_of_day[ws.station[rows_of_day] == st]
            p = present[st][ws.ts[rows] - day_start(day)]
            prop, other, label = p[:, 0], p[:, 1] | p[:, 2], ws.label[rows]
            bad = sum(int(((label == lab) & ((prop != a) | (other != b))).sum())
                      for lab, (a, b) in _LABEL_PRESENCE.items())
            if bad:
                raise ValueError(f"{st} {day}: {bad} window labels disagree with the class "
                                 "presence; windows and labels, tracks or passes come from "
                                 "different builds")
            out[rows] = p
    log.info("typed targets: PROP/JET/HELI present in %s of %d windows",
             out.sum(axis=0).tolist(), len(out))
    return out


def single_class(present: np.ndarray) -> np.ndarray:
    """int8 [n]: the CLASSES code of each typed_targets row, by the pre-registered precedence
    PROP > HELI > JET > NONE (a JET+HELI window is HELI, the scarcer class)."""
    out = np.zeros(len(present), dtype=np.int8)
    for c in (AircraftClass.JET, AircraftClass.HELI, AircraftClass.PROP):  # later wins
        out[present[:, TYPED.index(c)]] = CLASSES.index(c)
    return out


def as_target(
    passes: pd.DataFrame, cfg: Config, target: str
) -> tuple[pd.DataFrame, Config]:
    """(passes, cfg) under which the unchanged evaluate code scores `target` as it scores PROP.

    The cls labels of `target` and PROP swap places. The config gives "PROP" (now `target`)
    target's core radius with no elevation cut at all (-inf, so every finite elevation passes,
    a negative one too; None would break evaluate's comparisons), and swaps the arrival radii
    so each pass keeps its own (truth_prop_outer_km <-> outer_km[target]). truth_passes,
    match_events and threshold_for_far then give target hits, cross-triggers (PROP, JET or
    HELI passes of another class) as wrong_type, and an FA-only threshold. The identity for
    PROP.
    """
    if target == AircraftClass.PROP:
        return passes, cfg
    swap = {AircraftClass.PROP: target, target: AircraftClass.PROP}
    view = passes.assign(cls=[str(swap.get(c, c)) for c in passes["cls"]])
    return view, dataclasses.replace(
        cfg,
        core_km={**cfg.core_km, AircraftClass.PROP: cfg.core_km[target]},
        outer_km={**cfg.outer_km, target: cfg.truth_prop_outer_km},
        truth_prop_outer_km=cfg.outer_km[target],
        elev_cutoff_deg=-math.inf,
    )
