"""Typed window targets joined from the labels, and per-class views of the evaluation truth."""

import dataclasses
import logging

import numpy as np
import pandas as pd

from acras.aircraft_types import AircraftClass
from acras.config import Config
from acras.dataset import WindowSet, day_of
from acras.labels import DAY_S, Label, load_labels

log = logging.getLogger(__name__)

# Typed target codes are positions in CLASSES; -1 means the window has no typed target.
CLASSES = ("NONE", AircraftClass.PROP, AircraftClass.JET, AircraftClass.HELI)
NO_TARGET = -1
_OTHER_TYPES = (AircraftClass.JET, AircraftClass.HELI)


def typed_targets(ws: WindowSet, cfg: Config) -> np.ndarray:
    """int8 [n]: index in CLASSES of each window's class at its end second, NO_TARGET if none.

    NONE and PROP come from the stored label. An OTHER end is JET (HELI) when the label file's
    nearest aircraft at that second is a JET within core_km["JET"] (a HELI within
    core_km["HELI"]); any other OTHER end (a GROUND, UNKNOWN or out-of-core nearest aircraft)
    and any UNSURE end gets NO_TARGET. Windows are not rebuilt: the labels are read from
    labels/{station}/{day}.parquet. Raises ValueError if a stored label differs from the label
    file's, i.e. windows and labels come from different builds.
    """
    out = np.full(len(ws.ts), NO_TARGET, dtype=np.int8)
    keys = pd.DataFrame({"station": ws.station, "day": ws.ts // DAY_S})
    for (station, day_n), rows in keys.groupby(["station", "day"]).indices.items():
        day = day_of(int(day_n) * DAY_S)
        lab = load_labels(cfg, station, day).set_index("ts").loc[ws.ts[rows]]
        label = lab["label"].to_numpy()
        if not np.array_equal(label, ws.label[rows]):
            n_bad = int((label != ws.label[rows]).sum())
            raise ValueError(f"{station} {day}: {n_bad} window labels differ from the label file;"
                             " windows and labels come from different builds")
        cls, km = lab["nearest_cls"].to_numpy(dtype=object), lab["nearest_km"].to_numpy(float)
        t = np.full(len(rows), NO_TARGET, dtype=np.int8)
        t[label == Label.NONE] = CLASSES.index("NONE")
        t[label == Label.PROP] = CLASSES.index(AircraftClass.PROP)
        for c in _OTHER_TYPES:
            t[(label == Label.OTHER) & (cls == c) & (km <= cfg.core_km[c])] = CLASSES.index(c)
        out[rows] = t
    if n_none := int((out == NO_TARGET).sum()):
        log.info("typed targets: %d of %d windows have none", n_none, len(out))
    return out


def as_target(
    passes: pd.DataFrame, cfg: Config, target: str
) -> tuple[pd.DataFrame, Config]:
    """(passes, cfg) under which the unchanged evaluate code scores `target` as it scores PROP.

    The cls labels of `target` and PROP swap places. The config gives "PROP" (now `target`)
    target's core radius with no elevation cut, and swaps the arrival radii so each pass keeps
    its own (truth_prop_outer_km <-> outer_km[target]). truth_passes, match_events and
    threshold_for_far then give target hits, cross-triggers (PROP, JET or HELI passes of
    another class) as wrong_type, and an FA-only threshold. The identity for PROP.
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
        elev_cutoff_deg=0.0,
    )
