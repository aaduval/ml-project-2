"""X2 (plan section 4): recall of core PROP passes by stratum, with the share of misses.

Strata: band (<= 3 / 3-5 km), station, season, type group, elevation bin, a concurrent
JET/HELI within 5 km and +-60 s, and the VLF-missing period (passes whose core seconds carry
all-zero VLF, read from the sound).
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from acras_v1.aircraft_types import AircraftClass, load_type_table
from acras_v1.config import Config
from acras_v1.dataset import day_of
from acras_v1.download import load_sound
from acras_v1.labels import DAY_S
from acras_v1.research.truth import overlap_any, recall_counts, with_recalls

CONCURRENT_S = 60
ELEV_BINS = ((15.0, 30.0, "15-30"), (30.0, 45.0, "30-45"), (45.0, 60.0, "45-60"),
             (60.0, np.inf, "60-90"))
_AT7 = "AT7"


def type_group(type_code: str | None) -> str:
    """PC12, DH8D/AT7x, piston single (ICAO description ?1P) or other."""
    code = type_code or ""
    if code == "PC12":
        return "PC12"
    if code == "DH8D" or code.startswith(_AT7):
        return "DH8D/AT7x"
    return "piston single" if load_type_table().get(code, "")[1:3] == "1P" else "other"


def _elev_bin(e: float) -> str:
    return next((name for lo, hi, name in ELEV_BINS if lo <= e < hi), "below 15")


def concurrent(truth: pd.DataFrame) -> np.ndarray:
    """bool per row: a core PROP pass during which (its core seconds +- CONCURRENT_S) a JET or
    HELI of the same station is within 5 km (its in5 span)."""
    out = np.zeros(len(truth), dtype=bool)
    core = truth["core"].to_numpy(dtype=bool)
    other = truth[truth["cls"].isin((AircraftClass.JET, AircraftClass.HELI))
                  & (truth["in5_start"] >= 0)]
    for st in set(truth["station"]):
        o = other[other["station"] == st]
        rows = core & (truth["station"] == st).to_numpy()
        out[rows] = overlap_any(o["in5_start"].to_numpy(), o["in5_end"].to_numpy(),
                                truth["core_start"].to_numpy()[rows] - CONCURRENT_S,
                                truth["core_end"].to_numpy()[rows] + CONCURRENT_S)
    return out


def vlf_missing(truth: pd.DataFrame, cfg: Config,
                load: Callable[[Config, str, int, int], Any] = load_sound) -> np.ndarray:
    """bool per row: a core pass whose core seconds have sound and all-zero VLF (one sound read
    per station-day); False otherwise, no sound included."""
    out = np.zeros(len(truth), dtype=bool)
    core = np.flatnonzero(truth["core"].to_numpy(dtype=bool))
    key = [(truth["station"].iat[i], int(truth["core_start"].iat[i]) // DAY_S) for i in core]
    for st, day in sorted(set(key)):
        rows = [i for i, k in zip(core, key, strict=True) if k == (st, day)]
        lo = int(truth["core_start"].to_numpy()[rows].min())
        hi = int(truth["core_end"].to_numpy()[rows].max())
        block = load(cfg, st, lo, hi + 1)
        for i in rows:
            m = (block.t >= truth["core_start"].iat[i]) & (block.t <= truth["core_end"].iat[i])
            out[i] = bool(m.any() and not np.any(block.vlf[m]))
    return out


def strata_recall(pt: pd.DataFrame, cfg: Config, vlf: np.ndarray | None = None) -> pd.DataFrame:
    """Per (stratum, level), over the scorable core passes of a `pass_table` (all its truth rows,
    so the concurrent JET/HELI can be found): `recall_counts` with each recall and its Wilson
    interval, and the share of all misses (recall_core and causal) the level holds. `vlf`
    (`vlf_missing` per row) adds the VLF-missing stratum."""
    conc = concurrent(pt)
    keep = pt["core"].to_numpy(bool) & pt["scorable"].to_numpy(bool)
    base = pt[keep]
    day = [day_of(int(t)) for t in base["core_start"]]
    strata = {
        "all": np.full(len(base), "all"),
        "band": base["band"].to_numpy(dtype=object),
        "station": base["station"].to_numpy(dtype=object),
        "season": np.array(["summer" if d.month in cfg.summer_months else "winter" for d in day]),
        "type_group": np.array([type_group(c) for c in base["type_code"]]),
        "elev_bin": np.array([_elev_bin(e) for e in base["elev_at_min_deg"]]),
        "concurrent": conc[keep].astype(str),
        **({"vlf_missing": np.asarray(vlf)[keep].astype(str)} if vlf is not None else {}),
    }
    rows = [{"stratum": name, "level": str(level), **recall_counts(base[levels == level])}
            for name, levels in strata.items() for level in sorted(set(levels))]
    out = with_recalls(pd.DataFrame(rows))
    miss = out["n_core"] - out["n_core_hit"]
    cmiss = out["n_core"] - out["n_causal_hit"]
    total = len(base) - int(base["detected"].sum())
    ctotal = len(base) - int(base["causal"].sum())
    return out.assign(n_miss=miss, miss_share=miss / total if total else np.nan,
                      n_causal_miss=cmiss, causal_miss_share=cmiss / ctotal if ctotal else np.nan)
