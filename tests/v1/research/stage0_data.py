"""Synthetic val-day builders shared by the stage-0 tests (truth rows with the research extras)."""

import numpy as np
from helpers import NOON

from acras_v1.evaluate import ScoredSegment
from acras_v1.labels import HOUR_S

ST = "ACRAS1-8"
DAY0 = NOON - 12 * HOUR_S
T8 = DAY0 + 8 * HOUR_S  # segments start at 08:00 UTC by default


def row(pid: str, cls: str, cpa: int, half: int = 300, slant: float = 1.0,
        station: str = ST) -> dict:
    """A truth row with the research extras: arrival cpa +- half, core (and class core) cpa +- 30,
    within 5 km cpa +- 60; a PROP at <= 5 km is core."""
    core = cls == "PROP" and slant <= 5
    return {"pass_id": f"{station}|{pid}|{cpa}", "station": station, "cls": cls,
            "engine": "unknown", "arr_start": cpa - half, "arr_end": cpa + half,
            "core_start": cpa - 30 if core else -1, "core_end": cpa + 30 if core else -1,
            "min_slant_km": slant, "elev_at_min_deg": 45.0, "band": "0-3", "core": core,
            "icao24": pid, "type_code": "C172", "cpa_sound_ts": cpa, "cls_core_start": cpa - 30,
            "cls_core_end": cpa + 30, "in5_start": cpa - 60, "in5_end": cpa + 60}


def seg(scores: np.ndarray, start: int = T8, station: str = ST) -> ScoredSegment:
    s = np.asarray(scores, dtype=np.float32)
    return ScoredSegment(station, start + np.arange(s.size, dtype=np.int64), s,
                         np.zeros(s.size, bool))
