"""Paths and constants shared by the pipeline."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("ACRAS_V2_DATA_DIR", ROOT / "data" / "v2"))
RAW = DATA / "raw"  # immutable API cache, one gzip file per request
TABLES = DATA / "tables"  # type tables (ICAO Doc 8643, OpenSky), never committed
FRAMES = DATA / "frames"  # one frame array + valid flags per station-day
LABELS = DATA / "labels_elev5"  # one label table + one passage table per station-day (minimum elevation 5°)
LABELS_ALL_ELEVATIONS = DATA / "labels"  # first rule: no minimum elevation (second evaluation only)
COMPACT = DATA / "compact"  # one byte per value + background, per station-day: the input of the models
FEATURES = DATA / "features"  # hand-made features of every second, per station-day
DERIVED = DATA / "derived"  # per-day summaries (feasibility, weather)
CONFIGS = Path(__file__).resolve().parent / "resources"  # days, folds, and runs/<name>.toml

API_BASE = "https://acras.iav.ch"
ZONE_NAME = "Genève"
FIRST_DAY = date(2025, 8, 8)  # first full UTC day after the first record (2025-08-07 22:00 UTC)

# Labels (see report/6_results_guide.md#terms)
DETECTION_RADIUS_M = 5_000.0
MIN_ELEVATION_DEG = 5.0  # a propeller aircraft lower than this above the horizon is don't-care (R73)
FAR_RADIUS_M = 10_000.0  # R68 (was 8 km): beyond 8.1 km one side of each station is blind,
# whatever the radius; 10 km makes propellers at 8 to 10 km on the three visible sides don't-care.
MAX_TRACK_GAP_S = 60.0  # positions further apart than this are not interpolated

SECONDS_PER_DAY = 86_400

# Sensor fault at Tannay: the LF band is 15 to 30 dB too loud day and night, with a strong 50 Hz comb. Left out of
# training, normalization and validation (R72). No test day has this fault.
# Sauverny was faulty from the start of its records to 2025-06-29 (never downloaded here).
EXCLUDED_STATION_DAYS = frozenset(
    [("ACRAS2-8", day) for day in ("2026-04-02", "2026-04-03", "2026-04-05", "2026-04-07")]
    + [("ACRAS1-8", f"2025-06-{day}") for day in range(16, 30)]
)

# Frame columns: six SONIC blocks in this order
BLOCKS: tuple[tuple[str, str, str, int], ...] = (
    # name, band, array, number of bins
    ("lf_spectrogram", "lf", "spectrogram", 801),
    ("lf_azimuth", "lf", "azimuth", 180),
    ("lf_elevation", "lf", "elevation", 45),
    ("vlf_spectrogram", "vlf", "spectrogram", 200),
    ("vlf_azimuth", "vlf", "azimuth", 180),
    ("vlf_elevation", "vlf", "elevation", 45),
)
BLOCK_SLICES: dict[str, slice] = {}
_start = 0
for _name, _band, _array, _n in BLOCKS:
    BLOCK_SLICES[_name] = slice(_start, _start + _n)
    _start += _n
N_COLUMNS = _start  # 1451
REST_BLOCK_KEYS = {  # key of each block in the REST /api/sonic-data/historic reply
    "lf_spectrogram": "lfSpectrogram",
    "lf_azimuth": "lfAzimuth",
    "lf_elevation": "lfElevation",
    "vlf_spectrogram": "vlfSpectrogram",
    "vlf_azimuth": "vlfAzimuth",
    "vlf_elevation": "vlfElevation",
}
