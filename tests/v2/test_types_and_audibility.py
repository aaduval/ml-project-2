"""Type lookup order (Doc 8643, then OpenSky) and the line-excess score of the audibility analysis."""

from __future__ import annotations

import numpy as np
import pytest

from acras_v2.aircraft_types import (
    HELICOPTER,
    JET,
    PROPELLER,
    SOURCE_ADSB,
    SOURCE_NONE,
    SOURCE_OPENSKY_CLASS,
    SOURCE_OPENSKY_TYPE,
    UNKNOWN,
    TypeTable,
    classify_description,
)
from acras_v2.research.audibility import block_background, line_excess, smoothed_rows

TYPES = TypeTable(
    {"C172": "L1P", "PC12": "L1T", "A320": "L2J", "EC35": "H2T", "AUTOGYRO": "G1P"},
    {"aaaaaa": ("PC12", "L1T"), "bbbbbb": ("", "L1P"), "cccccc": ("A320", "L2J")},
)


@pytest.mark.parametrize(
    ("icao24", "code", "expected"),
    [
        ("ffffff", "C172", ("C172", "L1P", PROPELLER, SOURCE_ADSB)),
        ("cccccc", "C172", ("C172", "L1P", PROPELLER, SOURCE_ADSB)),  # a known ADS-B code wins over OpenSky
        ("aaaaaa", None, ("PC12", "L1T", PROPELLER, SOURCE_OPENSKY_TYPE)),
        ("aaaaaa", "XYZ1", ("PC12", "L1T", PROPELLER, SOURCE_OPENSKY_TYPE)),  # unknown ADS-B code: OpenSky is tried
        ("AAAAAA", " pc12 ", ("PC12", "L1T", PROPELLER, SOURCE_ADSB)),  # case and spaces do not matter
        ("bbbbbb", None, (None, "L1P", PROPELLER, SOURCE_OPENSKY_CLASS)),
        ("bbbbbb", "XYZ1", ("XYZ1", "L1P", PROPELLER, SOURCE_OPENSKY_CLASS)),
        ("ffffff", "XYZ1", ("XYZ1", None, UNKNOWN, SOURCE_NONE)),
        ("ffffff", None, (None, None, UNKNOWN, SOURCE_NONE)),
    ],
)
def test_type_lookup_order(icao24, code, expected):
    assert tuple(TYPES.lookup(icao24, code)) == expected
    assert TYPES.resolve(icao24, code) == expected[:3]


@pytest.mark.parametrize(
    ("description", "cls"),
    [("L1P", PROPELLER), ("L2T", PROPELLER), ("S1P", PROPELLER), ("A1P", PROPELLER), ("L1E", PROPELLER),
     ("L2J", JET), ("H2T", HELICOPTER), ("H1P", HELICOPTER), ("G1P", UNKNOWN), ("T2T", UNKNOWN), ("", UNKNOWN),
     (None, UNKNOWN), ("L1", UNKNOWN)],
)  # fmt: skip
def test_classify_description(description, cls):
    assert classify_description(description) == cls


def test_line_excess_scores_a_narrow_line_and_ignores_a_broadband_rise():
    bg = np.full((3, 100), -100.0, dtype=np.float32)
    x = bg.copy()
    x[1, 50] += 12  # a narrow line, 12 dB above the background
    x[2, :] += 12  # a broadband rise of 12 dB
    score = line_excess(x, bg, half_width=8)
    assert score[0] == pytest.approx(0)
    assert score[1] == pytest.approx(12)
    assert score[2] == pytest.approx(0)


def test_block_background_ignores_a_short_event_and_invalid_seconds():
    n_s, n_bins = 60 * 11, 4
    lf = np.full((n_s, n_bins), -90, dtype=np.int16)
    lf[300:330] = -40  # a 30 s event in the middle block
    valid = np.ones(n_s, dtype=bool)
    valid[0:60] = False  # first block missing
    lf[0:60] = 0  # zero-filled invalid frames must not count as values
    bg = block_background(lf, valid, block_s=60, n_blocks=11)
    assert bg.shape == (11, n_bins)
    assert np.allclose(bg, -90)


def test_smoothed_rows_skip_invalid_frames():
    lf = np.arange(10, dtype=np.int16)[:, None].repeat(2, axis=1) * 10  # second k has value 10 k
    valid = np.ones(10, dtype=bool)
    valid[5] = False
    lf[5] = 0  # zero-filled
    x = smoothed_rows(lf, valid, np.array([2, 5, 0]), width=3)
    assert np.allclose(x[0], 20)  # mean of 10, 20, 30
    assert np.allclose(x[1], 50)  # mean of 40 and 60, the invalid 5 left out
    assert np.allclose(x[2], (0 + 0 + 10) / 3)  # clipped at the start of the day: second 0 counted twice
