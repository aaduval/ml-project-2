"""Features of every second: only the past 30 s count, and known sounds give known values."""

from __future__ import annotations

import numpy as np
import pytest

from acras_v2.compact import DB_OFFSET, LF_LO_HZ, N_LF, CompactDay
from acras_v2.models.features import (
    FEATURE_NAMES,
    WINDOW_S,
    day_features,
    harmonic_score,
    line_excess,
    peak_azimuth,
)

BG = -80
COL = {n: i for i, n in enumerate(FEATURE_NAMES)}


def compact_day(db=None, hours=(5,), seed=0, direction=None):
    """One station-day with a flat background of -80 dB and noise of 3 dB; `db` adds levels above it (3600, 760)."""
    rng = np.random.default_rng(seed)
    h = len(hours)
    lf = rng.normal(BG, 3, (h, 3600, N_LF))
    if db is not None:
        lf[0] += db
    d = rng.integers(0, 4, (h, 3600, 225)) if direction is None else np.broadcast_to(direction, (h, 3600, 225)).copy()
    return CompactDay(
        hours=np.array(hours, dtype=np.int16),
        lf=np.clip(np.round(lf) + DB_OFFSET, 0, 255).astype(np.uint8),
        vlf=np.zeros((h, 3600, 200), dtype=np.uint8),
        dir=d.astype(np.uint8),
        valid=np.ones((h, 3600), dtype=bool),
        bg=np.full((h, 60, N_LF), BG, dtype=np.float32),
        ready=np.ones((h, 60), dtype=bool),
    )


def at(f, name, second, hour=5):
    return f[hour * 3600 + second, COL[name]]


def lines(*tracks):
    """Levels (3600, 760): each track is (function of the second -> Hz, dB), 3 bins wide."""
    out = np.zeros((3600, N_LF))
    for hz, db in tracks:
        for s in range(3600):
            k = int(round(hz(s))) - LF_LO_HZ
            out[s, k - 1 : k + 2] = db
    return out


def test_nothing_after_the_second_nor_older_than_the_window_counts():
    a, b = compact_day(), compact_day()
    t = 2000
    other = compact_day(seed=1)
    for x, y in ((b.lf, other.lf), (b.dir, other.dir)):
        x[0, t + 1 :], x[0, : t + 1 - WINDOW_S] = y[0, t + 1 :], y[0, : t + 1 - WINDOW_S]
    fa, fb = day_features(a), day_features(b)
    np.testing.assert_allclose(fa[5 * 3600 + t], fb[5 * 3600 + t], atol=1e-3)
    assert not np.allclose(fa[5 * 3600 + t + 1], fb[5 * 3600 + t + 1], atol=1e-3)


def test_long_recordings_are_cut_in_pieces_without_a_trace():
    f = day_features(compact_day(hours=(3, 4, 5, 6)))  # computed two hours at a time
    g = day_features(compact_day(hours=(3, 4, 5, 6)))
    single = compact_day(hours=(3, 4, 5, 6))
    one = CompactDay(*(getattr(single, k)[1:] for k in CompactDay.__dataclass_fields__))  # pieces fall elsewhere
    np.testing.assert_array_equal(f, g)
    s = slice(4 * 3600 + 60, 7 * 3600)
    np.testing.assert_allclose(f[s], day_features(one)[s], atol=1e-2)


def test_incomplete_windows_have_no_features():
    x = compact_day()
    x.valid[0, 1000] = False
    f = day_features(x)
    ok = np.isfinite(f).all(axis=1)
    h = 5 * 3600
    assert not ok[:h].any() and not ok[h : h + WINDOW_S - 1].any() and ok[h + WINDOW_S - 1]
    assert ok[h + 999] and not ok[h + 1000 : h + 1000 + WINDOW_S].any() and ok[h + 1000 + WINDOW_S]


def test_windows_cross_midnight():
    before, x = compact_day(hours=(23,)), compact_day(hours=(0,))
    assert not np.isfinite(day_features(x)[0]).any()
    assert np.isfinite(day_features(x, before)[0]).all()


def test_a_steady_line_is_found():
    f = day_features(compact_day(lines((lambda s: 140, 25))))
    assert at(f, "line_hz", 1800) == pytest.approx(140, abs=1)
    assert 20 < at(f, "line_db", 1800) < 30
    assert at(f, "line_slope_hz_s", 1800) == pytest.approx(0, abs=0.1) and at(f, "line_seen_share", 1800) == 1
    quiet = day_features(compact_day())
    assert at(quiet, "line_db", 1800) < 8 and at(quiet, "n_lines", 1800) == 0


def test_a_falling_line_has_a_negative_slope():
    f = day_features(compact_day(lines((lambda s: 200 - ((s % 60) if s >= 1740 else 0), 25))))
    assert at(f, "line_slope_hz_s", 1795) == pytest.approx(-1, abs=0.25)


def test_harmonics_find_the_blade_frequency_and_beat_a_single_line():
    family = day_features(compact_day(lines(*((lambda s, k=k: 85 * k, 18) for k in (1, 2, 3, 4)))))
    single = day_features(compact_day(lines((lambda s: 170, 30))))
    assert at(family, "harmonic_hz", 1800) == pytest.approx(85, abs=1)
    assert at(family, "harmonic_db", 1800) > at(single, "harmonic_db", 1800) + 3


def test_line_excess_ignores_broadband_noise():
    flat = np.full((2, N_LF), 20.0, dtype=np.float32)
    assert np.abs(line_excess(flat)).max() == 0
    assert harmonic_score(line_excess(flat))[0].max() == 0


def test_turning_every_azimuth_changes_nothing():
    rng = np.random.default_rng(3)
    d = rng.integers(0, 6, (3600, 225))
    for s in range(3600):
        d[s, (s // 4) % 180] = 40  # a source moving by 0.5 degrees per second
        d[s, 180 + 15] = 30  # 30 degrees above the horizon
    turned = d.copy()
    turned[:, :180] = np.roll(d[:, :180], 57, axis=1)
    a, b = day_features(compact_day(direction=d)), day_features(compact_day(direction=turned))
    ok = np.isfinite(a).all(axis=1)
    np.testing.assert_allclose(a[ok], b[ok], atol=1e-3)
    assert at(a, "azimuth_speed_deg_s", 1800) == pytest.approx(0.5, abs=0.11)
    assert at(a, "elevation_deg", 1800) == pytest.approx(30)


def test_tied_azimuths_do_not_depend_on_north():
    az = np.zeros((1, 180), dtype=np.float32)
    az[0, [10, 14]] = 7  # 20 and 28 degrees
    assert peak_azimuth(az)[0] == pytest.approx(24)
    assert peak_azimuth(np.roll(az, 170, axis=1))[0] == pytest.approx(4)  # 0 and 8 degrees: across north
