"""Inputs that bring out the lines of an engine: lines alone, families of harmonics, logarithmic frequencies."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from acras_v2.tonal import COMB_HZ, LOG_HZ, comb_block, lines_block, log_block, past_mean  # noqa: E402

HOURS = np.array([5])


def sound(lines=(), level=0.0, seconds=3600, db=20.0):
    """Bytes of the 1 Hz block: a flat level above the background, and lines `db` above it."""
    x = np.full((seconds, 760), 90 + 2 * level, np.uint8)
    for hz in lines:
        x[:, round(hz) - 40] += np.uint8(2 * db)
    return x


def test_the_mean_looks_back_skips_missing_seconds_and_stops_at_a_gap_between_hours():
    x = torch.arange(6, dtype=torch.float32)[:, None]
    there = torch.tensor([1, 1, 0, 1, 1, 1], dtype=torch.bool)
    stretch = torch.tensor([0, 0, 0, 0, 1, 1])
    assert past_mean(x, there, stretch, 3)[:, 0].tolist() == [0, 0.5, 0.5, 2, 4, 4.5]


def test_lines_ignore_a_loud_flat_noise():
    out = lines_block(sound([203], level=25.0), HOURS)
    assert out.shape == (3600, 152)
    assert out[100].argmax() == (203 - 40) // 5
    assert out[100, (203 - 40) // 5] == 90 + 2 * 20 and np.median(out[100]) == 90  # 20 dB above its neighbours


def test_a_family_of_harmonics_stands_out_at_its_first_frequency():
    out = comb_block(sound([80, 160, 240, 320, 400]), HOURS)
    assert out.shape == (3600, len(COMB_HZ))
    assert abs(COMB_HZ[out[100].argmax()] - 80) <= 0.5
    one = comb_block(sound([80]), HOURS)
    assert one[100].max() < out[100].max()  # a single line is not a family


def test_on_the_log_scale_a_faster_engine_is_the_same_picture_moved():
    def band(x, hz):  # the loudest band within 7% of a frequency
        near = (LOG_HZ[1:] > hz / 1.07) & (LOG_HZ[:-1] < hz * 1.07)
        return np.flatnonzero(near)[x[near].argmax()]

    slow, fast = (log_block(sound([f, 2 * f, 3 * f]), HOURS)[100].astype(int) for f in (100, 120))
    moved = [band(fast, 120 * k) - band(slow, 100 * k) for k in (1, 2, 3)]
    assert slow.size == 152 and set(moved) <= {9, 10}  # log(1.2) / log(800 / 40) * 152 = 9.25


def test_missing_seconds_stay_missing():
    x = sound([100])
    x[50:60] = 0
    for block in (lines_block, comb_block, log_block):
        out = block(x, HOURS)
        assert not out[50:60].any() and out[60:].all() and out[:50].all()


def test_a_family_of_harmonics_is_stacked_at_its_first_frequency():
    from acras_v2.tonal import harmonic_stack

    x = torch.from_numpy(log_block(sound([100, 200, 300]), HOURS)[:3].astype(np.float32))[None] - 90
    out = harmonic_stack(x, [2, 3, 0.5])
    assert out.shape == (1, 4, 3, 152)
    first = np.searchsorted(LOG_HZ, 100) - 1
    around = out[0, :, 0, first - 1 : first + 2].amax(dim=1)
    assert (around[:3] > 5).all() and around[3] == 0  # 100, 200 and 300 Hz are there, 50 Hz is not
    assert not out[0, 1, 0, 120:].any()  # twice these frequencies is above 800 Hz: given as background
