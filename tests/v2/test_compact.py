"""Compact files: frame arrays -> one byte per value and a background that only looks at the past."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from acras_v2.compact import (
    BG_MIN_VALID_S,
    DB_OFFSET,
    LF_LO_HZ,
    N_LF,
    bands,
    build_compact,
    load_day,
    make_day,
    to_byte,
    usable,
)
from acras_v2.config import BLOCK_SLICES, N_COLUMNS
from acras_v2.dataset import FrameStore
from acras_v2.extra_build import good_hours
from acras_v2.frames import frame_paths

ST, DAY = "ACRAS1-8", date(2026, 1, 15)
LF0 = BLOCK_SLICES["lf_spectrogram"].start + LF_LO_HZ


def write(folder, day, frames, valid):
    path, vpath = frame_paths(ST, day, folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, frames)
    np.save(vpath, valid)


@pytest.fixture
def day_frames():
    """Hours 3 and 4 recorded: level -80 dB until 04:00, then -60 dB. One bin rises by 30 dB at 03:30:00 for 60 s."""
    x = np.zeros((86_400, N_COLUMNS), dtype=np.int16)
    valid = np.zeros(86_400, dtype=bool)
    valid[3 * 3600 : 5 * 3600] = True
    x[3 * 3600 : 4 * 3600, : LF0 + N_LF + 1] = -80
    x[4 * 3600 : 5 * 3600, : LF0 + N_LF + 1] = -60
    x[3 * 3600 + 1800 : 3 * 3600 + 1860, LF0 + 100] = -50
    x[valid, BLOCK_SLICES["lf_azimuth"].start + 7] = 42
    return x, valid


def test_only_recorded_hours_are_kept_and_values_come_back(tmp_path, day_frames):
    write(tmp_path / "f", DAY, *day_frames)
    assert build_compact([(ST, DAY)], tmp_path / "f", tmp_path / "c", workers=1) > 0
    x = load_day(ST, DAY, tmp_path / "c")
    assert x.hours.tolist() == [3, 4]
    assert x.lf.shape == (2, 3600, N_LF) and x.lf.dtype == np.uint8
    assert int(x.lf[0, 1800, 100]) - DB_OFFSET == -50 and int(x.lf[1, 0, 0]) - DB_OFFSET == -60
    assert (x.dir[0, :, 7] == 42).all()


def test_not_ready_until_five_minutes_are_known(tmp_path, day_frames):
    write(tmp_path, DAY, *day_frames)
    x = make_day(ST, DAY, FrameStore(tmp_path))
    first = BG_MIN_VALID_S // 60
    assert not x.ready[0, :first].any() and x.ready[0, first:].all() and x.ready[1].all()
    assert np.isnan(bands(x)[0, BG_MIN_VALID_S - 1]).all() and np.isfinite(bands(x)[0, BG_MIN_VALID_S]).all()


def test_background_only_uses_the_past(tmp_path, day_frames):
    frames, valid = day_frames
    write(tmp_path / "a", DAY, frames, valid)
    a = make_day(ST, DAY, FrameStore(tmp_path / "a"))
    t = 3 * 3600 + 2000
    changed = frames.copy()
    changed[t:][valid[t:]] += 25  # another future
    write(tmp_path / "b", DAY, changed, valid)
    b = make_day(ST, DAY, FrameStore(tmp_path / "b"))
    np.testing.assert_array_equal(bands(a)[0, :2000], bands(b)[0, :2000])


def test_a_passage_stands_out_and_a_lasting_change_fades(tmp_path, day_frames):
    write(tmp_path, DAY, *day_frames)
    z = bands(make_day(ST, DAY, FrameStore(tmp_path)), width_hz=1)
    assert z[0, 1830, 100] == pytest.approx(3.0)  # 30 dB above the background, in units of 10 dB
    assert z[0, 1830, 99] == 0
    assert z[0, 1900, 100] == 0  # 60 s of sound do not move a 10 min median
    assert z[1, 0, 0] == pytest.approx(2.0)  # the level has just risen by 20 dB
    assert z[1, 1200, 0] == 0  # 20 min later it is the new background


def test_five_hz_bands_are_the_mean_of_the_bins(tmp_path, day_frames):
    write(tmp_path, DAY, *day_frames)
    x = make_day(ST, DAY, FrameStore(tmp_path))
    z1, z5 = bands(x, 1), bands(x, 5)
    assert z5.shape == (2, 3600, 152)
    np.testing.assert_allclose(z5[0, 1830], z1[0, 1830].reshape(152, 5).mean(axis=1), atol=1e-6)
    with pytest.raises(ValueError):
        bands(x, 7)


def test_background_crosses_midnight_when_the_day_before_exists(tmp_path):
    def day_at(level):
        x = np.zeros((86_400, N_COLUMNS), dtype=np.int16)
        x[:, BLOCK_SLICES["lf_spectrogram"]] = level
        return x

    valid = np.ones(86_400, dtype=bool)
    write(tmp_path, DAY, day_at(-70), valid)
    assert not make_day(ST, DAY, FrameStore(tmp_path)).ready[0, :5].any()
    write(tmp_path, DAY - timedelta(days=1), day_at(-90), valid)
    d = make_day(ST, DAY, FrameStore(tmp_path))
    assert d.ready.all() and d.bg[0, 0, 0] == -90


def test_invalid_seconds_are_not_used(tmp_path, day_frames):
    frames, valid = day_frames
    valid[3 * 3600 + 1000 : 3 * 3600 + 1100] = False  # zero-filled rows would read as 0 dB, very loud
    frames[3 * 3600 + 1000 : 3 * 3600 + 1100] = 0
    write(tmp_path, DAY, frames, valid)
    x = make_day(ST, DAY, FrameStore(tmp_path))
    assert not usable(x)[0, 1000:1100].any()
    assert x.bg[0, 25, 0] == -80


def test_values_outside_one_byte_are_refused():
    assert to_byte(np.array([-200, 55])).tolist() == [0, 255]
    with pytest.raises(ValueError):
        to_byte(np.array([-201]))


def test_seconds_without_vlf_are_marked_and_never_read_as_a_level(tmp_path, day_frames):
    frames, valid = day_frames
    frames[4 * 3600 : 5 * 3600, BLOCK_SLICES["vlf_spectrogram"]] = -70  # hour 4 has VLF, hour 3 has none
    write(tmp_path, DAY, frames, valid)
    x = make_day(ST, DAY, FrameStore(tmp_path))
    assert (x.vlf[0] == 0).all() and (x.vlf[1] == DB_OFFSET - 70).all()
    assert x.valid.all() and (x.lf[0] > 0).all()


def test_an_hour_with_a_dead_microphone_is_dropped_and_does_not_change_the_next_background(tmp_path, day_frames):
    frames, valid = day_frames
    lf = slice(BLOCK_SLICES["lf_spectrogram"].start, BLOCK_SLICES["lf_spectrogram"].stop)
    frames[4 * 3600 : 5 * 3600, lf] = -119
    frames[5 * 3600 : 6 * 3600, lf] = -95  # quiet, like a winter night at Tannay
    valid[5 * 3600 : 6 * 3600] = True
    frames[3 * 3600 : 4 * 3600, LF0 + 400 : lf.stop] = -150  # the level of the microphone is read up to 500 Hz only
    write(tmp_path, DAY, frames, valid)
    x, ok, _, faulty, dead = good_hours(ST, DAY, FrameStore(tmp_path))
    assert faulty.tolist() == [False] * 3 and dead.tolist() == [False, True, False]
    assert x.hours.tolist() == [3, 5] and not ok[4 * 3600 : 5 * 3600].any() and ok[5 * 3600]
    assert not x.ready[1, :5].any()  # the background of hour 5 starts again from nothing
    assert (bands(x)[1, 400:] == 0).all()


def test_a_faulty_hour_is_dropped(tmp_path, day_frames):
    frames, valid = day_frames  # hour 4 is at -60 dB, also above 400 Hz: the fault of Tannay
    frames[3 * 3600 : 4 * 3600, LF0 : LF0 + N_LF] = -100
    write(tmp_path, DAY, frames, valid)
    x, _, _, faulty, dead = good_hours(ST, DAY, FrameStore(tmp_path))
    assert x.hours.tolist() == [3] and faulty.tolist() == [False, True] and not dead.any()
