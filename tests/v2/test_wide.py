"""The extra input blocks: one byte per value, aligned with the packs, readable on the GPU without any other file."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from acras_v2.compact import DB_OFFSET, N_LF, CompactDay
from acras_v2.wide import CENTRE, STEP_DB, encode, vlf_block

DAY = date(2026, 1, 15)


def compact(hours, vlf_db, vlf_missing=()):
    h = len(hours)
    vlf = np.full((h, 3600, 200), DB_OFFSET + vlf_db, np.uint8)
    for i, a, b in vlf_missing:
        vlf[i, a:b] = 0
    return CompactDay(
        hours=np.array(hours, np.int16),
        lf=np.full((h, 3600, N_LF), DB_OFFSET - 70, np.uint8),
        vlf=vlf,
        dir=np.zeros((h, 3600, 225), np.uint8),
        valid=np.ones((h, 3600), bool),
        bg=np.full((h, 60, N_LF), -70, np.float32),
        ready=np.ones((h, 60), bool),
    )


def db(block):
    return (block.astype(float) - CENTRE) * STEP_DB


def test_half_decibels_come_back_exactly_and_zero_means_missing():
    x = np.array([-30.5, 0.0, 12.0, 60.5])
    assert encode(x, np.ones(4, bool)).dtype == np.uint8
    assert db(encode(x, np.ones(4, bool))).tolist() == x.tolist()
    assert encode(x, np.zeros(4, bool)).tolist() == [0, 0, 0, 0]
    assert encode(np.array([-500.0, 500.0]), np.ones(2, bool)).tolist() == [1, 255]  # clipped, never "missing"


def test_vlf_is_given_above_the_background_of_the_ten_minutes_before():
    x = compact([5, 6], -60)
    x.vlf[1, 1800:1810, 50] += 20  # a line at 10 Hz for 10 s
    out = vlf_block(x, None)
    assert out.shape == (7200, 200)
    assert (out[:300] == 0).all()  # the background is not known yet
    assert (db(out[300:3600]) == 0).all()
    assert (db(out[3600 + 1800 : 3600 + 1810, 50]) == 20).all() and db(out[3600 + 1805, 51]) == 0


def test_vlf_background_continues_from_the_day_before():
    out = vlf_block(compact([0], -60), compact([22, 23], -60))
    assert (db(out) == 0).all()


def test_seconds_without_vlf_are_missing_and_do_not_enter_the_background():
    out = vlf_block(compact([5], -60, vlf_missing=[(0, 1000, 1300)]), None)
    assert (out[1000:1300] == 0).all()
    assert (db(out[1300:]) == 0).all()


def test_model_takes_the_blocks_it_is_given():
    torch = pytest.importorskip("torch")
    from acras_v2.models.cnn import DEFAULTS, model_of

    n = 2
    x = {
        "z": torch.zeros(n, 30, 152),
        "d": torch.zeros(n, 30, 3),
        "vlf": torch.zeros(n, 30, 200, dtype=torch.uint8),
        "lf1": torch.zeros(n, 30, 760, dtype=torch.uint8),
        "log": torch.zeros(n, 30, 152, dtype=torch.uint8),
        "dir": torch.zeros(n, 30, 225, dtype=torch.uint8),
    }
    for inputs in (["z", "d"], ["z", "d", "vlf"], ["log", "d"], ["lf1", "d"], ["lf1", "d", "vlf"], ["z", "dir"]):
        model = model_of(DEFAULTS | {"inputs": inputs}).eval()
        assert model({k: x[k] for k in inputs}).shape == (n,)


def test_a_direction_map_turned_as_a_whole_gives_the_same_answer():
    """The absolute azimuth is never seen: only how the sound moves around its own main direction."""
    torch = pytest.importorskip("torch")
    from acras_v2.models.cnn import DEFAULTS, model_of

    torch.manual_seed(0)
    model = model_of(DEFAULTS | {"inputs": ["z", "dir"]}).eval()
    g = torch.Generator().manual_seed(0)
    az = torch.randint(0, 5, (1, 30, 180), generator=g)
    az[0, torch.arange(30), 40 + torch.arange(30) // 3] += 30  # moves by 20° in 30 s
    el = torch.randint(0, 5, (1, 30, 45), generator=g)
    z = torch.zeros(1, 30, 152)
    here = model({"z": z, "dir": torch.cat([az, el], 2).to(torch.uint8)})
    turned = model({"z": z, "dir": torch.cat([az.roll(77, 2), el], 2).to(torch.uint8)})
    other = model({"z": z, "dir": torch.cat([az.flip(1), el], 2).to(torch.uint8)})
    assert torch.allclose(here, turned, atol=1e-5) and not torch.allclose(here, other, atol=1e-5)


def test_the_store_puts_each_block_on_the_row_of_its_second(tmp_path):
    pytest.importorskip("torch")
    from acras_v2.models.cnn import Store
    from acras_v2.wide import wide_path
    from v2.test_cnn import _pack

    for k, st in enumerate(("ACRAS1-8", "ACRAS2-8")):
        _pack(tmp_path / "packs", st, "2026-01-01", [5, 9])
        path = wide_path("vlf", st, "2026-01-01", tmp_path / "wide")
        path.parent.mkdir(parents=True)
        block = np.zeros((7200, 200), np.uint8)
        block[3600 + 40] = 100 + k  # second 40 of hour 9
        np.save(path, block)
    days = [(st, "2026-01-01") for st in ("ACRAS1-8", "ACRAS2-8")]
    s = Store(days, "cpu", tmp_path / "packs", ("z", "d", "vlf"), tmp_path / "wide")
    row = int(np.flatnonzero((s.station == 1) & (s.t % 86_400 == 9 * 3600 + 40))[0])
    w = s.windows(__import__("torch").tensor([row]))
    assert w["vlf"].shape == (1, 30, 200) and (w["vlf"][0, -1] == 101).all() and (w["vlf"][0, :-1] == 0).all()
    np.save(wide_path("vlf", "ACRAS2-8", "2026-01-01", tmp_path / "wide"), np.zeros((3600, 200), np.uint8))
    with pytest.raises(ValueError, match="rows"):
        Store(days, "cpu", tmp_path / "packs", ("z", "vlf"), tmp_path / "wide")
