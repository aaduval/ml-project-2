from collections import Counter
from dataclasses import replace
from datetime import date
from itertools import pairwise

import pandas as pd
import pytest
from helpers import FakeSonicClient, mark_flights_done, ts

from acras_v1.api import AuthError
from acras_v1.config import CFG, all_study_days
from acras_v1.download import (
    SoundSlot,
    download_slots,
    eval_slots,
    load_sound,
    plan_eval_slots,
    plan_slots,
)

DAY = date(2026, 1, 12)
DAYS = {"ACRAS1-8": [DAY], "ACRAS2-8": [DAY]}
NOON = ts("2026-01-12T12:00:00Z")
COLS = [
    "pass_id", "station", "icao24", "callsign", "type_code", "cls", "start_ts",
    "end_ts", "tmin_ts", "min_slant_km", "elev_at_min_deg", "airborne",
]  # fmt: skip


def _pass(i: int, cls: str, start: int, slant: float = 1.0, st: str = "ACRAS1-8") -> dict:
    return {
        "pass_id": f"p{i}", "station": st, "icao24": f"a{i}", "callsign": "X",
        "type_code": "C172", "cls": cls, "start_ts": start, "end_ts": start + 120,
        "tmin_ts": start + 60, "min_slant_km": slant, "elev_at_min_deg": 30.0,
        "airborne": True,
    }  # fmt: skip


PASSES = pd.DataFrame(
    [_pass(i, "PROP" if i % 2 else "JET", NOON + 1800 * i) for i in range(12)], columns=COLS
)
ONE_PROP_PASS = pd.DataFrame([_pass(0, "PROP", NOON)], columns=COLS)
NO_PASSES = PASSES.iloc[0:0]
SLOTS = [
    SoundSlot("ACRAS1-8", NOON, NOON + 60, "prop"),
    SoundSlot("ACRAS2-8", NOON, NOON + 60, "none"),
]
ADJACENT_SLOTS = [
    SoundSlot("ACRAS1-8", NOON, NOON + 60, "prop"),
    SoundSlot("ACRAS1-8", NOON + 60, NOON + 120, "none"),
]


def test_plan_eval_slots_kind():
    ev = plan_eval_slots([date(2026, 2, 21)], CFG)
    va = plan_eval_slots([date(2026, 1, 14)], CFG, kind="val")
    assert {s.kind for s in ev} == {"eval"} and {s.kind for s in va} == {"val"}
    assert sorted(s.station for s in va) == sorted(CFG.stations)
    assert all(s.end_ts - s.start_ts == 86_400 for s in va)


def test_eval_slots_cover_eval_robustness_and_val_days():
    got = Counter(s.kind for s in eval_slots(CFG))
    n_eval = len(CFG.eval_days) + len(CFG.robustness_days)
    assert CFG.robustness_days and got == {"eval": 2 * n_eval, "val": 2 * len(CFG.val_days)}


def test_plan_is_deterministic_and_merges():
    a = plan_slots(PASSES, DAYS, CFG, seed=0)
    b = plan_slots(PASSES, DAYS, CFG, seed=0)
    assert a == b
    for st in CFG.stations:
        s = sorted((x for x in a if x.station == st), key=lambda x: x.start_ts)
        assert s and all(p.end_ts < q.start_ts for p, q in pairwise(s))


def test_plan_other_is_capped_and_far_prop_excluded():
    rows = [_pass(i, "JET", NOON + 3000 * i) for i in range(20)]
    rows.append(_pass(99, "PROP", NOON, slant=CFG.slot_prop_km + 1))
    cfg = replace(CFG, none_slots_per_day=0)
    s = plan_slots(pd.DataFrame(rows, columns=COLS), DAYS, cfg, 0)
    assert len(s) <= cfg.other_slots_per_day and {x.kind for x in s} == {"other"}


_ONE_KM = {"PROP": 1.0, "JET": 1.0, "HELI": 1.0}
_NINE_KM = {"PROP": 9.0, "JET": 9.0, "HELI": 9.0}


@pytest.mark.parametrize(
    "radii",
    [{}, {"core_km": _ONE_KM, "outer_km": {**CFG.outer_km, **_ONE_KM}},
     {"core_km": _NINE_KM, "outer_km": {**CFG.outer_km, **_NINE_KM}}],
    ids=["default", "narrow", "wide"],
)
def test_plan_slots_ignores_the_label_radii(radii):
    """R43: slots follow slot_prop_km / slot_other_km, so downloaded sound stays valid."""
    rows = [
        _pass(0, "PROP", NOON, slant=CFG.slot_prop_km - 0.1),
        _pass(1, "PROP", NOON + 7200, slant=CFG.slot_prop_km + 0.1),
        _pass(2, "JET", NOON + 14400, slant=CFG.slot_other_km - 0.1),
        _pass(3, "HELI", NOON + 21600, slant=CFG.slot_other_km + 0.1),
    ]
    cfg = replace(CFG, none_slots_per_day=0, **radii)
    s = plan_slots(pd.DataFrame(rows, columns=COLS), DAYS, cfg, 0)
    lead = CFG.hum_window_s + CFG.slot_pad_s
    assert [(x.kind, x.start_ts) for x in s] == [("prop", NOON - lead), ("other", NOON + 14400 - lead)]


def test_merge_priority_prop_wins():
    rows = [_pass(0, "PROP", NOON), _pass(1, "JET", NOON + 100)]
    cfg = replace(CFG, none_slots_per_day=0)
    s = plan_slots(pd.DataFrame(rows, columns=COLS), DAYS, cfg, 0)
    assert [x.kind for x in s] == ["prop"]


def test_prop_slot_has_hum_history():
    cfg = replace(CFG, none_slots_per_day=0, other_slots_per_day=0)
    s = next(x for x in plan_slots(ONE_PROP_PASS, DAYS, cfg, 0) if x.kind == "prop")
    assert s.start_ts == ONE_PROP_PASS["start_ts"].iloc[0] - CFG.hum_window_s - CFG.slot_pad_s


def test_none_slot_count_and_inside_own_hour():
    s = plan_slots(NO_PASSES, {"ACRAS1-8": [date(2026, 1, 12)]}, CFG, 0)
    assert sum(x.kind == "none" for x in s) == CFG.none_slots_per_day
    for x in s:
        hour = x.start_ts + CFG.hum_window_s - (x.start_ts + CFG.hum_window_s) % 3600
        assert x.start_ts >= hour and x.end_ts <= hour + 3600
        assert x.end_ts - x.start_ts == CFG.hum_window_s + CFG.none_slot_s


def test_download_skips_existing(tmp_cfg):
    download_slots(FakeSonicClient(), SLOTS, tmp_cfg)
    c = FakeSonicClient()
    assert download_slots(c, SLOTS, tmp_cfg) == (0, 0) and c.calls == 0


def test_empty_slot_marked_done(tmp_cfg):
    download_slots(FakeSonicClient(empty=True), SLOTS[:1], tmp_cfg)
    c = FakeSonicClient()
    assert download_slots(c, SLOTS[:1], tmp_cfg) == (0, 0)
    assert len(load_sound(tmp_cfg, "ACRAS1-8", NOON, NOON + 60).t) == 0


def test_load_sound_spans_files(tmp_cfg):
    download_slots(FakeSonicClient(), ADJACENT_SLOTS, tmp_cfg)
    b = load_sound(tmp_cfg, "ACRAS1-8", ADJACENT_SLOTS[0].start_ts, ADJACENT_SLOTS[1].end_ts)
    assert len(b.t) == ADJACENT_SLOTS[1].end_ts - ADJACENT_SLOTS[0].start_ts


def test_cli_plan_and_download_sound(tmp_cfg):
    from acras_v1.cli import _cmd_plan_slots
    from acras_v1.download import load_slots, slots_path
    from acras_v1.flights import passes_path

    path = passes_path(tmp_cfg)
    path.parent.mkdir(parents=True)
    PASSES.assign(start_ts=lambda d: d.start_ts - 5 * 86_400).to_parquet(path, index=False)
    mark_flights_done(tmp_cfg, all_study_days(tmp_cfg))
    assert _cmd_plan_slots(None, tmp_cfg) == 0 and slots_path(tmp_cfg).exists()
    slots = load_slots(tmp_cfg)[:2]
    assert slots and all(isinstance(s, SoundSlot) for s in slots)


class _FlakySound(FakeSonicClient):
    def __init__(self, fail_on_call: int, exc: Exception) -> None:
        super().__init__()
        self.fail_on_call, self.exc = fail_on_call, exc

    def get_json(self, path, params):
        if self.calls == self.fail_on_call:
            self.calls += 1
            raise self.exc
        return super().get_json(path, params)


def test_failed_slot_is_isolated_and_retried_later(tmp_cfg, caplog):
    got = download_slots(_FlakySound(0, RuntimeError("boom")), SLOTS, tmp_cfg)
    assert got == (1, 1) and "boom" in caplog.text
    c = FakeSonicClient()
    assert download_slots(c, SLOTS, tmp_cfg) == (1, 0) and c.calls == 1


def test_auth_error_propagates_from_sound(tmp_cfg):
    with pytest.raises(AuthError):
        download_slots(_FlakySound(0, AuthError("no")), SLOTS, tmp_cfg)


def test_cli_download_sound_exit_code_on_failure(tmp_cfg):
    from acras_v1 import cli
    from acras_v1.download import slots_path

    slots_path(tmp_cfg).parent.mkdir(parents=True)
    pd.DataFrame(
        [(s.station, s.start_ts, s.end_ts, s.kind) for s in SLOTS],
        columns=["station", "start_ts", "end_ts", "kind"],
    ).to_parquet(slots_path(tmp_cfg), index=False)
    assert cli._cmd_download_sound(None, tmp_cfg, client=_FlakySound(0, RuntimeError("x"))) == 1
    assert cli._cmd_download_sound(None, tmp_cfg, client=FakeSonicClient()) == 0


def _write_passes(cfg):
    from acras_v1.flights import passes_path

    path = passes_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    PASSES.to_parquet(path, index=False)


def test_plan_slots_refuses_incomplete_flights(tmp_cfg, caplog):
    from acras_v1.cli import _cmd_plan_slots
    from acras_v1.download import slots_path

    _write_passes(tmp_cfg)
    days = all_study_days(tmp_cfg)
    mark_flights_done(tmp_cfg, days[1:])  # first study day absent
    assert _cmd_plan_slots(None, tmp_cfg) == 1
    assert days[0].isoformat() in caplog.text and "download-flights" in caplog.text
    assert not slots_path(tmp_cfg).exists()


def test_plan_slots_refuses_partial_day(tmp_cfg, caplog):
    from acras_v1.cli import _cmd_plan_slots

    _write_passes(tmp_cfg)
    days = all_study_days(tmp_cfg)
    mark_flights_done(tmp_cfg, days)
    done = tmp_cfg.data_dir() / "raw" / "flights" / "_done.txt"
    lines = done.read_text().splitlines()
    done.write_text("\n".join(lines[:-1]) + "\n")  # last hour of the last day missing
    assert _cmd_plan_slots(None, tmp_cfg) == 1 and max(days).isoformat() in caplog.text


def test_stages_out_of_order_exit_1_with_message(tmp_cfg, caplog):
    from acras_v1.cli import _cmd_download_sound, _cmd_plan_slots

    assert _cmd_plan_slots(None, tmp_cfg) == 1 and "build-passes" in caplog.text
    caplog.clear()
    assert _cmd_download_sound(None, tmp_cfg, client=FakeSonicClient()) == 1
    assert "plan-slots" in caplog.text


def test_plan_slots_logs_hours_and_gb(tmp_cfg, caplog):
    import logging

    from acras_v1.cli import _cmd_plan_slots

    caplog.set_level(logging.INFO)
    _write_passes(tmp_cfg)
    mark_flights_done(tmp_cfg, all_study_days(tmp_cfg))
    assert _cmd_plan_slots(None, tmp_cfg) == 0
    assert "none" in caplog.text and "GB" in caplog.text


def test_changing_one_day_leaves_other_days_slots_identical():
    days = [date(2026, 1, 12), date(2026, 1, 14), date(2026, 1, 16)]
    plan_days = {st: days for st in CFG.stations}
    noon = [ts(f"{d.isoformat()}T12:00:00Z") for d in days]

    def passes(extra_on_middle: int) -> pd.DataFrame:
        rows = [_pass(100 + 40 * k + i, "JET", n + 1500 * i) for k, n in enumerate(noon) for i in range(3 if k == 1 else 12)]
        rows += [_pass(900 + i, "JET", noon[1] + 60 + 7 * i) for i in range(extra_on_middle)]
        return pd.DataFrame(rows, columns=COLS)

    def outside_middle(slots):
        lo, hi = noon[1] - 43_200, noon[1] + 43_200
        return [s for s in slots if not lo <= s.start_ts < hi]

    a = plan_slots(passes(0), plan_days, CFG, seed=3)
    b = plan_slots(passes(6), plan_days, CFG, seed=3)
    assert a != b and outside_middle(a) == outside_middle(b)


def test_download_slots_logs_progress(tmp_cfg, caplog):
    import logging

    caplog.set_level(logging.INFO)
    download_slots(FakeSonicClient(), SLOTS, tmp_cfg)
    assert "slot 1/2 ACRAS1-8" in caplog.text and "slot 2/2 ACRAS2-8" in caplog.text
