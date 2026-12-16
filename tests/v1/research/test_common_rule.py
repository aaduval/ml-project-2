"""The common scoring rule agreed with the other team (research/common_rule.py)."""

import numpy as np
import pandas as pd
import pytest

from acras_v1.config import CFG
from acras_v1.evaluate import ScoredSegment
from acras_v1.research.common_rule import common_counts, common_score, pick_levels

T0 = 1_000_000


def seg(station: str, on: list[tuple[int, int]], n: int = 3600, nan: tuple[int, int] | None = None
        ) -> ScoredSegment:
    """n seconds from T0, score 1 on the [a, b] offsets in `on` (inclusive), else 0."""
    s = np.zeros(n, dtype=np.float32)
    for a, b in on:
        s[a:b + 1] = 1.0
    if nan:
        s[nan[0]:nan[1] + 1] = np.nan
    return ScoredSegment(station, T0 + np.arange(n, dtype=np.int64), s, np.zeros(n, dtype=bool))


def truth(rows: list[tuple[str, str, int, int]]) -> pd.DataFrame:
    """(pass_id, cls, c5 start offset, c5 end offset) at station S1; -1 offsets mean never."""
    return pd.DataFrame([{"station": "S1", "pass_id": p, "cls": c,
                          "c5_start": T0 + a if a >= 0 else -1, "c5_end": T0 + b if b >= 0 else -1}
                         for p, c, a, b in rows])


def test_one_alarm_over_two_props_finds_both_and_no_false_alarm():
    c = common_counts([seg("S1", [(100, 110)])],
                      truth([("p1", "PROP", 95, 120), ("p2", "PROP", 105, 130)]), 0.5, CFG)
    assert (c["n_pass"], c["n_found"], c["n_fa"]) == (2, 2, 0)


def test_an_alarm_over_several_jets_is_one_false_alarm():
    c = common_counts([seg("S1", [(100, 110)])],
                      truth([("j1", "JET", 95, 120), ("j2", "JET", 100, 115)]), 0.5, CFG)
    assert (c["n_pass"], c["n_found"], c["n_fa"]) == (0, 0, 1)


@pytest.mark.parametrize(("gap", "found"), [(8, True), (10, True), (12, False)])
def test_ten_second_tolerance(gap: int, found: bool):
    end = 200 - gap  # the alarm ends `gap` seconds before the pass window starts
    c = common_counts([seg("S1", [(end - 5, end)])], truth([("p1", "PROP", 200, 260)]), 0.5, CFG)
    assert c["n_found"] == int(found) and c["n_fa"] == int(not found)


def test_pass_never_within_5_km_at_5_deg_is_not_truth_and_its_alarm_is_false():
    c = common_counts([seg("S1", [(100, 110)])], truth([("p1", "PROP", -1, -1)]), 0.5, CFG)
    assert (c["n_pass"], c["n_found"], c["n_fa"]) == (0, 0, 1)


def test_pass_mostly_without_scores_is_not_counted():
    c = common_counts([seg("S1", [], nan=(100, 180))], truth([("p1", "PROP", 100, 199)]), 0.5, CFG)
    assert c["n_pass"] == 0


def test_hours_count_finite_seconds_and_other_stations_are_ignored():
    c = common_counts([seg("S1", [], n=7200, nan=(0, 3599)), seg("S2", [(100, 110)], n=3600)],
                      truth([("p1", "PROP", 105, 120)]), 0.5, CFG)
    assert c["hours"] == pytest.approx(2.0)
    assert (c["n_found"], c["n_fa"]) == (0, 1)  # the S2 alarm is not on S1's pass


def test_pick_levels_takes_last_threshold_before_the_level_is_exceeded():
    rows = [{"threshold": t, "fa_day": f, "n_pass": 10, "n_found": k, "n_fa": 0, "hours": 24.0}
            for t, f, k in [(0.1, 30.0, 10), (0.5, 9.0, 8), (0.9, 1.5, 5), (0.99, 0.5, 2)]]
    picks = pick_levels([rows], (1, 2, 10, 20))
    assert picks["recall_pct"].tolist() == [20.0, 50.0, 80.0, 80.0]
    assert common_score(picks) == pytest.approx(57.5)
