"""Adding what the other station hears to the output of a station."""

import numpy as np
import pandas as pd

from acras_v2.research.both_stations import Sum, add_other_station, at_other_station, smoothed


def _rows(station, t, x):
    return pd.DataFrame({"station": station, "t": t, "x": np.asarray(x, float)})


def test_the_mean_looks_back_only_and_starts_again_after_a_break():
    d = _rows("A", [0, 1, 2, 10, 11], [0, 3, 6, 100, 200])
    assert smoothed(d, 3)["x"].tolist() == [0, 1.5, 3, 100, 150]


def test_each_second_gets_the_other_station_at_the_same_second_or_nothing():
    d = pd.concat([_rows("A", [0, 1, 2], [1, 2, 3]), _rows("B", [1, 2, 3], [10, 20, 30])], ignore_index=True)
    np.testing.assert_array_equal(at_other_station(d), [np.nan, 10, 20, 2, 3, np.nan])


def test_the_other_station_adds_only_what_is_between_the_floor_and_the_top():
    a, b = np.zeros(5), np.array([-9.0, -1.0, 3.0, 50.0, np.nan])
    rule = Sum(weight=0.5, floor=-2, top=4)
    np.testing.assert_allclose(add_other_station(a, b, rule), [0, 0.5, 2.5, 3, 0])


def test_a_station_that_hears_nothing_at_all_can_be_kept_silent():
    a, b = np.array([-9.0, -3.0]), np.array([4.0, 4.0])
    np.testing.assert_allclose(add_other_station(a, b, Sum(weight=1, floor=0, top=9, gate=-5)), [-9, 1])
