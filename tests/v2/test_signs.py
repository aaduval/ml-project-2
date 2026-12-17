"""Signs of a passage in the sound (direction, tonal line), and what the training does with the passages."""

from __future__ import annotations

import numpy as np
import pandas as pd

from acras_v2.models.training import covered, positive_weights
from acras_v2.research.signs import direction_points

T0 = 1_760_000_000


def azimuth_counts(peak_deg: float, n: int = 40, height: int = 12) -> np.ndarray:
    """n seconds of 180 azimuth bins of 2°, flat noise and one direction that stands out."""
    x = np.random.default_rng(0).integers(0, 4, (n, 180)).astype(np.uint8)
    x[:, round(peak_deg / 2) % 180] += height
    return x


def test_the_direction_points_at_the_aircraft_only_when_the_peak_is_on_its_bearing():
    assert direction_points(azimuth_counts(90), np.full(40, 92.0))  # one bin away
    assert not direction_points(azimuth_counts(90), np.full(40, 270.0))
    assert not direction_points(azimuth_counts(90, height=0), np.full(40, 92.0))  # nothing stands out there


def test_the_direction_follows_a_moving_aircraft_across_north():
    bearing = np.linspace(350, 370, 40) % 360
    x = np.zeros((40, 180), np.uint8)
    x[np.arange(40), np.round(bearing / 2).astype(int) % 180] = 9
    assert direction_points(x, bearing)


def test_seconds_covered_by_a_passage_of_their_station():
    p = pd.DataFrame({"station": ["ACRAS1-8", "ACRAS2-8"], "start_t": [T0 + 10, T0], "end_t": [T0 + 12, T0 + 1]})
    t = T0 + np.array([9, 10, 12, 13, 0])
    assert covered(np.zeros(5, np.int8), t, p).tolist() == [False, True, True, False, False]
    assert covered(np.ones(5, np.int8), t, p).tolist() == [False, False, False, False, True]


def test_a_faint_passage_is_left_out_unless_another_one_is_heard_at_the_same_time():
    p = pd.DataFrame(
        {
            "station": "ACRAS1-8",
            "start_t": [T0, T0 + 5, T0 + 20],
            "end_t": [T0 + 9, T0 + 14, T0 + 24],
            "engine": ["piston", "turboprop", "piston"],
            "faint": [True, False, False],
        }
    )
    t = T0 + np.array([0, 4, 5, 9, 14, 20])
    st = np.zeros(6, np.int8)
    assert positive_weights(st, t, p).tolist() == [1, 1, 1, 1, 1, 1]
    assert positive_weights(st, t, p, drop_faint=True).tolist() == [0, 0, 1, 1, 1, 1]
    assert positive_weights(st, t, p, piston=3).tolist() == [3, 3, 3, 3, 1, 3]
    assert positive_weights(st, t, p, drop_faint=True, piston=3).tolist() == [0, 0, 1, 1, 1, 3]
