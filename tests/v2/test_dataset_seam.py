"""Seam 1: raw cache -> dataset. Synthetic API replies, modelled on the real ones, go into a temporary raw cache;
the real build runs; the tests check the label table, the passage table and get_window."""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from acras_v2.aircraft_types import TypeTable
from acras_v2.api import RawCache, day_start, iso
from acras_v2.build import build_days, label_paths
from acras_v2.config import BLOCK_SLICES, BLOCKS, REST_BLOCK_KEYS
from acras_v2.dataset import FrameStore, get_window, window_ok
from acras_v2.days import add_fold_days, select_days
from acras_v2.frames import build_frames
from acras_v2.labels import (
    EARTH_RADIUS_M,
    LabelConfig,
    Track,
    emission_ranges,
    flight_data_holes,
    label_station_day,
)
from acras_v2.schema import DONT_CARE, NEGATIVE, POSITIVE

DAY = date(2026, 1, 15)
T0 = int(day_start(DAY).timestamp())
STATION = {"id": 1, "name": "ACRAS1-8", "latitude": 46.3, "longitude": 6.13, "altitude": 400.0, "nbSensors": 8,
           "sampleRate": 1600}  # fmt: skip
TEMP_C = 15.0
C = 331.3 + 0.606 * TEMP_C
TYPES = TypeTable({"C172": "L1P", "A320": "L2J"}, {})  # anything else is of unknown type


def latlon(e: float, n: float) -> tuple[float, float]:
    """Inverse of the station's flat east-north projection used by the label builder."""
    k = math.pi / 180 * EARTH_RADIUS_M
    return STATION["latitude"] + n / k, STATION["longitude"] + e / (k * math.cos(math.radians(STATION["latitude"])))


def fix(icao24: str, type_code: str, t: float, e: float, n: float, height: float, on_ground: bool = False) -> dict:
    lat, lon = latlon(e, n)
    ts = iso(datetime.fromtimestamp(t, tz=day_start(DAY).tzinfo))
    return {"icao24": icao24, "icaoTypeCode": type_code, "positionDateTime": ts, "dateTime": ts, "latitude": lat,
            "longitude": lon, "baroAltitudeM": STATION["altitude"] + height, "geoAltitudeM": None,
            "onGround": on_ground, "source": "OPENSKY"}  # fmt: skip


def static(
    icao24: str, type_code: str, start_s: int, e: float, n: float = 0.0, height: float = 500.0, on_ground: bool = False
) -> list[dict]:
    """An aircraft holding still for 10 minutes, one position every 5 s. At the default height it is seen more than 5°
    above the horizon everywhere inside the detection sphere."""
    return [fix(icao24, type_code, T0 + start_s + k, e, n, height, on_ground) for k in range(0, 601, 5)]


# A propeller aircraft overflying the station along the east axis, 500 m above it, at 50 m/s.
LINE_START = 6 * 3600
LINE_V, LINE_H = 50.0, 500.0


def scenario() -> list[dict]:
    rows = []
    rows += static("a00001", "C172", 1 * 3600, 3_000)  # propeller at 3 km -> positive
    rows += static("a00002", "C172", 2 * 3600, 7_000)  # propeller at 7 km -> don't-care
    rows += static("a00003", "C172", 3 * 3600, 11_000)  # propeller at 11 km -> negative (far radius 10 km)
    rows += static("a00004", "A320", 4 * 3600, 2_000)  # jet at 2 km alone -> negative
    rows += static("a00005", "ZZZZ", 5 * 3600, 6_000)  # unknown type at 6 km -> don't-care
    rows += static("a00006", "A320", 7 * 3600, 1_000)  # jet at 1 km ...
    rows += static("a00007", "C172", 7 * 3600, 0, 4_000)  # ... plus propeller at 4 km -> positive
    rows += [fix("a00008", "C172", T0 + LINE_START + k, -10_000 + LINE_V * k, 0, LINE_H) for k in range(401)]
    # leaves and re-enters the sphere: 3 km, out to 6 km, back to 3 km
    track = [(0, 3000), (120, 3000), (180, 6000), (300, 6000), (360, 3000), (480, 3000)]
    ts = np.arange(0, 481, 5)
    es = np.interp(ts, [a for a, _ in track], [b for _, b in track])
    rows += [fix("a00009", "C172", T0 + 8 * 3600 + int(t), float(e), 0, 500) for t, e in zip(ts, es, strict=True)]
    rows += static("a00010", "C172", 9 * 3600, 9_000)  # propeller at 9 km -> don't-care
    rows += static("a00011", "C172", 10 * 3600, 7_000, on_ground=True)  # on the ground at 7 km -> ignored
    rows += static("a00012", "C172", 11 * 3600, 3_000, on_ground=True)  # on the ground at 3 km -> ignored
    rows += static("a00013", "GND", 12 * 3600, 2_000, on_ground=True)  # airport vehicle at 2 km -> ignored
    # takes off at 7 km after 300 s on the ground: ignored before, don't-care once airborne
    rows += [
        fix("a00014", "C172", T0 + 13 * 3600 + k, 7_000, 0, 0 if k < 300 else 100, on_ground=k < 300)
        for k in range(0, 601, 5)
    ]
    rows += static("a00015", "C172", 14 * 3600, 4_500, height=200)  # inside the sphere, 2.5° above the horizon
    rows += static("a00016", "C172", 15 * 3600, 2_000, height=100)  # 2.9° above the horizon at 2 km ...
    rows += static("a00017", "C172", 15 * 3600, 0, 4_000)  # ... plus another propeller at 4 km, 7° -> positive
    # descends at 3 km from 600 m to 0 m at 2 m/s: crosses 5° at 262 m
    rows += [fix("a00018", "C172", T0 + 16 * 3600 + k, 3_000, 0, 600 - 2 * k) for k in range(0, 301, 5)]
    return rows


def sonic_hour(hour: int, drop: tuple[str, int] | None = None, null: tuple[str, int] | None = None) -> dict:
    """A REST SONIC reply for one hour; `drop` removes one second of one block, `null` nulls its values."""
    out = {}
    for name, _band, _array, n_bins in BLOCKS:
        entries = []
        for s in range(3600):
            if drop == (name, s):
                continue
            vals = None if null == (name, s) else [(s + b) % 50 - 100 for b in range(n_bins)]
            entries.append({"startTime": (T0 + hour * 3600 + s) * 1000, "values": vals})
        out[REST_BLOCK_KEYS[name]] = entries
    return out


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("acras")
    cache = RawCache(root / "raw")
    cache.write(cache.registry("station-registry"), json.dumps([STATION]).encode())
    cache.write(cache.registry("zones"), json.dumps([{"id": "z", "name": "Genève"}]).encode())
    rows = scenario()
    by_hour: dict[int, list] = {}
    for r in rows:
        h = (int(datetime.fromisoformat(r["positionDateTime"]).timestamp()) - T0) // 3600
        by_hour.setdefault(h, []).append(r)
    for h in range(24):
        cache.write(cache.flights(DAY, h), json.dumps(by_hour.get(h, [])).encode())
    grid = []
    for k in range(97):
        t = day_start(DAY) + timedelta(minutes=15 * k)
        for dlat, dlon in ((-0.05, -0.05), (-0.05, 0.05), (0.05, -0.05), (0.05, 0.05)):
            grid.append({"kind": "GRID", "success": True, "dateTime": iso(t), "latitude": 46.3 + dlat,
                         "longitude": 6.13 + dlon, "content": {"current": {"temperature_2m": TEMP_C,
                         "pressure_msl": 1013.25, "precipitation": 0.0, "wind_speed_10m": 5.0}}})  # fmt: skip
    cache.write(cache.meteo(DAY), json.dumps(grid).encode())
    cache.write(
        cache.sonic("ACRAS1-8", DAY, 0),
        json.dumps(sonic_hour(0, drop=("lf_azimuth", 100), null=("vlf_spectrogram", 200))).encode(),
    )
    cfg = LabelConfig(flight_hole_min_s=None)  # a few aircraft in an empty sky: the pauses between them are no holes
    summary = build_days([DAY], cache, root / "frames", root / "labels", cfg=cfg, types=TYPES)
    lp, pp = label_paths("ACRAS1-8", DAY, root / "labels")
    return {"labels": pd.read_parquet(lp), "passages": pd.read_parquet(pp), "summary": summary,
            "store": FrameStore(root / "frames")}  # fmt: skip


def label_at(built, seconds_of_day: int) -> int:
    lab = built["labels"]
    return int(lab.loc[lab["t"] == T0 + seconds_of_day, "label"].iloc[0])


@pytest.mark.parametrize(
    ("start_s", "expected"),
    [
        (1 * 3600, POSITIVE),  # propeller at 3 km
        (2 * 3600, DONT_CARE),  # propeller at 7 km
        (3 * 3600, NEGATIVE),  # propeller at 11 km, beyond the far radius
        (9 * 3600, DONT_CARE),  # propeller at 9 km, inside the far radius
        (10 * 3600, NEGATIVE),  # propeller on the ground at 7 km: ignored
        (11 * 3600, NEGATIVE),  # propeller on the ground at 3 km: ignored
        (12 * 3600, NEGATIVE),  # airport vehicle at 2 km: ignored
        (4 * 3600, NEGATIVE),  # jet at 2 km alone
        (5 * 3600, DONT_CARE),  # unknown type at 6 km
        (7 * 3600, POSITIVE),  # jet at 1 km plus propeller at 4 km
        (14 * 3600, DONT_CARE),  # propeller at 4.5 km but only 2.5° above the horizon
        (15 * 3600, POSITIVE),  # a low propeller at 2 km does not hide a high one at 4 km
    ],
)
def test_three_zone_labels(built, start_s, expected):
    assert label_at(built, start_s + 300) == expected


def row_at(built, seconds_of_day: int) -> pd.Series:
    lab = built["labels"]
    return lab.loc[lab["t"] == T0 + seconds_of_day].iloc[0]


def test_objects_on_the_ground_are_ignored_and_flagged(built):
    ground = row_at(built, 10 * 3600 + 300)
    assert np.isnan(ground["prop_dist_m"]) and np.isnan(ground["any_dist_m"])
    assert ground["ground_ignored"]
    assert not row_at(built, 1 * 3600 + 300)["ground_ignored"]  # airborne propeller at 3 km
    assert built["passages"].query("icao24 == 'a00012'").empty  # on the ground at 3 km: no passage
    before, after = row_at(built, 13 * 3600 + 200), row_at(built, 13 * 3600 + 400)
    assert before["label"] == NEGATIVE and after["label"] == DONT_CARE  # takeoff at 300 s


def test_low_propellers_make_no_passage(built):
    assert built["passages"].query("icao24 in ['a00015', 'a00016']").empty
    high = built["passages"].query("icao24 == 'a00017'")
    row = row_at(built, 15 * 3600 + 300)
    assert row["passage_id"] == high["passage_id"].iloc[0]
    assert row["prop_dist_m"] == pytest.approx(math.hypot(2_000, 100), abs=1)  # still the nearest propeller
    assert row["prop_elev_deg"] == pytest.approx(math.degrees(math.atan2(500, 4_000)), abs=0.01)  # of the passage
    assert row_at(built, 14 * 3600 + 300)["prop_elev_deg"] == pytest.approx(
        math.degrees(math.atan2(200, 4_500)), abs=0.01
    )
    assert high["elev_closest_deg"].iloc[0] == pytest.approx(math.degrees(math.atan2(500, 4_000)), abs=0.01)


def test_descent_below_five_degrees_ends_the_passage(built):
    height = 3_000 * math.tan(math.radians(5))
    te, r = (600 - height) / 2, math.hypot(3_000, height)  # emission time and range at exactly 5°
    last = math.floor(te + r / C)
    assert label_at(built, 16 * 3600 + last) == POSITIVE
    assert label_at(built, 16 * 3600 + last + 1) == DONT_CARE
    p = built["passages"].query("icao24 == 'a00018'")
    assert len(p) == 1 and int(p["end_t"].iloc[0]) == T0 + 16 * 3600 + last


def test_label_table_has_one_row_per_second(built):
    lab = built["labels"]
    assert len(lab) == 86_400
    assert (np.diff(lab["t"].to_numpy()) == 1).all()


def test_positive_exactly_r_over_c_after_entering_the_sphere(built):
    # emission time at which the overflying aircraft enters the sphere (r = 5 km), then heard 5 km / c later
    te_enter = LINE_START + (10_000 - math.sqrt(5_000**2 - LINE_H**2)) / LINE_V
    te_exit = LINE_START + (10_000 + math.sqrt(5_000**2 - LINE_H**2)) / LINE_V
    first, last = math.floor(te_enter + 5_000 / C) + 1, math.floor(te_exit + 5_000 / C)
    assert label_at(built, first - 1) != POSITIVE
    assert label_at(built, first) == POSITIVE
    assert label_at(built, last) == POSITIVE
    assert label_at(built, last + 1) != POSITIVE
    p = built["passages"].query("icao24 == 'a00008'")
    assert len(p) == 1
    assert int(p["start_t"].iloc[0]) == T0 + first and int(p["end_t"].iloc[0]) == T0 + last
    assert p["engine"].iloc[0] == "piston"
    assert p["min_dist_m"].iloc[0] == pytest.approx(LINE_H, abs=5)


def test_leaving_and_reentering_makes_two_passages(built):
    assert len(built["passages"].query("icao24 == 'a00009'")) == 2


def test_passage_ids_point_to_the_passage_table(built):
    lab, pas = built["labels"], built["passages"]
    pos = lab[lab["label"] == POSITIVE]
    assert (pos["passage_id"] >= 0).all()
    assert set(pos["passage_id"]) == set(pas["passage_id"])


def test_seconds_without_any_aircraft_position_are_a_hole_in_the_flight_data_by_day_only():
    t0 = 1_000_000
    night, day = np.arange(0, 4 * 3600, 3600.0), np.arange(5 * 3600, 21 * 3600 + 1, 60.0)
    kept = day[(day <= 13 * 3600) | (day >= 14.5 * 3600)]  # down from 13:00 to 14:30
    kept = kept[(kept <= 9 * 3600) | (kept >= 9 * 3600 + 540)]  # 9 min are not enough
    hole = flight_data_holes([t0 + night, t0 + kept[::2], t0 + kept[1::2]], t0, 600.0, (5, 21))
    assert np.flatnonzero(hole)[[0, -1]].tolist() == [13 * 3600, int(14.5 * 3600)]
    assert hole.sum() == 5401
    assert (
        flight_data_holes([], t0, 600.0, (5, 21)).sum() == 16 * 3600
    )  # no flight data at all: the whole day is unknown


def test_seconds_in_a_hole_of_the_flight_data_are_dont_care_and_passages_do_not_change():
    def track(icao, cls, seconds, east):
        n = len(seconds)
        return Track(icao, "X", "L1P", cls, None, "adsb", np.asarray(seconds, float) + T0, np.full(n, 46.3),
                     np.full(n, 6.13 + east / 76_800), np.full(n, 900.0), np.zeros(n, bool))  # fmt: skip

    far = track("a", "jet", np.r_[5 * 3600 : 10 * 3600 : 30, 12 * 3600 : 21 * 3600 : 30], 11_000)  # none from 10 to 12
    near = track("b", "propeller", np.r_[10 * 3600 : 10 * 3600 + 120 : 5], 2_000)  # the last thing seen
    with_rule = label_station_day([far, near], "ACRAS1-8", STATION, DAY)
    without = label_station_day([far, near], "ACRAS1-8", STATION, DAY, cfg=LabelConfig(flight_hole_min_s=None))
    a, b = with_rule.labels["label"].to_numpy(), without.labels["label"].to_numpy()
    assert a[11 * 3600] == DONT_CARE and b[11 * 3600] == NEGATIVE
    assert a[9 * 3600] == a[13 * 3600] == a[3 * 3600] == NEGATIVE
    assert (b == POSITIVE).any() and (a[b == POSITIVE] == POSITIVE).all()
    assert with_rule.passages.equals(without.passages)
    assert with_rule.stats["n_dc_unknown_only"] == 0 < with_rule.stats["n_flight_hole"]


def test_emission_time_fixed_point():
    ts = np.array([0.0, 100.0])
    e, n, u = np.array([-2000.0, 3000.0]), np.array([1000.0, 1000.0]), np.array([500.0, 500.0])
    t = np.arange(10.0, 100.0)
    r, te = emission_ranges(ts, e, n, u, t, np.full(len(t), C))
    x = np.interp(te, ts, e)
    assert np.allclose(te, t - np.sqrt(x**2 + 1000.0**2 + 500.0**2) / C, atol=1e-6)
    assert np.allclose(r, np.sqrt(x**2 + 1000.0**2 + 500.0**2))


def test_missing_second_or_null_block_marks_frame_invalid(built):
    store = built["store"]
    valid = store.valid("ACRAS1-8", DAY)
    assert not valid[100] and not valid[200]
    assert valid[:3600].sum() == 3600 - 2
    assert not valid[3600:].any()  # hours without SONIC data


@pytest.mark.parametrize(("day", "valid"), [(date(2025, 7, 10), True), (date(2025, 8, 8), False)])
def test_before_the_first_full_day_the_vlf_is_not_needed(tmp_path, day, valid):
    reply = sonic_hour(0)
    shift = (int(day_start(day).timestamp()) - T0) * 1000
    reply = {k: [e | {"startTime": e["startTime"] + shift} for e in v] for k, v in reply.items() if k.startswith("lf")}
    cache = RawCache(tmp_path / "raw")
    cache.write(cache.sonic("ACRAS1-8", day, 0), json.dumps(reply).encode())
    build_frames(cache, "ACRAS1-8", day, tmp_path / "frames")
    store = FrameStore(tmp_path / "frames")
    assert store.valid("ACRAS1-8", day)[:3600].all() == valid
    assert not store.frames("ACRAS1-8", day)[:, BLOCK_SLICES["vlf_spectrogram"]].any()


def test_no_window_contains_an_invalid_frame(built):
    store = built["store"]
    assert get_window("ACRAS1-8", T0 + 110, 30, store) is None  # contains second 100
    assert get_window("ACRAS1-8", T0 + 215, 30, store) is None  # contains second 200
    w = get_window("ACRAS1-8", T0 + 160, 30, store)
    assert w is not None
    assert w["lf_spectrogram"].shape == (30, 801) and w["vlf_elevation"].shape == (30, 45)
    assert w["lf_spectrogram"][-1, 0] == (160 + 0) % 50 - 100  # last row is second 160, first bin
    ok = window_ok("ACRAS1-8", DAY, 30, store)
    assert not ok[100:130].any() and not ok[200:230].any() and ok[130] and ok[230]
    assert ok.sum() == (3600 - 29) - 2 * 30


def synthetic_day_table(n_days: int = 480, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-08-08", periods=n_days, freq="D")
    from acras_v2.days import season

    return pd.DataFrame(
        {
            "day": [d.date().isoformat() for d in days],
            "flight_hours": 24,
            "sonic_up_all": rng.random(n_days) > 0.1,
            "meteo_records": 2000,
            "n_passages": rng.integers(0, 30, n_days),
            "n_passages_piston": rng.integers(0, 5, n_days),
            "precip_mm": rng.exponential(1.0, n_days),
            "gust_max_kmh": rng.uniform(10, 80, n_days),
            "thunder_steps": rng.integers(0, 2, n_days),
            "season": [season(d.date()) for d in days],
            "weekday": days.day_of_week < 5,
        }
    )


def test_no_day_in_two_split_roles_and_folds_never_share_a_day():
    split = select_days(synthetic_day_table())
    test, train = set(split["test"]), set(split["train"])
    assert len(test) == 12 and len(train) == 48
    assert not test & train
    assert set(split["folds"]) == train  # each training day in exactly one fold
    assert sorted(set(split["folds"].values())) == [0, 1, 2, 3, 4]
    assert set(split["summer_to_winter"]["train"]) <= train and set(split["summer_to_winter"]["eval"]) <= train
    assert not set(split["summer_to_winter"]["train"]) & set(split["summer_to_winter"]["eval"])


def test_days_added_to_the_folds_change_nothing_else():
    split = select_days(synthetic_day_table())
    new = [d for d in synthetic_day_table()["day"] if d not in split["folds"] and d not in split["test"]][:17]
    more = add_fold_days(split, new, [8, 8, 10, 10, 8], "added")
    assert more == add_fold_days(split, new[::-1], [8, 8, 10, 10, 8], "added")  # same seed, whatever the order given
    assert more["test"] == split["test"] and set(more["folds"]) == set(more["train"]) == set(split["folds"]) | set(new)
    assert all(more["folds"][d] == k for d, k in split["folds"].items())
    sizes = np.add([8, 8, 10, 10, 8], np.bincount([more["folds"][d] for d in new], minlength=5))
    assert sizes.max() - sizes.min() <= 1
    with pytest.raises(ValueError, match="already"):
        add_fold_days(split, [split["test"][0]], [0] * 5, "added")


def test_day_selection_is_reproducible():
    assert select_days(synthetic_day_table()) == select_days(synthetic_day_table())
