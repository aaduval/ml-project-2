import numpy as np
from helpers import historic_payload, last_record, ts

from acras_v1.sound import (
    concat,
    empty,
    load_sound_file,
    parse_sonic_payload,
    save_sound,
    slice_time,
)


def test_parse_historic_joins_streams():
    p = historic_payload(1_784_340_000, n=3)
    p["lfAzimuth"].append({"startTime": 1_784_340_003_000, "values": [0] * 180})
    b = parse_sonic_payload(p, "ACRAS1-8")
    assert b.t.tolist() == [1_784_340_000, 1_784_340_001, 1_784_340_002]
    assert b.lf.shape == (3, 801) and b.lf.dtype == np.int16 and b.lf_el.shape == (3, 45)


def test_parse_missing_stream_zero_filled():
    p = historic_payload(1_784_340_000, n=2)
    p["vlfAzimuth"] = []
    assert parse_sonic_payload(p, "ACRAS2-8").vlf_az.sum() == 0


def test_parse_last_record():
    b = parse_sonic_payload(last_record(1_784_340_000), "ACRAS1-8")
    assert b.t.tolist() == [1_784_340_000] and b.vlf.shape == (1, 200)


def test_parse_last_record_floors_fractional_datetime():
    rec = last_record(1_784_340_000)
    rec["dateTime"] = "2026-11-25T18:38:25.999Z"
    b = parse_sonic_payload(rec, "ACRAS1-8")
    assert b.t.tolist() == [ts("2026-11-25T18:38:25")]
    assert last_record(5)["dateTime"].endswith(".022Z")
    assert isinstance(last_record(5)["lfSpectrogram"][0], int)
    assert len(last_record(5)["lfSpectrogram"]) == 801


def test_parse_last_record_list_and_empty():
    b = parse_sonic_payload([last_record(100), last_record(101)], "ACRAS1-8")
    assert b.t.tolist() == [100, 101]
    assert parse_sonic_payload({}, "ACRAS1-8").t.size == 0


def test_save_load_roundtrip(tmp_path):
    b = parse_sonic_payload(historic_payload(1_784_340_000, n=5), "ACRAS1-8")
    save_sound(b, tmp_path / "x.npz")
    c = load_sound_file(tmp_path / "x.npz")
    assert c.station == b.station and np.array_equal(c.lf, b.lf) and np.array_equal(c.t, b.t)


def test_concat_dedupes_and_sorts():
    a = parse_sonic_payload(historic_payload(100, n=3), "ACRAS1-8")
    b = parse_sonic_payload(historic_payload(101, n=3), "ACRAS1-8")
    assert concat([b, a]).t.tolist() == [100, 101, 102, 103]
    assert concat([]).t.size == 0
    assert concat([empty("S")]).station == "S"


def test_slice_end_exclusive():
    a = parse_sonic_payload(historic_payload(100, n=10), "ACRAS1-8")
    assert slice_time(a, 102, 105).t.tolist() == [102, 103, 104]


def test_last_record_with_empty_stream_is_zero_filled():
    rec = last_record(1_784_340_000)
    rec["vlfAzimuth"] = []
    rec["lfElevation"] = None
    b = parse_sonic_payload(rec, "ACRAS1-8")
    assert b.t.tolist() == [1_784_340_000] and b.vlf_az.sum() == 0 and b.lf_el.sum() == 0
