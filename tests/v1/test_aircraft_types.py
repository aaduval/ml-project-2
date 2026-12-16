import json

import pytest

from acras_v1.aircraft_types import (
    AircraftClass,
    build_type_table,
    classify,
    load_type_table,
)


@pytest.mark.parametrize("code,cat,expected", [
    ("PC12", None, "PROP"), ("P28A", None, "PROP"), ("DH8D", None, "PROP"), ("A320", None, "JET"),
    ("EC35", None, "HELI"), ("ULAC", None, "PROP"), ("GND", None, "GROUND"),
    (None, "A7", "HELI"), (None, "A1", "UNKNOWN"), ("ZZZZ", None, "UNKNOWN")])
def test_classify(code, cat, expected):
    assert classify(code, cat) == expected


def test_classify_returns_enum():
    assert classify("PC12", None) is AircraftClass.PROP


def test_classify_other_for_known_non_prop_non_jet():
    table = load_type_table()
    others = [c for c, d in table.items() if d[0] not in "LASH" or d[2] not in "PTEJ"]
    non_heli = [c for c in others if not table[c].startswith("H")]
    assert non_heli
    assert classify(non_heli[0], None) == AircraftClass.OTHER


def test_build_type_table(tmp_path):
    src = tmp_path / "t.json"
    src.write_text(json.dumps([{"Designator": "AAAA", "Description": "L1P"}, {"Designator": "AAAA", "Description": "L2J"}]))
    build_type_table(src, tmp_path / "t.csv")
    assert (tmp_path / "t.csv").read_text().splitlines() == ["Designator,Description", "AAAA,L1P"]


def test_load_type_table_packaged_and_cached():
    table = load_type_table()
    assert table["PC12"] == "L1T"
    assert load_type_table() is table
