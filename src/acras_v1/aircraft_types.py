"""ICAO Doc 8643 aircraft type classification (propeller / jet / helicopter ...)."""

from __future__ import annotations

import csv
import json
from enum import StrEnum
from functools import cache
from importlib import resources
from pathlib import Path

_RESOURCE = "icao_types.csv"
_PROP_ENGINE_TYPES = "PTE"
_PROP_KINDS = "LAS"
_OVERRIDES = {"GND": "GROUND", "ULAC": "PROP"}
_HELICOPTER_CATEGORY = "A7"


class AircraftClass(StrEnum):
    PROP = "PROP"
    JET = "JET"
    HELI = "HELI"
    OTHER = "OTHER"
    GROUND = "GROUND"
    UNKNOWN = "UNKNOWN"


def build_type_table(json_path: Path, csv_path: Path) -> None:
    """Convert the ICAO JSON export to a Designator,Description CSV (first row wins)."""
    rows = json.loads(Path(json_path).read_text(encoding="utf-8"))
    seen: dict[str, str] = {}
    for row in rows:
        seen.setdefault(row["Designator"], row["Description"])
    with Path(csv_path).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["Designator", "Description"])
        writer.writerows(seen.items())


@cache
def load_type_table() -> dict[str, str]:
    """Packaged designator -> description table (loaded once)."""
    text = resources.files("acras_v1.resources").joinpath(_RESOURCE).read_text(encoding="utf-8")
    return {r["Designator"]: r["Description"] for r in csv.DictReader(text.splitlines())}


def classify(type_code: str | None, category: str | None) -> AircraftClass:
    if not type_code:
        return AircraftClass.HELI if category == _HELICOPTER_CATEGORY else AircraftClass.UNKNOWN
    if type_code in _OVERRIDES:
        return AircraftClass(_OVERRIDES[type_code])
    desc = load_type_table().get(type_code)
    if not desc:
        return AircraftClass.UNKNOWN
    if desc[0] == "H":
        return AircraftClass.HELI
    if len(desc) >= 3:
        if desc[0] in _PROP_KINDS and desc[2] in _PROP_ENGINE_TYPES:
            return AircraftClass.PROP
        if desc[2] == "J":
            return AircraftClass.JET
    return AircraftClass.OTHER
