"""Aircraft classes from ICAO type designators (ICAO Doc 8643), gaps filled from the OpenSky aircraft database.

Both tables are downloaded by script into data/v2/tables/ with their release information and never committed
(licences: ICAO personal non-commercial use without redistribution; OpenSky non-profit research, cite
Schäfer et al., IPSN 2014). See report/4_data_and_preprocessing.md.

Class rule: description class L, S or A with engine letter P, T or E = propeller aircraft;
class H = helicopter; engine J = jet; anything else or missing = unknown.
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import httpx

from acras_v2.config import TABLES

log = logging.getLogger(__name__)

PROPELLER, JET, HELICOPTER, UNKNOWN = "propeller", "jet", "helicopter", "unknown"

# How an aircraft's type was found (TypeTable.lookup)
SOURCE_ADSB = "adsb"  # ADS-B type code, known to Doc 8643
SOURCE_OPENSKY_TYPE = "opensky_type"  # OpenSky type code of the address, known to Doc 8643
SOURCE_OPENSKY_CLASS = "opensky_class"  # OpenSky description code of the address (type code unknown to Doc 8643)
SOURCE_NONE = "none"  # no usable information: class unknown


class TypeInfo(NamedTuple):
    designator: str | None
    description: str | None
    cls: str
    source: str


ICAO_TYPES_URL = "https://doc8643.icao.int/External/AircraftTypes"
ICAO_STATS_URL = "https://doc8643.icao.int/External/Stats"
OPENSKY_DB_URL = "https://s3.opensky-network.org/data-samples/metadata/aircraft-database-complete-2025-08.csv"
USER_AGENT = "ml-acras-detector/0.1"


def classify_description(description: str | None) -> str:
    """Class of an ICAO Doc 8643 description code such as 'L1P' (landplane, 1 engine, piston)."""
    if not description or len(description) != 3:
        return UNKNOWN
    body, engine = description[0], description[2]
    if body in "LSA" and engine in "PTE":
        return PROPELLER
    if body == "H":
        return HELICOPTER
    if engine == "J":
        return JET
    return UNKNOWN


def download_tables(tables: Path = TABLES, force: bool = False) -> None:
    tables.mkdir(parents=True, exist_ok=True)
    icao, osky = tables / "icao_doc8643_types.json", tables / "opensky_aircraft_database.csv"
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=300, follow_redirects=True) as http:
        if force or not icao.exists():
            r = http.post(ICAO_TYPES_URL)
            r.raise_for_status()
            icao.write_bytes(r.content)
            stats = http.post(ICAO_STATS_URL)
            info = {"url": ICAO_TYPES_URL, "downloaded": datetime.now(UTC).isoformat(timespec="seconds")}
            if stats.status_code == 200:
                info["stats"] = stats.json()
            (tables / "icao_doc8643_types.release.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
            log.info("ICAO Doc 8643: %d rows", len(r.json()))
        if force or not osky.exists():
            tmp = osky.with_name(osky.name + ".tmp")
            with http.stream("GET", OPENSKY_DB_URL) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_bytes(1 << 20):
                        f.write(chunk)
            tmp.replace(osky)
            info = {"url": OPENSKY_DB_URL, "downloaded": datetime.now(UTC).isoformat(timespec="seconds")}
            (tables / "opensky_aircraft_database.release.json").write_text(json.dumps(info, indent=1), "utf-8")
            log.info("OpenSky aircraft database: %.0f MB", osky.stat().st_size / 1e6)


class TypeTable:
    """Resolves (icao24, type designator) to an aircraft class."""

    def __init__(self, designator_to_description: dict[str, str], address_to_type: dict[str, tuple[str, str]]):
        self.designator_to_description = designator_to_description
        self.address_to_type = address_to_type  # icao24 -> (typecode, icaoAircraftClass)

    @classmethod
    def load(cls, tables: Path = TABLES, with_opensky: bool = True) -> TypeTable:
        rows = json.loads((tables / "icao_doc8643_types.json").read_text(encoding="utf-8"))
        d2d = {}
        for r in rows:
            des, desc = (r.get("Designator") or "").strip().upper(), (r.get("Description") or "").strip().upper()
            if des and desc:
                d2d.setdefault(des, desc)
        a2t: dict[str, tuple[str, str]] = {}
        osky = tables / "opensky_aircraft_database.csv"
        if with_opensky and osky.exists():
            with osky.open(encoding="utf-8", errors="replace", newline="") as f:
                reader = csv.DictReader(f, quotechar="'")
                for r in reader:
                    addr = (r.get("icao24") or "").strip().lower()
                    tc = (r.get("typecode") or "").strip().upper()
                    ac = (r.get("icaoAircraftClass") or "").strip().upper()
                    if addr and (tc or ac):
                        a2t[addr] = (tc, ac)
        log.info("type table: %d designators, %d addresses", len(d2d), len(a2t))
        return cls(d2d, a2t)

    def lookup(self, icao24: str, type_code: str | None) -> TypeInfo:
        """Type designator, description code, class and the way they were found, for one aircraft.

        Order: the ADS-B type code if Doc 8643 knows it; else the OpenSky type code of the address if Doc 8643
        knows it; else the OpenSky description code of the address; else unknown. OpenSky is also tried when ADS-B
        sends a code that Doc 8643 does not know (a typo or a non-ICAO code), not only when ADS-B sends none.
        """
        tc = (type_code or "").strip().upper()
        d2d = self.designator_to_description
        if tc in d2d:
            return TypeInfo(tc, d2d[tc], classify_description(d2d[tc]), SOURCE_ADSB)
        osky_tc, osky_desc = self.address_to_type.get((icao24 or "").lower(), ("", ""))
        if osky_tc in d2d:
            return TypeInfo(osky_tc, d2d[osky_tc], classify_description(d2d[osky_tc]), SOURCE_OPENSKY_TYPE)
        if osky_desc:
            return TypeInfo(osky_tc or tc or None, osky_desc, classify_description(osky_desc), SOURCE_OPENSKY_CLASS)
        return TypeInfo(tc or None, None, UNKNOWN, SOURCE_NONE)

    def resolve(self, icao24: str, type_code: str | None) -> tuple[str | None, str | None, str]:
        """Return (type designator, description code, class) for one aircraft."""
        info = self.lookup(icao24, type_code)
        return info.designator, info.description, info.cls


ENGINES = {"P": "piston", "T": "turboprop", "E": "electric"}


def engine_of(description: str | None) -> str | None:
    """Engine family of a propeller aircraft from its description code ('L1T' -> 'turboprop')."""
    return ENGINES.get(description[2]) if description and len(description) == 3 else None
