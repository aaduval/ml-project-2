"""X2 strata of core PROP passes (synthetic pass tables)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
from helpers import ts
from stage0_data import row

from acras_v1.config import CFG
from acras_v1.research.strata import concurrent, strata_recall, type_group, vlf_missing

JULY = ts("2025-07-23T10:00:00Z")
JAN = ts("2026-01-14T10:00:00Z")


def _pt() -> pd.DataFrame:
    """Five core PROP passes and a JET 4 km away during the first."""
    specs = [  # (station, cpa, type, elev, band, detected, causal, audible)
        ("ACRAS1-8", JULY, "PC12", 50.0, "0-3", True, True, True),
        ("ACRAS1-8", JULY + 3600, "AT72", 20.0, "3-5", False, False, True),
        ("ACRAS2-8", JAN, "C172", 70.0, "0-3", True, False, False),
        ("ACRAS2-8", JAN + 3600, "DH8D", 35.0, "3-5", False, False, True),
        ("ACRAS2-8", JAN + 7200, "BE20", 16.0, "0-3", True, True, True),
    ]
    rows = []
    for i, (st, cpa, tc, elev, band, det, cau, aud) in enumerate(specs):
        r = row(f"p{i}", "PROP", cpa, station=st)
        rows.append({**r, "type_code": tc, "elev_at_min_deg": elev, "band": band,
                     "scorable": True, "detected": det, "causal": cau, "audible": aud})
    jet = row("j", "JET", JULY + 100, slant=4.0)  # within 5 km from JULY + 40, core ends + 30
    rows.append({**jet, "scorable": True, "detected": False, "causal": False, "audible": True})
    return pd.DataFrame(rows)


def test_type_groups():
    assert [type_group(c) for c in ("PC12", "DH8D", "AT75", "C172", "P28A", "DA42", "BE20",
                                    None)] == [
        "PC12", "DH8D/AT7x", "DH8D/AT7x", "piston single", "piston single", "other", "other",
        "other"]


def test_concurrent_jet_or_heli_within_5_km_and_60_s():
    c = concurrent(_pt())
    assert c.tolist() == [True, False, False, False, False, False]


def test_strata_recall_counts_and_miss_shares():
    out = strata_recall(_pt(), CFG).set_index(["stratum", "level"])
    assert out.loc[("all", "all"), "n_core"] == 5 and out.loc[("all", "all"), "n_core_hit"] == 3
    assert out.loc[("band", "3-5"), "recall_core"] == 0.0
    assert out.loc[("band", "3-5"), "miss_share"] == 1.0
    assert out.loc[("season", "summer"), "n_core"] == 2
    assert out.loc[("type_group", "DH8D/AT7x"), "n_core"] == 2
    assert out.loc[("type_group", "piston single"), "recall_audible_core"] != \
        out.loc[("type_group", "piston single"), "recall_audible_core"]  # NaN: no audible pass
    assert out.loc[("elev_bin", "60-90"), "n_core"] == 1
    assert out.loc[("elev_bin", "15-30"), "n_core"] == 2
    assert out.loc[("concurrent", "True"), "n_core"] == 1
    assert out.loc[("station", "ACRAS2-8"), "n_causal_hit"] == 1
    assert out.loc[("all", "all"), "recall_core_lo"] < 0.6 < out.loc[("all", "all"),
                                                                      "recall_core_hi"]
    assert ("vlf_missing", "True") not in out.index
    with_vlf = strata_recall(_pt(), CFG, vlf=np.array([True, True, False, False, False, False]))
    v = with_vlf.set_index(["stratum", "level"])
    assert v.loc[("vlf_missing", "True"), "n_core"] == 2


def test_vlf_missing_reads_each_station_day_once():
    calls = []

    def load(cfg, station, start, end):
        calls.append((station, start, end))
        t = np.arange(start, end)
        vlf = np.zeros((t.size, 4)) if station == "ACRAS1-8" else np.ones((t.size, 4))
        return SimpleNamespace(t=t, vlf=vlf)

    pt = _pt()
    flags = vlf_missing(pt, CFG, load=load)
    assert flags.tolist() == [True, True, False, False, False, False]
    assert sorted(c[0] for c in calls) == ["ACRAS1-8", "ACRAS2-8"]  # one read per station-day
