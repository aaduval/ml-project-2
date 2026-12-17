import argparse
from datetime import date

import pandas as pd
import pytest
from helpers import FakeMeteoClient, meteo_row, ts

from acras_v1.api import AuthError
from acras_v1.config import CFG
from acras_v1.meteo import download_meteo, load_meteo, reduce_meteo, temperature_at


def test_nearest_point_per_station():
    rows = [meteo_row(lat=46.31, lon=6.13, temp=5.0), meteo_row(lat=46.40, lon=6.30, temp=-3.0)]
    m = reduce_meteo(rows, CFG)
    assert m.query("station == 'ACRAS1-8'")["temperature_c"].iloc[0] == 5.0


def test_failed_and_profile_records_dropped():
    rows = [meteo_row(success=False, content=None), meteo_row(kind="PROFILE"), meteo_row(temp=4.0)]
    assert reduce_meteo(rows, CFG)["temperature_c"].notna().all() and len(reduce_meteo(rows, CFG)) == 2


def test_temperature_forward_fill_and_default():
    m = reduce_meteo([meteo_row(ts="2026-01-12T10:00:00Z", temp=2.0)], CFG)
    assert temperature_at(m, "ACRAS1-8", ts("2026-01-12T11:30:00Z"), CFG) == 2.0
    assert temperature_at(m, "ACRAS1-8", ts("2026-01-12T09:00:00Z"), CFG) == CFG.default_temp_c


def test_reduce_empty_and_columns():
    m = reduce_meteo([], CFG)
    assert m.empty and "temperature_c" in m.columns
    assert temperature_at(m, "ACRAS1-8", 0, CFG) == CFG.default_temp_c


def test_download_skips_existing_and_load(tmp_cfg):
    c = FakeMeteoClient()
    assert download_meteo(c, date(2026, 1, 12), date(2026, 1, 14), tmp_cfg) == (2, 0)
    assert (tmp_cfg.data_dir() / "raw" / "meteo" / "2026-01-12.parquet").exists()
    c2 = FakeMeteoClient()
    assert download_meteo(c2, date(2026, 1, 12), date(2026, 1, 14), tmp_cfg) == (0, 0)
    assert c2.calls == 0
    m = load_meteo(tmp_cfg, ts("2026-01-12"), ts("2026-01-13"))
    assert isinstance(m, pd.DataFrame) and set(m["station"]) == {"ACRAS1-8", "ACRAS2-8"}


def test_cli_download_meteo_end_exclusive(tmp_cfg):
    from acras_v1 import cli

    args = argparse.Namespace(start="2026-01-12", end="2026-01-14")
    c = FakeMeteoClient()
    assert cli._cmd_download_meteo(args, tmp_cfg, client=c) == 0
    d = tmp_cfg.data_dir() / "raw" / "meteo"
    assert sorted(p.name for p in d.glob("*.parquet")) == ["2026-01-12.parquet", "2026-01-13.parquet"]


class _FlakyMeteo(FakeMeteoClient):
    def __init__(self, fail_on_call: int, exc: Exception) -> None:
        super().__init__()
        self.fail_on_call, self.exc = fail_on_call, exc

    def get_json(self, path, params):
        if self.calls == self.fail_on_call:
            self.calls += 1
            raise self.exc
        return super().get_json(path, params)


def test_failed_day_is_isolated_and_retried_later(tmp_cfg, caplog):
    got = download_meteo(
        _FlakyMeteo(0, RuntimeError("boom")), date(2026, 1, 12), date(2026, 1, 14), tmp_cfg
    )
    assert got == (1, 1) and "boom" in caplog.text
    assert not (tmp_cfg.data_dir() / "raw" / "meteo" / "2026-01-12.parquet").exists()
    assert download_meteo(FakeMeteoClient(), date(2026, 1, 12), date(2026, 1, 14), tmp_cfg) == (1, 0)


def test_auth_error_propagates_from_meteo(tmp_cfg):
    with pytest.raises(AuthError):
        download_meteo(
            _FlakyMeteo(0, AuthError("no")), date(2026, 1, 12), date(2026, 1, 14), tmp_cfg
        )


def test_cli_download_meteo_exit_code_on_failure(tmp_cfg):
    from acras_v1 import cli

    args = argparse.Namespace(start="2026-01-12", end="2026-01-14")
    assert cli._cmd_download_meteo(args, tmp_cfg, client=_FlakyMeteo(1, RuntimeError("x"))) == 1
