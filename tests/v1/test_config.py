from dataclasses import replace
from datetime import date

import pytest
from helpers import ts

from acras_v1.config import CFG, all_study_days, api_key, data_dir, in_outage, season_of


def test_stations_match_spec():
    s = CFG.stations["ACRAS1-8"]
    assert (s.lat, s.lon, s.alt_m) == (46.3084315, 6.13360817, 460.8)


def test_data_dir_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("ACRAS_DATA_DIR", str(tmp_path))
    assert data_dir() == tmp_path


def test_data_dir_default_is_repo_data(monkeypatch):
    monkeypatch.delenv("ACRAS_DATA_DIR", raising=False)
    assert data_dir().name == "data"
    assert (data_dir().parent / "pyproject.toml").exists()


def test_cfg_data_dir_prefers_data_root(tmp_cfg, tmp_path):
    assert tmp_cfg.data_dir() == tmp_path


def test_cfg_data_dir_falls_back_to_module(monkeypatch, tmp_path):
    monkeypatch.setenv("ACRAS_DATA_DIR", str(tmp_path))
    assert CFG.data_dir() == tmp_path


def test_api_key_from_dotenv(monkeypatch, tmp_path):
    monkeypatch.delenv("ACRAS_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("ACRAS_API_KEY=abc123\n")
    assert api_key() == "abc123"


def test_api_key_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("ACRAS_API_KEY", "fromenv")
    monkeypatch.chdir(tmp_path)
    assert api_key() == "fromenv"


def test_api_key_found_from_subdirectory_via_repo_root(monkeypatch, tmp_path):
    from acras_v1 import config

    monkeypatch.delenv("ACRAS_API_KEY", raising=False)
    root = tmp_path / "repo"
    sub = root / "src" / "deep"
    sub.mkdir(parents=True)
    (root / ".env").write_text("ACRAS_API_KEY='fromroot'\n")
    monkeypatch.setattr(config, "_repo_root", lambda: root)
    monkeypatch.chdir(sub)
    assert api_key() == "fromroot"


def test_missing_api_key_raises(monkeypatch, tmp_path):
    from acras_v1 import config

    monkeypatch.delenv("ACRAS_API_KEY", raising=False)
    monkeypatch.setattr(config, "_repo_root", lambda: tmp_path / "nowhere")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="ACRAS_API_KEY"):
        api_key()


def test_season_of():
    assert season_of(ts("2026-07-15")) == "summer"
    assert season_of(ts("2026-01-15")) == "winter"
    assert season_of(ts("2025-09-01")) == "winter"


def test_study_and_eval_days_avoid_outages():
    days = all_study_days(CFG) + [date.fromisoformat(d) for d in CFG.eval_days]
    for st in CFG.stations:
        assert not any(in_outage(st, d, CFG) for d in days)


def test_eval_days_not_in_study_weeks():
    assert not set(CFG.eval_days) & {d.isoformat() for d in all_study_days(CFG)}


def test_all_study_days_seven_per_week():
    n = len(CFG.study_weeks_summer) + len(CFG.study_weeks_winter)
    assert len(all_study_days(CFG)) == 7 * n


def test_in_outage_inclusive_ranges():
    assert in_outage("ACRAS2-8", date(2025, 10, 29), CFG)
    assert in_outage("ACRAS2-8", date(2025, 11, 6), CFG)
    assert not in_outage("ACRAS2-8", date(2025, 11, 7), CFG)
    assert in_outage("ACRAS1-8", date(2025, 12, 1), CFG)
    assert not in_outage("ACRAS1-8", date(2025, 10, 29), CFG)


def test_cli_help_runs(capsys):
    from acras_v1.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "acras" in capsys.readouterr().out


def test_cli_no_command_returns_nonzero(capsys):
    from acras_v1.cli import main

    assert main([]) != 0


def test_val_days_one_per_study_week():
    from datetime import timedelta

    def monday(d: str) -> str:
        day = date.fromisoformat(d)
        return (day - timedelta(days=day.weekday())).isoformat()

    assert sorted(monday(d) for d in CFG.val_days) == sorted(
        CFG.study_weeks_summer + CFG.study_weeks_winter
    )
    assert not set(CFG.val_days) & set(CFG.eval_days)
    assert not any(
        in_outage(st, date.fromisoformat(d), CFG) for st in CFG.stations for d in CFG.val_days
    )


def test_robustness_days_disjoint_from_other_days():
    study = {d.isoformat() for d in all_study_days(CFG)}
    assert not set(CFG.robustness_days) & set(CFG.eval_days)
    assert not set(CFG.robustness_days) & set(CFG.val_days)
    assert not set(CFG.robustness_days) & study
    assert not any(
        in_outage(st, date.fromisoformat(d), CFG)
        for st in CFG.stations
        for d in CFG.robustness_days
    )


def test_output_dirs_default_to_repo_and_follow_out_root(tmp_path):
    assert CFG.models_dir().name == "models"
    assert (CFG.models_dir().parent / "pyproject.toml").exists()
    cfg = replace(CFG, out_root=tmp_path)
    assert (cfg.models_dir(), cfg.results_dir(), cfg.report_dir()) == (
        tmp_path / "models", tmp_path / "results", tmp_path / "report",
    )


def test_every_core_lies_inside_its_outer_radius():
    assert CFG.core_km and all(CFG.outer_km[c] >= km for c, km in CFG.core_km.items())


def test_acquisition_radii_stay_at_the_downloaded_values():
    # R43: slots and the delay fit ran at these radii; other values would ask for new downloads
    # (slots) or move the fitted delay (calib_km).
    assert (CFG.slot_prop_km, CFG.slot_other_km, CFG.calib_km) == (5.0, 3.0, 3.0)
