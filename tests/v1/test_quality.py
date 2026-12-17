from dataclasses import replace
from datetime import date

from helpers import (
    block_with_seconds,
    night_block,
    noon_block,
    quality_row,
    ts,
    write_quality,
)

from acras_v1.cli import main
from acras_v1.config import CFG, all_study_days
from acras_v1.quality import (
    check_eval_days,
    excluded_day,
    excluded_hour,
    fault_flag,
    hour_completeness,
    quality_report,
    select_days,
)


def test_outage_and_missing_days():
    assert excluded_day("ACRAS2-8", date(2025, 11, 1), CFG) and not excluded_day(
        "ACRAS1-8", date(2025, 11, 1), CFG
    )
    assert excluded_day("ACRAS1-8", date(2025, 12, 1), CFG)


def test_dst_hour_excluded():
    assert excluded_hour(ts("2026-10-25T01:30:00Z"), CFG) and not excluded_hour(
        ts("2026-10-25T02:30:00Z"), CFG
    )


def test_fault_flag():
    assert fault_flag(night_block(level_db=-50), CFG) is True
    assert fault_flag(night_block(level_db=-110), CFG) is False
    assert fault_flag(noon_block(level_db=-50), CFG) is None


def test_fault_flag_detects_comb_lines_on_quiet_background():
    block = night_block(level_db=-110)
    for hz in range(400, 801, 50):
        block.lf[:, hz] = -50  # +60 dB mains-harmonic lines
    assert fault_flag(block, CFG) is True


def test_fault_flag_ignores_lines_outside_band():
    block = night_block(level_db=-110)
    block.lf[:, 100] = -20
    assert fault_flag(block, CFG) is False


def test_fault_band_is_configurable():
    assert CFG.fault_band_hz == (400, 800)
    block = night_block(level_db=-110)
    block.lf[:, 100] = -20
    assert fault_flag(block, replace(CFG, fault_band_hz=(50, 150))) is True


def test_hour_completeness():
    q = hour_completeness(block_with_seconds(3590))
    assert q["n_records"].iloc[0] == 3590 and not q["complete"].iloc[0]


def test_select_days_counts(tmp_cfg):
    d = select_days(tmp_cfg)
    n = len(all_study_days(tmp_cfg))  # study weeks avoid outages (test_config)
    assert len(d["ACRAS1-8"]) == n and len(d["ACRAS2-8"]) == n


def test_select_days_drops_faulty(tmp_cfg):
    write_quality(
        tmp_cfg,
        [
            quality_row("ACRAS2-8", date(2026, 7, 14), fault=True),
            quality_row("ACRAS2-8", date(2026, 7, 15), fault=None),
        ],
    )
    d = select_days(tmp_cfg)["ACRAS2-8"]
    assert date(2026, 7, 14) not in d and date(2026, 7, 15) in d


def test_quality_report_covers_study_val_eval(tmp_cfg):
    q = quality_report(tmp_cfg)
    assert list(q.columns) == ["station", "day", "kind", "n_records", "complete_hours", "fault"]
    n_st = len(tmp_cfg.stations)
    n_study = len(all_study_days(tmp_cfg)) - len(tmp_cfg.val_days)  # val days lie in study weeks
    assert q.groupby("kind").size().to_dict() == {
        "eval": n_st * len(tmp_cfg.eval_days),
        "study": n_st * n_study,
        "val": n_st * len(tmp_cfg.val_days),
    }
    assert q["fault"].isna().all()
    assert (tmp_cfg.data_dir() / "interim" / "quality.parquet").exists()


def test_check_eval_days(tmp_cfg):
    cfg = replace(tmp_cfg, missing_hours_utc=("2026-01-24T01:00:00Z",))
    write_quality(
        cfg,
        [
            quality_row("ACRAS2-8", date(2026, 7, 29), kind="eval", fault=True),
            quality_row("ACRAS1-8", date(2026, 7, 29), kind="eval", n_records=85_000),
            # short dropouts cost whole hours but keep >= min_day_coverage of the seconds
            quality_row("ACRAS1-8", date(2026, 1, 14), kind="val", n_records=86_000, complete_hours=21),
            # a known missing hour is not counted against the day
            quality_row("ACRAS2-8", date(2026, 1, 24), kind="val", n_records=82_800),
            quality_row("ACRAS2-8", date(2026, 7, 14), kind="study", complete_hours=0, fault=True),
        ],
    )
    bad = check_eval_days(cfg)
    assert sorted(zip(bad["station"], bad["kind"], strict=True)) == [
        ("ACRAS1-8", "eval"),
        ("ACRAS2-8", "eval"),
    ]


def test_cli_quality_exit_code(monkeypatch, tmp_path):
    monkeypatch.setenv("ACRAS_DATA_DIR", str(tmp_path))
    assert main(["quality"]) == 1
