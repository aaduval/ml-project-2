"""Single source of truth for every tunable value."""

import os
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Literal

_ENV_KEY = "ACRAS_API_KEY"
_ENV_DATA_DIR = "ACRAS_DATA_DIR"


@dataclass(frozen=True)
class Station:
    name: str
    lat: float
    lon: float
    alt_m: float


DateRange = tuple[str, str]


@dataclass(frozen=True)
class Config:
    api_base: str = "https://acras.iav.ch/api/"
    zone_id: str = "01a0435f-514a-7e54-b78e-51552112e6be"
    stations: dict[str, Station] = field(
        default_factory=lambda: {
            "ACRAS1-8": Station("ACRAS1-8", 46.3084315, 6.13360817, 460.8),
            "ACRAS2-8": Station("ACRAS2-8", 46.307697223, 6.182436939, 390.3532),
        }
    )
    keep_km: float = 15.0
    # Label core per class (R43, IAV: 5 km); other classes never make a core second.
    core_km: dict[str, float] = field(
        default_factory=lambda: {"PROP": 5.0, "JET": 5.0, "HELI": 3.0}
    )
    outer_km: dict[str, float] = field(
        default_factory=lambda: {
            "PROP": 7.0,
            "HELI": 5.0,
            "JET": 10.0,
            "OTHER": 10.0,
            "UNKNOWN": 10.0,
        }
    )
    truth_prop_outer_km: float = 10.0  # PROP arrival radius in evaluation truth (3-5, 5-10 km bands)
    ground_outer_km: float = 5.0
    # Data-acquisition radii, pinned at the values the sound downloads and calibration used (R43).
    slot_prop_km: float = 5.0  # PROP passes that get a prop slot
    slot_other_km: float = 3.0  # JET/HELI passes that may get an other slot
    # Passes and seconds that fit the sound delay. The audible flag covers PROP passes within
    # core_km["PROP"], on their seconds within calib_km if they come that close, else within the core.
    calib_km: float = 3.0
    elev_cutoff_deg: float = 15.0
    margin_s: int = 10
    pass_gap_s: int = 120
    delay_offset_s: dict[str, float] = field(
        default_factory=lambda: {"ACRAS1-8": -2.0, "ACRAS2-8": -1.0}
    )
    default_temp_c: float = 10.0
    window_s: int = 20
    hum_window_s: int = 600
    hum_step_s: int = 10
    hum_min_history_s: int = 60
    lf_band_hz: tuple[int, int] = (35, 650)
    lf_bin_hz: int = 5
    vlf_bin_hz: int = 1
    slot_pad_s: int = 90
    none_slots_per_day: int = 12
    none_slot_s: int = 300
    other_slots_per_day: int = 8
    train_stride_s: int = 5
    neg_pos_ratio: int = 5
    other_pos_ratio: int = 2
    n_groups: int = 5  # CV folds; weeks go round-robin by date in each season (spec 6.7, R38)
    max_fa_per_hour: float = 1.0
    event_merge_s: int = 5
    event_min_s: int = 3
    match_tol_s: int = 10
    min_scorable_frac: float = 0.5  # share of a pass's seconds that must be scorable for recall
    day_hours_utc: tuple[int, int] = (6, 22)  # daytime = [06:00, 22:00) UTC (spec 6.8)
    n_thresholds: int = 200
    threshold_q: tuple[float, float] = (0.5, 0.9999)  # score quantiles spanned by the candidates
    threshold_refine_steps: int = 50  # local grid values between the last passing and first failing candidate; 0 = off
    threshold_refine_rounds: int = 2
    audible_az_tol_deg: float = 10.0
    audible_el_tol_deg: float = 15.0
    overhead_elev_deg: float = 60.0
    audible_level_db: float = 10.0
    audible_min_seconds: int = 10
    # Seconds centred on closest approach that the audible flag judges, the same for every pass
    # so that chance agreement does not grow with distance (R43).
    audible_window_s: int = 90
    sweep_window_s: int = 20
    sweep_min_deg_s: float = 0.3
    sweep_max_deg_s: float = 8.0
    sweep_resid_deg: float = 5.0
    sweep_min_peak: int = 10
    noise_density_max: float = 1e-3
    # Site option (spec 6.8): models see noise-map density at the direction peak (x.nd). Off for
    # the site-free headline model; cv.py and score_sound fill nd only when it is on.
    use_noise_density: bool = False
    # Spec 6.8: training windows get a time-reversed copy each (never early-stopping windows,
    # threshold days or test slots).
    augment_time_reverse: bool = True
    # Hard negatives and motion inputs (spec 2026-12-08-hard-negatives-motion-design): mined
    # false alarms join training as extra negatives (pool "jet" or "all", ratio = hard : random
    # negatives); cnn_motion feeds the CNN the motion channels. All off by default.
    hard_negatives: bool = False
    hard_neg_pool: str = "jet"
    hard_neg_ratio: float = 1.0
    cnn_motion: bool = False
    fault_db: float = -95.0
    fault_band_hz: tuple[int, int] = (400, 800)  # inclusive; LF column k is k Hz
    fault_hours_utc: tuple[int, int] = (0, 4)
    min_day_coverage: float = 0.99  # eval/val gate: share of a day's seconds present (R33)
    summer_months: tuple[int, ...] = (5, 6, 7, 8)
    study_weeks_summer: tuple[str, ...] = (
        "2025-06-16",
        "2025-06-23",
        "2025-07-07",
        "2025-07-21",
        "2025-07-28",
        "2025-08-04",
        "2025-08-11",
        "2025-08-18",
        "2025-08-25",
        "2026-07-13",
        "2026-07-20",
        "2026-08-03",
        "2026-08-10",
        "2026-05-25",  # R54: May, after the ACRAS2-8 outage of 8-17 May
    )
    study_weeks_winter: tuple[str, ...] = (
        "2025-10-13",
        "2025-11-10",
        "2025-11-24",
        "2025-12-08",
        "2025-12-22",
        "2025-12-29",
        "2026-01-05",
        "2026-01-12",
        "2026-01-19",
        "2026-01-26",
        "2026-02-02",
        "2026-02-09",
        "2026-03-16",
        "2026-04-13",  # R54: April
        "2026-09-14",  # R54: September
    )
    eval_days: tuple[str, ...] = (
        "2025-07-02",
        "2025-07-19",
        "2025-12-16",
        "2026-02-21",
    )
    val_days: tuple[str, ...] = (  # one per study week, in week order
        "2025-06-18",
        "2025-06-25",
        "2025-07-12",
        "2025-07-23",
        "2025-07-30",
        "2025-08-09",
        "2025-08-13",
        "2025-08-23",
        "2025-08-27",
        "2026-07-18",
        "2026-07-22",
        "2026-08-05",
        "2026-08-12",
        "2025-10-15",
        "2025-11-12",
        "2025-11-26",
        "2025-12-10",
        "2025-12-27",
        "2026-01-03",
        "2026-01-07",
        "2026-01-14",
        "2026-01-24",
        "2026-01-28",
        "2026-02-07",
        "2026-02-11",
        "2026-03-21",
        "2026-05-30",  # R54 weeks: May (Saturday: the Wednesday failed at both stations), April, September
        "2026-04-15",
        "2026-09-16",
    )
    robustness_days: tuple[str, ...] = ("2026-07-29", "2026-08-01")  # Tannay fault (Task 19)
    outage_days: dict[str, tuple[DateRange, ...]] = field(
        default_factory=lambda: {
            "ACRAS2-8": (
                ("2025-10-29", "2025-11-06"),
                ("2025-11-22", "2025-11-23"),
                ("2026-03-01", "2026-03-10"),
                ("2026-05-08", "2026-05-17"),
                ("2026-07-08", "2026-07-12"),
                ("2026-10-02", "2026-10-02"),
                ("2026-11-06", "2026-11-08"),
            ),
            "ACRAS1-8": (
                ("2025-12-01", "2025-12-01"),
                ("2026-10-01", "2026-10-01"),
            ),
        }
    )
    missing_hours_utc: tuple[str, ...] = (
        "2025-10-26T01:00:00Z",
        "2026-10-25T01:00:00Z",
    )
    mb_per_station_hour: float = 3.2
    seed: int = 0
    cnn_channels: tuple[int, ...] = (16, 32, 64)
    cnn_lr: float = 1e-3
    cnn_batch: int = 128
    cnn_max_epochs: int = 20
    cnn_patience: int = 3
    data_root: Path | None = None
    out_root: Path | None = None  # parent of models/, results/, report/; None = the repo root

    def data_dir(self) -> Path:
        """Data directory: explicit root if set, else the module default."""
        return self.data_root if self.data_root is not None else data_dir()

    def _out(self, name: str) -> Path:
        return (self.out_root if self.out_root is not None else _repo_root()) / name

    def models_dir(self) -> Path:
        return self._out("models")

    def results_dir(self) -> Path:
        return self._out("results")

    def report_dir(self) -> Path:
        return self._out("report")


CFG = Config()

# Training flags that make two bundles or runs different: they name outputs (cv.run_suffix) and
# are checked by select_final. use_noise_density lives in a bundle's scoring config, the rest in
# its provenance.
FLAG_FIELDS: tuple[str, ...] = (
    "use_noise_density", "augment_time_reverse", "hard_negatives", "hard_neg_pool",
    "hard_neg_ratio", "cnn_motion",
)


def data_dir() -> Path:
    """ACRAS_DATA_DIR if set, else <repo>/data."""
    override = os.environ.get(_ENV_DATA_DIR)
    if override:
        return Path(override)
    return _repo_root() / "data"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def api_key() -> str:
    """API key from env or `.env` (cwd first, then the repo root). Errors never contain a value."""
    value = os.environ.get(_ENV_KEY)
    if value:
        return value
    for env_file in (Path.cwd() / ".env", _repo_root() / ".env"):
        if env_file.is_file():
            for line in env_file.read_text().splitlines():
                name, sep, rest = line.partition("=")
                if sep and name.strip() == _ENV_KEY and rest.strip():
                    return rest.strip().strip("\"'")
    raise RuntimeError(f"{_ENV_KEY} is not set (environment variable or .env file)")


def season_of(ts: int) -> Literal["summer", "winter"]:
    month = datetime.fromtimestamp(ts, tz=UTC).month
    return "summer" if month in CFG.summer_months else "winter"


def all_study_days(cfg: Config) -> list[date]:
    """Every day of every study week (7 days per Monday)."""
    mondays = cfg.study_weeks_summer + cfg.study_weeks_winter
    return [
        date.fromisoformat(m) + timedelta(days=i) for m in mondays for i in range(7)
    ]


def in_outage(station: str, day: date, cfg: Config) -> bool:
    """True if `day` falls in an inclusive outage range of `station`."""
    return any(
        date.fromisoformat(a) <= day <= date.fromisoformat(b)
        for a, b in cfg.outage_days.get(station, ())
    )
