"""Command-line entry point; later tasks add subcommands."""

import argparse
import logging
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from acras.api import AuthError
from acras.config import CFG, Config, api_key

log = logging.getLogger(__name__)


def _day_arg(text: str) -> str:
    """argparse type: a plain YYYY-MM-DD date (no time of day)."""
    try:
        date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a date, use YYYY-MM-DD") from None
    return text


def _day_ts(text: str) -> int:
    day = date.fromisoformat(text)
    return int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp())


def _cmd_download_flights(args: argparse.Namespace, cfg: Config, client: Any = None) -> int:
    from acras.api import ApiClient
    from acras.flights import download_flights

    start, end = _day_ts(args.start), _day_ts(args.end)
    if end <= start:
        raise SystemExit("--end must be after --start (end is exclusive)")
    client = client or ApiClient(api_key())
    n, failed = download_flights(client, start, end, cfg)
    log.info("downloaded %d hour(s), %d failed", n, failed)
    return 1 if failed else 0


def _cmd_download_meteo(args: argparse.Namespace, cfg: Config, client: Any = None) -> int:
    from acras.api import ApiClient
    from acras.meteo import download_meteo

    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    if end <= start:
        raise SystemExit("--end must be after --start (end is exclusive)")
    client = client or ApiClient(api_key())
    n, failed = download_meteo(client, start, end, cfg)
    log.info("downloaded %d day(s), %d failed", n, failed)
    return 1 if failed else 0


def _cmd_build_passes(args: argparse.Namespace, cfg: Config) -> int:
    from acras.flights import build_passes, load_tracks, passes_path

    if not (cfg.data_dir() / "raw" / "flights" / "_done.txt").exists():
        log.error("no flight tracks found: run `acras download-flights` first")
        return 1
    tracks = load_tracks(cfg, 0, 2**40)
    passes = build_passes(tracks, cfg)
    path = passes_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    passes.to_parquet(path, index=False)
    log.info("wrote %d passes to %s", len(passes), path)
    return 0


def _missing_stage(path: Path, stage: str) -> bool:
    """Log a one-line hint and return True if the stage output `path` does not exist."""
    if path.exists():
        return False
    log.error("%s not found: run `acras %s` first", path.name, stage)
    return True


def _cmd_plan_slots(args: argparse.Namespace, cfg: Config) -> int:
    import pandas as pd

    from acras.config import all_study_days, in_outage
    from acras.download import estimated_gb, plan_slots, planned_hours, slots_path
    from acras.flights import missing_flight_days, passes_path

    if _missing_stage(passes_path(cfg), "build-passes"):
        return 1
    days = {
        st: [d for d in all_study_days(cfg) if not in_outage(st, d, cfg)] for st in cfg.stations
    }
    missing = missing_flight_days(cfg, {d for ds in days.values() for d in ds})
    if missing:
        log.error(
            "flights are incomplete for %d study day(s): %s; run `acras download-flights` "
            "(then `acras build-passes`) first",
            len(missing), ", ".join(d.isoformat() for d in missing),
        )
        return 1
    slots = plan_slots(pd.read_parquet(passes_path(cfg)), days, cfg, cfg.seed)
    df = pd.DataFrame(
        [(s.station, s.start_ts, s.end_ts, s.kind) for s in slots],
        columns=["station", "start_ts", "end_ts", "kind"],
    )
    path = slots_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    hours = ", ".join(f"{k} {h:.1f} h" for k, h in sorted(planned_hours(slots).items()))
    log.info("wrote %d slots to %s: %s; about %.1f GB", len(df), path, hours, estimated_gb(slots, cfg))
    return 0


def _cmd_download_sound(args: argparse.Namespace, cfg: Config, client: Any = None) -> int:
    from acras.api import ApiClient
    from acras.download import download_slots, load_slots, slots_path

    if _missing_stage(slots_path(cfg), "plan-slots"):
        return 1
    client = client or ApiClient(api_key())
    n, failed = download_slots(client, load_slots(cfg), cfg)
    log.info("downloaded %d slot(s), %d failed", n, failed)
    return 1 if failed else 0


def _cmd_download_eval(args: argparse.Namespace, cfg: Config, client: Any = None) -> int:
    from acras.api import ApiClient
    from acras.download import download_slots, eval_slots

    client = client or ApiClient(api_key())
    n, failed = download_slots(client, eval_slots(cfg), cfg)
    log.info("downloaded %d eval/val day file(s), %d failed", n, failed)
    return 1 if failed else 0


def _cmd_quality(args: argparse.Namespace, cfg: Config) -> int:
    from acras.quality import check_eval_days, expected_seconds, quality_report

    quality_report(cfg)
    bad = check_eval_days(cfg)
    for row in bad.itertuples(index=False):
        log.warning(
            "%s %s %s: coverage=%.1f%% complete_hours=%s fault=%s",
            row.kind, row.station, row.day,
            100 * row.n_records / expected_seconds(row.day, cfg), row.complete_hours, row.fault,
        )
    return 1 if len(bad) else 0


def _cmd_label(args: argparse.Namespace, cfg: Config) -> int:
    from acras.flights import missing_flight_days, passes_path
    from acras.labels import build_labels
    from acras.quality import select_days

    if _missing_stage(cfg.data_dir() / "raw" / "flights" / "_done.txt", "download-flights"):
        return 1
    if _missing_stage(passes_path(cfg), "build-passes"):
        return 1
    days = select_days(cfg)
    missing = missing_flight_days(cfg, {d for ds in days.values() for d in ds})
    if missing:
        log.error(
            "flights are incomplete for %d study day(s): %s; run `acras download-flights` "
            "(then `acras build-passes`) first",
            len(missing), ", ".join(d.isoformat() for d in missing),
        )
        return 1
    n = build_labels(cfg, days, _sweep_provider(cfg))
    log.info("labelled %d station-day(s)", n)
    return 0


def _cmd_calibrate(args: argparse.Namespace, cfg: Config) -> int:
    from acras.calibrate import calibrate
    from acras.download import _sound_dir
    from acras.flights import passes_path

    if _missing_stage(passes_path(cfg), "build-passes"):
        return 1
    if _missing_stage(_sound_dir(cfg), "download-sound"):
        return 1
    result = calibrate(cfg)
    log.info("delta_s=%s from n_passes=%s", result["delta_s"], result["n_passes"])
    return 0


def _sweep_provider(cfg: Config) -> Any:
    """`(station, day) -> sweep mask` from the noise maps on disk, or None when there are none."""
    maps_dir = cfg.data_dir() / "interim" / "noise_maps"
    if not maps_dir.is_dir() or not any(maps_dir.glob("*.npz")):
        return None
    from acras.background import day_sweep, load_noise_map, noise_map_path
    from acras.config import season_of
    from acras.labels import _day_start

    warned: set[tuple[str, str]] = set()

    def sweep_for(station: str, day: date) -> Any:
        season = season_of(_day_start(day))
        path = noise_map_path(cfg, station, season)
        if path.exists():
            return day_sweep(cfg, station, day, load_noise_map(path))
        if (station, season) not in warned:
            warned.add((station, season))
            log.warning("no noise map for %s %s: no overhead check there", station, season)
        return None

    return sweep_for


def _cmd_noise_maps(args: argparse.Namespace, cfg: Config) -> int:
    import numpy as np

    from acras.background import (
        map_from_counts,
        noise_map_path,
        peak_counts,
        save_noise_map,
    )
    from acras.config import season_of
    from acras.download import load_sound
    from acras.labels import DAY_S, Label, _day_start, labels_path, load_labels
    from acras.quality import select_days

    if _missing_stage(cfg.data_dir() / "interim" / "labels", "label"):
        return 1
    counts: dict[tuple[str, str], Any] = {}
    for st, days in select_days(cfg).items():
        for day in days:
            if not labels_path(cfg, st, day).exists():
                continue
            start = _day_start(day)
            block = load_sound(cfg, st, start, start + DAY_S)
            if not len(block.t):
                continue
            lab = load_labels(cfg, st, day).set_index("ts")["label"]
            none = lab.reindex(block.t, fill_value=Label.UNSURE).to_numpy() == Label.NONE
            key = (st, season_of(start))
            counts[key] = counts.get(key, 0) + peak_counts(block.lf_az, block.lf_el, none)
    for (st, season), c in sorted(counts.items()):
        path = noise_map_path(cfg, st, season)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_noise_map(map_from_counts(np.asarray(c), st, season), path)
        log.info("noise map %s %s from %d background seconds", st, season, int(np.sum(c)))
    if not counts:
        log.error("no labelled station-day has sound yet: run `acras download-sound` first")
        return 1
    return 0


def _cmd_build_dataset(args: argparse.Namespace, cfg: Config) -> int:
    from acras.dataset import build_dataset
    from acras.download import slots_path

    if _missing_stage(slots_path(cfg), "plan-slots"):
        return 1
    if _missing_stage(cfg.data_dir() / "interim" / "labels", "label"):
        return 1
    build_dataset(cfg)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="acras", description="Propeller aircraft detection from ACRAS stations."
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")
    dl = sub.add_parser("download-flights", help="Download flights in hourly batches.")
    dl.add_argument("--start", required=True, type=_day_arg, help="first day, YYYY-MM-DD (UTC)")
    dl.add_argument("--end", required=True, type=_day_arg, help="end day YYYY-MM-DD, exclusive")
    dm = sub.add_parser("download-meteo", help="Download meteo grid, one file per day.")
    dm.add_argument("--start", required=True, type=_day_arg, help="first day, YYYY-MM-DD (UTC)")
    dm.add_argument("--end", required=True, type=_day_arg, help="end day YYYY-MM-DD, exclusive")
    sub.add_parser("build-passes", help="Build per-station passes from stored tracks.")
    sub.add_parser("plan-slots", help="Plan sound slots from passes.")
    sub.add_parser("download-sound", help="Download planned sound slots.")
    sub.add_parser("download-eval", help="Download eval and val days of sound.")
    sub.add_parser("quality", help="Write the data quality report and gate eval/val days.")
    sub.add_parser("label", help="Label every second of the selected study days from ADS-B.")
    sub.add_parser("calibrate", help="Fit the sound delay and flag inaudible propeller passes.")
    sub.add_parser("noise-maps", help="Build label-cleaning noise maps from NONE seconds.")
    sub.add_parser("build-dataset", help="Build the training windows per station and week.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    handlers = {
        "download-flights": _cmd_download_flights,
        "download-meteo": _cmd_download_meteo,
        "build-passes": _cmd_build_passes,
        "plan-slots": _cmd_plan_slots,
        "download-sound": _cmd_download_sound,
        "download-eval": _cmd_download_eval,
        "quality": _cmd_quality,
        "label": _cmd_label,
        "calibrate": _cmd_calibrate,
        "noise-maps": _cmd_noise_maps,
        "build-dataset": _cmd_build_dataset,
    }
    handler = handlers.get(args.command)
    if handler is None:
        return 0
    try:
        return handler(args, CFG)
    except AuthError as e:
        log.error("aborting: %s", e)
        return 1
