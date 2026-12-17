"""Command-line entry point; later tasks add subcommands."""

import argparse
import logging
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from acras_v1.api import AuthError
from acras_v1.config import CFG, Config, api_key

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
    from acras_v1.api import ApiClient
    from acras_v1.flights import download_flights

    start, end = _day_ts(args.start), _day_ts(args.end)
    if end <= start:
        raise SystemExit("--end must be after --start (end is exclusive)")
    client = client or ApiClient(api_key())
    n, failed = download_flights(client, start, end, cfg)
    log.info("downloaded %d hour(s), %d failed", n, failed)
    return 1 if failed else 0


def _cmd_download_meteo(args: argparse.Namespace, cfg: Config, client: Any = None) -> int:
    from acras_v1.api import ApiClient
    from acras_v1.meteo import download_meteo

    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    if end <= start:
        raise SystemExit("--end must be after --start (end is exclusive)")
    client = client or ApiClient(api_key())
    n, failed = download_meteo(client, start, end, cfg)
    log.info("downloaded %d day(s), %d failed", n, failed)
    return 1 if failed else 0


def _cmd_build_passes(args: argparse.Namespace, cfg: Config) -> int:
    from acras_v1.flights import build_passes, load_tracks, passes_path

    if not (cfg.data_dir() / "raw" / "flights" / "_done.txt").exists():
        log.error("no flight tracks found: run `acras-v1 download-flights` first")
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
    log.error("%s not found: run `acras-v1 %s` first", path.name, stage)
    return True


def _cmd_plan_slots(args: argparse.Namespace, cfg: Config) -> int:
    import pandas as pd

    from acras_v1.config import all_study_days, in_outage
    from acras_v1.download import estimated_gb, plan_slots, planned_hours, slots_path
    from acras_v1.flights import missing_flight_days, passes_path

    if _missing_stage(passes_path(cfg), "build-passes"):
        return 1
    days = {
        st: [d for d in all_study_days(cfg) if not in_outage(st, d, cfg)] for st in cfg.stations
    }
    missing = missing_flight_days(cfg, {d for ds in days.values() for d in ds})
    if missing:
        log.error(
            "flights are incomplete for %d study day(s): %s; run `acras-v1 download-flights` "
            "(then `acras-v1 build-passes`) first",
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
    from acras_v1.api import ApiClient
    from acras_v1.download import download_slots, load_slots, slots_path

    if _missing_stage(slots_path(cfg), "plan-slots"):
        return 1
    client = client or ApiClient(api_key())
    n, failed = download_slots(client, load_slots(cfg), cfg)
    log.info("downloaded %d slot(s), %d failed", n, failed)
    return 1 if failed else 0


def _cmd_download_eval(args: argparse.Namespace, cfg: Config, client: Any = None) -> int:
    from acras_v1.api import ApiClient
    from acras_v1.download import download_slots, eval_slots

    client = client or ApiClient(api_key())
    n, failed = download_slots(client, eval_slots(cfg), cfg)
    log.info("downloaded %d eval/val day file(s), %d failed", n, failed)
    return 1 if failed else 0


def _cmd_quality(args: argparse.Namespace, cfg: Config) -> int:
    from acras_v1.quality import check_eval_days, expected_seconds, quality_report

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
    from acras_v1.flights import missing_flight_days, passes_path
    from acras_v1.labels import build_labels
    from acras_v1.quality import select_days

    if _missing_stage(cfg.data_dir() / "raw" / "flights" / "_done.txt", "download-flights"):
        return 1
    if _missing_stage(passes_path(cfg), "build-passes"):
        return 1
    days = select_days(cfg)
    missing = missing_flight_days(cfg, {d for ds in days.values() for d in ds})
    if missing:
        log.error(
            "flights are incomplete for %d study day(s): %s; run `acras-v1 download-flights` "
            "(then `acras-v1 build-passes`) first",
            len(missing), ", ".join(d.isoformat() for d in missing),
        )
        return 1
    n = build_labels(cfg, days, _sweep_provider(cfg))
    log.info("labelled %d station-day(s)", n)
    return 0


def _cmd_calibrate(args: argparse.Namespace, cfg: Config) -> int:
    from acras_v1.calibrate import calibrate
    from acras_v1.download import _sound_dir
    from acras_v1.flights import passes_path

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
    from acras_v1.background import day_sweep, load_noise_map, noise_map_path
    from acras_v1.config import season_of
    from acras_v1.labels import day_start

    warned: set[tuple[str, str]] = set()

    def sweep_for(station: str, day: date) -> Any:
        season = season_of(day_start(day))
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

    from acras_v1.background import (
        map_from_counts,
        noise_map_path,
        none_counts_by_season,
        save_noise_map,
    )
    from acras_v1.quality import select_days

    if _missing_stage(cfg.data_dir() / "interim" / "labels", "label"):
        return 1
    counts = none_counts_by_season(cfg, select_days(cfg))
    for (st, season), c in sorted(counts.items()):
        path = noise_map_path(cfg, st, season)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_noise_map(map_from_counts(np.asarray(c), st, season), path)
        log.info("noise map %s %s from %d background seconds", st, season, int(np.sum(c)))
    if not counts:
        log.error("no labelled station-day has sound yet: run `acras-v1 download-sound` first")
        return 1
    return 0


def _cmd_build_dataset(args: argparse.Namespace, cfg: Config) -> int:
    from acras_v1.dataset import build_dataset
    from acras_v1.download import slots_path

    if _missing_stage(slots_path(cfg), "plan-slots"):
        return 1
    if _missing_stage(cfg.data_dir() / "interim" / "labels", "label"):
        return 1
    build_dataset(cfg)
    return 0


_MODEL_KINDS = ("baseline", "cnn", "crnn", "energy")
_FINAL_KINDS = ("baseline", "cnn", "crnn")
_SEASONS = ("summer", "winter")
_EXP_HELP = ("a final experiment (x22b_cnn_hn_jet): read and write the files of its flags' "
             "suffix")


def _folds_arg(text: str) -> list[int]:
    """`--folds 0,2,4`: a comma list of fold numbers (the option may repeat)."""
    try:
        return [int(f) for f in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected fold numbers like 0,2,4, got {text!r}") from None


def _add_folds(p: argparse.ArgumentParser) -> None:
    p.add_argument("--folds", type=_folds_arg, action="extend", default=None,
                   help="fold numbers to run, comma list or repeated (default: all); the "
                        "table keeps its other folds")


def _model_inputs_missing(cfg: Config) -> bool:
    """True (with a hint logged) if passes, slots or training windows are not built yet."""
    from acras_v1.dataset import windows_dir
    from acras_v1.download import slots_path
    from acras_v1.flights import passes_path

    return (
        _missing_stage(passes_path(cfg), "build-passes")
        or _missing_stage(slots_path(cfg), "plan-slots")
        or _missing_stage(windows_dir(cfg), "build-dataset")
    )


def _cmd_cv(args: argparse.Namespace, cfg: Config) -> int:
    from acras_v1.models.cv import run_cv

    if _model_inputs_missing(cfg):
        return 1
    mean = run_cv(args.model, cfg, args.folds).set_index("fold").loc["mean"]
    log.info("cv %s: mean recall_core %.3f at %.2f FA/h", args.model, mean["recall_core"],
             mean["fa_per_hour"])
    return 0


def _cmd_transfer(args: argparse.Namespace, cfg: Config) -> int:
    from acras_v1.models.cv import Filter, run_transfer

    if (args.train is None) != (args.test is None):
        log.error("give both --train and --test seasons, or neither")
        return 2
    if _model_inputs_missing(cfg):
        return 1
    every = tuple(sorted(cfg.stations))
    train = Filter((args.train_station,) if args.train_station else every, args.train)
    test = Filter((args.test_station,) if args.test_station else every, args.test)
    if train == test:
        log.error("give different sides: --train/--test seasons or --train-station/--test-station")
        return 2
    run_transfer(args.model, train, test, cfg, args.folds)
    return 0


def _arm_config(exp: str | None, cfg: Config, model: str | None = None) -> Config | None:
    """cfg with the flags of the final experiment `exp` (cfg itself without one); None, with the
    error logged, if `exp` is not in FINAL_EXPERIMENTS or (given `model`) trains as another kind."""
    if exp is None:
        return cfg
    from acras_v1.research.run import FINAL_EXPERIMENTS, experiment_config  # torch

    if FINAL_EXPERIMENTS.get(exp) is None or model not in (None, FINAL_EXPERIMENTS[exp]):
        log.error("--exp must name one of: %s", ", ".join(
            e for e, k in FINAL_EXPERIMENTS.items() if model in (None, k)))
        return None
    return experiment_config(exp, cfg)


def _cmd_train_final(args: argparse.Namespace, cfg: Config) -> int:
    from acras_v1.models.cv import train_final

    arm = _arm_config(args.exp, cfg, args.model)
    if arm is None:
        return 2
    cfg = arm
    make = None
    if args.exp is not None:
        from acras_v1.research.run import EXPERIMENTS  # torch: experiments only

        make = EXPERIMENTS[args.exp]
    if _model_inputs_missing(cfg):
        return 1
    log.info("final %s bundle in %s", args.model, train_final(args.model, cfg, make))
    return 0


def _cmd_select_final(args: argparse.Namespace, cfg: Config) -> int:
    from acras_v1.models.cv import FINAL_KINDS, run_suffix, select_final

    if (args.force is None) != (args.reason is None):
        log.error("give both --force and --reason, or neither")
        return 2
    if args.promote and args.force is None:
        log.error("--promote needs --force and --reason")
        return 2
    arm = _arm_config(args.exp, cfg)
    if arm is None:
        return 2
    cfg = arm
    suffix = run_suffix(cfg)
    for kind in () if args.force else FINAL_KINDS:  # a forced kind skips the CV ranking
        if _missing_stage(cfg.results_dir() / f"cv_{kind}{suffix}.csv", f"cv --model {kind}"):
            return 1
        if _missing_stage(cfg.models_dir() / f"final_{kind}{suffix}",
                          f"train-final --model {kind}"):
            return 1
    try:
        path = select_final(cfg, args.force, args.reason, args.promote)
    except ValueError as exc:
        log.error("cannot select a final model: %s", exc)
        return 1
    log.info("final bundle in %s", path)
    return 0


def _cmd_calibrate_bundle(args: argparse.Namespace, cfg: Config) -> int:
    from acras_v1.models.cv import add_calibration

    if _missing_stage(args.model_dir / "meta.json", "train-final"):
        return 1
    try:
        b = add_calibration(args.model_dir, cfg)
    except ValueError as exc:
        log.error("cannot calibrate %s: %s", args.model_dir, exc)
        return 1
    log.info("%s now reads 0-1 scores through Platt (a, b) = %s", args.model_dir, b.calibration)
    return 0


def _cmd_evaluate_days(args: argparse.Namespace, cfg: Config) -> int:
    from acras_v1.evaluate import pool_counts
    from acras_v1.flights import passes_path
    from acras_v1.models.cv import run_suffix
    from acras_v1.report import evaluate_days

    arm = _arm_config(args.exp, cfg, args.model)
    if arm is None:
        return 2
    cfg = arm
    path = cfg.models_dir() / f"final_{args.model}{run_suffix(cfg)}"
    if not (path / "meta.json").is_file():
        log.error("no %s bundle at %s: run `acras-v1 train-final --model %s` first", args.model,
                  path, args.model)
        return 1
    if _missing_stage(passes_path(cfg), "build-passes"):
        return 1
    try:
        df = evaluate_days(path, cfg, force=args.force)
    except (FileExistsError, ValueError) as exc:
        log.error("%s", exc)
        return 1
    p = pool_counts(df[df["split"] == "eval"], ["split"]).iloc[0]
    log.info("%s on the eval days: recall_core %.3f (%d/%d) at %.2f FA/h", args.model,
             p["recall_core"], p["n_core_hit"], p["n_core_passes"], p["fa_per_hour"])
    return 0


def _cmd_review_list(args: argparse.Namespace, cfg: Config) -> int:
    from acras_v1.models.cv import run_suffix
    from acras_v1.report import unmatched_for_review

    arm = _arm_config(args.exp, cfg)
    if arm is None:
        return 2
    cfg, name = arm, "final"
    if args.exp is not None:  # the arm's bundle, as evaluate-days --exp reads it
        from acras_v1.research.run import FINAL_EXPERIMENTS

        name = f"final_{FINAL_EXPERIMENTS[args.exp]}"
    path = args.model_dir or cfg.models_dir() / f"{name}{run_suffix(cfg)}"
    if not (path / "meta.json").is_file():
        log.error("no model bundle at %s: run `acras-v1 select-final` or give --model-dir", path)
        return 1
    try:
        r = unmatched_for_review(path, cfg)
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return 1
    out = cfg.results_dir() / f"manual_check{run_suffix(cfg)}.csv"
    r.to_csv(out, index=False)
    log.info("wrote %d unmatched detections to check to %s", len(r), out)
    return 0


def _cmd_figures(args: argparse.Namespace, cfg: Config) -> int:
    from acras_v1.report import make_figures

    arm = _arm_config(args.exp, cfg)
    if arm is None:
        return 2
    paths = make_figures(arm)
    if not paths:
        log.error("nothing to draw: run `acras-v1 evaluate-days --model <kind>` or `acras-v1 cv` first")
        return 1
    log.info("wrote %s", ", ".join(map(str, paths)))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="acras-v1", description="Propeller aircraft detection from ACRAS stations."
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
    cv = sub.add_parser("cv", help="Week-grouped cross-validation -> results/cv_{model}.csv.")
    cv.add_argument("--model", required=True, choices=_MODEL_KINDS)
    _add_folds(cv)
    tr = sub.add_parser("transfer", help="Train on one season or station, test on the other.")
    tr.add_argument("--model", required=True, choices=_MODEL_KINDS)
    _add_folds(tr)
    tr.add_argument("--train", choices=_SEASONS, help="training season")
    tr.add_argument("--test", choices=_SEASONS, help="test season")
    tr.add_argument("--train-station", choices=sorted(CFG.stations), help="training station")
    tr.add_argument("--test-station", choices=sorted(CFG.stations), help="test station")
    tf = sub.add_parser("train-final", help="Train the final bundle -> models/final_{model}/.")
    tf.add_argument("--model", required=True, choices=_FINAL_KINDS)
    tf.add_argument("--exp", help="the registered experiment to train, with its flags and the "
                                  "--model it trains as (x20b_crnn: crnn, x22b_cnn_hn_jet: cnn); "
                                  "default: the model's default settings")
    sf = sub.add_parser("select-final", help="Copy the model chosen by CV to models/final/.")
    sf.add_argument("--force", choices=_FINAL_KINDS,
                    help="copy this kind's final bundle instead, whatever the CV says")
    sf.add_argument("--reason", help="the ruling that forces it, e.g. R52 (kept in provenance)")
    sf.add_argument("--exp", help="read the bundle of this experiment's flags (x22b_cnn_hn_jet)")
    sf.add_argument("--promote", action="store_true",
                    help="write models/final whatever the flags (needs --force and --reason)")
    cb = sub.add_parser("calibrate-bundle",
                        help="Fit a bundle's 0-1 score calibration on its threshold val days.")
    cb.add_argument("--model-dir", required=True, type=Path, help="bundle to calibrate in place")
    ed = sub.add_parser("evaluate-days",
                        help="Score the held-out days once -> results/eval_{model}.csv, curve.")
    ed.add_argument("--model", required=True, choices=_FINAL_KINDS,
                    help="evaluates models/final_{model}/")
    ed.add_argument("--force", action="store_true",
                    help="read the held-out days again, overwriting results/eval_{model}.csv")
    ed.add_argument("--exp", help=_EXP_HELP)
    rl = sub.add_parser("review-list",
                        help="Random unmatched held-out detections -> results/manual_check.csv.")
    rl.add_argument("--model-dir", type=Path, default=None,
                    help="bundle whose evaluate-days events to sample (default: models/final, "
                         "with --exp the arm's models/final_{model}{suffix})")
    rl.add_argument("--exp", help=_EXP_HELP)
    fg = sub.add_parser("figures", help="Report figures and tables -> report/figures/, results/.")
    fg.add_argument("--exp", help=_EXP_HELP)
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
        "cv": _cmd_cv,
        "transfer": _cmd_transfer,
        "train-final": _cmd_train_final,
        "select-final": _cmd_select_final,
        "calibrate-bundle": _cmd_calibrate_bundle,
        "evaluate-days": _cmd_evaluate_days,
        "review-list": _cmd_review_list,
        "figures": _cmd_figures,
    }
    handler = handlers.get(args.command)
    if handler is None:
        return 0
    try:
        return handler(args, CFG)
    except AuthError as e:
        log.error("aborting: %s", e)
        return 1
