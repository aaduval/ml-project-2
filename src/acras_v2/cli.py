"""Command line: one subcommand per pipeline stage (also installed as `acras-v2`).

On Windows, long runs go through `python -m` so that the locked acras-v2.exe does not block `uv add`.

uv run python -m acras_v2.cli download tables             # aircraft types: public sources, no key
uv run python -m acras_v2.cli download registry
uv run python -m acras_v2.cli download stage1            # meteo, then flights, for the whole period
uv run python -m acras_v2.cli feasibility        # passages and weather per day (cached data only)
uv run python -m acras_v2.cli select-days        # writes resources/splits.json
uv run python -m acras_v2.cli download sonic --split src/acras_v2/resources/splits.json
uv run python -m acras_v2.cli build              # frame arrays and label tables of the split days
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date
from pathlib import Path

from acras_v2.config import CONFIGS, DATA

STATIONS = {"ACRAS1-8": "Sauverny (ACRAS1-8)", "ACRAS2-8": "Tannay (ACRAS2-8)"}


def _setup_logging(name: str) -> None:
    (DATA / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(DATA / "logs" / f"{name}.log")],
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request is too much


def _keep_awake() -> None:
    """Ask Windows not to sleep while this process runs (ES_CONTINUOUS | ES_SYSTEM_REQUIRED). Changes no setting:
    the request ends with the process. A sleeping laptop froze an overnight download on a dead connection."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def _days_arg(args) -> list[date]:
    from acras_v2.download import all_days

    if getattr(args, "days", None):
        return [date.fromisoformat(d) for d in args.days]
    if getattr(args, "split", None):
        split = json.loads(Path(args.split).read_text(encoding="utf-8"))
        return sorted({date.fromisoformat(d) for role in ("train", "test") for d in split.get(role, [])})
    first = date.fromisoformat(args.first) if args.first else None
    last = date.fromisoformat(args.last) if args.last else None
    return all_days(*([first] if first else []), last=last)


def _hours(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def cmd_download(args) -> None:
    from acras_v2 import download as dl
    from acras_v2.api import AcrasClient, RawCache, stations

    if args.what == "tables":
        from acras_v2.aircraft_types import download_tables

        return download_tables()
    _setup_logging(f"download-{args.what}")
    _keep_awake()
    cache = RawCache()
    if args.what == "extra":
        from acras_v2 import extra
        from acras_v2.days import load_coverage
        from acras_v2.models.training import load_split

        source = extra.helicopter_passes() if args.helicopters else extra.period_passages()
        passages = extra.extra_passages(source, load_split(), load_coverage(), args.with_noon_gaps)
        hours = extra.station_hours(passages)
        if args.pistons_only:
            hours = hours[hours["piston"]]
        here = sum(cache.sonic(r.station, date.fromisoformat(r.day), r.hour).exists() for r in hours.itertuples())
        left = len(hours) - here
        logging.info("extra hours: %d (%d with a piston), %d already here; about %.0f GB of traffic left", len(hours),
                     hours["piston"].sum(), here, left * extra.MB_PER_REQUEST / 1000)  # fmt: skip
        if args.dry_run:
            return
    pacer = None if args.own_pacer else DATA / "logs" / "api_pacer"
    with AcrasClient(min_interval_s=args.min_interval, shared_pacer=pacer) as client:
        dl.download_registry(client, cache, refresh=args.what == "registry")
        if args.what in ("meteo", "stage1"):
            dl.download_meteo(client, cache, _days_arg(args))
        if args.what in ("flights", "stage1"):
            days = _days_arg(args)
            dl.download_flights(client, cache, days[::-1] if args.reverse else days, _hours(args.hours))
        if args.what == "sonic":
            names = args.stations or sorted(stations(cache))
            dl.download_sonic(client, cache, _days_arg(args), names)
        if args.what == "extra":
            logging.info("hours that failed: %d", dl.download_hours(client, cache, hours, args.max_gb))
        logging.info("requests sent: %d, received %.1f MB", client.n_requests, client.bytes_received / 1e6)


def cmd_feasibility(args) -> None:
    from acras_v2 import days as dd
    from acras_v2.config import DERIVED
    from acras_v2.download import all_days

    _setup_logging("feasibility")
    period = _days_arg(args) if (args.first or args.last or args.days) else all_days()
    weather = dd.run_weather(period)
    feas = dd.run_feasibility(period, min_hours=args.min_hours)
    table = dd.day_table()
    table.to_parquet(DERIVED / "days.parquet", index=False)
    logging.info(
        "weather: %d days, feasibility: %d station-days, day table: %d days", len(weather), len(feas), len(table)
    )


def cmd_select_days(args) -> None:
    from acras_v2 import days as dd
    from acras_v2.config import DERIVED

    _setup_logging("select-days")
    CONFIGS.mkdir(parents=True, exist_ok=True)
    test_file = CONFIGS / "test_days.json"
    if args.test_only:
        test = dd.select_test_days(dd.base_table(), seed=args.seed)
        test_file.write_text(json.dumps({"seed": args.seed, "test": test}, indent=1), encoding="utf-8")
        logging.info("wrote %s: %s", test_file, test)
        return
    test = json.loads(test_file.read_text(encoding="utf-8"))["test"] if test_file.exists() else None
    split = dd.select_days(
        pd_read(DERIVED / "days.parquet"), seed=args.seed, test=test, min_flight_hours=args.min_flight_hours
    )
    out = Path(args.out) if args.out else CONFIGS / "splits.json"
    out.write_text(json.dumps(split, indent=1), encoding="utf-8")
    logging.info("wrote %s: %d test days, %d training days", out, len(split["test"]), len(split["train"]))


def cmd_add_fold_days(args) -> None:
    from acras_v2.days import add_fold_days
    from acras_v2.models.training import SPLITS, fold_days, load_split

    old = load_split(args.base)
    new = add_fold_days(old, args.days, [len(fold_days(old, k)[1]) for k in range(5)], args.reason)
    out = CONFIGS / SPLITS[args.name]
    out.write_text(json.dumps(new, indent=1), encoding="utf-8")
    print(f"wrote {out}: scored days per fold {[len(fold_days(new, k)[1]) for k in range(5)]}")


def cmd_build(args) -> None:
    from acras_v2.build import build_days

    _setup_logging("build")
    _keep_awake()
    if args.follow:
        from acras_v2.build import build_when_ready

        summary = build_when_ready(Path(args.split))
        logging.info("built %d station-days", len(summary))
        return
    summary = build_days(_days_arg(args), with_frames=not args.labels_only)
    logging.info("built %d station-days", len(summary))


def cmd_compact(args) -> None:
    from acras_v2.api import stations
    from acras_v2.compact import build_compact
    from acras_v2.config import FRAMES

    _setup_logging("compact")
    _keep_awake()
    jobs = [(s, d) for d in _days_arg(args) for s in sorted(stations())]
    logging.info("compact files: %.1f GB", build_compact(jobs, FRAMES, workers=args.workers) / 1e9)


def cmd_features(args) -> None:
    from acras_v2.api import stations
    from acras_v2.models.features import build_features
    from acras_v2.models.training import load_split

    _setup_logging("features")
    _keep_awake()
    test = set(load_split()["test"])  # not needed before the final scoring
    build_features(
        [(s, d) for d in _days_arg(args) if d.isoformat() not in test for s in sorted(stations())],
        workers=args.workers,
    )


def cmd_build_extra(args) -> None:
    from acras_v2.extra_build import build_extra

    _setup_logging("build-extra")
    _keep_awake()
    build_extra(workers=args.workers, features=not args.no_features)


def cmd_ordinary(args) -> None:
    from acras_v2 import download as dl
    from acras_v2 import ordinary
    from acras_v2.api import AcrasClient, RawCache

    _setup_logging("ordinary")
    _keep_awake()
    hours = ordinary.chosen_hours(args.workers)
    logging.info("ordinary hours: %s", hours.groupby(["station", "kind"]).size().to_dict())
    if args.what == "download":
        with AcrasClient(shared_pacer=DATA / "logs" / "api_pacer") as client:
            failed = dl.download_hours(client, RawCache(ordinary.ORDINARY / "raw"), hours, args.max_gb)
            logging.info("hours that failed: %d, received %.1f GB", failed, client.bytes_received / 1e9)
    if args.what == "build":
        t = ordinary.build_ordinary(args.workers)
        logging.info("distances of the aircraft: %d files", ordinary.build_air())
        logging.info("hours %s", t[["kept", "faulty", "dead_mic"]].sum().to_dict())


def cmd_signs(args) -> None:
    from acras_v2.extra_build import extra_training_days
    from acras_v2.packs import pack_station_days
    from acras_v2.research.signs import build_signs

    _setup_logging("signs")
    _keep_awake()
    t = build_signs(pack_station_days(extra_training_days()), workers=args.workers)
    logging.info("%d passages\n%s", len(t), t.groupby("engine")[["heard", "direction", "line", "faint"]].sum())


def cmd_wide(args) -> None:
    from acras_v2.extra_build import extra_training_days
    from acras_v2.packs import pack_station_days
    from acras_v2.wide import build_wide

    _setup_logging("wide")
    _keep_awake()
    for block in args.blocks:
        build_wide(block, pack_station_days(extra_training_days()), workers=args.workers)


def cmd_tonal(args) -> None:
    from acras_v2.packs import PACKS
    from acras_v2.wide import build_tonal

    _setup_logging("tonal")
    logging.info("%d files written", build_tonal(args.blocks, PACKS))
    if (PACKS.parent / "ordinary").exists():  # the ordinary hours have their own folder
        ordinary = PACKS.parent / "ordinary"
        logging.info("%d files written", build_tonal(args.blocks, ordinary / "packs", ordinary / "wide"))


def cmd_packs(args) -> None:
    import json

    from acras_v2.extra_build import extra_training_days
    from acras_v2.models.cnn import EXTRA_DAYS_FILE
    from acras_v2.packs import PACKS, build_packs, pack_station_days

    _setup_logging("packs")
    _keep_awake()
    extra = [] if args.fold_days_only else extra_training_days()
    if not args.fold_days_only:
        PACKS.mkdir(parents=True, exist_ok=True)
        (PACKS / EXTRA_DAYS_FILE).write_text(json.dumps(extra), encoding="utf-8")
    build_packs(pack_station_days(extra), workers=args.workers)


def cmd_cnn(args) -> None:
    from acras_v2.models.cnn import run_cnn
    from acras_v2.research.runs import load_config

    _setup_logging("cnn")
    for path in args.configs:
        cfg = load_config(path)
        if args.epochs:
            cfg.setdefault("settings", {})["epochs"] = args.epochs
        run_cnn(cfg, folds=args.folds)


def cmd_second_stage(args) -> None:
    from acras_v2.models.second_stage import run_second_stage
    from acras_v2.research.runs import load_config

    _setup_logging("run")
    for path in args.configs:
        row = run_second_stage(load_config(path))
        logging.info("%s: score %.3f, against its parent %s (%s folds better)", row["name"], row["score"],
                     row["vs_parent"], row["folds_better"])  # fmt: skip


def _station_day(text: str) -> tuple[str, str]:
    station, _, day = text.partition("/")
    if station not in STATIONS:
        raise argparse.ArgumentTypeError(f"{text!r}: expected a station and a UTC day, like ACRAS1-8/2025-11-21")
    return station, date.fromisoformat(day).isoformat()


def cmd_detect(args) -> None:
    from acras_v2.final_model import FinalModel

    d = FinalModel.load().detections(args.station_days)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(args.out, index=False) if args.out.suffix == ".csv" else d.to_parquet(args.out, index=False)
    print(f"wrote {args.out}: {len(d)} seconds of {len(args.station_days)} station-days")


def cmd_score(args) -> None:
    from acras_v2.models.simple_models import score_saved
    from acras_v2.research.runs import load_config

    _setup_logging("run")
    for path in args.configs:
        row = score_saved(load_config(path))
        logging.info("%s: score %.3f, against its parent %s (%s folds better)", row["name"], row["score"],
                     row["vs_parent"], row["folds_better"])  # fmt: skip


def cmd_run(args) -> None:
    from acras_v2.models.simple_models import run
    from acras_v2.research.runs import load_config

    _setup_logging("run")
    _keep_awake()
    for path in args.configs:
        row = run(load_config(path))
        logging.info("%s: score %.3f, against its parent %s (%s folds better)", row["name"], row["score"],
                     row["vs_parent"], row["folds_better"])  # fmt: skip


def cmd_rescore(args) -> None:
    from acras_v2.models.simple_models import rescore

    _setup_logging("run")
    rescore()


def cmd_errors(args) -> None:
    from acras_v2.research.errors import error_tables

    for title, table in error_tables(args.name, args.rate).items():
        print(f"\n{title}\n{table.to_string()}")


def cmd_compare(args) -> None:
    from acras_v2.research.runs import compare, compare_seeds, load_counts, score

    new, old = [load_counts(n) for n in args.runs], [load_counts(n) for n in args.to]
    for title, c in [
        (f"{a} against {b}", compare(x, y)) for a, b, x, y in zip(args.runs, args.to, new, old, strict=True)
    ] + [(f"mean of {len(new)} seeds", compare_seeds(new, old))]:
        stations = ", ".join(f"{STATIONS[s].split()[0]} {v:+.3f}" for s, v in c.stations.items())
        print(f"{title}: {c.difference:+.4f} ({c.low:+.4f} to {c.high:+.4f}), {c.folds_better}/{c.n_folds} folds, "
              f"{stations}, keep: {c.verdict}")  # fmt: skip
    print(
        "scores:", ", ".join(f"{n} {score(x):.4f}" for n, x in zip([*args.runs, *args.to], [*new, *old], strict=True))
    )


def cmd_curves(args) -> None:
    from acras_v2.plots import detection_curves
    from acras_v2.research.runs import FIGURES, detection_curve, load_counts, of_station

    counts = {n: load_counts(n) for n in args.names + (args.others or [])}
    if args.pooled:
        panels = {"Both stations": {n: detection_curve(c) for n, c in counts.items()}}
    else:  # what IAV asks for: one curve per station
        panels = {
            title: {n: detection_curve(of_station(c, st)) for n, c in counts.items()} for st, title in STATIONS.items()
        }
    out = Path(args.out) if args.out else FIGURES / "detection_curves.png"
    detection_curves(panels, out, highlight=args.names)
    print(f"wrote {out}")


def cmd_final(args) -> None:
    import json

    from acras_v2 import final_test as ft

    _setup_logging("final")
    if args.what == "inputs":
        ft.build_inputs(ft.load_split()["test"])
        return
    if args.what == "freeze":
        ft.freeze()
        return
    if args.what == "score":
        for m, r in ft.score_test_days()["models"].items():
            logging.info("%s: curve score %.4f", m, r["curve"]["score"])
        return
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name in ft.MODELS["final"]:
        if args.what == "check":
            gap = ft.check_detections(name, 0, device)
            logging.info("%s fold 0: largest difference %.2g", name, gap)
            if gap > 1e-3:
                raise ValueError(f"{name}: these are not the detections that were scored on the validation days")
        else:
            ft.detect(name, json.loads(ft.FROZEN.read_text(encoding="utf-8")), device)


def cmd_report(args) -> None:
    from acras_v2.reports import data_build_report

    _setup_logging("report")
    data_build_report(args.out, with_d3=not args.no_d3)
    logging.info("wrote %s", args.out)


def cmd_audit(args) -> None:
    from acras_v2.research.audit import run_audit

    _setup_logging("audit")
    aircraft, passages, classes = run_audit()
    logging.info(
        "audit: %d aircraft-station-days, %d passages, %d type rows", len(aircraft), len(passages), len(classes)
    )


def cmd_audibility(args) -> None:
    from acras_v2.config import DERIVED
    from acras_v2.research.audibility import plot_curves, run_audibility

    _setup_logging("audibility")
    df = run_audibility()
    (DERIVED / "plots").mkdir(parents=True, exist_ok=True)
    plot_curves(df, DERIVED / "plots" / "audibility_vs_distance.png")
    logging.info("audibility: %d seconds scored", len(df))


def cmd_status(args) -> None:
    from acras_v2.status import status

    print(status())


def pd_read(path):
    import pandas as pd

    return pd.read_parquet(path)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="acras-v2", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("download", help="fetch API data into the raw cache (resumable)")
    p.add_argument("what", choices=["tables", "registry", "meteo", "flights", "stage1", "sonic", "extra"])
    p.add_argument("--first", help="first UTC day (default: first day of data)")
    p.add_argument("--last", help="last UTC day (default: yesterday)")
    p.add_argument("--days", nargs="*", help="explicit list of UTC days")
    p.add_argument("--split", help="split file: download its train and test days")
    p.add_argument("--stations", nargs="*", help="station names (default: all)")
    p.add_argument("--min-interval", type=float, default=1.1, help="seconds between requests (limit: 60/min)")
    p.add_argument("--own-pacer", action="store_true", help="pace alone instead of sharing with other downloads")
    p.add_argument("--reverse", action="store_true", help="newest days first")
    p.add_argument("--hours", default="0-23", help="UTC hours of flight data, e.g. 5-19 or 23 (default: all)")
    p.add_argument("--pistons-only", action="store_true", help="extra: only the hours with a piston passage")
    p.add_argument("--max-gb", type=float, help="extra: stop after this much network traffic")
    p.add_argument("--with-noon-gaps", action="store_true", help="extra: also days without sound in the noon probe")
    p.add_argument("--helicopters", action="store_true", help="extra: hours with a helicopter within 5 km instead")
    p.add_argument("--dry-run", action="store_true", help="extra: count the hours and stop, no network")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("feasibility", help="weather and passage statistics per day (from cached flights and meteo)")
    p.add_argument("--first")
    p.add_argument("--last")
    p.add_argument("--days", nargs="*")
    p.add_argument("--min-hours", type=int, default=24, help="skip days with fewer cached flight hours")
    p.set_defaults(func=cmd_feasibility)

    p = sub.add_parser("select-days", help="choose test and training days, write the split file")
    p.add_argument("--seed", type=int, default=20261208)
    p.add_argument("--out", help="output path (default: resources/splits.json)")
    p.add_argument("--test-only", action="store_true", help="only fix the test days (resources/test_days.json)")
    p.add_argument("--min-flight-hours", type=int, default=24, help="flight hours a training candidate needs")
    p.set_defaults(func=cmd_select_days)

    p = sub.add_parser("add-fold-days", help="put more days in the five folds, at random (fixed seed)")
    p.add_argument("--days", nargs="+", required=True)
    p.add_argument("--base", default="44days", help="split to start from (training.SPLITS)")
    p.add_argument("--name", default="61days", help="split to write (training.SPLITS)")
    p.add_argument("--reason", default="validation (winter)")
    p.set_defaults(func=cmd_add_fold_days)

    p = sub.add_parser("build", help="frame arrays and label tables for the given days (default: the split file)")
    p.add_argument("--split", default=str(CONFIGS / "splits.json"))
    p.add_argument("--days", nargs="*")
    p.add_argument("--labels-only", action="store_true", help="rebuild label tables only (e.g. after a radius change)")
    p.add_argument("--follow", action="store_true", help="build each split day as soon as its SONIC is downloaded")
    p.add_argument("--first")
    p.add_argument("--last")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("compact", help="compact files with the background, from the frame arrays (model inputs)")
    p.add_argument("--split", default=str(CONFIGS / "splits.json"))
    p.add_argument("--days", nargs="*")
    p.add_argument("--first")
    p.add_argument("--last")
    p.add_argument("--workers", type=int, default=6)
    p.set_defaults(func=cmd_compact)

    p = sub.add_parser("features", help="hand-made features of every second, from the compact files (no test days)")
    p.add_argument("--split", default=str(CONFIGS / "splits.json"))
    p.add_argument("--days", nargs="*")
    p.add_argument("--first")
    p.add_argument("--last")
    p.add_argument("--workers", type=int, default=5)
    p.set_defaults(func=cmd_features)

    p = sub.add_parser("build-extra", help="labels, compact files and features of the extra hours (resumes)")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--no-features", action="store_true")
    p.set_defaults(func=cmd_build_extra)

    p = sub.add_parser("ordinary", help="hours without propeller, for training only: choose, download, build")
    p.add_argument("what", choices=["list", "download", "build"])
    p.add_argument("--max-gb", type=float, help="stop after this much traffic")
    p.add_argument("--workers", type=int, default=6)
    p.set_defaults(func=cmd_ordinary)

    p = sub.add_parser("signs", help="visible signs of every passage: direction, tonal line (never test days)")
    p.add_argument("--workers", type=int, default=6)
    p.set_defaults(func=cmd_signs)

    p = sub.add_parser(
        "wide", help="finer inputs of the CNN: vlf, lf1 (1 Hz), dir (maps), air (distances); never test days"
    )
    p.add_argument("blocks", nargs="+", choices=["vlf", "lf1", "dir", "air"])
    p.add_argument("--workers", type=int, default=6)
    p.set_defaults(func=cmd_wide)

    p = sub.add_parser("tonal", help="inputs made from the 1 Hz block: lines, comb (harmonics), log (frequencies)")
    p.add_argument("blocks", nargs="+", choices=["lines", "comb", "log", "log1"])
    p.set_defaults(func=cmd_tonal)

    p = sub.add_parser("packs", help="CNN inputs of the fold days and extra training days (never test days)")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--fold-days-only", action="store_true", help="only the fold days (extra hours not built yet)")
    p.set_defaults(func=cmd_packs)

    p = sub.add_parser("cnn", help="train the CNN of each config on the five folds (GPU, Kuma); keeps detections")
    p.add_argument("configs", nargs="+")
    p.add_argument("--folds", type=int, nargs="*", help="only these folds (a timing test)")
    p.add_argument("--epochs", type=int, help="override the number of passes (a timing test)")
    p.set_defaults(func=cmd_cnn)

    p = sub.add_parser("detect", help="probabilities of the final model, every second of the given station-days")
    p.add_argument("station_days", nargs="+", type=_station_day, help="like ACRAS1-8/2025-11-21; never a test day")
    p.add_argument("--out", type=Path, required=True, help="file to write: .parquet or .csv")
    p.set_defaults(func=cmd_detect)

    p = sub.add_parser("second-stage", help="train and score a second stage on saved detections (laptop)")
    p.add_argument("configs", nargs="+")
    p.set_defaults(func=cmd_second_stage)

    p = sub.add_parser("score", help="record runs trained elsewhere (the CNN) from their saved detections")
    p.add_argument("configs", nargs="+")
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("run", help="train and score runs on the five folds, in order (names or TOML files)")
    p.add_argument("configs", nargs="+")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("rescore", help="score every run of the results table again from its saved detections")
    p.set_defaults(func=cmd_rescore)

    p = sub.add_parser("errors", help="what a run misses and its false alarms, on the validation days")
    p.add_argument("name")
    p.add_argument("--rate", type=float, default=5.0, help="false alarms per station-day")
    p.set_defaults(func=cmd_errors)

    p = sub.add_parser("compare", help="a change against its base, seed by seed and on average (keep rule)")
    p.add_argument("runs", nargs="+", help="runs of the change, one per seed")
    p.add_argument("--to", nargs="+", required=True, help="runs of the base, same seeds in the same order")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("curves", help="detection curves of several runs on one graph")
    p.add_argument("names", nargs="+", help="runs drawn in colour")
    p.add_argument("--others", nargs="*", help="runs drawn in grey")
    p.add_argument("--out")
    p.add_argument("--pooled", action="store_true", help="one curve for both stations together")
    p.set_defaults(func=cmd_curves)

    p = sub.add_parser("final", help="the final model on the 12 test days, once (inputs, freeze, check, detect, score)")
    p.add_argument("what", choices=["inputs", "freeze", "check", "detect", "score"])
    p.set_defaults(func=cmd_final)

    p = sub.add_parser("report", help="Markdown summary of feasibility, chosen days, build and D3 inputs")
    p.add_argument("--out", default="results/data_summary_v2.md")
    p.add_argument("--no-d3", action="store_true", help="skip the statistics that read the frame arrays")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("audit", help="aircraft class table and full-period passage list (after feasibility)")
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("audibility", help="line excess vs distance around propeller passages (training days)")
    p.set_defaults(func=cmd_audibility)

    p = sub.add_parser("status", help="overview: running processes, chain steps, download progress, built days")
    p.set_defaults(func=cmd_status)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
