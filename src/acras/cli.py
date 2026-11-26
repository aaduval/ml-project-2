"""Command-line entry point; later tasks add subcommands."""

import argparse
import logging
from datetime import UTC, date, datetime
from typing import Any

from acras.config import CFG, Config, api_key

log = logging.getLogger(__name__)


def _day_ts(text: str) -> int:
    return int(datetime.fromisoformat(text).replace(tzinfo=UTC).timestamp())


def _cmd_download_flights(args: argparse.Namespace, cfg: Config, client: Any = None) -> int:
    from acras.api import ApiClient
    from acras.flights import download_flights

    start, end = _day_ts(args.start), _day_ts(args.end)
    if end <= start:
        raise SystemExit("--end must be after --start (end is exclusive)")
    client = client or ApiClient(api_key())
    n = download_flights(client, start, end, cfg)
    log.info("downloaded %d hour(s)", n)
    return 0


def _cmd_download_meteo(args: argparse.Namespace, cfg: Config, client: Any = None) -> int:
    from acras.api import ApiClient
    from acras.meteo import download_meteo

    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    if end <= start:
        raise SystemExit("--end must be after --start (end is exclusive)")
    client = client or ApiClient(api_key())
    n = download_meteo(client, start, end, cfg)
    log.info("downloaded %d day(s)", n)
    return 0


def _cmd_build_passes(args: argparse.Namespace, cfg: Config) -> int:
    from acras.flights import build_passes, load_tracks, passes_path

    tracks = load_tracks(cfg, 0, 2**40)
    passes = build_passes(tracks, cfg)
    path = passes_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    passes.to_parquet(path, index=False)
    log.info("wrote %d passes to %s", len(passes), path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="acras", description="Propeller aircraft detection from ACRAS stations."
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")
    dl = sub.add_parser("download-flights", help="Download flights in hourly batches.")
    dl.add_argument("--start", required=True, help="first day, YYYY-MM-DD (UTC)")
    dl.add_argument("--end", required=True, help="end day YYYY-MM-DD, exclusive")
    dm = sub.add_parser("download-meteo", help="Download meteo grid, one file per day.")
    dm.add_argument("--start", required=True, help="first day, YYYY-MM-DD (UTC)")
    dm.add_argument("--end", required=True, help="end day YYYY-MM-DD, exclusive")
    sub.add_parser("build-passes", help="Build per-station passes from stored tracks.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2
    logging.basicConfig(level=logging.INFO)
    if args.command == "download-flights":
        return _cmd_download_flights(args, CFG)
    if args.command == "download-meteo":
        return _cmd_download_meteo(args, CFG)
    if args.command == "build-passes":
        return _cmd_build_passes(args, CFG)
    return 0
