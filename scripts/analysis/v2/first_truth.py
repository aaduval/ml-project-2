"""Truth table of the first approach (passes in sound time) on the new days, from the raw flight cache and its own code.

    python scripts/analysis/v2/first_truth.py . 2025-09-18 2025-09-20 ...

Writes data/v2/derived/first_truth/<day>.parquet (git-ignored: holds aircraft addresses). Same steps as `truth_for_day` in
that repo: 1 s tracks from the hour before the day, the day's noon temperature, delay offset -1.0 s at both stations.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from acras_v2.api import RawCache, day_start, stations
from acras_v2.config import DERIVED
from acras_v2.meteo import at_seconds, grid_table, station_series

OUT = DERIVED / "first_truth"
DELTA_S = -1.0  # fitted by the first approach at both stations (data/interim/calibration.json, data summary)


def one(job: tuple[str, str]) -> str:
    repo, day = job
    path = OUT / f"{day}.parquet"
    if path.exists():
        return f"{day} already here"
    sys.path.insert(0, str(Path(repo) / "src"))
    from acras_v1.config import CFG
    from acras_v1.evaluate import truth_passes
    from acras_v1.flights import _resolve_types, build_passes, reduce_flight_batch
    from acras_v1.geometry import interpolate_tracks

    cache, d = RawCache(), date.fromisoformat(day)
    t0 = int(day_start(d).timestamp())
    hours = [(d - timedelta(days=1), 23)] + [(d, h) for h in range(24)]
    parts = [reduce_flight_batch(RawCache.read_json(cache.flights(x, h)), CFG) for x, h in hours if
             cache.flights(x, h).exists()]  # fmt: skip
    tracks = pd.concat([p for p in parts if len(p)], ignore_index=True)
    tracks = _resolve_types(tracks.drop_duplicates(["icao24", "ts"]).sort_values(["icao24", "ts"], ignore_index=True))
    passes, one_s, grid, out = build_passes(tracks, CFG), interpolate_tracks(tracks, CFG.pass_gap_s), None, []
    grid = grid_table(cache, d)
    for name, st in stations(cache).items():
        series = station_series(grid, st["latitude"], st["longitude"])
        temp = float(at_seconds(series, "temperature_2m", [t0 + 43_200.0], CFG.default_temp_c)[0])
        out.append(truth_passes(passes, one_s, CFG.stations[name], temp, DELTA_S, CFG))
    truth = pd.concat([x for x in out if len(x)], ignore_index=True)
    truth = truth[(truth["arr_end"] >= t0) & (truth["arr_start"] < t0 + 86_400)]
    OUT.mkdir(parents=True, exist_ok=True)
    truth.to_parquet(path, index=False)
    return f"{day}: {len(truth)} passes, {int(truth['core'].sum())} core propeller"


if __name__ == "__main__":
    repo, days = sys.argv[1], sys.argv[2:]
    with ProcessPoolExecutor(3) as pool:
        for line in pool.map(one, [(repo, d) for d in days]):
            print(line, flush=True)
