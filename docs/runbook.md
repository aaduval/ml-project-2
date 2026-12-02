# Data run — runbook

How to download and preprocess the ACRAS dataset on a laptop (plan Task 19): download (§3),
quality gate (§4), preprocessing into labelled training windows (§5), data summary (§6).
Model training is not covered yet.

## Rules

- **Your own key.** Credentials are personal (terms of use). Never share the key or the downloaded data.
- **Not in a cloud folder.** Clone outside Desktop/Documents/iCloud/Dropbox — the data must not be uploaded.
- **Nothing in git.** `data/`, `.env` and `logs/` are gitignored; keep it that way.
- **Everything that needs data runs on this laptop** (download, labels, dataset, training, evaluation): data files are never copied to another machine.
- **One download at a time per key.** Don't run two `acras download-*` commands in parallel with the same key.

## 1. Setup (once)

```bash
git clone -b aaduval/ml-pipeline https://github.com/aaduval/ml-project-2.git ~/Developer/ml-project-2
# already cloned from aaduval/foundation? → git fetch && git checkout aaduval/ml-pipeline && uv sync
cd ~/Developer/ml-project-2
curl -LsSf https://astral.sh/uv/install.sh | sh   # if uv is missing
uv sync
printf 'ACRAS_API_KEY=<your key>\n' > .env
uv run pytest -q                                  # expect all tests to pass
```

Disk: ≈ 20 GB free needed. Check `df -h .`.

## 2. Dress rehearsal (≈ 5 min)

```bash
uv run acras download-flights --start 2025-08-13 --end 2025-08-14
uv run acras build-passes
duckdb -c "SELECT station, count(*) FROM 'data/interim/passes.parquet' WHERE cls='PROP' AND airborne AND min_slant_km<=3 GROUP BY 1"
```

(`brew install duckdb` if the command is missing.) Expect a handful of PROP passes per station (≈ 8–10 per day over both stations).
`data/raw/flights/_done.txt` should have 24 lines. If anything fails here, stop and report.

## 3. Overnight download (several hours)

Plug the laptop in. `caffeinate -i` keeps it awake; the log goes to `logs/download.log`.

```bash
mkdir -p logs
caffeinate -i bash -c '
set -o pipefail
for r in "2025-06-16 2025-06-30" "2025-07-07 2025-07-14" "2025-07-21 2025-09-01" "2026-07-13 2026-07-27" \
         "2026-08-03 2026-08-17" \
         "2025-10-13 2025-10-20" "2025-11-10 2025-11-17" "2025-11-24 2025-12-01" "2025-12-08 2025-12-15" \
         "2025-12-22 2026-02-16" "2026-03-16 2026-03-23" \
         "2025-07-02 2025-07-03" "2025-07-19 2025-07-20" "2025-12-16 2025-12-17" "2026-02-21 2026-02-22" \
         "2026-07-29 2026-07-30" "2026-08-01 2026-08-02"; do
  set -- $r
  uv run acras download-flights --start "$1" --end "$2" && uv run acras download-meteo --start "$1" --end "$2" || exit 1
done
uv run acras build-passes && uv run acras plan-slots && uv run acras download-sound && uv run acras download-eval
' 2>&1 | tee -a logs/download.log
```

What it does: flights + meteo for the study weeks (`study_weeks_summer`, `study_weeks_winter`), the eval days
and the robustness days (`eval_days`, `robustness_days`; all in `src/acras/config.py`; ≈ 5–8 GB transfer), then
passes, slot planning (refuses to run if any study day's flights are incomplete), the planned sound slots, and
the eval, robustness and validation days of sound. Sound on disk ≈ 14–16 GB. After pulling a change to those
day lists, run this block again: only the new days are fetched. The ranges above are end-exclusive and must
cover every study week and every eval and robustness day.

**Every command resumes.** If the chain stops (a unit failed, the laptop slept, a traceback), run the same
block again: finished hours/days/slots are skipped. A command exits 1 when some units failed after
retries — rerunning retries only those. A `401`/`403` (bad key) stops immediately: check `.env`.

## 4. Morning checks

```bash
grep -c " ERROR " logs/download.log        # failed units (0 is ideal; rerun step 3 if not)
du -sh data/raw/*                           # flights, meteo, sound sizes
uv run acras quality; echo "exit $?"        # quality gate on eval/validation days
```

- `quality` exit 0: done.
- `quality` exit 1: it lists eval/validation station-days that are faulty (Tannay electrical fault, still fading
  Jul–Sep 2026) or incomplete. Follow plan Task 19 step 3 (replace the day in `src/acras/config.py`, rerun
  `uv run acras download-eval && uv run acras quality`), and tell the team which days changed — one person
  commits the config change. A replacement eval day must be at least one full day away from any study week: a
  sound slot crossing midnight into an eval day aborts `build-dataset` by design.
- `quality` exit 1 listing only the unreplaceable val station-days of rulings R34 and R35 (mostly ACRAS1-8
  summer val days): expected with the current config, continue to §5. Anything else on the list: stop.

## 5. Preprocessing (after `quality` passes)

Turns the downloaded data into labelled training windows. Needs the `aaduval/ml-pipeline` code
(`git pull` it first, then `uv sync`). Runs locally, no API calls; roughly 1–3 h (`calibrate` and `build-dataset` dominate; `calibrate` logs a progress line every 25 passes per station).

```bash
caffeinate -i bash -c '
uv run acras calibrate && uv run acras label && uv run acras noise-maps && uv run acras calibrate && uv run acras label && uv run acras build-dataset
' 2>&1 | tee -a logs/preprocess.log
```

`label` runs twice on purpose: the first pass gives the "nothing flying" seconds that `noise-maps` learns each
station's usual noise directions from; the second pass uses those maps to mark seconds with an untracked
aircraft overhead as "unsure". `calibrate` runs twice for the same reason: its "audible" check leaves out
seconds whose direction falls on a noise-map background source, so it runs again once the maps exist (the
sound delay it fits does not change between the two runs).

Check after the run (aggregate numbers only — fine to share with the team):

| Stage | Check | Expected | If not |
|---|---|---|---|
| `calibrate` | `cat data/interim/calibration.json` | `delta_s` per station between −4 and +1 s, `n_passes` ≥ 50, `fallback` false | stop and report: labels would be shifted |
| `label` | `duckdb -c "SELECT regexp_extract(filename,'labels/([^/]+)/',1) AS station, label, count(*) FROM read_parquet('data/interim/labels/*/*.parquet', filename=true) GROUP BY ALL ORDER BY ALL"` | per station: labels 0 none, 1 propeller, 2 jet/heli, 3 unsure; propeller > 0; unsure share higher at ACRAS2-8 | stop and report |
| `noise-maps` | `ls data/interim/noise_maps/` | 4 files (2 stations × summer/winter) | a missing file means no "overhead" check for that station-season |
| `build-dataset` | `uv run python -c "import numpy as np, collections; from acras.config import CFG; c=collections.Counter(); [c.update((p.parent.name, int(l)) for l in np.load(p)['label']) for p in (CFG.data_dir()/'processed/windows').glob('*/*.npz')]; print(sorted(c.items()))"` | `(station, label)` counts (0 none, 1 propeller, 2 jet/heli): per station none ≈ 5× and jet/heli ≤ 2× propeller; ≥ 3 000 propeller windows in total | fewer → more study days needed (plan Task 19) |

Every command can be rerun; `calibrate` must be rerun (and then `label` onwards) if flights or sound change.

**Changing a label radius or the cut-off** (`core_km`, `outer_km`, `ground_outer_km`, `elev_cutoff_deg`; ruling R43 did) needs
this full rerun, then cross-validation again. `calibrate` is part of it because the "audible" check
(`data/interim/inaudible.parquet`) must cover every propeller pass inside the new core. Move the old tables
aside first: `cv` and `transfer` merge new folds into an existing table, so old folds would mix with new ones.

```bash
mkdir -p results/old && mv results/cv_*.csv results/transfer_*.csv results/old/ 2>/dev/null
caffeinate -i bash -c '
uv run acras calibrate && uv run acras label && uv run acras noise-maps && uv run acras calibrate && uv run acras label && uv run acras build-dataset
' 2>&1 | tee -a logs/preprocess.log
```

then `uv run acras cv --model <kind>` (and `transfer`) as in plan Task 18. `plan-slots` and the sound
download do not change: slots use their own radii (`slot_prop_km`, `slot_other_km`).

## 6. Data summary

Write the aggregate numbers from §4 and §5 (passes per station, `delta_s`, label counts, windows per station and label,
days replaced by the quality gate) to `report/data_summary.md`, commit it on your own branch and open a PR
into `development`. Never commit data files.

## Known limits

- A malformed `Retry-After` header or a response cut inside a multi-byte character can still end a command
  with a traceback. Rare; rerunning the same command resumes.
- If `download-flights` is rerun after `build-passes`, rerun `build-passes` before `plan-slots`.
