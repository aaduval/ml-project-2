# Data run — runbook

How to run both pipelines, from the download of the data to the use of the trained models. The two approaches share one environment (`uv sync`), but no data
file: each one downloads and prepares its own, with a personal API key.

- [Part 1. First approach](#part-1-first-approach-acras-v1): package `acras_v1`, command `acras-v1`, data in `data/` (`ACRAS_DATA_DIR`). Sections 1 to 6.
- [Part 2. Second approach](#part-2-second-approach-acras-v2): package `acras_v2`, command `acras-v2`, data in `data/v2/` (`ACRAS_V2_DATA_DIR`). Sections 2.0 to 2.10.

Why each step is done this way: the [rulings](../report/5_decisions.md), R1 to R58 for part 1 and R59 to R92 for part 2. Words:
[Terms](../report/6_results_guide.md#terms) in the root README.

# Part 1. First approach (acras-v1)

How to download and preprocess the ACRAS dataset on a laptop (plan Task 19): download (§3),
quality gate (§4), preprocessing into labelled training windows (§5), data summary (§6).
Model training is in the section "Running the code" of the root README (`acras-v1 cv`, `acras-v1 train-final`) and, for the cluster, in `scripts/kuma/`.

## Rules

- **Your own key.** Credentials are personal (terms of use). Never share the key or the downloaded data.
- **Not in a cloud folder.** Clone outside Desktop/Documents/iCloud/Dropbox — the data must not be uploaded.
- **Nothing in git.** `data/`, `.env` and `logs/` are gitignored; keep it that way.
- **Everything that needs data runs on this laptop** (download, labels, dataset, training, evaluation): data files are copied nowhere else than to the private folder of the project on the EPFL cluster (R50).
- **One download at a time per key.** Don't run two `acras-v1 download-*` commands in parallel with the same key.

## 1. Setup (once)

```bash
git clone https://github.com/aaduval/ml-project-2.git ~/Developer/ml-project-2
cd ~/Developer/ml-project-2
curl -LsSf https://astral.sh/uv/install.sh | sh   # if uv is missing
uv sync
printf 'ACRAS_API_KEY=<your key>\n' > .env
uv run pytest -q                                  # expect all tests to pass (on Windows, test_presence_is_cached_per_station_day_outside_data fails: it moves a file time by 1 ns)
```

Disk: ≈ 20 GB free needed. Check `df -h .`.

## 2. Dress rehearsal (≈ 5 min)

```bash
uv run acras-v1 download-flights --start 2025-08-13 --end 2025-08-14
uv run acras-v1 build-passes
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
  uv run acras-v1 download-flights --start "$1" --end "$2" && uv run acras-v1 download-meteo --start "$1" --end "$2" || exit 1
done
uv run acras-v1 build-passes && uv run acras-v1 plan-slots && uv run acras-v1 download-sound && uv run acras-v1 download-eval
' 2>&1 | tee -a logs/download.log
```

What it does: flights + meteo for the study weeks (`study_weeks_summer`, `study_weeks_winter`), the eval days
and the robustness days (`eval_days`, `robustness_days`; all in `src/acras_v1/config.py`; ≈ 5–8 GB transfer), then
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
uv run acras-v1 quality; echo "exit $?"        # quality gate on eval/validation days
```

- `quality` exit 0: done.
- `quality` exit 1: it lists eval/validation station-days that are faulty (Tannay electrical fault, still fading
  Jul–Sep 2026) or incomplete. Follow plan Task 19 step 3 (replace the day in `src/acras_v1/config.py`, rerun
  `uv run acras-v1 download-eval && uv run acras-v1 quality`), and tell the team which days changed — one person
  commits the config change. A replacement eval day must be at least one full day away from any study week: a
  sound slot crossing midnight into an eval day aborts `build-dataset` by design.
- `quality` exit 1 listing only the unreplaceable val station-days of rulings R34 and R35 (mostly ACRAS1-8
  summer val days): expected with the current config, continue to §5. Anything else on the list: stop.

## 5. Preprocessing (after `quality` passes)

Turns the downloaded data into labelled training windows. Runs locally, no API calls; roughly 1–3 h (`calibrate` and `build-dataset` dominate; `calibrate` logs a progress line every 25 passes per station).

```bash
caffeinate -i bash -c '
uv run acras-v1 calibrate && uv run acras-v1 label && uv run acras-v1 noise-maps && uv run acras-v1 calibrate && uv run acras-v1 label && uv run acras-v1 build-dataset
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
| `build-dataset` | `uv run python -c "import numpy as np, collections; from acras_v1.config import CFG; c=collections.Counter(); [c.update((p.parent.name, int(l)) for l in np.load(p)['label']) for p in (CFG.data_dir()/'processed/windows').glob('*/*.npz')]; print(sorted(c.items()))"` | `(station, label)` counts (0 none, 1 propeller, 2 jet/heli): per station none ≈ 5× and jet/heli ≤ 2× propeller; ≥ 3 000 propeller windows in total | fewer → more study days needed (plan Task 19) |

Every command can be rerun; `calibrate` must be rerun (and then `label` onwards) if flights or sound change.

**Changing a label radius or the cut-off** (`core_km`, `outer_km`, `ground_outer_km`, `elev_cutoff_deg`; ruling R43 did) needs
this full rerun, then cross-validation again. `calibrate` is part of it because the "audible" check
(`data/interim/inaudible.parquet`) must cover every propeller pass inside the new core. Move the old tables
aside first: `cv` and `transfer` merge new folds into an existing table, so old folds would mix with new ones.

```bash
mkdir -p results/old && mv results/cv_*.csv results/transfer_*.csv results/old/ 2>/dev/null
caffeinate -i bash -c '
uv run acras-v1 calibrate && uv run acras-v1 label && uv run acras-v1 noise-maps && uv run acras-v1 calibrate && uv run acras-v1 label && uv run acras-v1 build-dataset
' 2>&1 | tee -a logs/preprocess.log
```

then `uv run acras-v1 cv --model <kind>` (and `transfer`) as in plan Task 18. `plan-slots` and the sound
download do not change: slots use their own radii (`slot_prop_km`, `slot_other_km`).

## 6. Data summary

Write the aggregate numbers from §4 and §5 (passes per station, `delta_s`, label counts, windows per station and label,
days replaced by the quality gate) to `report/4_data_and_preprocessing.md`, commit it on your own branch and open a PR
into `development`. Never commit data files.

## Known limits

- A malformed `Retry-After` header or a response cut inside a multi-byte character can still end a command
  with a traceback. Rare; rerunning the same command resumes.
- If `download-flights` is rerun after `build-passes`, rerun `build-passes` before `plan-slots`.

# Part 2. Second approach (acras-v2)

How to download the data, build the labels and the inputs, train, score and use the detector of the second approach. The plan behind these steps is in
[`report/2_what_worked_what_failed.md`](../report/2_what_worked_what_failed.md).

The steps were run on one laptop, one after the other as the project grew. Nobody has run them again in one go from an empty data folder.

## 2.0 Rules

- **Your own key.** The API key is personal (terms of use). Never share the key or the downloaded data.
- **Nothing in git.** `.env` and everything under `data/` are git-ignored; keep it that way.
- **One download at a time.** Two at once were refused (HTTP 429), even far under the limit of 60 requests per minute. A single one, at most one
  request every 1.1 s, never was.
- **Raw sound stays on the laptop.** The eight microphones can hear voices.
- **The 12 test days are used up.** They were scored once (entry 54) and no choice may follow from them. They are in `src/acras_v2/resources/test_days.json`. The commands `features`, `packs`, `wide` and `detect`
  leave them out or refuse them.
- **The days are already chosen.** Do not run `select-days` or `add-fold-days` again: they write over the files in git.

## 2.1 Setup (once)

```bash
git clone https://github.com/aaduval/ml-project-2.git && cd ml-project-2
uv sync                               # Python 3.12, dependencies from uv.lock, the same environment as part 1
cp .env.example .env                  # then write your key after ACRAS_API_KEY=
uv run acras-v2 --help                # one command per step
uv run pytest tests/v2                # no network needed
# tables of aircraft types, ICAO Doc 8643 and OpenSky: every label needs them
uv run acras-v2 download tables
```

- **Type tables:** they go to `data/v2/tables/`. Their licences forbid sharing them; cite Schäfer et al., "Bringing up OpenSky", IPSN 2014.
- **Data folder:** `data/v2/`. To put it elsewhere, set `ACRAS_V2_DATA_DIR`.
- **Disk:** plan 120 GB. The 60 days chosen first take about 41 GB (11 GB of replies, 30 GB of frame arrays), the extra hours about 32 GB, the `packs`
  10 GB and the `wide` inputs 43 GB.
- **Windows:** for long runs write `uv run python -m acras_v2.cli` in place of `uv run acras-v2`. The installed command blocks `uv add`
  while it runs.

## 2.2 Try it on one day

```bash
uv run acras-v2 download meteo --days 2025-11-21
uv run acras-v2 download flights --days 2025-11-20 2025-11-21     # the labels also read the last hour of the day before
uv run acras-v2 download sonic --days 2025-11-21                  # about 2 min for both stations
uv run acras-v2 build --days 2025-11-21                           # frame arrays, labels, passages
uv run acras-v2 compact --days 2025-11-21
```

The labels are in `data/v2/labels_elev5/<station>/`.

## 2.3 Download

```bash
uv run acras-v2 download stage1                                   # weather and flights of the whole period, about 4 h
uv run python -I scripts/analysis/v2/api_first_look.py coverage   # were the stations recording? 10 s at noon of each day
uv run acras-v2 feasibility                                       # passages, aircraft and weather per day
uv run acras-v2 download sonic --split src/acras_v2/resources/splits.json   # sound of the chosen days, about 2 min per day
uv run acras-v2 download extra --with-noon-gaps --dry-run         # extra hours: number and traffic, no download
uv run acras-v2 download extra --with-noon-gaps                   # hours with a propeller, more than 150 GB of traffic
uv run acras-v2 download extra --with-noon-gaps --helicopters     # hours with a helicopter, about 19 GB more
```

- **Every command resumes.** Each reply is written to a temporary file, then renamed: a file is complete or absent. Run the same command
  again after a stop; nothing is downloaded twice.
- **Extra hours** are the hours with a propeller passage on the other days, with the 10 minutes before (the background needs them) and one
  minute after. They are used for training only. `--pistons-only` takes the hours with a piston first (36 GB). Days next to a test day are
  left out.
- **The traffic is about 7 times the size on disk,** because the API does not compress its replies: one station-hour is about 25 MB.

## 2.4 Checks

```bash
uv run acras-v2 status                  # what is downloaded, what is built
```

There is no separate command for the quality of the sound. The checks are in the build:

| Check | Rule | Where |
|---|---|---|
| Faulty station-days | Tannay on 2026-04-02, 04-03, 04-05 and 04-07, Sauverny from 2025-06-16 to 06-29: left out by name | `EXCLUDED_STATION_DAYS` in `src/acras_v2/config.py` |
| Faulty extra hour | median level from 400 to 800 Hz above -87 dB: hour dropped | `src/acras_v2/extra_build.py` |
| Silent microphone | median level from 40 to 500 Hz under -105 dB: hour dropped | same |
| Hour without sound | not stored | same |
| Missing second | marked invalid; a window that holds one gets no detection | `src/acras_v2/frames.py` |
| Hole in the flight data | 10 min or more without any aircraft between 05:00 and 21:00 UTC: don't-care | `src/acras_v2/labels.py` |

## 2.5 Labels and inputs

```bash
uv run acras-v2 build                   # frame arrays and labels of the chosen days (5 km, at least 5°)
uv run acras-v2 compact                 # 1 byte per value, background of the past 10 min
uv run acras-v2 build-extra --no-features   # labels and compact files of the extra hours
uv run acras-v2 packs                   # 5 Hz bands and direction numbers (10 GB)
uv run acras-v2 wide lf1 dir            # 1 Hz spectrogram, direction maps
uv run acras-v2 wide air                # distance of the aircraft: used in training, never an input
uv run acras-v2 tonal log               # bands that grow by 2%, made from the 1 Hz files
uv run acras-v2 features                # the 37 features, for LightGBM only
```

What to expect (aggregate numbers of our build):

| Stage | Number |
|---|---|
| `build`, the 60 days chosen first | 120 station-days; their share of valid sound is in [`report/4_data_and_preprocessing.md`](../report/4_data_and_preprocessing.md) |
| `build-extra`, hours with a propeller or a helicopter | 7,368 hours downloaded, 6,844 kept, 471 without sound, 53 faulty (28 min with 6 processes) |
| `packs` | 32.1 million seconds |
| Scored passages on the 61 validation days | 1,422: 331 pistons and 1,091 turboprops |

Changing a radius or a label rule only needs `build --labels-only`, then the steps after it.

**Inputs of experiments that were not kept:** `wide vlf` (0 to 40 Hz), `tonal lines comb log1` (lines, families of harmonics, bands of 1%), `signs` (visible signs of each
passage), and `ordinary list`, `ordinary download`, `ordinary build` (hours without any propeller, about 35 GB of traffic).

## 2.6 Train and score

The settings of a run are in `src/acras_v2/resources/runs/<name>.toml`. A name is used once: `run` and `score` refuse a name that is already in
`artifacts/tables/v2/runs.csv`, as the ones below are. For a new run, copy a file under a new name and change one thing.

**LightGBM and the other simple models** train on the laptop:

```bash
uv run acras-v2 run lightgbm_61days     # 7 min for the five folds
```

**The networks** train on Kuma, the GPU cluster of EPFL, and are scored on the laptop:

```bash
dir=$(bash scripts/kuma/v2/push_code.sh)      # committed code, in a folder named after the commit
ssh kuma "cd $dir && sbatch scripts/kuma/v2/cnn.sbatch tcn_big64"
# copy data/runs/tcn_big64 from the scratch folder back to data/v2/runs/, then:
uv run acras-v2 score tcn_big64               # writes its line in runs.csv
```

- **Access:** through the EPFL network or VPN, with `kuma` as a name in your ssh settings. Heavy work goes through Slurm, never on the login nodes.
- **Paths:** `scripts/kuma/v2/env.sh`, `push_code.sh` and the `.sbatch` files hold the scratch folder of one account. Write yours in its place. Files there are deleted
  after 30 days.
- **Environment:** installed once from the login node with `uv sync --frozen`, after `source scripts/kuma/v2/env.sh`. `setup.sbatch` checks that it sees the GPU. The nodes have
  CUDA 12.6, so PyTorch must be a build for that version.
- **Data to copy there first:** the `packs` and the `wide` blocks that the run reads (about 12 GB at 5 Hz, 32 GB more at 1 Hz). `tonal.sbatch` makes the 2% bands on
  Kuma from the 1 Hz files.
- **GPU:** the jobs ask for `mig24gb`, a part of an H100 (2 of its 7 compute units, 24 GB). A run with the 1 Hz spectrogram as input needs a whole GPU: `sbatch -p l40s ...`.
- **Time for five folds:** 20 min for the first window CNN (`cnn_61days`), 44 min for `cnn_1hz`, about 5 h 20 min for `tcn_big64` and `cnn_recipe64_maps`.
  One job per fold is faster: `for k in 0 1 2 3 4; do sbatch ... --folds $k; done`.

**Compare and look:**

```bash
uv run acras-v2 compare tcn_big64 tcn_big64_seed1 --to tcn_recipe64 tcn_recipe64_seed1   # the keep rule, seed by seed
uv run acras-v2 errors tcn_big64                                                         # what it misses, its false alarms
uv run acras-v2 curves tcn_big64 cnn_61days lightgbm_61days --out curves.png             # one panel per station
```

Without `--out`, `curves` writes `artifacts/figures/v2/detection_curves.png`.

## 2.7 Use the final model

```bash
# its score on the validation days; needs the saved detections of the four runs
uv run python scripts/analysis/v2/mix_and_smooth.py tcn_big64+tcn_big64_seed1+cnn_recipe64_maps+cnn_recipe64_maps_seed1
# its probabilities, one per second: .parquet or .csv, columns station, t, probability
uv run acras-v2 detect ACRAS1-8/2025-11-21 --out detections.parquet
```

The 12 test days were scored once with `acras-v2 final inputs`, `freeze`, `check`, `detect` and `score`, in this order (on Kuma: `scripts/kuma/v2/final.sbatch`). `score` refuses a second run: its result,
`artifacts/tables/v2/test_days/final_test.json`, is in git. `uv run python scripts/analysis/v2/final_curves.py` draws its two figures from the saved counts.

The weights are in [`artifacts/models/v2_final_model/`](../artifacts/models/v2_final_model/). `detect` reads the inputs of §2.5 (`packs`, `wide dir`, `tonal log`), so the day must be
built first.

## 2.8 Make the tables and figures of the report

None of these commands trains anything. They read the saved detections and counts of the runs (`data/v2/runs/`).

```bash
uv run python scripts/analysis/v2/report_tables.py                  # the tables of artifacts/tables/v2/ (not runs.csv), the figures v2_*.png
uv run python scripts/analysis/v2/report_tables.py curves figures   # or only some parts of it
uv run python scripts/analysis/v2/steps_on_common_days.py           # from the first approach to the final model on the same 26 days, about 5 min
```

The last one writes `artifacts/tables/v2/compare_approaches/steps.csv` and `report/figures/v1_to_v2_steps_same_days.png`. It also needs the probabilities of the first approach's CNN
on these days (`data/v2/runs/first_cnn/`).

## 2.9 Data summary

```bash
uv run acras-v2 report                  # writes results/data_summary_v2.md
```

The file holds aggregate numbers only and is not in git. Its numbers are then copied by hand into the part of [`report/4_data_and_preprocessing.md`](../report/4_data_and_preprocessing.md) about
the second approach: the command does not write there, so that it cannot erase the rest of that page. Run `uv run acras-v2 audibility` before it, for the section on how far a
propeller stands out.

## 2.10 Known limits

- The detector does not run live: `detect` reads files prepared from whole hours of sound.
- `detect` gives no alarm, and its probability is too high as a chance of a propeller. The thresholds of each fold and the correction of the average are in
  `artifacts/tables/v2/test_days/final_model.json`.
- On a day that is not a validation day, the five folds of each run are averaged. This form has not been scored.
- A few training files are older than the rule that would drop them: see
  [`report/2_what_worked_what_failed.md`](../report/2_what_worked_what_failed.md#known-flaws-in-the-training-files-and-the-training).
