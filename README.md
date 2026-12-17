# Hearing propellers: detecting propeller aircraft with acoustic stations near Geneva airport

EPFL CS-433 Machine Learning, project 2 (ML4Science), by Anthonin Duval, Balthazar Bolze and Jaafar Filali, with IAV Sàrl (ACRAS project, with armasuisse).

**Task.** Two stations of eight microphones, at Sauverny (ACRAS1-8) and Tannay (ACRAS2-8), record sound all day. At every second and for each station, the detector gives the probability that a
propeller aircraft (turboprop or piston) is within 5 km. The labels come from ADS-B flight tracks.

**Result.** On 12 whole days kept closed until the model was frozen, the final model finds **86 %** of the 210 propeller passages at 1.6 false alarms per station-day. Its score, the mean share of
passages found at 1, 2, 5, 10 and 20 false alarms per station-day, is **0.889** (95 % interval 0.812 to 0.939).

The report is [`report/propeller-aircraft-detection-report.pdf`](report/propeller-aircraft-detection-report.pdf). This repository holds the code, the trained models, the result tables and the record of the experiments.

Contents: [The project in short](#the-project-in-short) · [The story in six figures](#the-story-in-six-figures) · [Where to find what](#where-to-find-what) · [How to start](#how-to-start) ·
[The pipeline, step by step](#the-pipeline-step-by-step) · [Data](#data) · [External resources](#external-resources)

## The project in short

We went through two approaches to the same task.

1. **First approach** (package `acras_v1`): sound downloaded around the flight passes of 29 study weeks, boosted trees as a baseline, then a small CNN on 20 s
   windows. The CNN finds 81 % of the passes of 4 held-out days at 0.6 false alarms per hour. Then it reached a ceiling: averaging two models, a network with
   memory and training on its own false alarms all looked better on validation days and gave no provable gain on the test folds (+0.009, +0.006, +0.002).
2. **Second approach** (package `acras_v2`): after the first of these three failures we started again from the raw data, while the two other attempts were carried through:
   whole days, at least twice as many passages at the same elevation, lower aircraft too, other negatives, another preprocessing, and a new way to compare experiments. The network of the
   first approach, trained this new way, already brings half of the final gain. One experiment after the other then led to the **final model**: four networks averaged,
   then a mean over the last 30 s. On 12 whole days kept closed until it was frozen, it scores **0.889** (95 % interval 0.812 to 0.939), against 0.910 on the validation days.

The full story, step by step, is in [section 0 of the experiment record](docs/3_all_experiments.md#0-the-project-in-steps); what worked and what did not is in
[`docs/2_what_worked_what_failed.md`](docs/2_what_worked_what_failed.md).

## The story in six figures

**1. The first approach works, and the CNN beats the boosted trees.** On 4 held-out days, read once, the CNN finds 59 of the 73 core passes (81 %) at about 14 false alarms per
station-day (the ×), the trees 37 (51 %).

![First approach on the held-out days](docs/figures/v1_detection_curve_held_out_days.png)

**2. Then it reaches a ceiling.** On the validation days (left) one version looks better than the CNN. On the test folds (right) no version is clearly above it.

![Every model of the first approach, validation days and test folds](docs/figures/v1_all_models_29_weeks.png)

**3. The second approach starts again from the data.** The same network with the new data, labels, preprocessing and training brings about half of the total gain; new networks bring the rest.

![From the first approach to the final model, on the same days](docs/figures/v1_to_v2_steps_same_days.png)

**4. One controlled change after the other leads to the final model**, from 0.722 for the boosted trees to 0.910 on the 61 validation days.

![Detection curves on the validation days](docs/figures/v2_detection_curve_validation.png)

**5. The final check on 12 closed days**, scored once with the frozen model: 0.889 (95 % interval 0.812 to 0.939), and 86 % of the passages at 1.6 false alarms per station-day.

![Detection curve on the test days](docs/figures/v2_detection_curve_test_days.png)

**6. What is still missed:** pistons, and aircraft that are far away or low above the horizon (validation days).

![Passages found in each group](docs/figures/v2_recall_by_group.png)

Why distance matters: [how far a propeller is heard](docs/figures/v2_audibility_vs_distance.png). Every other figure is listed in the [results guide](docs/6_results_guide.md#figures-and-tables-one-by-one).

## Where to find what

**One rule: `v1` is the first approach, `v2` the second one, everywhere** (code, tests, scripts, tables, figures, models).

| I look for | Where |
|---|---|
| The report | [`report/propeller-aircraft-detection-report.pdf`](report/propeller-aircraft-detection-report.pdf) |
| **The best results**, on one page | [`docs/1_best_results.md`](docs/1_best_results.md) |
| **What worked, what did not**, and the limits | [`docs/2_what_worked_what_failed.md`](docs/2_what_worked_what_failed.md) |
| Every test, one line each, with its verdict | [`artifacts/all_tests.csv`](artifacts/all_tests.csv) |
| Every experiment in detail | [`docs/3_all_experiments.md`](docs/3_all_experiments.md) |
| Data, labels, preprocessing, features | [`docs/4_data_and_preprocessing.md`](docs/4_data_and_preprocessing.md) |
| Every choice and its reason | [`docs/5_decisions.md`](docs/5_decisions.md) |
| **The trained models**, and how to load them | [`artifacts/models/`](artifacts/models/README.md) |
| How to run everything, from the download to the detector | [`docs/runbook.md`](docs/runbook.md) |
| Definitions, and how each table and figure was made | [`docs/6_results_guide.md`](docs/6_results_guide.md) |

```
src/acras_v1/, src/acras_v2/   the code of each approach: data, labels, features, models, evaluation
tests/v1/, tests/v2/           tests, on synthetic data
scripts/analysis/              analyses and figures, no training
scripts/kuma/                  jobs of the EPFL GPU cluster
artifacts/models/              trained weights
artifacts/tables/              result tables behind every number
report/                        the report (PDF)
docs/                          the record of the experiments, the results guide, the runbook and the figures
pyproject.toml, uv.lock, requirements.txt   dependencies, with pinned versions
```

## How to start

With [uv](https://docs.astral.sh/uv/) (Python 3.12, versions from `uv.lock`):

```bash
git clone https://github.com/aaduval/ml-project-2.git && cd ml-project-2
uv sync
uv run acras-v2 --help       # second approach, one command per step
uv run acras-v1 --help       # first approach
```

Without uv, with Python 3.12 and pip (`requirements.txt` pins every external library):

```bash
python -m venv .venv         # then activate it
pip install -r requirements.txt
pip install --no-deps -e .   # the commands acras-v1 and acras-v2
pip install pytest           # only to run the tests
```

### What runs without the data

| What | Command |
|---|---|
| All the tests (about 13 min on a laptop) | `uv run pytest` |
| Load the final model | `uv run python -c "from acras_v2.final_model import FinalModel; print(FinalModel.load().members[0].networks[0])"` |
| Draw the two figures of the report again from the result tables | `uv run python scripts/analysis/report_figures.py` |

On Windows one test fails for a known reason: `test_presence_is_cached_per_station_day_outside_data` moves a file time by 1 ns, which Windows does not keep.

## The pipeline, step by step

Each step is one command, and its code is in one or two modules. The [runbook](docs/runbook.md) gives the exact commands, their order, the disk space and the time they take.

| Step | v2, final model | v1 |
|---|---|---|
| 1. Download | `acras-v2 download`: [`api.py`](src/acras_v2/api.py), [`download.py`](src/acras_v2/download.py), [`extra.py`](src/acras_v2/extra.py) | `acras-v1 download-*`: [`download.py`](src/acras_v1/download.py) |
| 2. Labels from the flight tracks | `build`, `build-extra`: [`labels.py`](src/acras_v2/labels.py), [`aircraft_types.py`](src/acras_v2/aircraft_types.py) | `label`, `calibrate`: [`labels.py`](src/acras_v1/labels.py), [`calibrate.py`](src/acras_v1/calibrate.py) |
| 3. Days, folds and test days | `select-days`: [`days.py`](src/acras_v2/days.py), [`splits.json`](src/acras_v2/resources/splits.json), [`test_days.json`](src/acras_v2/resources/test_days.json) | [`config.py`](src/acras_v1/config.py) |
| 4. Preprocessing and features | `compact`, `packs`, `wide`, `tonal`, `features`: [`compact.py`](src/acras_v2/compact.py), [`tonal.py`](src/acras_v2/tonal.py), [`features.py`](src/acras_v2/models/features.py) | `noise-maps`, `build-dataset`: [`background.py`](src/acras_v1/background.py), [`dataset.py`](src/acras_v1/dataset.py) |
| 5. Training, 5 folds of whole days (v2) or weeks (v1) | `cnn` (GPU), `run` (laptop): [`cnn.py`](src/acras_v2/models/cnn.py), [`tcn.py`](src/acras_v2/models/tcn.py), [`augment.py`](src/acras_v2/models/augment.py), [`simple_models.py`](src/acras_v2/models/simple_models.py) | `cv`, `train-final`: [`cv.py`](src/acras_v1/models/cv.py), [`cnn.py`](src/acras_v1/models/cnn.py), [`baseline.py`](src/acras_v1/models/baseline.py) |
| 6. Scores and comparisons | `score`, `compare`: [`evaluation.py`](src/acras_v2/evaluation.py), [`runs.py`](src/acras_v2/research/runs.py) | [`evaluate.py`](src/acras_v1/evaluate.py) |
| 7. Final test, once | `final`: [`final_test.py`](src/acras_v2/final_test.py) | `evaluate-days`: [`report.py`](src/acras_v1/report.py) |
| 8. Use the detector | `detect`: [`final_model.py`](src/acras_v2/final_model.py) | [`detector.py`](src/acras_v1/detector.py) |

- **Hyper-parameters:** one file per run in [`src/acras_v2/resources/runs/`](src/acras_v2/resources/runs/); the result of each run is a line of [`runs.csv`](artifacts/tables/v2/runs.csv).
- **Hardware:** the networks were trained on slices of NVIDIA H100 GPUs. One run of the final recipe takes about 5 h 20 min for its five folds. The boosted trees take 7 min on a laptop.
- **Limit:** the steps were run one after the other as the project grew. Nobody has run them again in one go from an empty folder.

## Data

The sound, the flight tracks and the weather belong to the ACRAS project, so they are not in git. They come from its API with a personal key, generated on the ACRAS site:

```bash
cp .env.example .env                                      # then write the key after ACRAS_API_KEY=
uv run acras-v2 download tables                           # public tables of aircraft types, no key
uv run acras-v2 download meteo --days 2025-11-21          # then one day, as a first try
uv run acras-v2 download flights --days 2025-11-20 2025-11-21
uv run acras-v2 download sonic --days 2025-11-21
```

The full data take about 13 GB for v1 (`data/`) and 120 GB for v2 (`data/v2/`). [What is left out of git, and why](docs/6_results_guide.md#not-in-git).

## External resources

- **Libraries:** PyTorch, LightGBM, scikit-learn, NumPy, pandas, PyArrow, Matplotlib, HTTPX and websockets. Every version is in [`requirements.txt`](requirements.txt).
- **Data:** ACRAS (IAV and armasuisse); aircraft types of ICAO Doc 8643; OpenSky aircraft database (Schäfer et al., "Bringing up OpenSky", IPSN 2014).
- **Methods:** cited in the report. The sequence network follows the TCN of Bai et al. (2018), and the masking of the examples SpecAugment (Park et al., 2019). All the networks were trained from scratch.
