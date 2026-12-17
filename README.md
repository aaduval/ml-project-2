# ACRAS propeller-aircraft detector

Detects propeller aircraft (turboprops and pistons) in the sound of two ACRAS acoustic stations near
Geneva airport: ACRAS1-8 (Sauverny) and ACRAS2-8 (Tannay, about 1.6 km from the runway-22 approach).
Each station sends one record per second: a spectrum (0.5-800 Hz) and the direction the sound comes
from. ADS-B flight tracks give the truth: a model scores every second, alarms are runs of seconds
above a threshold, and an alarm that overlaps a propeller pass within 5 km is a detection.

EPFL CS-433 Machine Learning, project 2 (ML4Science), by Anthonin Duval, Balthazar Bolze and Jaafar Filali, with IAV Sàrl (ACRAS project, with armasuisse).

The report is in [`report/report.tex`](report/report.tex); its appendix describes our use of AI tools. This page explains how the code is organised and how to run it, then lists every
result behind the report: what each one shows, how it was made, its main number and its main caveat. Everything was produced by code. The section
[Reading the results](#reading-the-results) explains them in plain words.

Contents: [The project in short](#the-project-in-short) · [The story in six figures](#the-story-in-six-figures) · [Where to find what](#where-to-find-what) · [How to start](#how-to-start) ·
[Headline numbers](#headline-numbers) · [Models](#models) · [Terms](#terms) ·
[Resources for the report](#resources-for-the-report) · [Reading the results](#reading-the-results) ·
[Not in git](#not-in-git) · [Running the code](#running-the-code)

## The project in short

We went through two approaches to the same task.

1. **First approach** (package `acras_v1`): sound downloaded around the flight passes of 29 study weeks, boosted trees as a baseline, then a small CNN on 20 s
   windows. The CNN finds 81 % of the passes of 4 held-out days at 0.6 false alarms per hour. Then it reached a ceiling: averaging two models, a network with
   memory and training on its own false alarms all looked better on validation days and gave no provable gain on the test folds (+0.009, +0.006, +0.002).
2. **Second approach** (package `acras_v2`): after the first of these three failures we started again from the raw data, while the two other attempts were carried through:
   whole days, at least twice as many passages at the same elevation, lower aircraft too, other negatives, another preprocessing, and a new way to compare experiments. The network of the
   first approach, trained this new way, already brings half of the final gain. One experiment after the other then led to the **final model**: four networks averaged,
   then a mean over the last 30 s. On 12 whole days kept closed until it was frozen, it scores **0.889** (95 % interval 0.812 to 0.939), against 0.910 on the validation days.

The full story, step by step, is in [section 0 of the experiment record](report/3_all_experiments.md#0-the-project-in-steps); what worked and what did not is in
[`report/2_what_worked_what_failed.md`](report/2_what_worked_what_failed.md).

## The story in six figures

**1. The first approach works, and the CNN beats the boosted trees.** On 4 held-out days, read once, the CNN finds 59 of the 73 core passes (81 %) at about 14 false alarms per
station-day (the ×), the trees 37 (51 %).

![First approach on the held-out days](report/figures/v1_detection_curve_held_out_days.png)

**2. Then it reaches a ceiling.** On the validation days (left) one version looks better than the CNN. On the test folds (right) no version is above it.

![Every model of the first approach, validation days and test folds](report/figures/v1_all_models_29_weeks.png)

**3. The second approach starts again from the data.** The same network with the new data, labels, preprocessing and training brings about half of the total gain; new networks bring the rest.

![From the first approach to the final model, on the same days](report/figures/v1_to_v2_steps_same_days.png)

**4. One controlled change after the other leads to the final model**, from 0.722 for the boosted trees to 0.910 on the 61 validation days.

![Detection curves on the validation days](report/figures/v2_detection_curve_validation.png)

**5. The final check on 12 closed days**, scored once with the frozen model: 0.889 (95 % interval 0.812 to 0.939), and 86 % of the passages at 1.6 false alarms per station-day.

![Detection curve on the test days](report/figures/v2_detection_curve_test_days.png)

**6. What is still missed:** pistons, and aircraft that are far away or low above the horizon (validation days).

![Passages found in each group](report/figures/v2_recall_by_group.png)

Why distance matters: [how far a propeller is heard](report/figures/v2_audibility_vs_distance.png). Every other figure is listed in [Resources for the report](#resources-for-the-report).

## Where to find what

**One rule: `v1` is the first approach, `v2` the second one, everywhere** (code, tests, scripts, tables, figures, models). What has no number is about both.

| I look for | Document |
|---|---|
| **The report** | [`report/report.tex`](report/report.tex) |
| **The best results**, on one page | [`report/1_best_results.md`](report/1_best_results.md) |
| **What worked, what did not**, what we learned, limits | [`report/2_what_worked_what_failed.md`](report/2_what_worked_what_failed.md) |
| **Every test, one line each**, with its verdict | [`artifacts/all_tests.csv`](artifacts/all_tests.csv) (82 lines, v1 and v2) |
| Every experiment in detail, with its numbers | [`report/3_all_experiments.md`](report/3_all_experiments.md) |
| The data, the labels and the preprocessing | [`report/4_data_and_preprocessing.md`](report/4_data_and_preprocessing.md) |
| Every choice and its reason (R1 to R92) | [`report/5_decisions.md`](report/5_decisions.md) |
| How to run everything | [`docs/runbook.md`](docs/runbook.md) |
| The words | [Terms](#terms), on this page |

```
README.md                  this page
report/                    the report and what it is written from
  1_best_results.md          the best of each phase, on one page
  2_what_worked_what_failed.md
  3_all_experiments.md       part 1: v1, then the two side by side, part 2: v2
  4_data_and_preprocessing.md
  5_decisions.md
  figures/                   v1_*.png, v2_*.png, v1_to_v2_steps_same_days.png
  report.tex                 the report (literature.bib, figures/steps.pdf, figures/curves.pdf)
artifacts/                 results and trained models
  best_results.csv           the best of each phase
  all_tests.csv              every test of both phases with its verdict
  models/                    v1_cnn, v1_boosted_trees, v2_final_model
  tables/v1/                 26_weeks, 29_weeks, held_out_days
  tables/v2/                 runs.csv, experiments.csv, test_days, compare_approaches, ...
  figures/v1, figures/v2     earlier curves
src/acras_v1, src/acras_v2 the code of each phase
tests/v1, tests/v2
scripts/analysis/v1, v2    analyses without training; report_figures.py draws the two figures of the report
scripts/kuma/v1, v2        jobs of the GPU cluster
docs/runbook.md            how to run both
requirements.txt           pinned versions of every library (pyproject.toml and uv.lock hold the same for uv)
docs/v1_design/            first plans and designs of v1 (working documents)
```

| What | v1, first approach | v2, second approach |
|---|---|---|
| Command | `acras-v1` (its earlier name `acras` still works) | `acras-v2` |
| Code | [`src/acras_v1/`](src/acras_v1/) | [`src/acras_v2/`](src/acras_v2/) |
| Models, features and training | [`src/acras_v1/models/`](src/acras_v1/models/) | [`src/acras_v2/models/`](src/acras_v2/models/) |
| Comparing runs, analyses | [`src/acras_v1/research/`](src/acras_v1/research/) | [`src/acras_v2/research/`](src/acras_v2/research/) |
| Settings | [`src/acras_v1/config.py`](src/acras_v1/config.py) | [`src/acras_v2/config.py`](src/acras_v2/config.py), and one file per run in [`src/acras_v2/resources/runs/`](src/acras_v2/resources/runs/) |
| Best model | [`artifacts/models/v1_cnn/`](artifacts/models/v1_cnn/) | [`artifacts/models/v2_final_model/`](artifacts/models/v2_final_model/) |
| Data, never in git | `data/raw`, `data/interim`, `data/processed` | `data/v2/` |

## How to start

```bash
uv sync                      # one environment for both: Python 3.12, dependencies from uv.lock
cp .env.example .env         # then write your personal ACRAS API key in it; needed for downloads only
uv run acras-v1 --help          # first approach
uv run acras-v2 --help       # second approach
uv run pytest                # all the tests; `tests/v1` or `tests/v2` for one approach only
```

Without uv, with Python 3.12 and pip (`requirements.txt` pins every external library):

```bash
python -m venv .venv         # then activate it
pip install -r requirements.txt
pip install --no-deps -e .   # the commands acras-v1 and acras-v2
pip install pytest           # only to run the tests
```

The tables, the figures and the trained models are in git. The data is not: each person downloads it
with their own key (`ACRAS_API_KEY` in `.env`). The two pipelines do not share any data file: the first
one uses `data/` (or `ACRAS_DATA_DIR`), the second `data/v2/` (or `ACRAS_V2_DATA_DIR`). How to run each
one is at the end of this page, in [Running the code](#running-the-code).

## Headline numbers

### One scale for the whole project

The same 26 days for every model, 598 passages, one alarm rule. Score: mean share of the propeller passages found at 1, 2, 5, 10 and 20 false alarms per
station-day.

| Model | Found at 1 per day | Found at 5 per day | Score | Gain over the line above |
|---|---|---|---|---|
| First approach, CNN as delivered | 24 % | 57 % | 0.533 | |
| Same network, with the new data, labels, preprocessing and training | 52 % | 76 % | 0.722 | **+0.188** |
| New CNN, with its own inputs | 67 % | 81 % | 0.790 | +0.069 |
| Four networks at 1 Hz, 30 s mean | 77 % | 87 % | 0.858 | +0.068 |
| **Final model** | **83 %** | **91 %** | **0.891** | +0.033 |

Source: [`steps.csv`](artifacts/tables/v2/compare_approaches/steps.csv), figure [`v1_to_v2_steps_same_days.png`](report/figures/v1_to_v2_steps_same_days.png), record
[§10.3.4](report/3_all_experiments.md#1034-the-same-26-days-step-by-step-up-to-the-final-model). Caveat: the choices of the second approach were made on validation days
that include these 26, so its lines are a little optimistic. It also trained on days close to them, and the first approach on few of the same months: part of the gain may be a better
cover of the seasons (§10.3.6).

### The two headline scores below cannot be compared

**0.869 and 0.808 (first approach) and 0.910 (second approach) do not measure the same thing.** Side by side, they say nothing about which detector is
better:

| | 0.869 and 0.808 | 0.910 |
|---|---|---|
| What the number is | share of passes found at **one** threshold | mean share of passages found at **five** false alarm rates: 1, 2, 5, 10 and 20 per station-day |
| False alarms | 0.907 per hour in cross-validation, 0.60 per hour (about 14 per station-day) on the held-out days | from 1 to 20 per station-day |
| Lowest aircraft counted | 15° above the horizon | 5° above the horizon |
| Where the threshold is chosen | on other days than the scored ones | on the scored days themselves |
| Sound that is scored | 0.869: recording slots around passes, plus background. 0.808: 4 whole days | 61 whole days |
| Days never used for a choice | 0.808, read once for this result | not 0.910, but **0.889 on 12 test days**, scored once with the frozen model |

Section 10 of the [experiment record](report/3_all_experiments.md#10-the-two-approaches-side-by-side) lists every difference between the rules.

### Numbers of the first approach

| Quantity | Value | Source |
|---|---|---|
| Delivered detector | CNN trained on 29 study weeks (R54), threshold 0.9642 on its raw score (0.149 after calibration) | [`artifacts/models/v1_cnn/meta.json`](artifacts/models/v1_cnn/meta.json) |
| **Held-out days, CNN** (4 days x 2 stations, run once) | recall_core **0.808** (59 / 73) at **0.60** false alarms per hour (daytime 0.87 [0.72, 1.05], night 0.05); about 14 false alarms per station-day | [`artifacts/tables/v1/held_out_days/table_period.csv`](artifacts/tables/v1/held_out_days/table_period.csv) |
| Held-out days, HGB baseline | recall_core 0.507 (37 / 73) at 0.51 false alarms per hour | same |
| Held-out curve, read off at ≤ 1 false alarm per hour | CNN 0.822 (at 0.66 / h); HGB 0.425 | [`artifacts/tables/v1/held_out_days/curve_cnn.csv`](artifacts/tables/v1/held_out_days/curve_cnn.csv) |
| Cross-validation, 29 weeks, test folds (2,483 core passes) | CNN 0.869 [0.855, 0.881] at 0.907 / h (the highest of six trainings of the same CNN, which range 0.838-0.869, mean 0.848); HGB 0.732 [0.714, 0.749] at 1.055 / h | [`artifacts/tables/v1/29_weeks/cv_cnn.csv`](artifacts/tables/v1/29_weeks/cv_cnn.csv), [`cv_baseline.csv`](artifacts/tables/v1/29_weeks/cv_baseline.csv) |
| Cross-validation, 26 weeks (before R54, 2,326 core passes) | CNN 0.847 [0.832, 0.861] at 0.86 / h; HGB 0.715 at 1.05 / h | [`artifacts/tables/v1/26_weeks/core_5km_refined_threshold/`](artifacts/tables/v1/26_weeks/core_5km_refined_threshold/) |
| Final checks of challengers (test folds, read once) | CNN + HGB average (X5) +0.009 (p 0.44); CRNN x20b +0.006 (p 0.73); CNN + all negatives x22c +0.002 (p 0.72): all fail, CNN stays | rulings R48, R53, R57 |
| Their gains on validation days | +0.035, +0.031, +0.041 | same |
| Noise between identical trainings | 5 seeds on 29 weeks: S = 2 SD = 0.018 on val, test 0.838-0.853 (SD 0.006); on 26 weeks S = 0.013 | record §4.5; [`artifacts/tables/v1/29_weeks/research/x0_cnn_seed1.csv`](artifacts/tables/v1/29_weeks/research/x0_cnn_seed1.csv) (and seed2-4), ruling R47 |
| Detection rate at 10 false alarms per day (R54 test folds) | CNN 71.2 %, HGB 57.8 %; the x22 arms 62.2 to 72.0 % | [`report/figures/v1_all_models_29_weeks.png`](report/figures/v1_all_models_29_weeks.png) |
| Transfer (29 weeks): train on one season or station, test on the other | CNN summer → winter 0.691 at 0.51 / h; winter → summer 0.850 at 2.55 / h; Tannay → Sauverny 0.783 at 0.65 / h; Sauverny → Tannay 0.733 at 8.47 / h | [`artifacts/tables/v1/29_weeks/`](artifacts/tables/v1/29_weeks/) `transfer_*.csv` |
| Distance (held-out, all passes) | CNN 0.77 within 3 km, 0.29 at 3-5 km, 0.21 at 5-10 km | [`artifacts/tables/v1/held_out_days/table_band.csv`](artifacts/tables/v1/held_out_days/table_band.csv) |
| What the false alarms are (val days, 473 CNN alarms) | 76 % overlap a jet or helicopter pass; 60 % would by chance; the sound points at a tracked jet or helicopter for 26 %, and 71 % match no tracked aircraft | record §6 |
| Data | 29 study weeks (14 summer, 15 winter), 203 days, 2 stations; 343 labelled station-days; 79,944 training windows of 20 s, 9,993 of them propeller | [`report/4_data_and_preprocessing.md`](report/4_data_and_preprocessing.md) |

### Numbers of the second approach

Every score below is a **validation** score, except the line of the test days. 98 settings were scored on these same 61 days,
65 of them in one round, so the score of the final model is a little optimistic.

| Quantity | Value | Source |
|---|---|---|
| Final model | average of four networks (two sequence networks and two window CNNs), then a mean over the last 30 s | [record, entry 47](report/3_all_experiments.md#entry-47-the-final-model) |
| **Validation score of the final model** (61 whole days, 5 folds, both stations, 1,422 passages) | **0.910**: 85.7 %, 88.3 %, 92.2 %, 93.6 % and 94.9 % of the passages at 1, 2, 5, 10 and 20 false alarms per station-day | same |
| **Test days, scored once** (12 whole days, both stations, 210 passages; model, thresholds and calibration frozen before) | **0.889** [0.812, 0.939] with the score of the validation days. At the thresholds fixed on validation: 85.9 % of the passages at 1.6 false alarms per station-day (aimed at 1), 90.8 % at 6.8 (5), 92.8 % at 26.0 (20) | [`artifacts/tables/v2/test_days/final_test.json`](artifacts/tables/v2/test_days/final_test.json), [entry 54](report/3_all_experiments.md#entry-54-the-test-days-once) |
| The same detector with sequence networks that answer 30 s later | 0.916 (86.2 % at 1 false alarm per station-day); measured, not adopted | entry 47 |
| Fixed reference (four networks on 1 Hz spectrograms, same 30 s mean) | 0.877 (79.9 % at 1 per station-day); the final model is +0.032 [0.026, 0.041] above it, better on 5 folds of 5 | entries 31 and 47 |
| One network alone, without the 30 s mean | sequence network 0.884, 0.883, 0.883 (three seeds); window CNN 0.883, 0.879 (two seeds) | [`artifacts/tables/v2/runs.csv`](artifacts/tables/v2/runs.csv), runs `tcn_big64*`, `cnn_recipe64_maps*` |
| First references on the same days, without the 30 s mean | CNN 0.814, 0.819, 0.817 (three seeds); LightGBM 0.722 | same, runs `cnn_61days*`, `lightgbm_61days` |
| Noise between identical trainings (three seeds, highest minus lowest) | 0.005 for the first window CNN, 0.010 for the first sequence network that was kept, 0.001 for the last one | same, runs `cnn_61days*`, `tcn_average*`, `tcn_big64*` |
| Groups of passages (mean over the five rates) | turboprops 0.958, pistons 0.750; 15° or more above the horizon 0.963, 5 to 10° 0.483 | entry 47 |
| What the false alarms are | a jet is within 5 km during 23 % of the 99 surest ones, against 37 % of random moments; at 5 per station-day about 29 % [19, 38] are estimated to be aircraft that the flight data does not know | [entry 43](report/3_all_experiments.md#entry-43-what-are-the-false-alarms-that-are-left-no-training) |
| Data | 61 validation days, both stations; for training only, the hours with a propeller or a helicopter of 384 other days | entries 2 and 18 |

## Models

### Models of the first approach

| Run id | Plain description | Data | Trained on | Status |
|---|---|---|---|---|
| `v1_cnn` (`final` and `final_cnn` in the record) | CNN on 20 s windows with two branches, one for the spectrum and one for the direction-of-arrival maps (convolutions of 16, 32, 64 channels) | 29 weeks | Kuma GPU | **best of v1** |
| `v1_boosted_trees` (`final_baseline` in the record) | HGB: gradient-boosted trees on hand-made features of the same windows | 29 weeks | Kuma | baseline |
| `x0_cnn`, `x0_hgb` | the same two models in the research harness (5 folds), the reference every challenger is compared to | 26 and 29 weeks | laptop / Kuma | reference |
| `x0_cnn_seed1`-`seed4` | The CNN with other random seeds, to measure run-to-run noise | 26 and 29 weeks | laptop / Kuma | noise bar |
| X5 | average of the CNN and HGB scores (no training of its own) | 26 weeks | laptop | failed final check (R48) |
| `x20_crnn` | CRNN: CNN encoder + one-way GRU over time | 26 weeks | laptop | failed screen |
| `x20b_crnn` | CRNN with a two-way GRU (hidden 64) | 26 weeks | laptop | failed final check (R53) |
| `x20c_crnn` | wider CRNN (two-way GRU 128, encoder 64 channels) | 26 weeks | laptop | passed screen, not chosen |
| `x22a_cnn_mo` | CNN + 3 channels for how the sound direction moves | 29 weeks | Kuma | failed screen |
| `x22b_cnn_hn_jet` | CNN trained twice: the second time with its own false alarms that a tracked jet explains, as negatives | 29 weeks | Kuma | passed screen, not chosen |
| `x22c_cnn_hn_all` | same, with all its false alarms as negatives | 29 weeks | Kuma | failed final check (R57) |
| `x22d_cnn_nd` | CNN + a channel for the station's usual background noise | 29 weeks | Kuma | failed screen |

### Models of the second approach

"Score" is the mean share of passages found at 1 to 20 false alarms per station-day, for one network
alone, without the 30 s mean, on the 61 validation days. Every name is a line of
[`artifacts/tables/v2/runs.csv`](artifacts/tables/v2/runs.csv) and a file of
[`src/acras_v2/resources/runs/`](src/acras_v2/resources/runs/); `_seed1` and `_seed2` are the same training with another random seed.

| Run id | Plain description | Score | Trained on | Status |
|---|---|---|---|---|
| average of `tcn_big64`, `tcn_big64_seed1`, `cnn_recipe64_maps`, `cnn_recipe64_maps_seed1` | mean of the four log-odds at each second, then their mean over the last 30 s | 0.910 (with the 30 s mean) | no training of its own | **final model** |
| `tcn_big64` (3 seeds) | sequence network: reads the sound second by second and looks back over about two minutes; spectrum in 152 bands that grow by 2 %, three direction numbers per second; 465,089 weights | 0.883 to 0.884 | Kuma GPU | in the final model (2 seeds) |
| `cnn_recipe64_maps` (2 seeds) | window CNN: judges each second on the last 30 s; same 152 bands, full maps of azimuth and elevation turned around the main direction; 154,817 weights | 0.879 to 0.883 | Kuma GPU | in the final model |
| `cnn_big64_maps` (2 seeds) | `cnn_recipe64_maps` with twice the filters; 372,065 weights | 0.883 to 0.885 | Kuma GPU | not kept (entry 50) |
| `tcn_big64_late30` (2 seeds) | `tcn_big64` that answers for a second 30 s later | 0.892 to 0.894 | Kuma GPU | measured, not adopted |
| `cnn_1hz`, `tcn_1hz` (2 seeds each) | earlier window CNN and sequence network on 1 Hz spectrograms | 0.828 to 0.838 | Kuma GPU | their average (0.877 with the 30 s mean) is the fixed reference |
| `tcn_average` (3 seeds) | first sequence network that was kept: 5 Hz bands, weights averaged over the end of the training; 117,345 weights | 0.823 to 0.833 | Kuma GPU | earlier base |
| `cnn_61days` (3 seeds) | first window CNN: 30 s, 5 Hz bands, three direction numbers per second; 103,329 weights | 0.814 to 0.819 | Kuma GPU | first reference |
| `lightgbm_61days` | boosted trees on 37 hand-made features of the last 30 s | 0.722 | laptop | baseline |
| `constant`, `line`, `logistic`, `lightgbm` | from a constant answer to boosted trees, one step at a time | on 44 days only | laptop | first ladder (entry 1) |
| `first_net` (2 seeds) | The network of the first approach (48,289 weights) rebuilt and trained on the new data with the new procedure | 0.750 and 0.770 | Kuma GPU | analysis only (entry 26) |

## Terms

### Terms of the first approach

- **Core pass**: a propeller pass that comes within 5 km of the station and at least 15° above the horizon. Recall is counted on these.
- **recall_core**: share of core passes with an alarm overlapping the pass. **Causal recall**: share with an alarm overlapping a short window around the moment the aircraft is heard closest (closest approach to closest approach + 20 s, with a small tolerance), the timing a live alert would need.
- **False alarm (FA)**: an alarm that matches no propeller pass: `false_alarm` (no aircraft at all) or `wrong_type` (it overlaps a jet or helicopter). **untracked**: an alarm with no tracked aircraft whose sound direction sweeps across the sky like a moving aircraft (probably one without ADS-B), counted apart. **hit_at_range**: an alarm on a propeller pass that is not a core pass (5-10 km away, or lower than 15°): neither a false alarm nor a core hit.
- **FA/h, FA per day**: false alarms per scored hour or per 24 h; "daytime" counts 06:00-22:00 UTC.
- **Threshold rule (R45)**: the highest recall whose daytime false alarms on validation days stay at or below 1 per hour. The resulting point is the **operating point** (the × on every curve).
- **Study weeks / folds**: weeks are split into 5 groups; each cross-validation fold trains on 3 groups, picks the threshold on one (its **val days**: one whole day per week) and tests on the last (**test folds**: recording slots around passes, plus background).
- **Held-out days**: 4 whole days never used for training, tuning or choosing (2025-07-02, 2025-07-19, 2025-12-16, 2026-02-21). **Robustness days**: 2 days with the Tannay fault (2026-07-29, 2026-08-01), reported apart.
- **W-screen**: the cheap check on validation days (recall up ≥ 0.01, no station down > 0.03, airport-path guard). **W-final**: the decisive check on test folds, read once (gain ≥ 0.02, p < 0.05, interval excluding 0, 4 of 5 folds not worse, false alarms not above the reference, no station down > 0.03).
- **Rn** (R45, R54, ...): a numbered decision in the rulings file, with its reason.
- **26 weeks / 29 weeks (R54)**: the data before and after adding April, May and September 2026. Results of the two are never mixed on one axis.

### Terms of the second approach

*Sensing*

- **Station**: One 8-microphone acoustic array of ACRAS: ACRAS1-8 (Sauverny) or ACRAS2-8 (Tannay).
- **SONIC data**: The per-second spectrograms and DOA correlograms that ACRAS computes for each station, in two bands: LF (40 to 800 Hz) and VLF (0 to 40 Hz).
- **Frame**: One second of SONIC data from one station.
- **Station-day**: All frames of one station over one UTC day (86,400 frames). The unit of storage, of the splits and of the false alarm rate.
- **Window**: The frames of the last N seconds up to and including a given second, the input of a detector at that second. A window with an invalid frame is never used.
- **Background**: The usual level of each frequency band at a station just before a given second, known from past seconds only.
- **DOA correlogram**: A per-second map of how strongly coherent sound arrives from each direction, over azimuth or elevation.

*Ground truth*

- **Aircraft**: An object reported by ADS-B in the ACRAS flight data, identified by its ICAO 24-bit address.
- **Propeller aircraft**: A fixed-wing aircraft (land, sea or amphibian) driven by propellers, with piston, turboprop or electric engines. Helicopters, gyrocopters and jets are not propeller aircraft.
- **Emission time**: The instant at which the sound heard by a station at time t left the aircraft: t − r/c, with r the aircraft-station distance and c the speed of sound.
- **Detection sphere**: The ball of 5 km slant-range radius around one station. A propeller aircraft inside it must be detected, unless it is below the minimum elevation.
- **Minimum elevation**: The angle above a station's horizon, 5°, below which a propeller aircraft is not required to be detected, even inside the detection sphere.
- **Far radius**: The distance from a station beyond which an aircraft is assumed inaudible: 10 km. The flight data available to the project stops 8.1 km from each station on one side (the edge of the "Genève" zone), so on that side aircraft between 8.1 and 10 km are not seen and their frames can be labelled negative.

*Frame labels*

- **Positive frame**: A frame whose station has a propeller aircraft inside its detection sphere and above the minimum elevation at emission time.
- **Negative frame**: A frame with no airborne propeller aircraft and no airborne aircraft of unknown type within the far radius of its station, at a time when the flight data would show them. Any other sound may be present. Objects on the ground (parked or taxiing aircraft, airport vehicles) are ignored in every label.
- **Don't-care frame**: A frame that is neither positive nor negative: a propeller aircraft lies between the detection sphere and the far radius or below the minimum elevation, or an aircraft of unknown type lies within the far radius, or the flight data has a hole.
- **Hole in the flight data**: Ten minutes or more without a position of any aircraft, between 05:00 and 21:00 UTC. The data stopped, so nobody knows what flew. At night an empty sky is normal.
- **Hard negative**: A negative frame containing loud non-propeller sound: jets, helicopters, trains, road traffic, construction work, wind or rain.
- **Ordinary hour**: An hour without any positive frame, downloaded so that the models hear more of what is not one.

*Evaluation*

- **Passage**: A continuous interval during which one propeller aircraft is inside a station's detection sphere and above the minimum elevation. An aircraft that leaves and comes back makes several passages.
- **Closest approach**: The moment of a passage when the aircraft is nearest to the station.
- **Detected passage**: A passage touched by an alarm, up to 10 s before its first frame or after its last one.
- **Visible sign**: What a passage leaves in the sound that a simple measure can see: the direction of the sound follows the aircraft, or a narrow spectral line stands out. A passage with neither is called faint. It may still be heard: the network finds part of them.
- **Alarm**: A group of frames of one station with the detection above the decision threshold. Frames above it with at most 5 s between them belong to the same alarm, and a group that lasts less than 3 s is not an alarm.
- **False alarm**: An alarm made of negative frames. Negative frames within 30 s of a positive or don't-care frame are ignored, so that a detection slightly too early or too late is not counted.
- **Detection curve**: The share of passages detected (%) against the number of false alarms per station-day (log scale), one point per decision threshold.

*Experiments*

- **Experiment**: One question about the detector, answered by comparing runs that differ by a single change.
- **Run**: One model with one set of settings and one seed, trained and scored on every fold.
- **Side task**: Something a network learns at the same time as its detection and that is not used to detect: which other aircraft are near, and how close the propeller is.
- **Fold**: One of the five groups of days. Each group in turn is kept out of training and used to score the model.
- **Score**: mean share of passages detected at 1, 2, 5, 10 and 20 false alarms per station-day heard (a day with half of its sound counts as half a day). **As it is**: the output of the network, as in `runs.csv`. **30 s mean**: after the mean over the last 30 s, as in the final model.
- **Validation days**: 61 whole days in 5 folds. Each fold is scored by networks that did not train on it, nor on the days next to it. **Test days**: 12 other whole days, 3 per season, scored once with the frozen final model (entry 54).
- **Extra hours**: hours with a propeller or a helicopter on other days, used for training only.
- **Keep rule**: a change is kept if the 95 % interval of its gain is above zero, at least 4 folds of 5 improve, and no station loses more than 0.03. Under a gain of 0.02, a second seed decides.
- **Entry n**, experiment n: a numbered section of part 2 of the [experiment record](report/3_all_experiments.md).

*Prediction*

- **Detector**: A model that outputs a detection for one target class. This project builds the propeller detector.
- **Detection**: The detector's output for one frame: a probability between 0 and 1 that its target class is present. It is calibrated: among frames with a detection of 0.7, the target is present about 70% of the time. A yes/no decision above a threshold is an optional extra.

### Same words, two meanings

| Words | First approach | Second approach |
|---|---|---|
| score | the output of the model at one second | the mean share of passages found at five false alarm rates |
| "the CNN", "first CNN" | 20 s windows, two branches, 48,289 weights, one model delivered | "window CNN": 30 s windows; half of the final model. Its first version is the "first window CNN" |
| pass, passage | **core pass**: within 5 km and at least 15° | **passage**: within 5 km and at least 5° |
| validation days | one whole day per study week, used to set the threshold and to screen changes | the 61 days on which every run is scored |
| days kept aside | 4 **held-out days**, read once | 12 **test days**, scored once |
| false alarm | one for each jet or helicopter that the alarm overlaps | one per alarm |

The complete list is in §10.7 of the [experiment record](report/3_all_experiments.md#107-two-words-for-the-same-thing).

## Resources for the report

Each entry: what it shows, how it was made (command, code commit, machine), its main number and its
main caveat. Commands run from the repository root with `uv run`. "Laptop" is the machine that holds
the data and the API key (each approach has its own); "Kuma" is the EPFL SCITAS GPU cluster
(account cs-433).

### 1. Days never used for a choice (v1: 4 held-out days, v2: 12 test days)

#### First approach

- [`report/figures/v1_detection_curve_held_out_days.png`](report/figures/v1_detection_curve_held_out_days.png): detection rate against false alarms per day on the 4 held-out days, CNN and HGB, × at the operating point. The supervisors' requested graph. Made by `acras-v1 evaluate-days --model cnn` / `--model baseline` then `acras-v1 figures` (code a9ccc24, laptop). Main number: CNN 81 % at about 14 per day. Caveat: 73 core passes only, so recall is known to about ±0.09.
- [`report/figures/v1_recall_by_distance.png`](report/figures/v1_recall_by_distance.png): recall by distance band (0-3, 3-5, 5-10 km), both models. Same commands. Main number: CNN 0.77 / 0.29 / 0.21. Caveat: counts all passes, not only core passes.
- [`artifacts/tables/v1/held_out_days/`](artifacts/tables/v1/held_out_days/): `eval_{cnn,baseline}.csv` (counts per station x day x day/night), `table_station_season.csv`, `table_period.csv`, `table_band.csv`, `table_engine.csv` (with Wilson / Poisson intervals), `curve_*.csv` (the held-out curve), `held_out_run.log`. Main numbers: ACRAS1-8 17 / 18, ACRAS2-8 42 / 55; robustness days 23 / 28 but 2.4 false alarms per hour at Tannay. Caveat: 3 of the 4 days lie within a week of training data, so this shows short-term generalisation; `evaluate-days` refuses a second run (held-out days are read once).
- Record §4.13 has all of it in one place, including the flight-data check of the 14 unexplained alarms (1 matches an untyped aircraft, 13 have no tracked aircraft in their direction).

#### Second approach

- [`src/acras_v2/resources/test_days.json`](src/acras_v2/resources/test_days.json): the 12 test days, 3 per season, drawn at random, before any model of the second approach existed (`acras-v2 select-days --test-only`). The training code and `acras-v2 detect` refuse them.
- [`artifacts/tables/v2/test_days/`](artifacts/tables/v2/test_days/): `final_model.json` (thresholds of each fold, calibration and fingerprints of the weights, written before any label of these days was read) and `final_test.json` (the result). Made by `acras-v2 final freeze`, then `final score`, which refuses a second run ([`src/acras_v2/final_test.py`](src/acras_v2/final_test.py), Kuma). Main number: **0.889** [0.812, 0.939] against 0.910 on validation. Caveats: 12 days and 210 passages, so the size of the loss is not known well; the model rings 1.3 to 1.6 times more often than aimed at.
- [`report/figures/v2_detection_curve_test_days.png`](report/figures/v2_detection_curve_test_days.png): **the figure to use for the final result**: the detection curve on the test days with its interval, next to the validation days, with the five fixed thresholds. [`v2_detection_curve_test_days_by_station.png`](report/figures/v2_detection_curve_test_days_by_station.png): per station, with the two families of networks alone. Made by [`scripts/analysis/v2/final_curves.py`](scripts/analysis/v2/final_curves.py).
- [`report/2_what_worked_what_failed.md`](report/2_what_worked_what_failed.md), step 5: how the scoring was planned and done. **The days are used up:** no choice may follow from them. Caveat: 6 of these 12 days are in the study weeks of the first approach, so its delivered models can only be scored fairly on the 6 others.
- The 4 held-out days of the first approach are left out of this training, with the day before and the day after each.

### 2. Cross-validation results

#### First approach

- [`artifacts/tables/v1/29_weeks/cv_cnn.csv`](artifacts/tables/v1/29_weeks/cv_cnn.csv), [`cv_baseline.csv`](artifacts/tables/v1/29_weeks/cv_baseline.csv): per fold and pooled, recall_core with interval, FA/h, precision, counts by outcome and distance band. Made by `acras-v1 cv --model cnn|baseline` in `scripts/kuma/v1/stage2.sbatch` (code 40503be, Kuma). Main number: CNN 0.869 at 0.907 / h. Caveat: thresholds were tuned on these folds' val days; these are development numbers.
- `artifacts/tables/v1/29_weeks/transfer_{cnn,baseline}_*.csv` ([folder](artifacts/tables/v1/29_weeks/)): train on one season or station, test on the other (4 directions x 2 models, 5 folds each). Made by `acras-v1 transfer --model cnn|baseline --train summer --test winter` (and the other directions) in `scripts/kuma/v1/transfer_*.sbatch` (code 40503be, Kuma). Main numbers: CNN 0.691 summer → winter, 0.850 winter → summer at 2.55 false alarms per hour, 0.733 Sauverny → Tannay at 8.47 per hour. Caveat: the threshold comes from the training domain, so false alarms on the other side are out of control; the per-fold rates vary widely (Sauverny → Tannay 1.7 to 26.5 per hour).
- [`artifacts/tables/v1/29_weeks/research/month_breakdown_test.csv`](artifacts/tables/v1/29_weeks/research/month_breakdown_test.csv): recall and false alarms per month, CNN and HGB. Made by `scripts/kuma/v1/month_breakdown.py` (Kuma). Main number: CNN between 0.77 (February) and 0.96 (October). Caveat: April and May hold 34 and 44 passes.
- [`artifacts/tables/v1/26_weeks/`](artifacts/tables/v1/26_weeks/): the history on 26 weeks, one folder per version: `core_3km/` (3 km core), `core_5km_coarse_threshold/` (first threshold rule, with the season and station transfer runs, `transfer_*.csv`), `core_5km_refined_threshold/` (current rule). Caveat: 3 km and 5 km runs count different passes and cannot be compared; the 26-week transfer runs use the old threshold rule (the 29-week ones above use the current one).
- Record §4.1-4.4: every CV run in one table, per-fold numbers, transfer table, threshold and calibration of each delivered bundle.

#### Second approach

- [`artifacts/tables/v2/runs.csv`](artifacts/tables/v2/runs.csv): one line per run, 202 runs. For each: the question, the parent run and the one change, seed, code commit, minutes of training, score, share of passages found at each false alarm rate, per station and per engine type, gain over the parent with its 95 % interval, what the keep rule says, Brier score. Made by `acras-v2 score` (networks trained on Kuma) and `acras-v2 run` (laptop). Main numbers: LightGBM 0.722, first window CNN 0.814 to 0.819, last networks 0.879 to 0.884. Caveats: 23 runs were scored on 44 days and 179 on 61 days (column `split`), never compare the two; averages of networks such as 0.877 and 0.910 are in the record and not in this table; the column `verdict` is empty.
- [`src/acras_v2/resources/runs/`](src/acras_v2/resources/runs/): the settings of each run, one file per run. Four of the 206 files have no result: `tcn_1hz_side` and `tcn_big64_maps_late30`, two seeds each.
- [`artifacts/tables/v2/runs_old_alarm_rule.csv`](artifacts/tables/v2/runs_old_alarm_rule.csv): the same table before the alarm rule changed. The first window CNN (`cnn`) scores 0.740 under the old rule and 0.811 under the new one, on the same 44 days. Caveat: entries 1 to 13 of the record quote the old rule.
- [`artifacts/tables/v2/experiments.csv`](artifacts/tables/v2/experiments.csv): **what worked and what did not, in one table**: one line per entry of the record (1 to 54) with the question, the change, the gain and its interval, the folds and the verdict. Written from the record and checked against it by `report_tables.py`. Main number: 14 kept, 28 not kept, 14 analyses. Caveat: one main change per entry; the others are in `runs.csv`.
- [`artifacts/tables/v2/groups/recall_by_group.csv`](artifacts/tables/v2/groups/recall_by_group.csv): passages found in 32 groups (engine, station, distance, elevation, duration, season) for the fixed reference, the final model and its late version. Figure: [`report/figures/v2_recall_by_group.png`](report/figures/v2_recall_by_group.png). Main numbers: pistons 0.691 to 0.750, elevation of 5 to 10° 0.403 to 0.483. Caveat: the intervals per group are for reading, no decision used them.
- [`artifacts/tables/v2/averages.csv`](artifacts/tables/v2/averages.csv), [`artifacts/tables/v2/seeds.csv`](artifacts/tables/v2/seeds.csv), [`artifacts/tables/v2/training_history.csv`](artifacts/tables/v2/training_history.csv): what averaging networks and the 30 s mean bring (final model: 0.901 without the mean, 0.910 with it), the spread between seeds (0.001 to 0.010 over three seeds), and the training loss per pass of the four networks. Caveat: training loss only, there is no validation loss per pass.
- [`artifacts/tables/v2/checks.csv`](artifacts/tables/v2/checks.csv): 200 numbers of these tables next to their reference; 192 are the same, 8 differ for a written reason. A run can differ by 0.001 to 0.003 between an entry of the record and these tables: every run was scored again, when the holes in the flight data were left out. For the report, use the tables.
- Transfer between seasons or between stations was not tested on this side.

Every table of this list except `runs.csv` and `runs_old_alarm_rule.csv` is made by
[`scripts/analysis/v2/report_tables.py`](scripts/analysis/v2/report_tables.py) (laptop), on validation days only.

### 3. Detection curves of every model (the supervisors' sketch)

#### First approach

- [`report/figures/v1_all_models_29_weeks.png`](report/figures/v1_all_models_29_weeks.png): all 29-week models (HGB, CNN, the four x22 arms), validation days left, test folds right. Made by `python -m acras_v1.research.curves --runs ... --split val` and `--split test --unseal` in `scripts/kuma/v1/curves.sbatch` (code 40503be, Kuma), drawn by `scripts/analysis/v1/plot_curves.py`. Main numbers on test: operating points CNN 85.3 % at 22.5 false alarms per day, x22c 85.5 %, x22b 84.1 %, x22a 82.9 %, x22d 82.4 %, HGB 73.2 % at 25.3 per day; at 10 per day CNN 71.2 %, HGB 57.8 %. Caveat: the arms' test folds were opened for this figure only (R58), after every decision was taken.
- [`report/figures/v1_all_models_26_weeks.png`](report/figures/v1_all_models_26_weeks.png): the 26-week models (HGB, CNN, three CRNNs), same layout. Made by the same module at code 240706f on the laptop (the 26-week results need the 26-week fold layout). Main number on test at 10 false alarms per day: HGB 56.7 %, CNN 69.8 %, CRNN x20b 71.1 %. Caveat: CRNN gains at low false-alarm rates did not hold at the operating point.
- Raw curve tables and default figures: [`artifacts/tables/v1/29_weeks/research/curves_29w/`](artifacts/tables/v1/29_weeks/research/curves_29w/), [`artifacts/tables/v1/26_weeks/research/curves_26w/`](artifacts/tables/v1/26_weeks/research/curves_26w/) (`det_val.csv`, `det_test.csv`: recall at 1, 2, 5, ... 1,000 false alarms per day and at the operating point). The first version with three models is in [`artifacts/figures/v1/`](artifacts/figures/v1/).

#### Second approach

- [`report/figures/v2_detection_curve_validation.png`](report/figures/v2_detection_curve_validation.png): **the figure to use for the progress on validation days**: share of passages found against false alarms per station-day for LightGBM, the first window CNN, the fixed reference and the final model, 61 validation days, both stations together. Made by `report_tables.py figures` from [`artifacts/tables/v2/curves_61days/`](artifacts/tables/v2/curves_61days/) (the same curves per station are there). Main numbers: at 1 false alarm per station-day 56.0 %, 70.0 %, 79.9 % and 85.7 %. Caveat: validation days, with thresholds chosen on the scored days.
- [`artifacts/tables/v2/curves_44days/`](artifacts/tables/v2/curves_44days/): the first ladder, from a constant answer to the first window CNN, on the 44 earlier days, under the common alarm rule. Never next to the curves of 61 days.

The four figures below are older. They were made by `acras-v2 curves` on the laptop.

- [`artifacts/figures/v2/detection_curves_loop.png`](artifacts/figures/v2/detection_curves_loop.png): 61 validation days, one panel per station; LightGBM, first window CNN, first kept sequence network, and the average of four networks that is the fixed reference (code cecfff5). Main number: the average finds 80 % of the passages at 1 false alarm per station-day and 89 % at 5. Caveat: older than the final model.
- [`artifacts/figures/v2/detection_curves_61days.png`](artifacts/figures/v2/detection_curves_61days.png): the first references only, LightGBM and CNN, per station (code 27ca4d9). Main number: at 5 false alarms per station-day, CNN 84 % and LightGBM 74 %.
- [`artifacts/figures/v2/detection_curves_cnn.png`](artifacts/figures/v2/detection_curves_cnn.png): CNN and LightGBM with and without the extra hours, 44 days (code 36f2c3b). Main number: without the extra hours the CNN is no better than LightGBM. Caveat: old alarm rule.
- [`artifacts/figures/v2/detection_curves.png`](artifacts/figures/v2/detection_curves.png): the simple models, 44 days (code 70a7d94). Main number: LightGBM finds 66 % at 5 false alarms per station-day. Caveat: old alarm rule.

### 4. Research screens and final checks (what was tried and why it was not adopted)

#### First approach

- [`artifacts/tables/v1/29_weeks/research/stage0/`](artifacts/tables/v1/29_weeks/research/stage0/): validation screens of the four x22 arms against the CNN: `pair_paired_*` (change in recall with bootstrap interval and per fold), `pair_stations_*`, `pair_airport_path_*` (Tannay approach sector), `pair_fa_kinds_*` (false alarms by kind per day). Made by `python -m acras_v1.research.stage0 --pair --runs x0_cnn,ARM --split val` (`scripts/kuma/v1/stage3.sbatch`, Kuma). Main numbers: x22a -0.018, x22d -0.006, x22b +0.020, x22c +0.041.
- Final checks, test folds: [`artifacts/tables/v1/29_weeks/research/stage0/sealed/`](artifacts/tables/v1/29_weeks/research/stage0/sealed/) (x22c), [`artifacts/tables/v1/26_weeks/research/stage0/sealed/`](artifacts/tables/v1/26_weeks/research/stage0/sealed/) (CRNN x20b and X5). Main number: every gain between +0.002 and +0.009, none significant.
- Per-arm summaries on test folds: [`artifacts/tables/v1/29_weeks/research/sealed/`](artifacts/tables/v1/29_weeks/research/sealed/), [`artifacts/tables/v1/26_weeks/research/sealed/`](artifacts/tables/v1/26_weeks/research/sealed/).
- 26-week analyses (stage 0, validation days only): [`artifacts/tables/v1/26_weeks/research/stage0/`](artifacts/tables/v1/26_weeks/research/stage0/): X1 false-alarm attribution and ceilings, X2 missed passes by stratum (distance, station, season, aircraft type, elevation), X4 score transforms, X5 averaging, CRNN screens. Record §4.6-4.8 explains each table.
- Rulings R47-R48 (noise bar, X5), R52-R53 (CRNN), R55-R58 (x22 arms) give the rule fixed before each readout and its result.

#### Second approach

- [`report/3_all_experiments.md`](report/3_all_experiments.md), entries 18 to 46 and 50 to 53: one entry per question, with what was done, the result, how to read it and the decision. Made by `acras-v2 compare` and [`scripts/analysis/v2/compare_smoothed.py`](scripts/analysis/v2/compare_smoothed.py), with the keep rule fixed beforehand ([`report/2_what_worked_what_failed.md`](report/2_what_worked_what_failed.md), step 3). One exception: the window CNN also takes 64 passes, without a proven gain (entry 46).
- What was kept. Each gain is measured against the base of that moment, without the 30 s mean, so the gains do not add up:

  | Change | Gain | Entry |
  |---|---|---|
  | weights averaged over the end of the training, sequence network | +0.017 | 27 |
  | the seconds near the closest approach count more in training | +0.017 sequence network, +0.018 window CNN | 37 |
  | frequency bands that grow by 2 %, in place of 5 Hz bands | +0.012 sequence network, +0.013 window CNN | 38 |
  | harder examples at each pass (mixed, weakened, moved, partly hidden), with 32 passes in place of 8, sequence network | +0.012 | 34, 46 |
  | 64 passes in place of 32, sequence network | +0.006 | 46 |
  | twice the filters, sequence network | +0.007 | 46 |
  | full direction maps, window CNN only | +0.022 | 44 |

- 1 Hz spectrograms passed on the window CNN (+0.011, entry 29). The bands that grow by 2 % then did better with a fifth of the size (entry 38).
- Measured and left open: an answer 30 s later, +0.009 to +0.015 (entry 45).
- Not kept: more sound from summer 2025 (19), training without the faint passages (20, -0.010), pistons counted 3 times (21, -0.026), very low frequencies (22), a 60 s window (24, 27), a second stage that judges the first (28), two stations that listen together (32), eight settings of the sequence network (33), training on its own false alarms (35), side tasks (36), recurrent or attention layers (39), a threshold that follows the last hour (40), the eight microphones taken apart (41), ordinary hours without propeller (42), a window CNN with twice the filters (50), direction maps hidden half of the time (51), a CRNN with the new recipe (52), 128 passes in place of 64 (53).
- Main caveat: all of this is measured on the same days. Only the final model was scored on days kept aside (entry 54).

### 5. False-alarm analysis

#### First approach

- Record §6: profile of the 473 CNN false alarms on validation days (76 % overlap a jet or helicopter, 63 % at Tannay, median length 11 s), flight-data attribution (which aircraft the sound points at), the airport axis (88 of 100 jet-explained alarms at Tannay come from 30-150°), per-station threshold. Scripts: [`scripts/analysis/v1/`](scripts/analysis/v1/) (`fa_profile.py`, `fa_aircraft.py`, `fa_axis.py`, `axis_props.py`, `jet_null.py`, `per_station_th.py`), run on the laptop against the 26-week caches. Caveat: the per-event outputs stay local (they carry times and aircraft identifiers).
- `fa_kinds` tables (section 4 above): false alarms per day by kind for every x22 arm, validation and test.

#### Second approach

- Record, [entry 43](report/3_all_experiments.md#entry-43-what-are-the-false-alarms-that-are-left-no-training): what is left at 1 to 5 false alarms per station-day. Made by [`false_alarm_aircraft.py`](scripts/analysis/v2/false_alarm_aircraft.py) and [`untracked_aircraft.py`](scripts/analysis/v2/untracked_aircraft.py) (laptop, validation days). Main numbers, final model: a jet within 5 km in 23 % of the 99 surest alarms, against 37 % of random moments of the same days and hours; 29 % [19, 38] of the alarms at 5 per station-day are estimated to be aircraft missing from the flight data. Caveats: the estimate supposes that unknown aircraft ring at the other station as often as known ones; at 1 per station-day it is not stable (19 %, and 42 % with an earlier average); nobody has listened to the alarms yet.
- [`artifacts/tables/v2/false_alarms/`](artifacts/tables/v2/false_alarms/): the numbers behind entry 43 for the final model: closest known aircraft of the false alarms and of random moments, how often the other station rings too, estimated share of unknown aircraft. Made by `report_tables.py`. Caveat: the estimate supposes that unknown aircraft ring at the other station as often as known ones.
- Record, entry 12: the 358 false alarms of the first window CNN at 5 per station-day. Made by [`false_alarm_causes.py`](scripts/analysis/v2/false_alarm_causes.py) and [`false_alarm_patterns.py`](scripts/analysis/v2/false_alarm_patterns.py). Main number: 60 % have no tracked aircraft within 10 km. Caveat: old alarm rule, under which one event could count several times.
- Record, entry 49: broken flight tracks explain at most a few false alarms in a hundred (521 alarms against 5,210 random moments; [`broken_tracks.py`](scripts/analysis/v2/broken_tracks.py)).
- The 76 % of alarms of the first approach that overlap a jet or a helicopter pass and the 23 % above are not the same measure: the models, the days and the distance differ. Both records give what chance alone would give: 60 % by seconds in the first approach (§6.1), 37 % here.

### 6. Data

#### First approach

- [`report/4_data_and_preprocessing.md`](report/4_data_and_preprocessing.md), part 1: downloads, passes per station, quality gate (which days failed and why), station faults, delay calibration, label seconds per class, noise maps, training windows per station and cross-validation group. 29-week state, 26-week values alongside.
- [`docs/v1_design/data_pipeline.html`](docs/v1_design/data_pipeline.html): diagram of the pipeline from download to training windows (download the file and open it in a browser; GitHub shows its source).
- [`artifacts/tables/v1/29_weeks/snapshots/`](artifacts/tables/v1/29_weeks/snapshots/): label seconds, windows and inaudible passes per station and week before R54, after stage 1 and after stage 2 (used to check that adding weeks did not change the old ones).
- [`docs/runbook.md`](docs/runbook.md): how the data run is done, step by step.

#### Second approach

- [`report/4_data_and_preprocessing.md`](report/4_data_and_preprocessing.md), part 2: propeller passages per day over 487 days, the 60 days chosen first, uptime, how each aircraft got its type, how far above the background a propeller line rises with distance. Made by `acras-v2 report` (code b387522, laptop). Main numbers: 14.8 passages per day at Sauverny and 13.1 at Tannay, 20.7 % and 15.1 % of them pistons. Caveat: written before the 5° rule (its 1,741 passages on 48 training days become 1,280 with it), before 17 winter days were added to the folds, and without the extra hours.
- [`report/figures/v2_audibility_vs_distance.png`](report/figures/v2_audibility_vs_distance.png), tables in [`artifacts/tables/v2/audibility/`](artifacts/tables/v2/audibility/): how far a propeller is heard, per station and engine. Made by `report_tables.py`. Main number: at Sauverny the median line of a piston is 29.6 dB above the background at 1 to 2 km and 13.2 dB at 7 to 8 km, where the background alone gives 11.1 dB. Caveat: counted in seconds and not in passages, on 48 days without any test day.
- [`src/acras_v2/resources/splits.json`](src/acras_v2/resources/splits.json): the days in use with their folds: 65 days, 61 of them scored (the 4 others are next to a test day), and the 12 test days. [`src/acras_v2/resources/splits_44days.json`](src/acras_v2/resources/splits_44days.json) is the earlier version. Made by `acras-v2 select-days`, then `add-fold-days` for the 17 winter days.
- Extra hours: 6,844 hours kept of 7,368 downloaded (R83, record entry 2); 384 days in use since the winter days moved to the folds (entry 18). Whole period, test days left out: 10,173 passages, 17 % without any visible sign (entry 20).
- The 37 hand-made features of LightGBM, each with its reason, and whether it was measured or reasoned: end of [`report/4_data_and_preprocessing.md`](report/4_data_and_preprocessing.md). Caveat: chosen by hand, not tuned.
- What the API gives and its limits, and how a propeller aircraft is told from a jet (sources and licences): same document. Main number: the flight data stops 8.1 km from each station on one side.
- [`docs/runbook.md`](docs/runbook.md), part 2: how the data run is done, step by step.

### 7. Experiment record (master list of facts)

- [`report/3_all_experiments.md`](report/3_all_experiments.md): everything that was trained, measured and found, in one document. [Section 0](report/3_all_experiments.md#0-the-project-in-steps): the project in steps, on one page. **Part 1** (§1 to §9), first approach: every preprocessing version, training run, readout, failure and change, each with its source: data (§2), methods (§3), runs (§4, incl. §4.12 x22 arms, §4.13 Task 20), failures and fixes (§5), false alarms (§6), infrastructure and compute times (§8), open items (§9). **§10**: the two approaches side by side, and the same days for both. **Part 2**, second approach: one line per experiment, the common rules, then entries 1 to 54; read entry 31 (the fixed reference), 34 to 46 (the changes), 47 (the final model) and 54 (the test days) first. Start here for any number not listed above. Caveat: entries 1 to 13 use an older alarm rule.
- [`report/2_what_worked_what_failed.md`](report/2_what_worked_what_failed.md): **what worked, what did not, what we learned**, for both approaches, then the plan of the experiments, the known limits, what is left to do and the ideas not tried.
- Compute times of the second approach: column `minutes` of [`runs.csv`](artifacts/tables/v2/runs.csv). A `tcn_big64` run takes about 5 h 20 min for its five folds on a slice of an H100.

### 8. Rulings (why each decision was made)

- [`report/5_decisions.md`](report/5_decisions.md): every decision with what was decided, why, and for the first approach what it would cost if wrong. **R1 to R58**, first approach. Key ones: R33-R35 (quality gate, study weeks), R43 (5 km radius, from the supervisors' meeting), R45 (threshold rule), R47 (noise bar), R54 (three more months), R55-R58 (hard negatives, final checks, curves). **R59 to R92**, second approach. Key ones: R73 (minimum elevation of 5°), R75 (preprocessing), R77 (how experiments are compared), R81 (the output is a probability), R84 to R86 (common scoring, common alarm rule, keep rule), R88 (holes in the flight data), R90 (the fixed reference), R91 (the new recipe and the form of the final model), R92 (the model frozen, and how the test days are scored).

### 9. Design documents (methods)

#### First approach

- [`docs/v1_design/detector_design.md`](docs/v1_design/detector_design.md): the detector design: data, labels, windows, models, evaluation protocol.
- [`docs/v1_design/crnn_design.md`](docs/v1_design/crnn_design.md): the CRNN, detection curves and calibrated scores.
- [`docs/v1_design/hard_negatives_design.md`](docs/v1_design/hard_negatives_design.md): the false-alarm investigation and the x22 arms.
- Implementation plans (step lists, not needed for the report): [`docs/v1_design/`](docs/v1_design/).

#### Second approach

- [`report/2_what_worked_what_failed.md`](report/2_what_worked_what_failed.md): preprocessing settings with their support, rules of the experiments, what was tried in which order.
- [`report/4_data_and_preprocessing.md`](report/4_data_and_preprocessing.md): the inputs and the 37 hand-made features, each with its reason.

### 10. Delivered models

#### First approach

- [`artifacts/models/`](artifacts/models/): `v1_cnn` (the delivered CNN, called `final` and `final_cnn` in the record) and `v1_boosted_trees` (`final_baseline`). Each holds the model, its threshold, its calibration, the four noise maps and its provenance in `meta.json`. Copy one to `models/final/` to use it:

  ```python
  from acras_v1.detector import predict
  p = predict(sonic_records, "ACRAS2-8")  # pandas Series: P(propeller) per second, NaN where unscorable
  ```

  `predict` returns calibrated probabilities (0.7 reads as about 70 %); an alarm needs the raw score at or above the bundle threshold for at least 3 s (gaps of 5 s or less merged). Caveat: a second is scored only with at least 60 s of earlier sound (600 s recommended, for the hum removal).

#### Second approach

- [`artifacts/models/v2_final_model/`](artifacts/models/v2_final_model/): the four runs of the final model, `tcn_big64`, `tcn_big64_seed1`, `cnn_recipe64_maps` and `cnn_recipe64_maps_seed1`. Each folder holds the weights of its five folds (`fold0.pt` to `fold4.pt`), its settings (`<run>.toml`) and the training log of each fold (`cnn_meta_*.json`). Trained on Kuma (code 3d60e10 and 5ec2f29 of the separate repository). Loaded by [`src/acras_v2/final_model.py`](src/acras_v2/final_model.py):

  ```bash
  uv run acras-v2 detect ACRAS1-8/2025-11-21 --out detections.parquet   # station, second, probability
  ```

  Main number: 0.910 on the validation days. Caveats:
  - `detect` gives probabilities and no alarm: the thresholds of each fold for 1, 2, 5, 10 and 20 false alarms per station-day are in `artifacts/tables/v2/test_days/final_model.json`, and the result is reported as the whole curve, without one operating point;
  - its probability is too high as a chance of a propeller; the correction fitted on validation is in the same file (Platt, after the 30 s mean), and `detect` does not apply it;
  - on a validation day, the networks that did not train on it answer, and this is what gives 0.910. On any other day the five folds are averaged, and that has not been scored;
  - test days are refused;
  - the command reads prepared inputs (the packs and the `log` and `dir` blocks), so it needs the data of that day ([Running the code](#running-the-code)).

### 11. Scripts

#### First approach

- [`scripts/kuma/v1/`](scripts/kuma/v1/): the Slurm jobs of the R54 rebuild (`stage1*.sbatch` data, `stage2.sbatch` CV and final bundles, `stage3*.sbatch` x22 arms, `stage4.sbatch` final check, `curves.sbatch`), code update by git bundle (`update_code.zsh`), job watchers, and the snapshot and comparison scripts.
- [`scripts/analysis/v1/`](scripts/analysis/v1/): false-alarm analyses (section 5), the review pack (`review_pack.py`, local images) and the report curve figures (`plot_curves.py CURVES_DIR OUT_PNG TITLE`).

#### Second approach

- [`scripts/kuma/v2/`](scripts/kuma/v2/): `push_code.sh` copies the committed code to Kuma in a folder named after the commit, `cnn.sbatch` trains the networks of one or more run files, `tonal.sbatch` makes the 2 % frequency bands, `setup.sbatch` checks the GPU, `env.sh` holds the paths. Caveat: the paths are those of one scratch folder, change them to use another account.
- [`scripts/analysis/v2/`](scripts/analysis/v2/): one script per question, most with their command at the top of the file. They read saved detections and train no network. The most useful ones: `mix_and_smooth.py` (averages of networks and the 30 s mean), `compare_smoothed.py` and `compare_groups.py` (where a change helps), `false_alarm_*.py` and `untracked_aircraft.py` (section 5), `short_passages.py` (entry 48), `compare_approaches*.py`, `common_rule.py` and `crossed_test.py` (section 12).

### 12. Both approaches on common ground

- [`artifacts/tables/v2/compare_approaches/`](artifacts/tables/v2/compare_approaches/): the 26 common days. `steps.csv` (from the first approach to the final model, figure [`v1_to_v2_steps_same_days.png`](report/figures/v1_to_v2_steps_same_days.png)), `common_rule.csv` (common alarm rule), `first_rules.csv` (rules of the first approach), `crossed_test.csv` (the first network on the new data), `groups.csv`, `smoothed.csv`, `hit_rules.csv`, `gate.csv`. Made by [`steps_on_common_days.py`](scripts/analysis/v2/steps_on_common_days.py), [`compare_approaches.py`](scripts/analysis/v2/compare_approaches.py), [`common_rule.py`](scripts/analysis/v2/common_rule.py) and [`crossed_test.py`](scripts/analysis/v2/crossed_test.py) (laptop, no training). Main numbers: 0.533, 0.722, 0.790, 0.858, 0.891. Caveat: validation days of the second approach.
- The common rule is coded twice: [`src/acras_v1/research/common_rule.py`](src/acras_v1/research/common_rule.py) and `COMMON` in [`src/acras_v2/evaluation.py`](src/acras_v2/evaluation.py). They differ on aircraft between 5 and 10 km (record §10.2 and §10.4): never put a number of one next to a number of the other.

### 13. Report file

- [`report/report.tex`](report/report.tex) and [`report/literature.bib`](report/literature.bib): the report in the course template: 4 pages at most up to the conclusion, then ethics, references and appendix. Its two figures, [`steps.pdf`](report/figures/steps.pdf) and [`curves.pdf`](report/figures/curves.pdf), are drawn from the tables of `artifacts/tables/v2/` by [`scripts/analysis/report_figures.py`](scripts/analysis/report_figures.py). To compile it, put the folder `report/` on Overleaf.
- The use of AI tools is described in the appendix of the report.

## Reading the results

Plain explanations of the results.

### First approach

1. **The CNN is the clear winner over the hand-made-feature baseline**, everywhere: +0.14 recall in cross-validation and +0.30 on the held-out days, at similar false-alarm rates. Learning from the direction maps matters.
2. **Three challengers looked better on validation days and gave nothing on test folds** (+0.035 → +0.009, +0.031 → +0.006, +0.041 → +0.002). The likely reason: validation days hold about 330 passes, so the best of several arms is partly the luckiest one. The protocol (screen on validation, one fixed final check on test) caught it each time; this is a result worth reporting.
3. **Run-to-run noise is about the size of the gains we chased**: six trainings of the same CNN on the same 29 weeks give 0.838 to 0.869 on the test folds, and five seeds spread by S = 0.018 on validation days. Any gain under about 0.02 is not distinguishable from noise, and the headline CV number (0.869) is the luckiest of the six; about 0.85 is the fairer estimate.
4. **Most false alarms overlap a jet, and few come from one for sure.** On validation days 76 % overlap a jet or helicopter pass, mostly at Tannay on the airport approach, but 60 % would by chance, and the sound points at a jet or helicopter for only 26 %. Teaching the CNN its own false alarms (x22c) cut jet false alarms on test only from 9.5 to 9.0 per day, with no gain in recall. On the test-fold curves every x22 arm lies on or under the CNN's line; x22b, which was never final-checked, sits at 84.1 % against the CNN's 85.3 % and would have failed too.
5. **Distance is the main limit**: recall is high within 3 km and drops beyond. The supervisors' advice (signal-to-noise too low beyond 5 km) is why the core radius is 5 km (R43).
6. **Tannay is harder than Sauverny** (louder background, more jets): held-out recall 0.76 against 0.94.
7. **Held-out numbers are lower than cross-validation (0.81 against 0.87)** but within their interval: 73 passes cannot pin recall closer than about ±0.09.
8. **A threshold does not transfer between sites or seasons.** Trained and thresholded at quiet Sauverny, the CNN raises 8.5 false alarms per hour at Tannay; thresholded in winter, 2.5 per hour in summer. Recall holds up better than the false-alarm rate. A new station would need its own validation days to set its threshold.
9. **Data limits to state**: truth exists only for aircraft with ADS-B; false alarms are an upper bound (aircraft without transponder count as false alarms); Tannay had a fault from July to August 2026 and in spring 2026, so the added months are mostly Sauverny data.

### Second approach

1. **The last step, from 0.877 to 0.910, kept the same form of detector and changed its training and its inputs**: the seconds near the closest approach count more, the frequency bands grow by 2 %, the examples are harder and change at each pass, and the training is longer.
2. **Variety came before size.** A larger network was useless while it saw the same examples again and again. Once the examples changed, longer training and a larger network both helped (entries 33, 34 and 46).
3. **More data helped the network and not the trees.** Without the extra hours the first window CNN loses 0.08 (common rule); LightGBM does not move (entries 3 and 14).
4. **Two kinds of networks are worth more than more seeds of one**: they do not make the same mistakes (entry 31).
5. **Far and low pistons are the weakest group** (0.454 with the final model, entry 47). Pistons are 23 % of the passages and were 60 % of the misses of the first window CNN (entry 18). At 1 false alarm per station-day the final model misses 203 of the 1,422 passages; 72 are still missed at 20 (record, just before entry 48). In a small test, the eight microphones taken apart did not bring the faint pistons out (entry 41).
6. **Jets do not explain the false alarms that are left**, when they are compared with random moments (entry 43). Read this together with note 4 of the first approach's list before writing about jets: the two were not measured the same way.
7. **One large gain was not real.** Letting the two stations listen together gave +0.035. It came from alarms for aircraft between 5 and 10 km, which the rule does not count. Once they are counted, the gain is -0.005 (entry 32).
8. **Limits to state**: 0.910 is a validation score, after 98 settings scored on the same days, 65 of them in one round, with thresholds chosen on these days; the 12 test days give 0.889 with a wide interval (0.812 to 0.939), and more false alarms than aimed at; aircraft without ADS-B count as false alarms; the 30 s mean delays the alarm (on the first window CNN, from 18 s to 27 s after the aircraft enters the zone, medians, entry 14).

## Not in git

### Files of the first approach

| What | Where | Why |
|---|---|---|
| Raw data: sound, flight tracks, meteo (about 13 GB), labels and training windows | the laptop that holds the API key (`data/`), and Kuma (`~/acras/data`) | size, and the data come through a personal API key; never on shared storage |
| Per-pass and per-event files: `eval_passes_*`, `eval_events_*`, `manual_check.csv`, `results/fa_analysis/` | laptop `results/` | they carry aircraft identifiers and times |
| Review images (spectrograms of false alarms) | laptop `results/review/` (`fa_val_x0_cnn/`, `heldout_cnn/`) | derived from the recordings; open `index.html` on the laptop |
| Per-second scores and truth of every research fold (parquet) | laptop `results/research/*/fold*/`, Kuma `~/acras/repo/results/research/` | size (about 240 MB per run) |
| x22c's own final bundle (not promoted) | Kuma `~/acras/repo/models/final_cnn_hn_all` | not delivered (R57) |
| Logs of every Kuma job | Kuma `~/acras/logs/`, laptop `results/kuma_r54/logs/` | size; key lines are in the record |

### Files of the second approach

| What | Where | Why |
|---|---|---|
| Raw replies of the API, labels, frames, compact files, features | laptop, `data/v2/` | size, and the terms of use of ACRAS |
| Inputs of the networks: `packs` (10 GB) and `wide` (43 GB) | the same, and Kuma, scratch folder (files there are deleted after 30 days) | size |
| Detections per second, counts and weights of every run | laptop `data/v2/runs/` | size; the weights of the final model are in `artifacts/models/v2_final_model/` |
| Networks of the fixed reference (0.877) | laptop `data/v2/` | size; only the networks of the final model are in git |
| Lists of passages, of aircraft and of false alarms | laptop `data/v2/derived/` and `data/v2/false_alarm_audio/` | they carry aircraft addresses or times |
| Raw sound of some moments | laptop `data/v2/audio_clips/` and `data/v2/false_alarm_audio/` | the microphones can hear voices |
| Tables of aircraft types (ICAO Doc 8643, OpenSky aircraft database) | laptop `data/v2/tables/`, downloaded once by hand ([runbook](docs/runbook.md#21-setup-once)) | their licences forbid sharing them; cite Schäfer et al., "Bringing up OpenSky", IPSN 2014 |

Ask the person who ran the downloads for any of these.

## Running the code

### First approach, command `acras-v1`

```bash
uv sync                    # Python 3.12, dependencies from uv.lock
uv run acras-v1 --help        # every pipeline step: download-*, quality, label, calibrate, noise-maps,
                           # build-dataset, cv, transfer, train-final, select-final, calibrate-bundle,
                           # evaluate-days, review-list, figures
uv run pytest              # tests
```

The data run follows [`docs/runbook.md`](docs/runbook.md); downloads need the personal API key in
`.env` and run one at a time.

### Second approach, command `acras-v2`

```bash
uv run acras-v2 --help                       # every pipeline step: download, build, compact, build-extra, packs, wide,
                                                 # tonal, features, cnn, run, score, compare, errors, curves, detect, report
uv run acras-v2 run NAME                     # train and score a simple model on the laptop
uv run acras-v2 score NAME                   # score a network trained on Kuma
uv run acras-v2 detect ACRAS1-8/2025-11-21 --out detections.parquet   # the final model
uv run pytest tests/v2                       # tests
```

The whole run, from the download to the detector, follows [`docs/runbook.md`](docs/runbook.md).
`NAME` is a file of [`src/acras_v2/resources/runs/`](src/acras_v2/resources/runs/), and a name is used once. The days are
already chosen: do not run `select-days` again, it writes over the files in git. Every reply of the API
is cached, so each step can be stopped and run again; downloads run one at a time.

`uv run pre-commit install` makes `ruff` check `src/acras_v2` before each commit. It does not touch
`src/acras_v1`.
