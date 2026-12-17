# Artifacts

Curated copies of results that `results/`, `models/` and the data folder (git-ignored) hold locally, kept in git so
that a reader can check every number without the data. Aggregates and trained bundles only: no raw
recordings, no per-second scores, no per-pass or per-event lists (they carry aircraft identifiers
and times). The full record of what each table means is [`report/3_all_experiments.md`](../report/3_all_experiments.md): sections 1 to 9
for the first approach, entries 1 to 54 for the second.

**`v1` is the first approach, `v2` the second one.** Start with the two tables that cover both:

- [`best_results.csv`](best_results.csv): the best of each phase, with its measure, its days and its source. As a page: [`report/1_best_results.md`](../report/1_best_results.md).
- [`all_tests.csv`](all_tests.csv): every test of both phases, 82 lines: what was tested, the theme (data, inputs, network, training, after the network, ...), the verdict, the
  result and where it is told. The verdicts: `worked`; `no clear gain` (too small for the noise, or not confirmed); `worse`; `worked, not taken`; `choice` (made for another reason than a score); `analysis` (no change was tested); `final result`.
  Written by hand from the record for v1. For v2, made from `tables/v2/experiments.csv`, with the verdict of twelve entries and three more lines written by hand from the text of the record. The scores of two alarm rules are not comparable: the rule is in the last column. As a page: [`report/2_what_worked_what_failed.md`](../report/2_what_worked_what_failed.md).

Then the detail of each phase: [first approach](#first-approach), [second approach](#second-approach), and the [final model](#final-model).

The scores of the two approaches do not follow the same rules: read
[section 10 of the record](../report/3_all_experiments.md#10-the-two-approaches-side-by-side) before you put two numbers side by side. The one table where every model is scored
on the same days with the same rule is [`tables/v2/compare_approaches/steps.csv`](tables/v2/compare_approaches/steps.csv).

## First approach

| Folder | Content | Origin |
|---|---|---|
| [`tables/v1/26_weeks/`](tables/v1/26_weeks/) | cross-validation and transfer on 26 study weeks, one folder per version: `core_3km/`, `core_5km_coarse_threshold/` (R43, R44, with the transfer runs, which were not run again with the refined threshold), `core_5km_refined_threshold/` (R46). `research/`: the CNN with other seeds (`x0_cnn_seed*`), the networks with memory (`x20*_crnn`), the average of two models (X5), detection curves (`curves/`, `curves_26w/`) | `results/` on the laptop |
| [`tables/v1/29_weeks/`](tables/v1/29_weeks/) | the same after three more weeks (R54): `cv_cnn.csv`, `cv_baseline.csv`, `transfer_*.csv`. `research/`: seeds, the versions with motion and noise channels and with their own false alarms (`x22a` to `x22d`), recall per month, `curves_29w/`. `snapshots/`: delay fit, inaudible passes, label seconds and training windows per station and week | `~/acras/repo/results` and `~/acras/logs` on Kuma |
| [`tables/v1/held_out_days/`](tables/v1/held_out_days/) | **the best result of v1:** the 4 held-out days, read once (Task 20): `eval_{cnn,baseline}.csv`, `curve_*.csv`, `table_*.csv` (by station and season, period, distance, engine) and the log | `results/` on the laptop |
| [`report/figures/earlier/v1/`](../report/figures/earlier/v1/) | detection rate against false alarms per day, validation days and test folds | `results/research/curves/` |
| [`models/v1_cnn/`](models/v1_cnn/), [`models/v1_boosted_trees/`](models/v1_boosted_trees/) | the delivered CNN (`final` and `final_cnn` in the record: one model, two names) and the baseline (`final_baseline`); each with its threshold, Platt calibration, noise maps and provenance in `meta.json` | `models/` on Kuma, code 40503be |

In both `research/` folders, `stage0/` holds the comparisons on validation days, `stage0/sealed/` the final checks on test folds (X5, x20b and x22c), and `sealed/` the test folds of each version. The
figures for the report are `report/figures/v1_*.png`. Earlier names of these folders, as the record cites them: `laptop`, `kuma_r54` and `task20`.

Left out on purpose:
- `results/review/` (spectrogram images of false alarms) and `results/fa_analysis/` (per-event
  lists): derived from the recordings, with times and aircraft identifiers; they stay on the laptop.
- Per-second score and truth parquet files of the research runs.
- Task 20's per-pass and per-event files (`eval_passes_*`, `eval_events_*`) and `manual_check.csv`: pass ids and event times.

Scripts that produced the Kuma tables and the false-alarm analyses are in `scripts/kuma/v1/` and
`scripts/analysis/v1/`.

## Second approach

| Folder | Content | Origin |
|---|---|---|
| [`tables/v2/`](tables/v2/) | `runs.csv`: one line per run, 202 runs, [columns below](#columns-of-runscsv). `runs_old_alarm_rule.csv`: the first 23 runs as they were scored before the alarm rule changed | written by `acras-v2 run` (laptop) and `acras-v2 score` (networks trained on Kuma) |
| `tables/v2/experiments.csv` | one line per experiment, 56 lines: question, change, what it is compared with, score, gain with its 95 % interval, folds better, verdict, decision | written by hand from the record; every number is checked against it by the part `experiments` of `scripts/analysis/v2/report_tables.py` |
| `tables/v2/curves_61days/`, `curves_44days/` | detection curves: `points.csv` (share of passages found at 1, 2, 5, 10 and 20 false alarms per station-day, score, days and passages; both stations and each alone) and `curve.csv` (28 rates from 0.5 to 50). 61 days: from LightGBM to the final model (0.910) and its late version (0.916). 44 days: from the constant to the first window CNN. Never compare the two folders | `report_tables.py`, part `curves`, from the saved counts |
| `tables/v2/groups/`, `averages.csv`, `seeds.csv`, `training_history.csv` | passages found per group; what averaging and the 30 s mean bring; spread between seeds; training loss per pass and fold | `report_tables.py`, parts `groups`, `averages`, `seeds`, `history` |
| `tables/v2/compare_approaches/steps.csv` | **from the first approach to the final model, step by step, on the same 26 days:** score, share found at each rate, gain over the first approach with its interval (record §10.3.4) | `scripts/analysis/v2/steps_on_common_days.py` |
| `tables/v2/compare_approaches/`, other files | the same 26 days in detail (entries 15, 16 and 26): `our_rules.csv` (rules of the second approach), `first_rules.csv` (rules of the first), `common_rule.csv`, `hit_rules.csv`, `groups.csv`, `versus.csv` (gains), `smoothed.csv` (after a 30 s mean), `gate.csv` (without the faulty station-days), `crossed_test.csv` and `crossed_test_gains.csv` (the first network on the new data). The model `first_cnn` is the delivered CNN of the first approach | outputs of `compare_approaches*.py`, `hit_rules.py` and `common_rule.py`, copied by `report_tables.py`, part `two_approaches`, which scores the crossed test again |
| `tables/v2/alarm_rule/` | the alarm rules, and smoothing with its delay (entry 14) | outputs of `scoring_rules.py` and `smoothing_delay.py`, copied by the same part |
| `tables/v2/false_alarms/`, `audibility/` | what the false alarms of the final model are (entry 43); how far a propeller stands out of the background, by distance | `report_tables.py`, parts `false_alarms`, `audibility` |
| `tables/v2/averages.csv`, `groups/`, `curves_*/` | these files still call the final model "proposed model", its name when they were made. In `compare_approaches/common_rule.csv`, the rule called `proposed` is the common alarm rule (R84), and no model | |
| `tables/v2/checks.csv` | 200 numbers of these tables next to their reference (`runs.csv` for a run, the record for an average): 192 are equal, 8 differ for a reason written in the line | `report_tables.py`, every part |
| [`tables/v2/test_days/`](tables/v2/test_days/) | the final scoring (entry 54): `final_model.json` (frozen thresholds, calibration, fingerprints of the weights), `final_test.json` (passages found and false alarms at the fixed thresholds, curve, per station and engine, for the final model and its two families; second reading without the hum) | `acras-v2 final freeze` and `final score`, Kuma, once |
| [`report/figures/earlier/v2/`](../report/figures/earlier/v2/) | share of passages detected against false alarms per station-day, validation days: `detection_curves_loop.png` (61 days, one panel per station: LightGBM, first window CNN, first kept sequence network, average of four networks, 0.877), `detection_curves_61days.png` (61 days, the first references), `detection_curves_cnn.png` and `detection_curves.png` (44 days, old alarm rule: first CNNs, then simple models) | `acras-v2 curves` on the laptop |
| [`models/v2_final_model/`](models/v2_final_model/) | the four runs of the [final model](#final-model), 25 MB | trained on Kuma, code 3d60e10 and 5ec2f29 |

The figures made for the report are in [`report/figures/`](../report/figures/): `v2_detection_curve_test_days.png`, `v2_detection_curve_test_days_by_station.png`, `v2_detection_curve_validation.png`, `v2_recall_by_group.png`,
`v2_audibility_vs_distance.png` and `v1_to_v2_steps_same_days.png`.

### Columns of `runs.csv`

| Columns | Meaning |
|---|---|
| `name`, `question`, `parent`, `change`, `model`, `seed` | the run, the question it answers, the run it starts from and the one thing that changes; the settings are in `src/acras_v2/resources/runs/<name>.toml` |
| `date`, `code`, `data`, `minutes` | written by the run itself: when it was recorded, code commit (a `+` means uncommitted changes), version of the data, duration of the training |
| `split` | `61days` (179 runs) or `44days` (23 runs): the validation days. Never compare two runs of different splits |
| `score` | mean of the five next columns, without the 30 s mean of the final model |
| `recall_1fa` to `recall_20fa` | share of passages detected at 1, 2, 5, 10 and 20 false alarms per station-day |
| `score_ACRAS1-8`, `score_ACRAS2-8` | the same score for one station |
| `recall_ACRAS1-8`, `recall_ACRAS2-8`, `recall_piston`, `recall_turboprop` | share of passages detected in each group at 5 false alarms per station-day |
| `vs_parent`, `vs_parent_low`, `vs_parent_high`, `folds_better` | gain over the parent, its 95 % interval, number of folds that improve |
| `vs_parent_ACRAS1-8`, `vs_parent_ACRAS2-8` | gain over the parent at one station |
| `keep_rule`, `verdict` | what the rule says for this one seed (`yes`, `no`, `second seed`); `verdict` is empty: the verdicts are in `experiments.csv` |
| `average_precision`, `brier`, `brier_skill` | quality of the probability at each second; Brier after calibration, each fold calibrated on the four others |

The averages of several networks (0.877, 0.910) have no line in the table: they are in entries 31 and 47 of the record. The first 23 runs were
scored again when the alarm rule changed; `runs_old_alarm_rule.csv` is the table before that, with fewer columns and scores that are not comparable.

### Final model

The mean of four runs, then a mean over the past 30 s (entry 47 of the record, R91). It is frozen since R92 and was scored
once on the 12 test days: **0.889** (entry 54). Code: [`src/acras_v2/final_model.py`](../src/acras_v2/final_model.py).

**Files.** One folder per run in `models/v2_final_model/`. No detections, no day list, no aircraft address.

| Run | Network | Inputs | Weights | Score alone |
|---|---|---|---|---|
| `tcn_big64`, `tcn_big64_seed1` | sequence network (TCN), two minutes of past | `log`, `d` | 465,089 | 0.884, 0.883 |
| `cnn_recipe64_maps`, `cnn_recipe64_maps_seed1` | window CNN, the last 30 s | `log`, `dir` | 154,817 | 0.883, 0.879 |

- `fold0.pt` to `fold4.pt`: the weights of the network of each fold (a `state_dict`). There is no network trained on
  all the days.
- `cnn_meta_<fold>.json`: the settings, the number of weights, the loss of each pass and the code commit of that fold.
- `<run>.toml`: the run config, a copy of `src/acras_v2/resources/runs/<run>.toml`.
- `platt.json`: calibration of the run alone (`src/acras_v2/models/calibration.py`). The average does not use it. The files of the
  two sequence networks were missing from the saved results and were fitted again with the same function;
  the fit gives back the saved files of the two CNNs digit for digit, and the Brier scores of `runs.csv`.

**Use.**

```python
from acras_v2.final_model import FinalModel
model = FinalModel.load()                                      # the 20 networks, on the CPU
detections = model.detections([("ACRAS1-8", "2025-11-21")])    # station, t, probability: one row per second
```

Or `uv run acras-v2 detect ACRAS1-8/2025-11-21 --out detections.parquet` (or `.csv`).

It reads, in the data folder (`data/v2`, or `ACRAS_V2_DATA_DIR`), the pack of each station-day and its `log` and
`dir` blocks: commands `packs`, `wide dir` and `tonal log` ([runbook, §2.5](../docs/runbook.md#25-labels-and-inputs)). The `log` block was only ever made
on Kuma: on the laptop, run `tonal log` first (it reads `wide/lf1`), or `detect` stops on the missing file. The day before is read too when it
has a pack, as context. These commands cover the fold days and the extra training days only; the pack of another day
has to be made from code (`packs.build_packs`), and needs the label table of that day.

Which networks answer:

- **Validation day:** the four networks of its fold, which did not train on it. This is what the score below measures.
- **Any other day:** the mean of the log-odds of the five folds. **This choice has not been scored:** every validation
  day was a training day of four of the five networks, so no day is left to measure it on. The code warns when the day
  was a training day.
- **Test day** (`src/acras_v2/resources/test_days.json`): refused. They were scored once, by `acras-v2 final`, and are used up.

5 to 10 minutes per station-day on the laptop CPU, which was busy with other work; a day outside the folds runs five
times as many networks.

**Validation score: 0.910.** 85.7%, 88.3%, 92.2%, 93.6% and 94.9% of the 1,422 passages at 1, 2, 5, 10 and 20 false alarms per
station-day (61 validation days, 5 folds, both stations; Sauverny 0.903, Tannay 0.915). On the 26 days shared with the first approach: 0.891,
against 0.533 for the CNN of the first approach.

**Limits.**

- 98 settings were scored on the same 61 days, 65 of them in one round, so the score is a little optimistic. On the 12 test days: 0.889 (0.812 to 0.939).
- The decision threshold of each rate is chosen on the validation days of each fold. These thresholds are in
  `tables/v2/test_days/final_model.json`; `detect` does not apply them, and the result is the whole curve, without one operating point.
- The probability only ranks the seconds. It is too high as a chance of a propeller. The correction of the average
  (Platt, fitted on the validation days) is in the same file; `detect` does not apply it.
- The score is that of the detections saved on Kuma (GPU). It was not computed again from probabilities made on a CPU.

**What was verified** (laptop CPU).

- The 20 weight files are byte for byte those of the saved results, and load into the networks built from their
  settings (`tests/v2/test_final_model.py`).
- The rule of `final_model.py` on the saved detections gives the score above, and the same table as
  `scripts/analysis/v2/mix_and_smooth.py` gave before it used this module.
- Four validation station-days of three folds (Sauverny 2025-11-21, Tannay 2025-11-07, 2025-11-08 and 2026-06-13) were
  computed again from these weights and compared with the saved detections, on the same seconds:

  | | Largest difference | Median difference |
  |---|---|---|
  | each sequence network | 0.0007 to 0.0010 | 0.0000005 to 0.0000015 |
  | each window CNN | 0.06 to 0.19 | 0.000002 to 0.000012 |
  | the full rule (what `detect` writes) | 0.0017 to 0.0029 | 0.000002 to 0.000004 |

  The large differences of the window CNN have a known cause. It turns the azimuth map around the main direction of
  the window; when two directions are equal first (1% of the seconds at Sauverny, 11 to 13% at Tannay), the GPU and the
  CPU do not pick the same one. Four of the eight CNN comparisons were looked at second by second: every difference
  above 0.0013 is on such a second, and the 1,061 largest ones, run again with the other direction, all fall under
  0.0009. The rest, up to 0.0013, has no established cause.

**Not verified:** the score from probabilities computed on a CPU (an estimated 10 to 20 hours for the 61 days), and the
mean of the five folds on a new day, which ran once on two hours of a training day and cannot be scored.

### Left out on purpose

- Runs that had not finished when the two pipelines were brought together.
- The weights of all the other runs, and the detections per second and counts of every run: they stay on the laptop
  that holds the data (`data/v2/runs/`).
- Lists of passages, aircraft and false alarms, and the raw sound.

Scripts: `scripts/kuma/v2/` (training jobs) and `scripts/analysis/v2/` (analyses without training).
