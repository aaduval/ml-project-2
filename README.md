# ACRAS propeller-aircraft detector

Detects propeller aircraft (turboprops and pistons) in the sound of two ACRAS acoustic stations near
Geneva airport: ACRAS1-8 (Sauverny) and ACRAS2-8 (Tannay, about 1.6 km from the runway-22 approach).
Each station sends one record per second: a spectrum (0.5-800 Hz) and the direction the sound comes
from. ADS-B flight tracks give the truth: a model scores every second, alarms are runs of seconds
above a threshold, and an alarm that overlaps a propeller pass within 5 km is a detection.

This page lists every resource the report can use: what each one shows, how it was made, its main
number and its main caveat, so that anyone in the group can use it without asking. Everything was
produced by code; the report text is ours to write (supervisors' rule: "œuvre personnelle, pas
d'IA"). The section [Notes for the group](#notes-for-the-group-not-report-text) explains the
results in plain words; it is reading material, not text for the report.

Contents: [Headline numbers](#headline-numbers) · [Models](#models) · [Terms](#terms) ·
[Resources for the report](#resources-for-the-report) · [Notes for the group](#notes-for-the-group-not-report-text) ·
[Not in git](#not-in-git) · [Running the code](#running-the-code)

## Headline numbers

| Quantity | Value | Source |
|---|---|---|
| Delivered detector | CNN trained on 29 study weeks (R54), threshold 0.9642 on its raw score (0.149 after calibration) | [`artifacts/models/r54/final/meta.json`](artifacts/models/r54/final/meta.json) |
| **Held-out days, CNN** (4 days x 2 stations, run once) | recall_core **0.808** (59 / 73) at **0.60** false alarms per hour (daytime 0.87 [0.72, 1.05], night 0.05); about 14 false alarms per station-day | [`artifacts/tables/task20/table_period.csv`](artifacts/tables/task20/table_period.csv) |
| Held-out days, HGB baseline | recall_core 0.507 (37 / 73) at 0.51 false alarms per hour | same |
| Held-out curve, read off at ≤ 1 false alarm per hour | CNN 0.822 (at 0.66 / h); HGB 0.425 | [`artifacts/tables/task20/curve_cnn.csv`](artifacts/tables/task20/curve_cnn.csv) |
| Cross-validation, 29 weeks, test folds (2,483 core passes) | CNN 0.869 [0.855, 0.881] at 0.907 / h (the highest of six trainings of the same CNN, which range 0.838-0.869, mean 0.848); HGB 0.732 [0.714, 0.749] at 1.055 / h | [`artifacts/tables/kuma_r54/cv_cnn.csv`](artifacts/tables/kuma_r54/cv_cnn.csv), [`cv_baseline.csv`](artifacts/tables/kuma_r54/cv_baseline.csv) |
| Cross-validation, 26 weeks (before R54, 2,326 core passes) | CNN 0.847 [0.832, 0.861] at 0.86 / h; HGB 0.715 at 1.05 / h | [`artifacts/tables/laptop/_before_r54/`](artifacts/tables/laptop/_before_r54/) |
| Final checks of challengers (test folds, read once) | CNN + HGB average (X5) +0.009 (p 0.44); CRNN x20b +0.006 (p 0.73); CNN + all negatives x22c +0.002 (p 0.72): all fail, CNN stays | rulings R48, R53, R57 |
| Their gains on validation days | +0.035, +0.031, +0.041 | same |
| Noise between identical trainings | 5 seeds on 29 weeks: S = 2 SD = 0.018 on val, test 0.838-0.853 (SD 0.006); on 26 weeks S = 0.013 | record §4.5; [`artifacts/tables/kuma_r54/research/x0_cnn_seed1.csv`](artifacts/tables/kuma_r54/research/x0_cnn_seed1.csv) (and seed2-4), ruling R47 |
| Detection rate at 10 false alarms per day (R54 test folds) | CNN 71.2 %, HGB 57.8 %; the x22 arms 62.2 to 72.0 % | [`report/figures/curves_r54.png`](report/figures/curves_r54.png) |
| Transfer (29 weeks): train on one season or station, test on the other | CNN summer → winter 0.691 at 0.51 / h; winter → summer 0.850 at 2.55 / h; Tannay → Sauverny 0.783 at 0.65 / h; Sauverny → Tannay 0.733 at 8.47 / h | [`artifacts/tables/kuma_r54/`](artifacts/tables/kuma_r54/) `transfer_*.csv` |
| Distance (held-out, all passes) | CNN 0.77 within 3 km, 0.29 at 3-5 km, 0.21 at 5-10 km | [`artifacts/tables/task20/table_band.csv`](artifacts/tables/task20/table_band.csv) |
| What the false alarms are (val days, 473 CNN alarms) | 76 % overlap a jet or helicopter pass; the sound points at a tracked jet for 26 %, at no aircraft within 15 km for 12 % | record §6 |
| Data | 29 study weeks (14 summer, 15 winter), 203 days, 2 stations; 343 labelled station-days; 79,944 training windows of 20 s, 9,993 of them propeller | [`report/data_summary.md`](report/data_summary.md) |

## Models

| Run id | Plain description | Data | Trained on | Status |
|---|---|---|---|---|
| `final` = `final_cnn` | CNN on 20 s windows with two branches, one for the spectrum and one for the direction-of-arrival maps (convolutions of 16, 32, 64 channels) | 29 weeks | Kuma GPU | **delivered** |
| `final_baseline` | HGB: gradient-boosted trees on hand-made features of the same windows | 29 weeks | Kuma | baseline |
| `x0_cnn`, `x0_hgb` | the same two models in the research harness (5 folds), the reference every challenger is compared to | 26 and 29 weeks | laptop / Kuma | reference |
| `x0_cnn_seed1`-`seed4` | the CNN with other random seeds, to measure run-to-run noise | 26 and 29 weeks | laptop / Kuma | noise bar |
| X5 | average of the CNN and HGB scores (no training of its own) | 26 weeks | laptop | failed final check (R48) |
| `x20_crnn` | CRNN: CNN encoder + one-way GRU over time | 26 weeks | laptop | failed screen |
| `x20b_crnn` | CRNN with a two-way GRU (hidden 64) | 26 weeks | laptop | failed final check (R53) |
| `x20c_crnn` | wider CRNN (two-way GRU 128, encoder 64 channels) | 26 weeks | laptop | passed screen, not chosen |
| `x22a_cnn_mo` | CNN + 3 channels for how the sound direction moves | 29 weeks | Kuma | failed screen |
| `x22b_cnn_hn_jet` | CNN trained twice: the second time with its own false alarms that a tracked jet explains, as negatives | 29 weeks | Kuma | passed screen, not chosen |
| `x22c_cnn_hn_all` | same, with all its false alarms as negatives | 29 weeks | Kuma | failed final check (R57) |
| `x22d_cnn_nd` | CNN + a channel for the station's usual background noise | 29 weeks | Kuma | failed screen |

## Terms

- **Core pass**: a propeller pass that comes within 5 km of the station and at least 15° above the horizon. Recall is counted on these.
- **recall_core**: share of core passes with an alarm overlapping the pass. **Causal recall**: share with an alarm overlapping a short window around the moment the aircraft is heard closest (closest approach to closest approach + 20 s, with a small tolerance), the timing a live alert would need.
- **False alarm (FA)**: an alarm that matches no propeller pass: `false_alarm` (no aircraft at all) or `wrong_type` (it overlaps a jet or helicopter). **untracked**: an alarm with no tracked aircraft whose sound direction sweeps across the sky like a moving aircraft (probably one without ADS-B), counted apart. **hit_at_range**: an alarm on a propeller pass that is not a core pass (5-10 km away, or lower than 15°): neither a false alarm nor a core hit.
- **FA/h, FA per day**: false alarms per scored hour or per 24 h; "daytime" counts 06:00-22:00 UTC.
- **Threshold rule (R45)**: the highest recall whose daytime false alarms on validation days stay at or below 1 per hour. The resulting point is the **operating point** (the × on every curve).
- **Study weeks / folds**: weeks are split into 5 groups; each cross-validation fold trains on 3 groups, picks the threshold on one (its **val days**: one whole day per week) and tests on the last (**test folds**: recording slots around passes, plus background).
- **Held-out days**: 4 whole days never used for training, tuning or choosing (2025-07-02, 2025-07-19, 2025-12-16, 2026-02-21). **Robustness days**: 2 days with the Tannay fault (2026-07-29, 2026-08-01), reported apart.
- **W-screen**: the cheap check on validation days (recall up ≥ 0.01, no station down > 0.03, airport-path guard). **W-final**: the decisive check on test folds, read once (gain ≥ 0.02, p < 0.05, interval excluding 0, 4 of 5 folds not worse, false alarms not above the reference, no station down > 0.03).
- **Rn** (R45, R54, ...): a numbered decision in the rulings file, with its date and reason.
- **26 weeks / 29 weeks (R54)**: the data before and after adding April, May and September 2026. Results of the two are never mixed on one axis.

## Resources for the report

Each entry: what it shows, how it was made (command, code commit, machine), its main number and its
main caveat. Commands run from the repository root with `uv run`. "Laptop" is the machine that holds
the data and the API key; "Kuma" is the EPFL SCITAS GPU cluster (account cs-433).

### 1. Held-out evaluation (Task 20): the only untuned numbers

- [`report/figures/detection_curve.png`](report/figures/detection_curve.png): detection rate against false alarms per day on the 4 held-out days, CNN and HGB, × at the operating point. The supervisors' requested graph. Made by `acras evaluate-days --model cnn` / `--model baseline` then `acras figures` (code a9ccc24, laptop, 10 Dec). Main number: CNN 81 % at about 14 per day. Caveat: 73 core passes only, so recall is known to about ±0.09.
- [`report/figures/recall_by_band.png`](report/figures/recall_by_band.png): recall by distance band (0-3, 3-5, 5-10 km), both models. Same commands. Main number: CNN 0.77 / 0.29 / 0.21. Caveat: counts all passes, not only core passes.
- [`artifacts/tables/task20/`](artifacts/tables/task20/): `eval_{cnn,baseline}.csv` (counts per station x day x day/night), `table_station_season.csv`, `table_period.csv`, `table_band.csv`, `table_engine.csv` (with Wilson / Poisson intervals), `curve_*.csv` (the held-out curve), `task20_run.log`. Main numbers: ACRAS1-8 17 / 18, ACRAS2-8 42 / 55; robustness days 23 / 28 but 2.4 false alarms per hour at Tannay. Caveat: 3 of the 4 days lie within a week of training data, so this shows short-term generalisation; `evaluate-days` refuses a second run (held-out days are read once).
- Record §4.13 has all of it in one place, including the flight-data check of the 14 unexplained alarms (1 matches an untyped aircraft, 13 have no tracked aircraft in their direction).

### 2. Cross-validation results

- [`artifacts/tables/kuma_r54/cv_cnn.csv`](artifacts/tables/kuma_r54/cv_cnn.csv), [`cv_baseline.csv`](artifacts/tables/kuma_r54/cv_baseline.csv): per fold and pooled, recall_core with interval, FA/h, precision, counts by outcome and distance band. Made by `acras cv --model cnn|baseline` in `scripts/kuma/stage2.sbatch` (code 40503be, Kuma, 9 Dec). Main number: CNN 0.869 at 0.907 / h. Caveat: thresholds were tuned on these folds' val days; these are development numbers.
- `artifacts/tables/kuma_r54/transfer_{cnn,baseline}_*.csv` ([folder](artifacts/tables/kuma_r54/)): train on one season or station, test on the other (4 directions x 2 models, 5 folds each). Made by `acras transfer --model cnn|baseline --train summer --test winter` (and the other directions) in `scripts/kuma/transfer_*.sbatch` (code 40503be, Kuma, 14 Dec). Main numbers: CNN 0.691 summer → winter, 0.850 winter → summer at 2.55 false alarms per hour, 0.733 Sauverny → Tannay at 8.47 per hour. Caveat: the threshold comes from the training domain, so false alarms on the other side are out of control; the per-fold rates vary widely (Sauverny → Tannay 1.7 to 26.5 per hour).
- [`artifacts/tables/kuma_r54/research/month_breakdown_test.csv`](artifacts/tables/kuma_r54/research/month_breakdown_test.csv): recall and false alarms per month, CNN and HGB. Made by `scripts/kuma/month_breakdown.py` (Kuma). Main number: CNN between 0.77 (February) and 0.96 (October). Caveat: April and May hold 34 and 44 passes.
- [`artifacts/tables/laptop/`](artifacts/tables/laptop/): the history on 26 weeks, one folder per version: `r3km_core/` (3 km core), `coarse_threshold/` and `_before_r45/` (first threshold rule), `_before_r54/` (current rule), with the season and station transfer runs (`transfer_*.csv`). Caveat: 3 km and 5 km runs count different passes and cannot be compared; the 26-week transfer runs use the old threshold rule (the 29-week ones above use the current one).
- Record §4.1-4.4: every CV run in one table, per-fold numbers, transfer table, threshold and calibration of each delivered bundle.

### 3. Detection curves of every model (the supervisors' sketch)

- [`report/figures/curves_r54.png`](report/figures/curves_r54.png): all 29-week models (HGB, CNN, the four x22 arms), validation days left, test folds right. Made by `python -m acras.research.curves --runs ... --split val` and `--split test --unseal` in `scripts/kuma/curves.sbatch` (code 40503be, Kuma, 10 Dec), drawn by `scripts/analysis/plot_curves.py`. Main numbers on test: operating points CNN 85.3 % at 22.5 false alarms per day, x22c 85.5 %, x22b 84.1 %, x22a 82.9 %, x22d 82.4 %, HGB 73.2 % at 25.3 per day; at 10 per day CNN 71.2 %, HGB 57.8 %. Caveat: the arms' test folds were opened for this figure only (R58), after every decision was taken.
- [`report/figures/curves_26w.png`](report/figures/curves_26w.png): the 26-week models (HGB, CNN, three CRNNs), same layout. Made by the same module at code 240706f on the laptop (the 26-week results need the 26-week fold layout). Main number on test at 10 false alarms per day: HGB 56.7 %, CNN 69.8 %, CRNN x20b 71.1 %. Caveat: CRNN gains at low false-alarm rates did not hold at the operating point.
- Raw curve tables and default figures: [`artifacts/tables/kuma_r54/research/curves_r54/`](artifacts/tables/kuma_r54/research/curves_r54/), [`artifacts/tables/laptop/research/curves_26w/`](artifacts/tables/laptop/research/curves_26w/) (`det_val.csv`, `det_test.csv`: recall at 1, 2, 5, ... 1,000 false alarms per day and at the operating point). The 8 Dec version with three models is [`artifacts/figures/`](artifacts/figures/).

### 4. Research screens and final checks (what was tried and why it was not adopted)

- [`artifacts/tables/kuma_r54/research/stage0/`](artifacts/tables/kuma_r54/research/stage0/): validation screens of the four x22 arms against the CNN: `pair_paired_*` (change in recall with bootstrap interval and per fold), `pair_stations_*`, `pair_airport_path_*` (Tannay approach sector), `pair_fa_kinds_*` (false alarms by kind per day). Made by `python -m acras.research.stage0 --pair --runs x0_cnn,ARM --split val` (`scripts/kuma/stage3.sbatch`, Kuma). Main numbers: x22a -0.018, x22d -0.006, x22b +0.020, x22c +0.041.
- Final checks, test folds: [`artifacts/tables/kuma_r54/research/stage0/sealed/`](artifacts/tables/kuma_r54/research/stage0/sealed/) (x22c), [`artifacts/tables/laptop/research/stage0/sealed/`](artifacts/tables/laptop/research/stage0/sealed/) (CRNN x20b and X5). Main number: every gain between +0.002 and +0.009, none significant.
- Per-arm summaries on test folds: [`artifacts/tables/kuma_r54/research/sealed/`](artifacts/tables/kuma_r54/research/sealed/), [`artifacts/tables/laptop/research/sealed/`](artifacts/tables/laptop/research/sealed/).
- 26-week analyses (stage 0, validation days only): [`artifacts/tables/laptop/research/stage0/`](artifacts/tables/laptop/research/stage0/): X1 false-alarm attribution and ceilings, X2 missed passes by stratum (distance, station, season, aircraft type, elevation), X4 score transforms, X5 averaging, CRNN screens. Record §4.6-4.8 explains each table.
- Rulings R47-R48 (noise bar, X5), R52-R53 (CRNN), R55-R58 (x22 arms) give the rule fixed before each readout and its result.

### 5. False-alarm analysis

- Record §6: profile of the 473 CNN false alarms on validation days (76 % overlap a jet or helicopter, 63 % at Tannay, median length 11 s), flight-data attribution (which aircraft the sound points at), the airport axis (88 of 100 jet-explained alarms at Tannay come from 30-150°), per-station threshold. Scripts: [`scripts/analysis/`](scripts/analysis/) (`fa_profile.py`, `fa_aircraft.py`, `fa_axis.py`, `axis_props.py`, `jet_null.py`, `per_station_th.py`), run on the laptop on 8 Dec against the 26-week caches. Caveat: the per-event outputs stay local (they carry times and aircraft identifiers).
- `fa_kinds` tables (section 4 above): false alarms per day by kind for every x22 arm, validation and test.

### 6. Data

- [`report/data_summary.md`](report/data_summary.md): downloads, passes per station, quality gate (which days failed and why), station faults, delay calibration, label seconds per class, noise maps, training windows per station and cross-validation group. 29-week state, 26-week values alongside.
- [`docs/data-pipeline.html`](docs/data-pipeline.html): diagram of the pipeline from download to training windows (download the file and open it in a browser; GitHub shows its source).
- [`artifacts/tables/kuma_r54/snapshots/`](artifacts/tables/kuma_r54/snapshots/): label seconds, windows and inaudible passes per station and week before R54, after stage 1 and after stage 2 (used to check that adding weeks did not change the old ones).
- [`docs/runbook.md`](docs/runbook.md): how the data run is done, step by step.

### 7. Experiment record (master list of facts)

- [`report/experiment_record.md`](report/experiment_record.md): every preprocessing version, training run, readout, failure and change from 26 Nov to 10 Dec, each with its source (file, ruling or commit). Sections: data (§2), methods (§3), runs (§4, incl. §4.12 x22 arms, §4.13 Task 20), failures and fixes (§5), false alarms (§6), infrastructure and compute times (§8), open items (§9). Start here for any number not listed above.

### 8. Rulings (why each decision was made)

- [`docs/superpowers/plans/2026-11-26-acras-prop-detector-rulings.md`](docs/superpowers/plans/2026-11-26-acras-prop-detector-rulings.md): R1-R58, each with its date, what was decided, why, and what it would cost if wrong. Key ones: R33-R35 (quality gate, study weeks), R43 (5 km radius, from the supervisors' meeting), R45 (threshold rule), R47 (noise bar), R54 (three more months), R55-R58 (hard negatives, final checks, curves).

### 9. Design documents (methods)

- [`docs/superpowers/specs/2026-11-25-acras-prop-detector-design.md`](docs/superpowers/specs/2026-11-25-acras-prop-detector-design.md): the detector design: data, labels, windows, models, evaluation protocol.
- [`docs/superpowers/specs/2026-12-07-crnn-sequence-model-design.md`](docs/superpowers/specs/2026-12-07-crnn-sequence-model-design.md): the CRNN, detection curves and calibrated scores.
- [`docs/superpowers/specs/2026-12-08-hard-negatives-motion-design.md`](docs/superpowers/specs/2026-12-08-hard-negatives-motion-design.md): the false-alarm investigation and the x22 arms.
- Implementation plans (step lists, not needed for the report): [`docs/superpowers/plans/`](docs/superpowers/plans/).

### 10. Delivered models

- [`artifacts/models/r54/`](artifacts/models/r54/): `final` (the CNN), `final_cnn` (same), `final_baseline` (HGB). Each holds the model, its threshold, its calibration, the four noise maps and its provenance in `meta.json`. Copy one to `models/final/` to use it:

  ```python
  from acras.detector import predict
  p = predict(sonic_records, "ACRAS2-8")  # pandas Series: P(propeller) per second, NaN where unscorable
  ```

  `predict` returns calibrated probabilities (0.7 reads as about 70 %); an alarm needs the raw score at or above the bundle threshold for at least 3 s (gaps of 5 s or less merged). Caveat: a second is scored only with at least 60 s of earlier sound (600 s recommended, for the hum removal).

### 11. Scripts

- [`scripts/kuma/`](scripts/kuma/): the Slurm jobs of the R54 rebuild (`stage1*.sbatch` data, `stage2.sbatch` CV and final bundles, `stage3*.sbatch` x22 arms, `stage4.sbatch` final check, `curves.sbatch`), code update by git bundle (`update_code.zsh`), job watchers, and the snapshot and comparison scripts.
- [`scripts/analysis/`](scripts/analysis/): false-alarm analyses (section 5), the review pack (`review_pack.py`, local images) and the report curve figures (`plot_curves.py CURVES_DIR OUT_PNG TITLE`).

## Notes for the group (not report text)

Plain explanations of the results, to read and rewrite in our own words.

1. **The CNN is the clear winner over the hand-made-feature baseline**, everywhere: +0.14 recall in cross-validation and +0.30 on the held-out days, at similar false-alarm rates. Learning from the direction maps matters.
2. **Three challengers looked better on validation days and gave nothing on test folds** (+0.035 → +0.009, +0.031 → +0.006, +0.041 → +0.002). The likely reason: validation days hold about 330 passes, so the best of several arms is partly the luckiest one. The protocol (screen on validation, one fixed final check on test) caught it each time; this is a result worth reporting.
3. **Run-to-run noise is about the size of the gains we chased**: six trainings of the same CNN on the same 29 weeks give 0.838 to 0.869 on the test folds, and five seeds spread by S = 0.018 on validation days. Any gain under about 0.02 is not distinguishable from noise, and the headline CV number (0.869) is the luckiest of the six; about 0.85 is the fairer estimate.
4. **Most false alarms are jets.** On validation days 76 % overlap a jet or helicopter pass, mostly at Tannay on the airport approach. Teaching the CNN its own false alarms (x22c) cut jet false alarms on test only from 9.5 to 9.0 per day, with no gain in recall. On the test-fold curves every x22 arm lies on or under the CNN's line; x22b, which was never final-checked, sits at 84.1 % against the CNN's 85.3 % and would have failed too.
5. **Distance is the main limit**: recall is high within 3 km and drops beyond. The supervisors' advice (signal-to-noise too low beyond 5 km) is why the core radius is 5 km (R43).
6. **Tannay is harder than Sauverny** (louder background, more jets): held-out recall 0.76 against 0.94.
7. **Held-out numbers are lower than cross-validation (0.81 against 0.87)** but within their interval: 73 passes cannot pin recall closer than about ±0.09.
8. **A threshold does not transfer between sites or seasons.** Trained and thresholded at quiet Sauverny, the CNN raises 8.5 false alarms per hour at Tannay; thresholded in winter, 2.5 per hour in summer. Recall holds up better than the false-alarm rate. A new station would need its own validation days to set its threshold.
9. **Data limits to state**: truth exists only for aircraft with ADS-B; false alarms are an upper bound (aircraft without transponder count as false alarms); Tannay had a fault from July to August 2026 and in spring 2026, so the added months are mostly Sauverny data.

## Not in git

| What | Where | Why |
|---|---|---|
| Raw data: sound, flight tracks, meteo (about 13 GB), labels and training windows | the laptop that holds the API key (`data/`), and Kuma (`~/acras/data`) | size, and the data come through a personal API key; never on shared storage |
| Per-pass and per-event files: `eval_passes_*`, `eval_events_*`, `manual_check.csv`, `results/fa_analysis/` | laptop `results/` | they carry aircraft identifiers and times |
| Review images (spectrograms of false alarms) | laptop `results/review/` (`fa_val_x0_cnn/`, `heldout_cnn/`) | derived from the recordings; open `index.html` on the laptop |
| Per-second scores and truth of every research fold (parquet) | laptop `results/research/*/fold*/`, Kuma `~/acras/repo/results/research/` | size (about 240 MB per run) |
| x22c's own final bundle (not promoted) | Kuma `~/acras/repo/models/final_cnn_hn_all` | not delivered (R57) |
| Logs of every Kuma job | Kuma `~/acras/logs/`, laptop `results/kuma_r54/logs/` | size; key lines are in the record |

Ask the person who ran the downloads for any of these.

## Running the code

```bash
uv sync                    # Python 3.12, dependencies from uv.lock
uv run acras --help        # every pipeline step: download-*, quality, label, calibrate, noise-maps,
                           # build-dataset, cv, transfer, train-final, select-final, calibrate-bundle,
                           # evaluate-days, review-list, figures
uv run pytest              # tests
```

The data run follows [`docs/runbook.md`](docs/runbook.md); downloads need the personal API key in
`.env` and run one at a time.
