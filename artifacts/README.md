# Artifacts

Curated copies of results that `results/` and `models/` (git-ignored) hold locally, kept in git so
the report authors and the supervisors can reach them. Aggregates and trained bundles only: no raw
recordings, no per-second scores, no per-pass or per-event lists (they carry aircraft identifiers
and times). The full record of what each table means is `report/experiment_record.md`.

| Folder | Content | Origin |
|---|---|---|
| `tables/laptop/` | CV, transfer and research tables of the laptop runs (26 study weeks), by version: `r3km_core/` (3 km core), `coarse_threshold/` (R43/R44), `_before_r45/`, `_before_r54/` (R46, refined threshold), `research/` (x0 runs, seeds, CRNN variants, stage-0 tables, detection curves) | `results/` on the laptop, 2-8 Dec 2026 |
| `tables/kuma_r54/` | R54 rebuild on the SCITAS Kuma cluster (29 study weeks): `cv_baseline.csv`, `cv_cnn.csv`, `research/` (x0_cnn, x0_hgb, x22 arms' val tables, month breakdown, stage-0 screens), `snapshots/` (delay fit, inaudible counts, label seconds and training windows per station and week, before R54 / after stage 1 / after stage 2) | `~/acras/repo/results` and `~/acras/logs` on Kuma, 8-9 Dec 2026 |
| `tables/task20/` | Task 20 held-out days, run once on 10 Dec with the R54 bundles: `eval_{cnn,baseline}.csv` (station x day x period counts and rates), `curve_*.csv` (held-out detection curve), `table_*.csv` (by station and season, period, distance band, engine), the run log; figures in `report/figures/` | `results/` on the laptop, 10 Dec 2026 |
| `figures/` | detection rate vs false alarms per day, val and test folds (`det_val.png`, `det_test.png`) | `results/research/curves/` |
| `models/r54/` | delivered bundles after R54: `final` (= CNN, selected by CV), `final_cnn`, `final_baseline` (HGB); each with its threshold, Platt calibration, noise maps and provenance in `meta.json` | `models/` on Kuma, code 40503be |

Since 10 Dec (R58, every decision final) the test-fold tables once kept sealed are included: `*/research/sealed/` (per-arm test summaries) and `*/research/stage0/sealed/` (the W-final readouts of X5, x20b and x22c). Detection curves of every model: `laptop/research/curves_26w/` and `kuma_r54/research/curves_r54/` (`det_val.csv`, `det_test.csv`, default figures); report versions in `report/figures/curves_*.png`. The root `README.md` describes every resource for the report.

Left out on purpose:
- `results/review/` (spectrogram images of false alarms) and `results/fa_analysis/` (per-event
  lists): derived from the recordings, with times and aircraft identifiers; they stay on the laptop.
- Per-second score and truth parquet files of the research runs.
- Task 20's per-pass and per-event files (`eval_passes_*`, `eval_events_*`) and `manual_check.csv`: pass ids and event times.

Scripts that produced the Kuma tables and the 8 Dec false-alarm analyses are in `scripts/kuma/` and
`scripts/analysis/`.
