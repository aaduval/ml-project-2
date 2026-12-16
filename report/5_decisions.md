# Decisions: constraints and rulings R1 to R92

Every choice of the project with its reason: R1 to R58 for the first approach (package `acras_v1`), [R59 to R92](#second-approach-rulings-r59-to-r92) for the second
(package `acras_v2`).

Companion to [the plan](../docs/v1_design/detector_plan.md). The rulings R1–R32 were made while implementing Tasks 1–13; where they conflict with the plan text (notably the Task 3/6/7/8 contracts and the NONE formula), **the rulings win**. Copied from the local subagent-driven-development ledger.

## Global constraints

- Python `>=3.12,<3.13`, managed with uv (`uv sync`, `uv run pytest`, `uv run acras-v1 ...`).
- Runtime deps only: numpy, pandas, pyarrow, scikit-learn, torch, matplotlib. Dev: pytest, pytest-cov, ruff. Adding one needs team agreement.
- Every tunable number comes from `CFG` in `src/acras_v1/config.py`; no literals for radii, margins, thresholds, dates elsewhere.
- Type hints on every signature; frozen dataclasses for data containers; `logging`, not `print`.
- API key: from env `ACRAS_API_KEY` or `.env`; never printed, logged, put in an exception message, a URL, or a `repr`.
- API: one request at a time per key; on HTTP 429 sleep `Retry-After` then retry; `to` is exclusive; ≤ 1 h per call for flights and sound, ≤ 1 day for meteo.
- All times UTC. Internal time = int64 epoch seconds (`ts`). Sound second = `startTime // 1000`.
- Data lives under `CFG.data_dir()` (default `<repo>/data`, override `ACRAS_DATA_DIR`); nothing under `data/`, `models/`, `results/` is committed; never inside a cloud-synced folder.
- Each person downloads with their own key; data files are never shared (terms of use).
- Never hold more than one hour of raw flight JSON or one sound slot of raw JSON in memory.
- Tests run offline with synthetic data; coverage ≥ 80 % on `src/acras_v1` (`uv run pytest --cov=acras_v1`).
- Report: aggregate tables and curves only; no spectrogram images or noise maps until IAV approves.
- Branch per task (`feat/<task-slug>`), conventional commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`), PR into `main`.


**Test helpers:** names in the test snippets that are not listed under a task's *Produces* (e.g. `straight_track`, `synthetic_block`, `FakeClient`, `ST1`, `NOON`, `tiny_study`) are synthetic-data builders and fixtures. Each task adds the ones it needs to `tests/v1/helpers.py` (shared builders) or `tests/v1/conftest.py` (fixtures), with the behaviour the assertions imply.

## Controller rulings (binding)
- R1: `Config` gets field `data_root: Path | None = None` and method `data_dir(self) -> Path` (returns `data_root` if set, else module `data_dir()`, which reads `ACRAS_DATA_DIR` or defaults to `<repo>/data`). All stage code uses `cfg.data_dir()`. Test fixture `tmp_cfg = dataclasses.replace(CFG, data_root=tmp_path)`. — Both plan statements satisfied, tests need no env mutation. — Cost if wrong: rename a method.
- R2: The function is `chunks(start_ts, end_ts, max_s)` (Interfaces block governs; File Structure comment is a typo). — Cost if wrong: rename.
- R3: `test_prop_slot_has_hum_history` uses `replace(CFG, none_slots_per_day=0, other_slots_per_day=0)`. — Keeps the test deterministic. — Cost: none.
- R4: A none slot `[s − hum_window_s, s + none_slot_s]` is drawn so it lies entirely inside its own UTC hour (s ∈ [hour + hum_window_s, hour + 3600 − none_slot_s]); none slots in different hours therefore never overlap. — Makes the count test exact. — Cost if wrong: slightly less uniform start times.
- R5: All day-range arguments (CLI `--start/--end`, `download_meteo(start_day, end_day)`) are end-exclusive, matching `download-flights`. — Consistency. — Cost: off-by-one day if someone expected inclusive.
- R6 (mle audit #4): `Config` gains `val_days: tuple[str, ...] = ("2025-08-13", "2025-08-23", "2025-08-27", "2026-07-18", "2026-07-22", "2026-01-14", "2026-01-24", "2026-01-28", "2026-02-07", "2026-02-11")` — one continuous day per study week (Wed/Sat alternating) used to fit thresholds on continuous data. `SoundSlot.kind` adds `"val"`; `plan_eval_slots(days, cfg, kind="eval")` takes the kind; CLI `download-eval` downloads `eval_days` (kind "eval") and `val_days` (kind "val"). — Validation FA/h must come from continuous seconds. — Cost if wrong: ~1.5 GB extra download per person.
- R7 (mle audit #5): `fault_flag(block, cfg) -> bool | None` returns None when the block has no seconds in `fault_hours_utc`. `quality_report` covers study, val and eval station-days with columns `station, day, kind ("study"|"val"|"eval"), n_records, complete_hours, fault`. New `check_eval_days(cfg) -> pd.DataFrame`: eval/val station-days with `fault == True` or `complete_hours < 24`; CLI `acras-v1 quality` prints them and returns exit code 1 if any. `select_days` drops only `fault == True`. — Eval days must pass the gate (Tannay fault fading Jul–Sep 2026). — Cost if wrong: a stricter gate than needed.

## Final-review rulings (foundation) — binding, override plan text where they conflict
- R8 (I1 vs Task 3 text "other HTTP errors → RuntimeError"): transport errors and HTTP 500/502/503/504 are RETRIED; other 4xx (except 429) raise RuntimeError for that unit; HTTP 401/403 raise a distinct `AuthError(RuntimeError)` that aborts the whole run. — Spec requires an unattended, resumable download.
- R9 (I5 vs Task 8 text "default_rng(seed)"): slot planning uses one generator per (station, day, kind): `np.random.default_rng([cfg.seed, station_index, day.toordinal(), kind_index])` with station_index from sorted station names and kind_index none=0, other=1. — Spec §6.1 "same config gives the same files" across teammates whose flight downloads may differ slightly.
- R10 (I6): `fault_flag` per-second level = energy mean `10*log10(mean(10**(x/10)))` over LF columns in `cfg.fault_band_hz` (new Config field, `(400, 800)` inclusive), then median over night seconds vs `cfg.fault_db`. — The −95 dB threshold came from an energy-mean statistic in the audit.
- R11: the plan's reference to `spikes/` (line ~13, "Throwaway reference code from the data audit: `spikes/`") is removed; spikes stay local and untracked (teammates don't have them).

## Run-2 rulings (Tasks 10–20), from the pre-flight scan — binding, override plan text where they conflict
- R12: `tests/v1/helpers.py::historic_payload(start_ts, n, drop=(), **overrides)` removes the `drop` offsets from every stream. Task 16's gappy test asserts `iloc[150:150+W-1]` is NaN and `iloc[150+W-1]` is finite (only windows containing the gap are unscorable).
- R13: `ModelBundle.kind: str` is resolved through `detector.MODEL_TYPES: dict[str, type]` ("baseline", "energy", "cnn" — CnnModel imported lazily); tests register test models with `monkeypatch.setitem(MODEL_TYPES, ...)`; helper `bundle_with(model, ..., fitted=False)`.
- R14: `Config` gains `out_root: Path | None = None` and methods `models_dir()`, `results_dir()`, `report_dir()` (default under the repo root: `models/`, `results/`, `report/`); Tasks 16/18/20 write only there; fixtures set `out_root=tmp_path`. Never write into the real repo from tests.
- R15: Task 20 adds `robustness_days: tuple[str, ...] = ()` to Config (and Task 19's config test) if missing; Task 19 only fills it.
- R16: `truth_passes` keeps only airborne PROP/JET/HELI passes; events over other aircraft fall to untracked / false_alarm by the sweep rule.
- R17: Task 11 writes `data/interim/inaudible.parquet` with columns `station, pass_id, icao24, start_ts, end_ts` (sound time). Task 10's `apply_audibility(labels, inaudible)` filters by station; `acras-v1 label` reads that file if present.
- R18: Task 10 ships the sweep veto as `sweep=None` (parameter + test only); Task 12 wires noise maps into `acras-v1 label` (lazy import, only when the map files exist).
- R19: `acras-v1 label` takes each aircraft's `cls` from `passes.parquet` (join on station + icao24 + time within the pass) so labels and truth agree; tracks' own `cls` is the fallback outside passes.
- R20: `tests/v1/helpers.py::block_following(track, station, delta_s, temp_c, az_noise=False, level_rise_db=0.0)`.
- R21: `spy` (tests/v1/helpers.py) stays generic (records call args/kwargs); Task 18 tests derive groups with `groups_of(call, cfg)` / `group_of(seg, cfg)` and take segments from `call.args[0]`.
- R22: Shared test builders are defined by the first task in run order, with a signature covering all later callers: `synthetic_block` (Task 12), `random_windows`, `separable_window_sets(n=200)`, `spy` (Task 14), `tiny_study` (Task 18; writes slots, labels, windows, tracks, passes, meteo; `tiny_study_with_eval` = same fixture with eval days). `download.py` gains public `slot_path(cfg, slot)` and `save_slots(cfg, slots)` (cli.py uses them).
- R23: One home per shared piece: `threshold_candidates(scores, cfg)` and `is_daytime(ts, cfg)` in evaluate.py with Config `day_hours_utc=(6, 22)`, `n_thresholds=200`, `threshold_q=(0.5, 0.9999)`; `load_delta(cfg) -> dict[str, float]` in labels.py (reads `data/interim/calibration.json`, falls back to `cfg.delay_offset_s`) — reused by Tasks 11/18/20; the eval-day guard `assert_not_eval(ts_or_days, cfg)` in download.py; `evaluate_segments(...)` in models/cv.py, reused by report.py.
- R24: `unmatched_for_review` returns `station, start_utc, end_utc, outcome` (seed `cfg.seed`); its test and Task 18's threshold test assert non-empty results (`len(seen) == n_groups`). Task 10 parametrises Review Focus 3: PROP with NaN altitude, and UNKNOWN with valid altitude, both → UNSURE.
- R25: transfer file name `transfer_{kind}_{train}_to_{test}.csv`; `day_rng` uses the sorted station index (as R9); CNN head `Linear(cnn_channels[-1] + 32, 32)`; File Structure includes `report.py`; new CLI handlers have signature `(args, cfg) -> int` and use cli.py's existing `_missing_stage` helper for out-of-order stages.
- R26: OTHER requires that no PROP **and no UNKNOWN** aircraft is in `near` (an untyped aircraft may be a prop; OTHER seconds are training negatives) → otherwise UNSURE.
- R27: Commits carry NO `Co-Authored-By` trailer (user's global git rule: attribution disabled). Already-pushed commits stay as they are (no force push).
- R15 (amended): `robustness_days: tuple[str, ...] = ()` and Task 19's config test (disjoint from eval/val/study days, no outage day) are added in Task 11 (not Task 20) so the data laptop can use them in Task 19 step 3 before the model tasks land.
- R28 (Task 12): when the sweep veto is wired into `acras-v1 label`, the sweep mask is dilated by `margin_s` on both sides before it turns NONE into UNSURE (NONE seconds next to an untracked overhead source must not stay negatives).
- R29 (Task 12): labels.py may be edited to accept the sweep veto explicitly — the label-building entry point used by `acras-v1 label` takes an optional `sweep_for: Callable[[str, date], np.ndarray | None] | None = None`; no monkeypatching/context-manager swapping of module functions.
- R30 (Task 13): a window is valid only if all W seconds exist AND all W seconds have hum_ok (stricter than 'hum_ok[end]': the first floor bin after a long gap is 0 and warm-up floors are weak) — cost: lose ~20 s after each warm-up.
- R31 (Task 13, overrides the brief's per-day NONE quota): the NONE quota is computed per station-week (neg_pos_ratio × #PROP ends − #OTHER ends of the week, floored at 0, capped by candidates) and allocated to the week's days in proportion to each day's valid all-NONE candidates (largest-remainder rounding, deterministic); within a day, ends are drawn with day_rng(cfg, station, day). Days without PROP still contribute negatives.
- R32 (replaces R31's NONE formula, keeps its allocation): per station-week NONE = min(neg_pos_ratio × #PROP, candidates), OTHER capped at min(other_pos_ratio × #PROP, candidates) with Config other_pos_ratio=2, both allocated across days by candidates and drawn with independent day_rng streams; per-station-week INFO log.

## Data-run rulings (Task 19) — binding, override plan text where they conflict
- R33 (amends R7's completeness rule): an eval/val station-day is incomplete when fewer than `cfg.min_day_coverage` (0.99) of its expected seconds are present (86 400 minus `missing_hours_utc` hours), not when `complete_hours < 24`. The fault rule is unchanged. — ACRAS1-8 never reached 24 complete hours on any of 27 whole days scanned (2025-06 to 2026-07): every day has 2–5 dropouts of 2–6 min (≈ 99.4–99.9 % of seconds present), and several days at both stations lose 5 s at local midnight, which spoils two hours. Scoring already skips windows that contain a gap (R12). — Cost if wrong: eval/val days with up to ≈ 14 min of missing sound.
- R34 (Task 19 step 3 outcome): `eval_days` = 2025-07-02, 2025-07-19, 2025-12-16, 2026-02-21 (the summer days moved to summer 2025 because ACRAS2-8 carries the Tannay fault in summer 2026); `robustness_days` = 2026-07-29, 2026-08-01; `val_days` unchanged. Six val station-days stay failing and unreplaceable: ACRAS1-8 on 2025-08-13, 2025-08-23, 2025-08-27, 2026-07-18, 2026-07-22 (83–97 % coverage; no day of those weeks reaches 99 % at ACRAS1-8) and ACRAS2-8 on 2026-07-22 (fault). So `acras-v1 quality` exits 1 listing exactly these six, which Task 19 step 3 accepts.
- R35 (Task 19, more study weeks): the first 10 study weeks gave 1,174 PROP windows, under the 3,000 target, so 16 weeks are added. Summer: 2025-06-16, 06-23, 07-07, 07-21, 07-28, 08-04 and 2026-08-03, 08-10. Winter: 2025-10-13, 11-10, 11-24, 12-08, 12-22, 12-29, 2026-01-05, 2026-03-16. Every new week avoids the outage lists and lies at least one full day from an eval or robustness day. `n_groups` goes from 5 to 13 because `week_groups` pairs the i-th summer week with the i-th winter week, so cross-validation becomes 13-fold. Flight data from the API starts at 2025-06-15 20:00 UTC, a fixed start (the boundary did not move between probes two hours apart); sound goes back further. Earlier June 2025 weeks would get labels with no aircraft and were not used. One val day per new week, the Wednesday or the Saturday, chosen to pass the gate at both stations where either did and at ACRAS2-8 otherwise; in the two August 2026 weeks ACRAS2-8 carries the Tannay fault on every day, so their val days 2026-08-05 and 2026-08-12 fail there and those weeks contribute ACRAS1-8 windows only. Expected failing new val station-days: ACRAS1-8 on 2025-06-18, 06-25 (fault: narrowband tones at 405–460 Hz near −60 dB, day and night, on every June 2025 day checked; not the 50 Hz comb), 2025-07-23, 07-30, 08-09 (dropouts, 33–94 % coverage), and ACRAS2-8 on 2025-06-25, 2026-08-05, 2026-08-12 (fault). With R34's six, `acras-v1 quality` exits 1 listing these 14; a slot pre-screen of every day in those weeks found no day that could pass at both stations. ACRAS1-8 returned no sound at all on 2025-07-26, a study day; it yields no windows but is not an outage day, because study weeks must not contain outage days. — Cost if wrong: 13 folds take about 2.6 × the training time of 5.

## Model-phase rulings (Tasks 14–17) — binding, override plan text where they conflict
- R36 (spec 6.7, no absolute bearing in any model): the per-second azimuth peak is `models.features.azimuth_peak` — the circular mean of every bin tied for the second's maximum count (the direction arrays are small integer counts, so most seconds have ties and `argmax` would pick the lowest tied bin, i.e. depend on where north is); a second with no positive count, or whose tied bins cancel, has no peak. The baseline's `az_circ_std_deg` and `az_slope_deg_s` use only seconds with a peak (NaN std with none, NaN slope with fewer than two; HistGradientBoosting handles NaN), and the slope unwraps with steps wrapped into [−180, 180) so an exact 180° step always reads −180. The CNN rotates each window so `azimuth_peak` of its first peaked second, rounded to the nearest bin, sits at bin 0. Both are exactly invariant under any rotation of the azimuth arrays (checked on all 31,445 study windows). Elevation still uses argmax (allowed by the spec; quiet seconds read as 0°). — Cost if wrong: two azimuth features and the CNN anchor to revisit.
- R37 (spec 6.8, site-free headline model): `Config.use_noise_density = False`, carried in `SCORING_FIELDS`; `score_sound` fills `x.nd` only when the bundle's flag is set, and Task 18's training code must apply the same flag. — Cost if wrong: flip one default.
- R38 (spec 6.7, supersedes R35's `n_groups = 13`): `n_groups = 5`; `week_groups` sends each season's study weeks, in date order, round-robin to the 5 groups, so every group mixes summer and winter weeks and grouping stays a function of the configured dates, not of the labels. Chosen on the study data against 13 pairs, contiguous date blocks and propeller-balanced groups: 13 pairs gave test groups of 88–597 PROP windows and threshold groups of 2–4 usable val station-days; round-robin gives 352–1,177 and 6–10, the largest floor of threshold data; balanced groups even the PROP counts (778–793) but leave one threshold group with 3 val station-days. Folds train on 3 of 5 groups (60 %), so fold scores understate the final model; report mean ± spread with pooled intervals. Restores the plan's Task 18 split (train groups 0–3, threshold group 4). — Cost if wrong: regroup the weeks; nothing to re-download.
- R39 (spec 6.6/6.8, Task 18): each fold builds its noise maps from NONE seconds of its training groups only, whatever `use_noise_density` says, because they also feed `sweep_mask` (the "untracked" outcome); only `fill_noise_density` is gated by the flag (R37). Per-(station, day) NONE peak counts come from one function shared with `acras-v1 noise-maps` and are cached for the run. — Cost if wrong: one map build per fold.
- R40 (spec 6.8): `Config.augment_time_reverse = True` appends time-reversed copies (axis 1 of spec/az/el/nd) of the training windows only, never of early-stopping windows, threshold days or test slots; the flag is recorded in bundle provenance. Runs with non-default flags write suffixed results and bundles (`_nd` for `use_noise_density`, `_norev` for no reversal), so an ablation or site-option run never overwrites the headline tables; `select_final` refuses bundles whose flags differ from its config. — Cost if wrong: one flag flip and renamed files.
- R41 (spec 6.7): `assert_not_eval` is the single held-out guard and covers eval and robustness days, including each scored slot's `hum_window_s` lead-in; a test slot counts only if every day it touches is a selected day of the test group; slots are scored with the lead-in and trimmed to their own seconds. — Cost if wrong: none found on real data (0 of 7,756 study slots cross midnight).
- R42 (Task 18 results): CV and transfer tables are written after every fold and merged by fold (`--folds` resumes a run); they carry `mean`, `std` and `pooled` rows (pooled = summed counts with Wilson / Poisson 95 % bounds). `select_final` ranks on the `mean` row as the plan says and refuses a table with a missing or NaN fold. First real result (baseline, 5 folds): mean recall_core 0.685 ± 0.102 at 0.67 ± 0.34 FA/h on slot seconds; pooled 1,180 / 1,717 core passes; 1,171 of 1,450 false alarms are JET/HELI (wrong type). — Cost if wrong: re-rank from the pooled row.
- R43 (spec 6.5/6.9, 5 km training radius; changes only the radii of R1–R42): source, IAV meeting transcript (`meetings/iav-meeting-transcript.md`, commit c80e761 on origin/aaduval/ml-pipeline, not on development): "travailler sur des signaux à moins de 5 kilomètres, ça fait du sens. Au-delà, le rapport signal-bruit est trop mauvais", "95 % de détection à 5 kilomètres", "Pour les jets, c'est 5 kilomètres. Pour les hélicoptères, il faudrait peut-être descendre à 2, 3."; user ruling "5 km training radius". `core_km` becomes per class `{"PROP": 5.0, "JET": 5.0, "HELI": 3.0}`; no other class has a core (UNKNOWN, OTHER and GROUND never make a core second, and an UNKNOWN within its 10 km outer radius still makes a PROP second UNSURE). `outer_km["PROP"]` goes from 5 to 7 km, keeping a 2 km UNSURE margin beyond the core; HELI 5, JET/OTHER/UNKNOWN 10, `ground_outer_km` 5 and `truth_prop_outer_km` 10 are unchanged, and a test holds `outer_km[c] >= core_km[c]` for every class with a core. Headline recall counts PROP passes within 5 km; PROP passes at 5–10 km are hit-at-range; `BANDS` are 0–3 / 3–5 / 5–10 km (`recall_0_3`, `recall_3_5`, `recall_5_10`). Data-acquisition radii are pinned at the values the downloads and the delay fit ran with, so re-running `plan-slots` reproduces today's slots and `calibrate` today's delay fit (`delta_s`, `n_passes`, `fallback`, byte-identical): `slot_prop_km = 5.0` (PROP passes that get a prop slot), `slot_other_km = 3.0` (JET/HELI candidates for other slots), `calib_km = 3.0` (PROP/JET passes and seconds of the delay fit, collected apart exactly as before). The audible flag (inaudible.parquet) covers every PROP pass whose 1-s track enters the 5 km PROP core, as the labels see it (candidates: raw `min_slant_km` ≤ core + 1 km, then the 1-s minimum decides), so every PROP label in the core has passed the spec 6.4 test (773 airborne PROP passes at 3–5 km above 15° on the study data, against 2,202 within 3 km; prop slots already cover PROP passes to 5 km, so no download is needed). Every candidate is judged the same way at any distance: agreement over `audible_window_s = 90` sound seconds centred on closest approach, `audible_min_seconds = 10` as before, leaving out seconds whose measured peak sits in a station-season noise-map cell at or above `noise_density_max` (the cells `sweep_mask` treats as background; with no map, nothing is left out and calibrate logs it once per station-season). Measured on synthetic mute passes (uniform random direction peaks, 200 seeds, 30° elevation, 1 to 4.9 km): the share judged audible by chance is 2.5–4.0 % at 60 m/s and 1.0–3.5 % at 40 m/s; the pre-R43 rule (seconds within 3 km) gave 3.0 % and 28.5 % at 1 km; an intermediate rule (3 km window for close passes, 5 km beyond) reached about 20 % at 3.05 km. A fixed background bearing 20° off the bearing of closest approach still gives 17–30 agreeing seconds to passes at 3–5 km with this window: only its noise-map cell removes it (0 seconds then). Verdicts of passes within 3 km may therefore change; only slots and the delay fit must reproduce. Regeneration order, after moving `results/cv_*.csv` and `results/transfer_*.csv` aside (R42 merges tables by fold, so old folds would mix with new ones): `acras-v1 calibrate` → `label` → `noise-maps` → `calibrate` → `label` → `build-dataset` → `cv` / `transfer`. `calibrate` must run because inaudible.parquet has to cover the 5 km core; it runs again after `noise-maps` because the audible flag reads the noise maps that `noise-maps` rebuilds from the new labels. Labels, noise maps, windows and every CV result must be regenerated (R42's result is on the 3 km core). R43 supersedes the plan's band keys `0_3`/`3_6`/`6_10` (Task 15's `summarize`, reported by Task 20) with `0_3`/`3_5`/`5_10`, the prop-slot rule `min_slant_km ≤ cfg.outer_km["PROP"]` (Task 8) with `cfg.slot_prop_km`, Task 11's `min_slant_km ≤ core_km` (now `calib_km` for the fit and the rule above for the flag), and the `core_km` / `outer_km` values in the Task 1 table and Task 10 rules. — Cost if wrong: one config revert and a relabel/rebuild/CV rerun (~3 h).
- R44 (Task 18 results under R43; supersedes R42's 3 km numbers as the reference): with the 5 km core (2,326 core PROP passes over the 5 folds, against 1,717 at 3 km), 5-fold CV on slot seconds gives CNN mean recall_core 0.778 ± 0.031 at 0.56 ± 0.10 FA/h (pooled 1,816 / 2,326 = 0.781 [0.763, 0.797] at 0.55 FA/h) and baseline 0.676 ± 0.061 at 0.76 ± 0.19 FA/h (pooled 0.678 [0.659, 0.697]). Wrong-type alarms remain most false alarms (CNN 1,063 of 1,197). `select-final` chose the CNN (models/final, train groups 0-3, threshold group 4, threshold 0.99, code 034b97e). Transfer checks (CNN, pooled): summer→winter 0.661 at 0.45 FA/h; winter→summer 0.836 at 1.79 FA/h; ACRAS2-8→ACRAS1-8 0.639 at 0.45 FA/h; ACRAS1-8→ACRAS2-8 0.581 at 3.31 FA/h. A threshold chosen on the quieter side (winter, Sauverny) overshoots the 1 FA/h cap on the busier side 2-3×, so the per-station/per-season threshold site option (spec 6.8) is worth reporting beside the site-free headline. The 3 km tables stay archived outside git for comparison only; the two cores are not comparable. — Cost if wrong: re-read the tables; nothing to rerun.
- R45 (spec 6.8, finer threshold search; changes only how the threshold is picked, not the rule): `threshold_for_far` still scans the 200 quantile candidates high to low and stops at the first one whose daytime FA/h exceeds the cap, but then refines between the last passing candidate and the first failing one: `threshold_refine_steps = 50` values (quantiles of the segment scores inside the gap, or an even split when too few), scanned high to low with the same first-exceed rule, repeated `threshold_refine_rounds = 2` times inside the new bracket. The result is never above the coarse choice and always has FA/h at or below the cap (unless the cap is unreachable, where the old warning applies); `threshold_refine_steps = 0` gives the old result exactly, as do scans that never fail or fail on the first candidate (the cannot-meet warning is kept). One correction applies even then: the search now measures FA/h as consumers compare (`float(th)` against float32 scores), so a coarse candidate lying between two float32 levels can be judged differently from the old float64-scalar comparison; the old scan could accept a value whose real FA/h was over the cap. Refined values are snapped to float32 levels and the search compares with a Python `float`, exactly as every consumer does (NumPy 2 compares a Python float against float32 scores in float32, so an unsnapped value between two levels could admit extra alarms). Both fields stay out of `SCORING_FIELDS` (the threshold is stored in the bundle), so existing bundles load unchanged. Why: on real CNN validation days the coarse grid chose a threshold using only about 63% of the 1 FA/h budget, about 0.05 recall left unused. Every CV table, final bundle and the research X0 caches must be regenerated (thresholds, hence all FA/h and recall figures including R44's, shift). — Cost if wrong: set `threshold_refine_steps = 0`.
- R46 (results under R43 + R45; supersedes R44's CV numbers): with the refined threshold search (R45) the 5-fold CV on slot seconds gives CNN mean recall_core 0.844 ± 0.026 at 0.86 ± 0.12 FA/h (pooled 1,971 / 2,326 = 0.847 [0.832, 0.861] at 0.86 [0.82, 0.90] FA/h) and baseline 0.709 ± 0.065 at 1.06 ± 0.18 FA/h (pooled 0.715 [0.696, 0.733] at 1.05 [1.01, 1.09] FA/h). Per fold the CNN gains +0.04 to +0.09 recall and the baseline +0.02 to +0.09 against the coarse search. The gain spends false-alarm budget the coarse search left unused (CNN test-slot FA/h 0.55 → 0.86, baseline 0.74 → 1.05); the rule (≤ 1 FA/h on continuous daytime val days, chosen inside each fold) is unchanged, and slot-second FA/h is not the same quantity as continuous-day FA/h, so the final FA/h must be read on the held-out days (Task 20). The pooled interval of the baseline on slots is above 1.0 ([1.01, 1.09]). `select-final` chose the CNN (models/final threshold 0.9758, code de2adef). Coarse-threshold tables and bundles are archived in `results/coarse_threshold` and `models/_coarse_threshold` in the main clone (not in git). The research X0 caches predate R45 (their cached threshold values are coarse; the per-second scores are unchanged). — Cost if wrong: set `threshold_refine_steps = 0` and rerun `cv`, `train-final`, `select-final` (about 2 h).
- R47 (research plan, W-final registration, written before any test-fold readout of a non-X0 arm): the short list is closed with one comparison, the X5 mean-logit average of `x0_cnn` and `x0_hgb` (seed 0 caches, scores unchanged by R45; stage0 re-chooses each fold's threshold with the refined search) against `x0_cnn` alone. User ruling: "close the list, run the test". Val evidence (W-screen, 318 core passes): recall_core +0.035, causal recall +0.025, ACRAS1-8 +0.045 / +0.045, ACRAS2-8 +0.029 / +0.014. The noise bar from 5 CNN seeds on val (pooled recall_core 0.8585, 0.8648, 0.8616, 0.8491, 0.8522) is S = 2 SD = 0.013, so the bar is max(0.02, S) = 0.02. CNN + CNN seed averages give at most +0.019 (mean +0.009), so the val gain is not only an averaging effect. Not listed: X4 (best CNN transform +0.009 < 0.01), typed heads (G1 verdict "null expected", E +0.003 < 0.02), mean-probability and rank averages (causal recall -0.009 and -0.003 on val). Readout, once: `python -m acras_v1.research.stage0 --x5 --runs x0_cnn,x0_hgb --split test --unseal`, plus a per-station breakdown with each fold's threshold chosen on its val days. The tool also prints the mean-probability and rank rows; they are descriptive only. The Holm family is the single listed comparison, so its p-value is the bootstrap p of mean_logit. The average wins only if all six W-final conditions hold on recall_core and causal recall: pooled change >= 0.02; p < 0.05; the two-level cluster bootstrap 95 % CI excludes 0; change >= 0 in at least 4 of 5 folds; pooled test FA/h (all hours and daytime) no higher than the CNN's Poisson 95 % upper bound; no station loses more than 0.03. If it wins, the delivered detector becomes the mean-logit average of the CNN and baseline final models with its threshold re-chosen on group 4, and Task 20 evaluates that; otherwise the CNN stays. Nothing is tuned after the readout; X19 (3-seed re-run) is not run. — Cost if wrong: none to the data; a wrongly registered list can only be reported as such.
- R48 (W-final result for R47, read once on the 5 CV test folds, 2,326 core PROP passes; stage0 at development 336d7b0, tables in `results/research/stage0/sealed/` of the main clone, not in git): the mean-logit average of the CNN and the baseline **fails** W-final and the CNN stays the delivered detector. The CNN reference reproduces R46 exactly (1,971 / 2,326 = 0.847). Against it the average gives recall_core 0.856 (+0.009, cluster bootstrap 95 % CI [-0.014, +0.035], p = 0.44) and causal recall +0.009 ([-0.014, +0.036], p = 0.47). Per fold: +0.057, -0.015, +0.012, -0.053, +0.031 (3 of 5 non-negative). Test FA/h rises from 0.857 [0.819, 0.897] to 0.954 (daytime 0.966 [0.922, 1.013] to 1.063), above the CNN's upper bound. By station: ACRAS1-8 +0.046 / +0.047, ACRAS2-8 -0.010 / -0.010. Conditions: change >= 0.02 fails, p < 0.05 fails, CI excluding 0 fails, 4 of 5 folds fails, FA/h bound fails, station guard passes. The val gain (+0.035 on 318 passes, under the val MDE of about 0.05) did not hold on 7 times as many test passes. The descriptive mean-probability and rank rows lose recall (-0.024 and -0.017). The station split (a gain at ACRAS1-8 on both val and test, a loss at ACRAS2-8 on test) is a hypothesis for new data only; it is not tuned on these folds. Stage 0 thus ends with no lever over the R45 CNN. Task 20 evaluates the R46 CNN bundle (models/final, threshold 0.9758). — Cost if wrong: none; the CNN bundle is unchanged.
- R49 (research plan, deviation from the G1 table): X9 and X10 are not run. User ruling: "skip X9/X10". G1 read "null expected" (E +0.003 against max(0.02, S) = 0.02), whose row says to run X9 (and X10 only if X8 ran; X8 did not). With R48 the propeller short list is closed and read, so X9 could only give JET/HELI numbers; other teams build the jet and helicopter detectors. No HELI download. The typed-head code (`acras_v1.research`, `x9_cnn3`, `x9c_cnn3_prop_only`) stays in the tree untested on real data. — Cost if wrong: one X9 run (about a day) can still be done as interest, outside the propeller result.
- R50 (spec 3.1 and section 9, compute and data location): user ruling "these rules are changed", given after the question whether data may be copied to EPFL's SCITAS cluster. Data and derived files may be copied to and processed on the user's EPFL SCITAS account, nowhere else. Unchanged: no data in git or in cloud-synced folders; nothing published or pasted into chats, artifacts or gists (aggregate tables only, spec 6.11); the API key stays personal and on the laptop, so downloads stay on the laptop, one at a time (call made here: the cluster never needs the key). Spec 3.1 and section 9 now read "laptops plus the team's EPFL SCITAS cluster account". — Cost if wrong: delete the cluster copies.
- R51 (CRNN plan `crnn_plan.md`, its plan-level ruling, the registered variants and the detection curve): (1) Readable scores: spec 8.2 puts the Platt calibration "after the model in `score_sound`", but events use `scores >= threshold` and a float32 calibrated score can tie with the calibrated threshold where the raw scores did not, so calibration is applied in `predict` only (the per-second output a person reads); the bundle stores the calibrated threshold beside the raw one for display, and events, thresholds and metrics stay on the raw scores. (2) The three CRNN variants are pre-registered: `x20_crnn` (`CrnnSettings()`), `x20b_crnn` (bidirectional), `x20c_crnn` (hidden 128, bidirectional, 64 encoder channels). (3) Detection curve (spec 8.1, plan Task 4; replaces the rule both name, found in the whole-branch review): for each false-alarm level, each fold scans its candidate thresholds from high to low and keeps the last one before its FA per day first exceeds the level (R45's first-exceed rule), not the lowest candidate anywhere at or under it; a fold whose highest candidate already exceeds the level takes it and the level is `reached = False`, as before. Why: false alarms are not monotone in the threshold. Under the alarm scores `events_from_scores` merges runs over gaps <= `event_merge_s` with no maximum length, so separate alarms join one long event, often matched to a pass, and the count falls. At the high levels (200 to 1000 per day) the old rule could then pick a near-median threshold with about 100 % recall, which inflated the high-FA end of the curve, could make the line run backwards in x, and read the curve under a different rule from its R45 operating point. — Cost if wrong: (3) restore the lowest-candidate rule in `curves._pick` and rerun `python -m acras_v1.research.curves` (minutes).
- R52 (CRNN plan, W-final registration, written before any test-fold readout of an `x20*` run): W-screen on val days (`stage0 --pair` against the `x0_cnn` reference caches, 318 core passes, code c0aa2df). `x20_crnn` fails: recall_core +0.006, causal +0.003, ACRAS2-8 -0.010 / -0.014. `x20b_crnn` passes: recall_core +0.031 [-0.023, +0.080], causal +0.031 [-0.026, +0.084]; per fold +0.027, +0.023, +0.020, 0.000, +0.078; ACRAS1-8 +0.027 / +0.027, ACRAS2-8 +0.034 / +0.034. `x20c_crnn` passes: recall_core +0.038, causal +0.028; per fold +0.055, -0.012, +0.100, -0.022, +0.078; ACRAS1-8 +0.018 / +0.018, ACRAS2-8 +0.048 / +0.034. By the pre-registered rule (largest min of the two changes), `x20b_crnn` (bidirectional GRU, hidden 64, encoder 32 channels) is registered: min 0.031 against 0.028 for `x20c_crnn`. The single comparison is `x20b_crnn` against `x0_cnn` on the 5 CV test folds, read once with `python -m acras_v1.research.stage0 --pair --runs x0_cnn,x20b_crnn --split test --unseal`; the Holm family is this one comparison. The CRNN wins only if all six W-final conditions hold on recall_core and causal recall: pooled change >= max(0.02, S) with S = 0.013; bootstrap p < 0.05; the cluster bootstrap 95 % CI excludes 0; change >= 0 in at least 4 of 5 folds; pooled test FA/h, all hours and daytime, no higher than the CNN's Poisson 95 % upper bound; no station loses more than 0.03. Risks stated before the readout: on val the CRNN's all-hours FA/h is 0.817 against the CNN's 0.765 (daytime is 0.99 for both, the threshold rule's target), so condition 5 may fail on all hours; and the last val winner (X5, +0.035) gave +0.009 on test (R48). If it wins: `acras-v1 train-final --model crnn --exp x20b_crnn`, then `acras-v1 select-final --force crnn --reason R53`. If it fails: the CNN stays the delivered detector and the CRNN is reported as one of the other models. — Cost if wrong: none to the data; the readout is recorded either way in R53.
- R53 (W-final result for R52, read once on the 5 CV test folds, 2,326 core PROP passes; `stage0 --pair --split test --unseal`, code c0aa2df, tables in `results/research/stage0/sealed/pair_*_x0_cnn_x20b_crnn_test.csv` of the main clone, not in git): `x20b_crnn` **fails** W-final and the CNN stays the delivered detector. The CNN reference reproduces R46 (1,971 / 2,326 = 0.847). The CRNN gives recall_core 0.854 (+0.006, cluster bootstrap 95 % CI [-0.023, +0.034], p = 0.73) and causal recall 0.843 (+0.004, [-0.024, +0.034], p = 0.81); per fold +0.049, +0.019, -0.038, -0.055, +0.068 (3 of 5 non-negative). Test FA/h rises from 0.857 [0.819, 0.897] to 0.969 (daytime 0.966 [0.922, 1.013] to 1.081), above the CNN's upper bound on both. By station: ACRAS1-8 +0.040 / +0.037, ACRAS2-8 -0.010 / -0.012. Conditions: change >= 0.02 fails, p < 0.05 fails, CI excluding 0 fails, 4 of 5 folds fails, FA/h bound fails (both), station guard passes. As with X5 (R48), a val gain (+0.031 on 318 passes) did not hold on the test folds, and the same split appears: a gain at ACRAS1-8, a small loss at ACRAS2-8, more false alarms. The CRNN is reported as one of the "other models" with these numbers; nothing is tuned on these folds. Task 20 evaluates the R46 CNN bundle (models/final, threshold 0.9758), now with its Platt calibration for readable scores. — Cost if wrong: none; the CNN bundle is unchanged.
- R54 (spec 6.7, full-year coverage): user decisions "keep HGB, add the 3 months after Task 20", then "1 and 2 now" and "A" (add the months now; Task 20 runs once, afterwards, on the model retrained with them, so the held-out days are read a single time). The supervisors were told "one week per month across all 12 months"; the 26 study weeks covered 9 months (none in April, May or September). Three study weeks are added, one per missing month, each clear of the outage lists and more than a day from every eval and robustness day: 2026-04-13 (winter by `summer_months`), 2026-05-25 (summer; after the ACRAS2-8 outage of 2026-05-08 to 2026-05-17) and 2026-09-14 (winter; before the 2026-10-01/02 outages). Flight data starts 2025-06-15, so April and May come from 2026. Val days, one per new week, the Wednesday: 2026-04-15, 2026-05-27, 2026-09-16; a val day that fails the quality gate at both stations is replaced by the same week's Saturday, as R35 did. `week_groups` sorts weeks by date, so the May week shifts the groups of the four 2026 summer weeks; every downstream product is regenerated in R43's order (labels, calibrate, noise maps, calibrate, labels, windows, CV, final bundles, select-final, calibration of the bundles). Results under R44-R53 were measured on the 26 weeks and stay as records; Task 20 reports the retrained model. — Cost if wrong: drop the three weeks from the config and rerun (about 5 h).
- R55 (spec 5.2, 5.3, 5.7 and the plan's Global Constraints, hard negatives and motion channels, written before any x22 run): four pre-registered CNN arms against the R54 `x0_cnn`: `x22a_cnn_mo` {cnn_motion}, `x22b_cnn_hn_jet` {hard_negatives, hard_neg_pool jet}, `x22c_cnn_hn_all` {hard_negatives, hard_neg_pool all}, `x22d_cnn_nd` {use_noise_density}. Mined windows come from the whole val days of the fold's training groups only, candidates are NONE/OTHER windows without a sweep flag; the jet pool keeps candidates whose sound direction agrees with a tracked JET or HELI on at least half the seconds, the all pool keeps every candidate and checks itself (if the unexplained sounds were propellers, learning them as negatives would cut recall on the tracked propellers and the recall condition below would reject the arm). Quota `hard_neg_ratio` 1.0 per station (x that station's PROP training windows before time reversal), highest round-1 score first, mined ends at least 20 s apart; round 1 is the arm's own model with `hard_negatives` off, round 2 a fresh model with the same seed and settings. W-screen on val (`stage0 --pair --runs x0_cnn,ARM --split val`): recall_core and causal recall both up by at least 0.01; no station's recall_core or causal recall down by more than 0.03; airport-path guard (`research/airport.py`): core recall of ACRAS2-8 propeller passes with bearing 30-150 deg at closest approach not down by more than 0.03, a missing slice fails the guard; the `airport_path` and `fa_kinds` tables are reported, not gated. Combined arm: with two or more passing arms, `x22e_cnn_combo` runs with the flags of every passing arm (both hard-negative arms passing: the one with the better min-rule value) and joins the comparison. The best arm by the min rule (largest min of the two recall changes) is registered in a ruling before any test-fold readout, then read once on the 5 CV test folds with `stage0 --pair --split test --unseal` under the six W-final conditions of R52, with the same airport-path guard next to the station guard. If it wins: `acras-v1 train-final --model cnn --exp ARM`, then `acras-v1 select-final --exp ARM --force cnn --reason R5x --promote`, then `acras-v1 calibrate-bundle --model-dir models/final`; if `x22d_cnn_nd` wins, the delivered model needs a noise map per station (site option, spec 6.8). If it fails, or W-final is not read in time, the R54 CNN stays and Task 20 runs on it. Report limit: with one station near an airport, transfer to another airport's geometry cannot be tested, and the guard covers only the ACRAS2-8 approach slice. — Cost if wrong: none to the data; the R54 bundle stays unless an arm wins, and a rule found wrong is amended in a later ruling before the readout.
- R55a (amends R55, final whole-branch review, written before any x22 run): (a) `x22d_cnn_nd` feeds the noise density `x.nd` to the CNN as one more direction channel, after the az/el and motion channels (226 channels alone, 229 with motion); the CNN's meta.json records `use_noise_density`, and the CRNN refuses the flag. As registered, the arm was a no-op (the CNN ignored `x.nd`), which this fixes; no run had happened. The nd channel is multiplied by N_AZ x N_EL (8100), so a uniform noise map reads 1. (b) Task 20 on a promoted arm runs `acras-v1 evaluate-days --model cnn --exp ARM`, `acras-v1 review-list --exp ARM`, `acras-v1 figures --exp ARM`, which read `models/final_cnn{suffix}` of the arm and its suffixed results. (c) `x22e_cnn_combo`, if the combined-arm rule triggers, is added by a commit whose only change is one `EXPERIMENT_FLAGS` entry, the union of the passing arms' flags. (d) The elevation velocity of the motion channels is zero where either second has no elevation mass, as the azimuth velocity is where either has no peak. — Cost if wrong: none to the data; (a) and (d) change only the `x22d` and `_mo` inputs before their first run, and a wrong rule is amended again before the readout.
- R56 (R55's combined arm and registration, written before the `x22c_cnn_hn_all` W-screen and before any test-fold readout of an `x22` run): W-screen on val days so far (342 core passes, code 40503be, Kuma job 5245390): `x22a_cnn_mo` fails (recall_core -0.018, min rule -0.023), `x22d_cnn_nd` fails (recall_core -0.006, min rule -0.023), `x22b_cnn_hn_jet` passes (recall_core +0.020 [-0.032, +0.050], causal +0.023; ACRAS1-8 0.000 / 0.000, ACRAS2-8 +0.032 / +0.036; airport path +0.028). (a) `x22e_cnn_combo` is not run: with `x22a` and `x22d` failed, the only possible passers are the two hard-negative arms, and R55 gives `x22e` the flags of the better of those two, the configuration of an arm already run; a second run would add only GPU run-to-run noise (0.016 between the CV CNN and `x0_cnn` in stage 2) and a choice among duplicates. (b) The registered arm is the W-screen passer with the largest min of the recall_core and causal changes, computed from the val pair tables by `scripts/kuma/v1/stage4.sbatch` (Kuma job 5250298, queued afterok on 5245390) before it unseals anything: `x22b_cnn_hn_jet` (min +0.020) unless `x22c_cnn_hn_all` passes with a larger min; the job logs the choice. (c) The same job then runs the single test readout (`stage0 --pair --runs x0_cnn,ARM --split test --unseal`) and `acras-v1 train-final --model cnn --exp ARM` (into `models/final_cnn{suffix}`, not `models/final`). Promotion (`select-final --exp ARM --force cnn --reason R57 --promote`, then `calibrate-bundle --model-dir models/final`) happens only after the six W-final conditions of R52 and the airport-path guard are read from the test tables and recorded in R57. — Cost if wrong: (a) one arm fewer, which cannot be added fairly once the test folds are read; (b) and (c) none to the data, and a train-final of an arm that then fails W-final costs about one GPU hour and is never promoted.
- R56a (amends R56's job numbers, still before the `x22c_cnn_hn_all` W-screen and before any test-fold readout): stage 3 (job 5245390) failed at 20:18 in `x22c_cnn_hn_all` fold 4 with `OSError: [Errno 122] Disk quota exceeded` while saving the fold's scores (Kuma home at its 100 GB quota: 31 GB data, 68 GB of caches). The pip download cache (20 GB, re-downloadable, not used by the installed venv) was deleted; nothing of the project was. `results/research/x22c_cnn_hn_all.csv` kept folds 0-3 (val recall_core 0.863, 0.890, 0.968, 0.839). Job 5250298 never started (dependency never satisfied) and was cancelled. `scripts/kuma/v1/stage3c.sbatch` (job 5250845) reruns fold 4 alone (`run --exp x22c_cnn_hn_all --folds 4`, which keeps the rows of folds 0-3) and then the x22c screen; `stage4.sbatch`, unchanged, is job 5250846, queued afterok on 5250845. R56's rule and the arm choice are unchanged. — Cost if wrong: none to the data; a fold 4 that differs from an uninterrupted run differs only by GPU run-to-run noise, as every fold does.
- R57 (W-final result for R56, read once on the 5 CV test folds, 2,483 core PROP passes; Kuma job 5250846, `stage0 --pair --runs x0_cnn,x22c_cnn_hn_all --split test --unseal`, code 40503be; tables `results/research/stage0/sealed/pair_*_x0_cnn_x22c_cnn_hn_all_test.csv` on Kuma, copied to `results/kuma_r54/research/stage0/sealed/` of the main clone, not in git): `x22c_cnn_hn_all` passed the W-screen (job 5250845): val recall_core +0.041 [-0.003, +0.077], causal +0.044; per fold +0.027, +0.012, +0.048, +0.036, +0.087; ACRAS1-8 +0.025 / +0.025, ACRAS2-8 +0.050 / +0.054; airport path +0.044 (151 -> 159 of 180). By R56's min rule `x22c_cnn_hn_all` (min +0.041) was registered over `x22b_cnn_hn_jet` (+0.020). On test `x22c_cnn_hn_all` **fails** W-final and the R54 CNN stays the delivered detector. Reference `x0_cnn` 2,117 / 2,483 = 0.853; arm 0.855 (+0.002, cluster bootstrap 95 % CI [-0.022, +0.028], p = 0.72); causal 0.845 (+0.005, [-0.020, +0.028], p = 0.63); per fold core 0.000, -0.048, +0.017, -0.004, +0.053 (3 of 5 non-negative), causal 0.000, -0.042, +0.019, 0.000, +0.056 (4 of 5). Test FA/h all hours 0.938 [0.900, 0.978] -> 0.919, daytime 1.063 [1.018, 1.110] -> 1.048. Stations: ACRAS1-8 +0.024 / +0.030, ACRAS2-8 -0.010 / -0.009. Airport path (ACRAS2-8 30-150 deg, 1,251 passes) -0.020. Conditions: 1 fail, 2 fail, 3 fail, 4 fail (recall_core), 5 pass (both), 6 pass; airport guard pass. Reported, not gated: false alarms per 24 h overlapping a tracked jet 9.49 -> 8.96, untracked 0.37 -> 0.30, no aircraft 1.71 -> 1.87. `models/final_cnn_hn_all` (trained by the same job, threshold 0.9830) is not promoted; `x22b_cnn_hn_jet`'s test folds stay sealed. Third val winner that did not hold on test (X5 +0.035 -> +0.009, `x20b_crnn` +0.031 -> +0.006, `x22c_cnn_hn_all` +0.041 -> +0.002). Task 20 runs on the R54 CNN (`models/final`, threshold 0.9642). — Cost if wrong: none to the data; the readout is recorded either way.
- R58 (user, after R57 and Task 20, before any of these readouts): the test folds of the arms still sealed (`x20_crnn`, `x20c_crnn`, `x22a_cnn_mo`, `x22b_cnn_hn_jet`, `x22d_cnn_nd`) are unsealed for one purpose: detection-rate against false-alarms-per-day curves of every trained model (`python -m acras_v1.research.curves --split test --unseal`), next to the same curves on val days, as the supervisors' sketch asks. The 26-week runs (laptop caches: `x0_hgb`, `x0_cnn`, `x20_crnn`, `x20b_crnn`, `x20c_crnn`) and the R54 runs (Kuma caches: `x0_hgb`, `x0_cnn`, `x22a`-`x22d`) are drawn in separate figures, never on one axis, since their data differ. Every model decision is closed: the R54 CNN stays the delivered detector (R57) and Task 20 is read; nothing in these curves may promote, register or retune a model, and an arm that looks better on them is reported as such, not adopted. — Cost if wrong: none to the data or the delivered model; the arms' test numbers become descriptive only.
- R54a (amends R54, recording what was done before any R54 training): R54's replacement rule was applied once. The May Wednesday 2026-05-27 failed the quality gate at both stations (ACRAS1-8 coverage 91.8 %, ACRAS2-8 fault) and was replaced by Saturday 2026-05-30 (commit 5d178a0), which also fails at both (ACRAS1-8 coverage 91.1 %, ACRAS2-8 fault). 2026-05-30 is kept as the week's val day, as R35 kept its failing val station-days; R54 names no second replacement, and its week contributes ACRAS1-8 windows only (ACRAS2-8 is faulty on every day of 2026-05-25 to 05-31). 2026-04-15 and 2026-09-16 fail at ACRAS2-8 only (fault; coverage 95.1 %) and stay, as the rule replaces only a day that fails at both stations. `acras-v1 quality` therefore exits 1 listing 18 val station-days (14 before R54). — Cost if wrong: the May week's val day gives the ACRAS1-8 threshold group a day with 9 % of seconds missing; no ACRAS2-8 val seconds come from it.

---

# Second approach: rulings R59 to R92

The second approach started again from the raw data. Its choices are numbered after those of the first one. They come in the order in which they were made:
each says what was decided then, and a later one can change it. R59 to R67 plan and build the data, R68 to R83 set the labels, the preprocessing, the
examples and the first models, R84 to R91 the common scoring and the experiments, R92 the final scoring.

- "We" and "our" mean the second approach in these rulings. D1 to D3 are three decision points of the data build (R64, R70).
- The details of R65 to R67, R79, R83 and R87 were chosen by the AI alone, and the results of R89 and R91 were judged by the keep rule; the group did not confirm them one by one ([`6_ai_usage.md`](6_ai_usage.md)).
- "The spec" in R65 to R69 is the first specification of the second approach. It is not in this repository: its rules are in these rulings and in the [Terms](../README.md#terms).
- Experiments are numbered as in [`report/3_all_experiments.md`](3_all_experiments.md#11-second-approach-all-the-experiments).
- A bare file name such as `signs.py` is a module of `src/acras_v2/` (at its root, in `models/` or in `research/`).

### R59. Keep partner documents and ACRAS data out of git

The partner's documents and `data/` are in `.gitignore`.

**Why:** the IAV / armasuisse terms of use forbid publishing the ACRAS information, and the course requires
a GitHub link to the code, so the repo will likely be shared with graders or made public. Anything committed
stays in the history, so the safe default is to never commit these files. The README explains how to get
the data through the ACRAS API instead.

### R60. Scope of the second approach

- **Target: a propeller detector.** Three student groups share the ACRAS project and each owns one detector; this
  group owns propeller. Output: a probability (0 to 1) of propeller presence per frame. A 4-class model (no
  aircraft, jet, propeller, helicopter) is a later evolution once the detector is strong.
- **One model for both stations**, trained on frames from Sauverny and Tannay. Training must include many loud
  negatives: Tannay rail and road noise, storms, strong wind, rain.
- **Detection range: 5 km** slant range around a station. A propeller farther away is not penalized whether it is
  detected or not; detecting it is a bonus.
- **Input: SONIC data only** (spectrograms and DOA correlograms), no raw signal. Why: it is what IAV asked to
  exploit, already denoised, and about 5x lighter than raw.
- **One detection per second from a causal window** of the last N seconds. Why: the detector must be able to run
  live inside ACRAS, where future seconds are not available.
- **Split by whole days**, never by random frames, plus a summer vs winter robustness test. Why: neighbouring
  seconds are near-copies, so a random split leaks and inflates scores.
- **Independent from the other two groups** for now (no shared code).
- **Compute:** laptop (no CUDA GPU) for data and classical models; EPFL SCITAS for deep-learning training.

### R61. Labels and evaluation

- **Two versions.** The first approach goes on apart; the two are compared at the end.
- **Propeller aircraft = fixed-wing (class L, S or A) with piston, turboprop or electric engines (P, T, E)**, read
  from the ICAO Doc 8643 description code of the aircraft's type designator (e.g. C172 = L1P, PC12 = L1T).
  Why: the ADS-B emitter category does not encode propulsion (a PC-12 and a C172 are both A1).
- **Type lookup tables are downloaded by script, never committed.** ICAO Doc 8643 allows personal non-commercial use
  only, without redistribution; the OpenSky aircraft database allows non-profit research and must be cited
  (Schäfer et al., IPSN 2014). The ADS-B Exchange database is not used (no redistribution, owner names inside).
- **Aircraft of unknown type make the frame don't-care.** Extended to the whole far radius for consistency (an
  unknown aircraft might be a propeller).
- **Three frame labels: positive (< 5 km), don't-care (5 km to far radius), negative.** Far radius 10 km to start,
  to revisit once ADS-B coverage around the stations is known.
- **Per-station detection sphere, one shared model** trained on frames from both stations.
- **Labels use the aircraft position at emission time** (sound travel delay r/c, about 15 s at 5 km).
- **Several sources at once:** a frame with a propeller inside the sphere is positive whatever else is present. The
  future 4-class model will be multi-label (one probability per class).
- **The 4-class classifier is out of scope** (future work in the report).
- **Hard negatives:** pick windy, rainy and stormy days on purpose; add Tannay's rail, road and construction noise;
  hard negative mining after a first model; metrics reported per condition and per station.
- **Cross-validation:** fixed test days chosen once; 5-fold grouped by day for classical models; one train/validation
  split by day for deep models; plus a summer to winter experiment. Details may be revisited.
- **Standardization:** statistics computed on training data only. The exact scheme is decided after looking at the
  first data.
- **Metrics:** average precision for model selection; recall at a fixed false-alarm rate; recall vs distance; and a
  curve of detection rate (%) vs false positives per day.
- **Baseline ladder:** prior, physics feature + threshold, logistic regression, LightGBM, small CNN.
- **API key in a git-ignored `.env` file**, never in code.
- **One small config file per experiment,** saved in git.
- **Ethics:** "Situation 1" with dual use as the risk.
- **Open:** how meteo data enters the model (weather changes propagation a lot).

### R62. Data side, weather and evaluation details

- **Meteo: three variants compared** for each model family: no meteo, physics-motivated features only (wind and gusts
  at 10 m, precipitation, temperature, humidity, vertical temperature and wind gradients), full meteo. Plus a
  meteo-only diagnostic model. Why: weather changes propagation and noise, but it also predicts whether light
  aircraft fly at all (a shortcut); the comparison shows whether meteo helps and for the right reason.
- **Tannay ground noise:** frames with no aircraft in the far radius are negatives anyway; hard negative mining
  after a first model; SBB open data used to tag train passages (evaluation breakdown and hard negative sampling).
  No direction-based tagging of ground sources. Why: Tannay is surrounded by buildings and its small aperture
  (baselines 1.1 to 4 m) gives poor elevation resolution at low frequencies.
- **Missing ADS-B on light aircraft is a documented limitation.** A sample of the top-scoring false alarms is
  inspected by eye and the share that look like real aircraft is reported; labels are not changed.
- **Feasibility check first:** count propeller passages within 5 km per day and station from flight data only,
  before downloading acoustic data.
- **Day selection:** training days enriched in propeller passages and bad weather; test days drawn at random per
  season, not enriched, so false alarms per day reflect real conditions.
- **Event-level evaluation:** passages, detected passages and false alarms as defined in `README.md#terms`; curve of
  % passages detected vs false alarms per station per day (log x-axis).
- **Deliverable to IAV:** a Python class fed with SONIC messages, plus a demo on a replayed window.
- **Storage:** compressed raw API cache; one frame array per station-day; labels in a separate table per
  station-day. Why: changing a radius or rule only reruns the cheap label step.
- **Gaps:** a valid flag per frame; a window is used only if all its frames are valid (relax with a mask if too
  much data is lost); station uptime reported.

### R63. Integration and data contract

- **SONIC spectrogram values are in dB.** No log transform needed; to be confirmed on the first download.
- **IAV integrates models in Python.** The deliverable is a Python class; no ONNX export.
- **Tests** only on emission time, labels, passages and evaluation. They write fake API replies into a temporary cache and run the
  real build, so they check the behaviour from end to end without the network.
- **Data/model contract:** `get_window`, sampler and `compute_stats` on the data side; models return a
  (station, time, probability) table. May evolve.
- **No per-train SBB tags.** The open "Ist-Daten" archive only records trains that stop at Tannay (regional trains,
  about 160 of about 430 trains a day on Mies-Tannay); fast trains pass without a record and freight has no
  per-train data. Hard negative mining already brings train noise into training. The report cites the traffic
  figure (data.sbb.ch, "Zugzahlen pro Monat") to explain why Tannay is hard.

### R64. First look at the API: go (D1), 60 days (D2)

Facts in `report/4_data_and_preprocessing.md`.

- **D1: go, far radius 8 km** (was 10 km). Why: our account only sees flights inside the "Genève" zone box, whose
  edge is 8.1 km from each station on one side, so 8 km is the largest radius fully covered by the flight data. A
  7-day sample gives about 12 (Sauverny) and 9 (Tannay) propeller passages per station-day within 5 km.
- **Bulk download through the REST API**, paced under its limit of 60 requests per minute. The WebSocket gives the
  same SONIC values about 10× slower; it stays the input format of the live detector and the replay demo.
- **D2: 60 days, 48 training + 12 test.** Test days: 3 random days per season with a fixed seed, not enriched.
  Training days: enriched in propeller passages (pistons weighted up), bad weather and weekdays, spread over the
  flight-source periods. Why: SONIC download costs about 2 min per day for both stations, so volume is limited by
  frame storage (about 30 GB) and training time rather than by the API.

### R65. Implementation choices of the data build

Each is easy to change (label tables are rebuilt from the cache in minutes); listed so none goes unnoticed.

- **Emission time** is found by repeating t_e = t - r(t_e)/c. It converges because aircraft fly slower than sound: each step
  shrinks the error by about v/c. Check: on plots of passages over the spectrogram, the labels line up with the lines of the
  propeller and their Doppler shift.
- **Downloads can be stopped at any time.** Each reply of the API is written to a temporary file and then renamed, so a file is
  complete or absent, and nothing is downloaded twice.
- **Days are UTC days** (00:00 to 24:00 UTC). Weekday and season use the same date.
- **Altitude:** barometric altitude corrected with the sea-level pressure of the meteo grid (8.3 m per hPa, ISA near
  sea level); geometric altitude when the barometric one is missing; aircraft on the ground at the station's height.
- **Tracks** are interpolated linearly only between positions at most 60 s apart; longer gaps break the track.
- **Track ends are don't-care (new, not in the spec):** 60 s before a track of a propeller aircraft or of an
  aircraft of unknown type starts, and 60 s after it ends, when that happens inside the far radius. Why: a track that
  begins or stops near a station usually means coverage was lost (low altitude), not that the aircraft vanished.
  About 20 to 30% of don't-care frames come from this rule in the first days.
- **Aircraft on the ground count like airborne ones** (spec default). The label table has a `ground_only_dc` column
  marking frames that are don't-care only because of aircraft on the ground, to measure the effect before deciding.
- **Day selection details:** candidate days need flights for all 24 hours, meteo, and SONIC at both stations in the
  noon probe of the API first look. Per season: 5 training days with the highest propeller score (passages at both stations,
  pistons counted three times), 4 with the highest weather score (precipitation in mm + maximum gust / 10 +
  5 × thunder steps), 3 random weekdays. Test days are drawn first (seed 20261208) from candidates that only need
  SONIC and meteo, so their SONIC could be downloaded while the flights were still downloading; the training days
  are chosen afterwards around them. Folds: snake order on the propeller score within each season.
- **Weather conditions for the evaluation breakdowns:** storm if any thunder code in the zone during the day, else
  rain if precipitation ≥ 2 mm, else wind if a gust ≥ 50 km/h somewhere in the zone, else calm. The wind threshold
  is probably too low (a quarter of the days are "wind"); to tune once results exist.
- **Speed of sound** from the temperature of the 4 grid points nearest each station (inverse-distance mean,
  interpolated in time).

### R66. Evaluation module

Choices where the spec was silent:

- **Operating threshold:** the smallest threshold such that it and every higher threshold give at most the target
  false alarms per day. Why: the false alarm count is not monotone in the threshold; at θ = 0 every second is in one
  run that contains a positive frame, so the literal "smallest threshold under the target" would pick θ = 0.
- **Threshold grid:** quantiles of the positive and negative frames' probabilities, spaced geometrically in the share
  of frames above threshold (resolves the top 1% where about one false alarm per day sits). Don't-care frames are
  left out so they change no threshold.
- **A false alarm run "touches" a positive or don't-care frame when it contains one** (the Terms say "touches";
  the code means "contains").

**Open question, closed by R71: an always-on detector is not penalized by the false alarm count.** A detector that stays above
threshold for hours around passages makes one long run that contains positive frames, so it scores 0 false alarms
and full passage recall (test `test_always_on_detector_shows_in_negative_seconds_above`). Average precision catches
it at frame level, and the evaluation now also reports **negative seconds above threshold per station-day**. Options:
keep the definition and report both numbers (no change), or redefine a false alarm as a run of above-threshold
negative frames, ignoring negative frames within a tolerance (e.g. 30 s) of a positive or don't-care frame.
Recommendation: the redefinition, since the weather shortcut would produce exactly this kind of detector.

### R67. Download order and the API's concurrency limit

- **One API request at a time.** Running two downloads at once gave HTTP 429 ("At most 60 requests per minute") on
  the flight endpoint even at combined rates far below 60 per minute, and even with a shared pacer spacing the
  request starts by 1.1 s across processes; requests of a single sequential process never got one. Most likely the
  API also rejects a request while another one of the same user is in progress. So every download runs alone.
  (The shared pacer stays in the client: harmless, and it protects against accidental parallel runs.)
- **Training days chosen from daytime flight data (05:00 to 19:59 UTC).** Why: October to December 2025 hours are
  heavy (about 13 MB of JSON per hour, 4 s per request), so the full flight download takes about 4.5 h. Daytime
  hours are enough to rank days by propeller passages, which rarely fly at night, and fetching them first made the
  built training data available about an hour earlier. The night hours of the chosen days are downloaded before
  their labels are built; the night hours of all other days come last, for the full-period feasibility numbers.
  The split file records `min_flight_hours: 15`.

### R68. The far radius goes back to 10 km; type lookup; list of aircraft

- **Far radius 10 km** (replaces the 8 km of D1). Why: the zone box hides aircraft beyond 8.1 km
  on one side of each station (west of Sauverny, east of Tannay) whatever the far radius, so 8 km did not remove that
  blind spot; it only turned propellers at 8 to 10 km on the three visible sides into negatives. With 10 km they are
  don't-care. The blind part is a sliver of about 6% of the 5 to 10 km ring. Label tables of the 60 days rebuilt;
  full-period statistics recomputed (the 8 km ones kept in `data/v2/derived/*_far8km*`). Day selection and splits are
  unchanged: they only use passages within 5 km.
- **Side effect, measured:** Geneva airport is 8 to 10 km away, so aircraft on the ground there now fall inside the
  far radius. On the 48 training days, don't-care grows from 4.0% to 12.6% of frames at Sauverny (7.3 points only
  because of ground aircraft) and from 2.8% to 6.8% at Tannay (1.8 points). Positives and passages are unchanged.
  Aircraft on the ground are ignored since R69.
- **Type lookup fix:** OpenSky is now tried also when ADS-B sends a type code unknown to Doc 8643 (before: only
  when ADS-B sent no code). Gyrocopters (description G...) and tiltrotors (T...) stay unknown, hence don't-care.
- **Audit outputs** (git-ignored, they contain aircraft addresses): `data/v2/derived/aircraft_classes.csv` (every type
  heard, its class and how it was found), `data/v2/derived/passages_all.parquet` (every propeller passage of the
  period), per-day tables in `data/v2/derived/aircraft/` and `data/v2/derived/passages/`. The label table gains
  `prop_air_dist_m` (airborne propellers only). Stored per-day results carry `labels_version` and `far_radius_m`
  and are recomputed when either changes.
- **Audibility analysis** (`src/acras_v2/research/audibility.py`, training days only): "line excess" = strongest narrow
  line of 40 to 500 Hz above a ±5 min per-bin background, after a 5 s average. Chosen over 1 s and 9 s averages on
  one training day, 2025-08-11 (best separation of close passages from background). Deliberately simple and non-causal: it is an
  analysis for the far radius, not a detector, and gives a lower bound on the audible range. Table: section "Audibility vs
  distance" of `report/4_data_and_preprocessing.md`.
- **Why there is no sharp limit of hearing:** a source that spreads its sound in all directions loses 20·log₁₀(r₂/r₁) dB, which is 6 dB
  from 5 to 10 km; the air absorbs about 0.4 to 1 dB/km more at 125 to 250 Hz. Wind and temperature gradients move the limit by
  more than distance does.
- **How to read the line excess:** one bin of a one-second spectrum moves by about ±5.6 dB, and the highest of hundreds of bins sits
  about 3 standard deviations above the mean, so the background itself has an excess of 11 to 12 dB. At the closest approach the
  Doppler effect changes the frequency fastest and an average over time smears the line: this is why the excess falls at 0 to
  1 km.

### R69. Objects on the ground are ignored

- Aircraft and vehicles on the ground count for nothing: labels, distances and passages only
  use airborne positions. Replaces the spec default "aircraft on the ground count like airborne ones". Why: with the
  10 km far radius, Geneva airport (8 to 10 km away) made 7.3% of the training frames at Sauverny don't-care only
  because of parked or taxiing aircraft and airport vehicles, which the stations are not expected to hear.
- **Effect on the 48 training days:** don't-care falls from 12.6% to 5.3% at Sauverny and from 6.8% to 5.0% at Tannay.
  8 training passages (4 per station, all on 2026-06-25) and 85 positive seconds disappear; test days keep all theirs.
  Checked one by one: the 8 passages are ghosts. The aircraft had passed 1 to 3 minutes earlier and was landing, and
  the flight data then repeated an old position with a new timestamp.
- **Label table:** `prop_air_dist_m` is dropped (`prop_dist_m` is now airborne only) and `ground_only_dc` becomes
  `ground_ignored` (negative frames that would be don't-care if ground objects counted). `LABELS_VERSION` is 3.

### R70. Standardization (D3), sampler and learning curve

- **D3, standardization.** Per station:
  spectrograms are z-scored per bin with the training days of the fold; LF bins below 40 Hz are dropped (high-pass
  skirt); LF azimuth and elevation are divided by 40; VLF azimuth and elevation are dropped at both stations (always
  zero at Tannay). 1,186 of the 1,451 columns remain. The "all frames of a window valid" rule stays: it keeps at least
  97.5% of the frames. Not measured: how much of the per-bin spread is slow drift of the noise floor, so a background
  removal may still help. It is left to the models' features.
- **Sampler:** all positive seconds, and 3 negatives per positive: 25% among the loudest 10% of each station
  (to train on noisy non-propeller sounds: trains, traffic, works, wind), 25% with a jet or helicopter
  within 5 km, 50% random. False alarms of a first model can be fed back with a higher weight.
- **Learning curve before more data:** train on nested subsets of 10, 20 and 39 days (fold 0 for validation, 9 days)
  and look at average precision. If it still rises at 39 days, download about 40 more training days; if not, keep 60.
  The largest size is 39 and not 48, because the validation days cannot be trained on and the test days are scored once.

### R71. False alarm definition and model order

- **False alarm (closes the open question of R66):** a run of above-threshold negative frames,
  ignoring negative frames within 30 s of a positive or don't-care frame. Why: with the previous rule a detector that
  stays on around passages got zero false alarms. Implemented. On validation fold 0, a detector that is always on now
  makes 28 false alarms per station-day, one per gap between passages. So a target near or above 28 per day means
  nothing: recall is reported at 1, 2, 5, 10 and 20 per day, with the time wrongly on next to it.
- **Evaluation gap found:** `evaluate` picks its operating threshold on the data it scores. On the test days that would
  be leakage. Fixed: `evaluate` takes a `threshold`, and refuses test days without one.
- **Model order:** constant (B0), strongest line (B1), logistic regression, LightGBM, then a small CNN. The three
  weather variants and the meteo-only diagnostic are dropped to make room (replaces R62). Why the CNN is not optional: the results of the first approach show a CNN clearly ahead of boosted
  trees on simple features. Details, settings to test and leakage rules in `report/2_what_worked_what_failed.md`.

### R72. Station-days with a sensor fault left out

- **Tannay on 2026-04-02, 04-03, 04-05 and 04-07** is left out of training, normalization and validation
  (`EXCLUDED_STATION_DAYS` in `config.py`). Why: the level between 400 and 800 Hz is about -80 dB day and night (normal:
  about -109 dB at night, -95 dB by day), with a 50 Hz comb 30 to 60 dB above its surroundings, which masks aircraft.
  Cost: 47 of the 1,741 training passages. Sauverny is kept on these days.
- **Kept:** days with the 50 Hz comb but a normal level (the clearest are 2026-04-23 and 2026-05-18). Two test days,
  2026-04-25 and 2026-04-28, have this milder comb, mostly at night, so training should contain it too. The test days are
  not changed. 2026-06-28, flagged by a first screening, is only a louder night.

### R73. Minimum elevation of 5° for positives

- A propeller aircraft makes a frame positive only if it is within 5 km and at least 5° above the
  station's horizon. Below 5° the frame is don't-care. Recall on all passages within 5 km is reported next to it. IAV
  confirmed the 5 km and gave no elevation; the 5° is our choice.
- **Why:** on the training days, 429 passages at Sauverny come no closer than 4 km and stay below 5° at closest approach
  (mostly landings at Geneva). The measured sound direction points at the aircraft for 5% of them, against about 2% when
  the sound is taken 10 minutes earlier or later, so the station can almost never tell them from the background.
- **Why not 15°** (choice of the first approach): at Tannay, the sound points at the aircraft for 85% of the passages between 10
  and 15° that come closer than 4 km.
- **Effect on the 48 training days:** 1,741 passages become 1,280 and 159,563 positive seconds become 110,158.

### R74. More propeller passages for training

- Download the SONIC hours that contain a propeller passage on the remaining days, pistons first.
  Negatives are taken from the same hours, so that season or sensor state cannot give the label away. These hours are used
  for training only; validation and test days stay as they are.
- **Alternatives:** the 40 richest full days (simpler, but leans towards sunny busy days); a learning curve first (about a
  day of work).
- **What was left to take** (counted before the 5° rule): 367 usable days with 9,812 passages. The 40 richest days would have added about
  1,800 to the 1,741 of the training days, for about 1.5 h of download and 30 GB.
- **Only aircraft can be searched before the sound is downloaded.** The other noises wanted in the training (cars, trains,
  birds, road works) have no label: the false alarms of a first model tell which ones matter.

### R75. Preprocessing of the spectrograms and direction data

- **Background removal:** subtract, per frequency bin, the median of the past 10 minutes, updated every minute. Only past
  seconds are used, so that the detector can compute it live. *Measured* on 89 station-days with two hand-made scores (a
  tonal one and plain loudness), from 1 minute to 2 hours: between 5 and 60 minutes the area under the ROC curve moves by
  at most 0.02, longer is slightly better for loudness and slightly worse for lines; 1 minute loses up to 0.09 on
  loudness. 10 minutes is kept because longer gains almost nothing.
- **After a gap:** a frame needs at least 5 valid minutes in its past 10, otherwise the detector is not ready. *Measured:*
  costs 0.2% of the positive seconds and about 1% of all seconds at Sauverny.
- **Frequency range:** 40 to 800 Hz. *Measured:* 650 to 800 Hz separates turboprops from the background at Sauverny (0.62
  to 0.71) better than 500 to 650 Hz (0.54 to 0.60).
- **Frequency detail:** the first CNN reads 5 Hz bands; the same CNN on the 1 Hz data is an experiment. Tonal features of
  LightGBM use the 1 Hz data. *Measured:* the tonal score is 0.01 to 0.03 lower at 1 Hz than at 5 Hz, since a single bin
  is noisy; a CNN could learn to average neighbouring bins.
- **Scaling:** after background removal, every band is divided by the same 10 dB. Replaces the z-score per station and per
  bin (D3). Why: it does not depend on statistics of each station, and scaling each band by its own spread slightly
  lowered the simple tonal score.
- **Direction:** elevation, azimuth speed and peak strength. The azimuth map rotated to start at 0° is an experiment. The
  raw azimuth is never an input. *Measured:* the azimuth alone, learned on other days and without any sound, already gives
  0.71 at Sauverny, so a model could learn the flight paths of the site. IAV also asked for no
  absolute direction.
- **VLF (0 to 40 Hz):** left out of the default input, tested in one experiment. *Measured:* no information at Sauverny
  (0.50); at Tannay a loud VLF points away from a propeller (0.37 to 0.46 against jets).
- **One-day gap against leakage:** no training day next to a test day. 2025-08-28, 2026-01-09, 2026-02-26 and 2026-08-20
  leave the training set, and extra hours stay at least one day away from every test day. In cross-validation, each fold
  also leaves out the training days next to one of its validation days. Why: weather, background noise and aircraft carry
  over from one day to the next. The size of the effect was not measured. To be stated in the report.

### R76. Training examples

- **Passages the station may not hear:** for about 25% of the passages above 5°, the measured sound direction does not point
  at the aircraft. They stay positive in training; leaving them out of training is an experiment. Validation and test
  always keep them.
- **Positive seconds:** each training pass draws a different random fifth of the positive seconds. Why: neighbouring
  windows of 30 s share almost all their seconds. This concerns training only: the detector still gives one detection per
  second, from the window that ends at that second.
- **Window:** 30 s by default, not a measured value; 10 and 60 s are an experiment.
- **Balance:** 3 negatives per positive and no second balancing in the loss.
- **Pistons:** no extra weight by default; recall is reported for pistons and turboprops apart.
- **Rule for settings:** every setting is marked as measured, reasoned, or borrowed and untested. Nothing borrowed and
  untested becomes a default without our agreement.

### R77. How experiments are run and compared

- **Record:** every run has a config file and one line in a results table (question, parent run, the one change, code
  version, data version, seed, scores, verdict), all in git.
- **Deciding score:** mean share of passages detected at 1, 2, 5, 10 and 20 false alarms per station-day. Replaces average
  precision (R61), which counts seconds and so favours long passages; average precision stays as a second number.
- **Folds:** every run is scored on all five folds. Why: one fold has about 250 passages, so its recall is only known to
  about ±5 points; five folds give about ±2.
- **Keeping a change:** the basic CNN is trained 3 times with different seeds to measure our own noise. A change is kept
  only if it gains more than this noise and helps on at least 4 of the 5 folds.
- **Order:** simple models; basic CNN on 5 Hz bands and its noise; extra passages; 1 Hz; keeping the frequency position or
  averaging it; direction; window of 10, 30 or 60 s; retraining on its own false alarms. If time allows: negative ratio,
  VLF, 30 min background, unheard passages left out, piston weight, rotated azimuth.
- **Final figure:** detection curves of the models on one graph, as sketched by IAV.

### R78. Final choices before the first models

- **Comparing runs:** bootstrap over validation days, both stations drawn together since they hear the same aircraft. The
  test days are only used for the final error bars. Why: comparing runs on the test days would choose with them.
- **Operating point:** chosen on the validation curve, over many false alarm rates, before the test days are
  opened. The 1 to 1000 axis of IAV's sketch is not a target: with our definition of a false alarm, a detector that is
  always on makes about 28 per station-day.
- **Final model:** the five fold models score the test days, each with its own threshold. Why: one model trained on all days
  would leave no day to set its threshold. IAV gets one of the five, picked in advance.
- **Added experiments:** loud noise mixed into passages, log-spaced frequencies, a small search on model size and learning
  rate, smoothing of the detections, average of LightGBM and the CNN.

### R79. Simple models

- **Features:** 37 numbers per second over the last 30 s: loudness against the past background, narrow lines, harmonics,
  direction. No raw azimuth (it tells the station's surroundings, not the aircraft) and no absolute level.
- **Training rows:** a random fifth of the positive seconds and 3 negatives for each, about 58,000 rows per fold.
- **LightGBM settings are not tuned:** 400 trees, learning rate 0.05, 31 leaves, at least 200 seconds per leaf. Reasoned
  starting values, never tuned (experiment 11 tested the CNN only).
- **Result:** score 0.647 for LightGBM, 0.252 for logistic regression, 0.040 for the strongest line alone. Controls: 0.002
  with detections shifted by one hour, 0.010 with shuffled labels. Details in
  `report/3_all_experiments.md`.
- **Extra hours:** downloaded with the 10 minutes before each passage, pistons first, station-days in random order so that a
  partial download still covers the whole period.
- **Open:** averaging the detections over the last 10 s (score 0.700 on validation, not adopted).

### R80. Download of the extra hours and evaluation fixes

- **All extra propeller passages are downloaded**, not whole
  days: the hours of each passage, with the 10 minutes before (the background needs them) and one minute after. 6,046
  station-hours, 7,901 passages, about 150 GB of traffic, pistons first. The API serves at
  most one hour of SONIC per request, so the hour is the natural unit.
- **Days without sound in the noon probe are downloaded too.** The probe was a single 10 s window at 12:00. At Sauverny
  its 15 "down" days are all isolated days, so most are probably short gaps; at Tannay there are real outages of 5 to 10
  days. 554 more hours (786 passages) follow the main download; hours that turn out to have no sound are dropped when the
  compact files are built.
- **The gap around validation days is kept.** Measured with LightGBM: keeping the neighbouring days changes the score by
  +0.001 (interval -0.013 to +0.011), and by +0.003 at equal training size. The test is weak (11 neighbouring days); with
  the extra hours every validation day has neighbours with data, so it is run again then.
- **False alarms per day are per day heard.** A station-day counts by its share of seconds with a detection: on the 60
  days 18 of 120 station-days have less than 90% of their sound (lowest 59%), and the old count lowered the false alarm
  rate. All runs were rescored from their saved detections (`cli rescore`): scores fell by about 0.005, no comparison
  changed.
- **Background length becomes a setting to test later** (5, 10, 30 min), in the "if time allows" list.
- **Open:** whether to download hours with a close helicopter as hard negatives; whether to keep the 12 test days (the
  AI recommends keeping them: a random redraw loses as many passages on average).

### R81. The detector's output is a probability

- **The output is the probability of a propeller, every second and for each station.** Other models will give
  the same probability for jets and helicopters, and a person looks at the three and makes the call. A yes/no decision
  (probability above a threshold) is welcome as an extra output, but it must be removable: the probability is always
  there.
- **The threshold stays in the evaluation only.** The deciding score (passages detected at 1 to 20 false alarms per day)
  compares models by how well they rank seconds; it does not change if the probabilities are rescaled in a monotone way.
- **The probability must mean what it says, and today it does not.** LightGBM is trained with 1 positive for 3 negatives
  (25% positives), while a whole validation day has 1.5% of positive seconds. On the out-of-fold detections of the 44
  validation days: when it says 0.5 to 0.7, a propeller is there 6% of the time; 0.7 to 0.9, 19%. Its Brier score (mean
  squared error of the probability) is 0.036, worse than the constant 1.5% (0.015).
- **A calibration fixes it, tested on the same detections**, fitted on four folds and applied to the fifth: Platt scaling
  (a logistic regression on the log-odds: shift -2.9, slope 1.05, so mostly undoing the training ratio) and isotonic
  regression both give a Brier score of 0.0096, and the probabilities then match the observed shares (0.5 to 0.7: 65%;
  0.7 to 0.9: 87%).
- **Decided: the output is a calibrated probability, by Platt scaling.** Preferred to isotonic regression: two
  numbers cannot overfit, it keeps the order of every second (the detection score does not move), and its fitted shift is
  what undoing the training ratio predicts. Every run now records the Brier score and its skill against the constant
  share of positive seconds, with each fold calibrated on the other four; the correction fitted on all folds is kept to
  apply to the test days. LightGBM: Brier 0.0096, skill 0.35; logistic regression 0.135; one line 0.02.
- **Known limits:** calibrated for an average whole day (1.5% positive seconds); a don't-care second (propeller 5 to
  10 km away, or below 5°) has no defined truth, so the probability means nothing there; the three probabilities
  (propeller, jet, helicopter) need not add up to 1. If smoothing is adopted, calibration comes after it.

### R82. Whole-day labels, helicopter hours, test days kept

- **False alarms per day count a partly downloaded day by the share heard.** The share is the seconds scored over the
  labelled seconds of the station-day, and a label table always covers the whole day (the label code labels all
  86,400 s; flights are complete on every day we use). `load_labels` refuses a table that does not. So a day with 6
  hours downloaded counts as 0.25 day. On the 60 days nothing changes (rescored: identical table). Chosen over dividing
  by a literal 86,400 because the hand-made test scenes each stand for a whole day.
- **Helicopter hours are downloaded as hard negatives**. Every hour with a helicopter within 5 km of a
  station, with the same rules as the extra hours (no day of the 60, none within one day of a test day, noon-gap days
  included since their hours are not all empty), the 10 minutes before and one minute after. Hours already downloaded
  are skipped. Why: rotor blades make tones like a propeller, and training had only 121 such passes.
  Result of the list (labels of 374 days, 13 min): 1,626 passes on 309 allowed days (889 Sauverny, 737 Tannay;
  median 111 s), 1,581 hours of which 813 were already downloaded with the propeller hours. The 768 new hours
  are about 19 GB.
- **The 12 test days are kept**: fixed before any result and never opened; a random redraw loses
  more passages on average (about 260 + 520 against 211 + 420); choosing them to lose few passages would make them
  quiet, unrepresentative days.
- **The held-out days of the first approach are left out of training**. The four days (2025-07-02, 2025-07-19, 2025-12-16, 2026-02-21) and the day before and after each, as
  for our own test days. Only 2025-12-15 to 12-17 and 2026-02-20 to 02-22 hold extra hours: 118 passages (10 pistons)
  of about 8,700, and 27 helicopter passes. Why: it costs about 1% of the extra passages and keeps a comparison of
  the two approaches possible; once trained on, a fair comparison would need every run again. Whether the comparison is
  made is open: it needs the four whole days and the scoring rules of the first approach, on about 73 passes.

### R83. Extra hours and first window CNN

- **Night program:** build the extra hours, LightGBM with them on the laptop, the CNN on Kuma
  (3 seeds with the extra hours, then without), and only the flights and meteo of 2025-06-15 to 2025-08-06.
- **Data before 2025-08-07 22:00:** sound and flights exist from mid-June 2025, but only the LF block (no VLF). Our first
  API look took the first complete record as the start, and frames need all six blocks. Not used at first; to decide
  after experiment 3 (does more data help?). Known issues there (first approach): Sauverny faulty 2025-06-16 to 06-29,
  nearly silent on parts of July; flights missing on 2025-07-15 at noon.
- **Sensor fault check, per hour:** median over the valid seconds of the mean level from 400 to 800 Hz above -87 dB.
  Measured on the 60 days: the faulty Tannay hours sit at -85 to -76 dB; on good days only 1 hour of about 2,800 is
  above -87 (2025-09-03, -78 dB).
- **Extra hours:** frame arrays are deleted after compacting (they would take about 200 GB); their valid flags stay for
  the sampler. Labels cover the whole day.
- **CNN inputs (packs):** 5 Hz bands from 40 to 800 Hz, dB above the background / 10, plus 3 direction series per
  second (elevation of the strongest direction, turn of the strongest azimuth, height of the azimuth peak), smoothed
  like the features. A window may cross midnight when both days are stored; the first 29 s of a day whose day before is
  not stored get no detection.
- **CNN:** 4 blocks (3×3 convolution, batch normalization, ReLU, 2×2 max pooling; 16, 32, 64, 64 channels), dense layer
  of 64 with the 90 direction numbers, one output; 103,329 weights. Binary cross-entropy, Adam 0.001, batches of 256, 8
  passes, a new draw at each pass with the LightGBM rules (shared function `training.draw`, checked to draw exactly the
  same seconds as before). No early stopping. Reasoned, not tuned.
- **Kuma:** partition `mig24gb` (a 24 GB slice of an H100; `l40s` had 53 jobs waiting), 8 CPUs and 40 GB (the limit is
  5,900 MB per CPU). The job saves detections and weights; the laptop scores them (`score`), so that only the laptop
  writes the results table.
- **Result of the extra-hours build** (28 min with 6 processes): 7,368 hours downloaded, 6,844 kept on 768
  station-days (407 days); 471 hours without sound (447 at Tannay, mostly noon-gap days); 53 Tannay hours dropped by the
  fault check, 45 of them from 2026-04-04 to 04-16 (next to the 4 faulty days already known); no error. 401 days remain
  for training once the first approach's held-out days and their neighbours are removed.
- **June to early August 2025, counted** (flights and meteo downloaded: 1,325 requests, 5.1 GB): 52 days with complete
  flights, 1,333 passages within 5 km and above 5° (274 pistons): about +17% over the extra passages. How many were
  heard is unknown (LF only; Sauverny faulty or silent on part of it). Labels in `data/v2/labels_summer2025`, used for
  nothing yet.

### R84. One scoring for the two approaches, validation days, keep rule

The two approaches were kept apart on purpose, to avoid being stuck in one local maximum. Their evaluation is brought together.

- **One class:** propellers only. The output stays a calibrated probability per second and per station.
- **Positives confirmed:** propeller within 5 km and at least 5° up, also with a jet nearby. No audibility filter in the
  main score. Whether audibility is used elsewhere (training, second reading) is open.
- **Azimuth:** never the absolute angle; its change over time is allowed. This is what IAV asked for.
- **Aircraft without ADS-B** stay false alarms; the most confident alarms are checked by hand.
- **One base:** the new data and scoring; ideas of the first approach come in one at a time, as experiments.
- **Comparison:** the delivered model of the first approach and ours on the days neither has seen, under both sets of rules.
- **Validation days added:** the 17 days from November to February that neither approach uses and that are not in a known
  outage (2025-11-07, 11-08, 11-18 to 11-21, 12-03 to 12-06, 12-18 to 12-20, 2026-02-17 to 02-19, 02-23). Why: only 2 of
  the 28 common days are in winter (December to February).
- **Final test:** the 12 closed days. The 4 held-out days of the first approach, already read, are a secondary result. Its
  delivered model can only be scored on the 6 test days outside its study weeks.
- **False alarms:** alarms at most 5 s apart are one. The same way of counting as in the first approach, which also drops
  alarms under 3 s and counts one false alarm per jet or helicopter overlapped. Results before and after the change are
  never compared.
- **Keeping a change:** the 95% interval of the gain excludes zero and at least 4 of 5 folds improve; a second seed when the
  gain is under 0.02. Why: three gains of 0.03 to 0.04 of the first approach on validation days were under 0.01 on test folds.
- **Verdicts on experiments 2, 3, 5, 7 and 11:** the CNN with the extra hours is the reference, with its 30 s window,
  frequency position, size and learning rate. 16 passes: second seed. Smoothing: tested again with merged alarms.
- **Summer 2025** (2025-06-16 to 08-06) goes into training only, without Sauverny's faulty days (06-16 to 06-29) and the first approach's
  held-out days with their neighbours: 1,000 of the 1,333 passages (207 of 274 pistons).
- **Later:** a TCN with 60 to 120 s of context, then a two-stage model (find a sound event, then say what it is). The CRNN
  comes last: three of them gave the first approach no gain on test folds.
- **Next:** the CNN at 1 Hz (done in experiment 29) and the VLF back in the inputs.

### R85. Alarms, final model and next inputs

- **Alarms, common rule:** merge alarms up to 5 s apart, drop those under 3 s, count each alarm once. The
  same alarms are used to detect passages. Not taken from the first approach: one false alarm per jet or helicopter overlapped, because
  it counts the traffic as well as the detector.
- **3-seed average:** for the final model only. Experiments keep single seeds.
- **The 17 winter days** are spread at random over the 5 folds, both stations together, and the reference models are trained
  again. All 34 station-days are usable (no faulty hour; lowest share of sound 69%), with 295 passages (39 pistons).
- **VLF and 1 Hz**, one at a time: VLF added to the 5 Hz CNN, then 1 Hz alone, then both. The VLF comes with a "missing"
  signal and is hidden at random in training, because summer 2025 has none. 1 Hz with the VLF takes about 31 GB, more than
  the 24 GB slice used so far.
- **Smoothing:** none while models are compared; it is added at the end, on the final model.
- **Faint passages:** an experiment leaves them out of training, kept only if it passes the keep rule.
- **Open:** when an alarm detects a passage (measured in experiment 16).

### R86. Plan of the experiment loop

- **No target for the false alarm rate.** The fewer the better; what IAV wants is the curve of passages detected (%)
  against false alarms per day, one curve per station.
- **Data:** the references are trained again with the winter days first; summer 2025 is a separate experiment.
- **Altitude:** barometric, corrected for pressure. The GNSS altitude of the first approach puts aircraft 68 m higher (median).
- **Inputs, in this order:** VLF, 1 Hz, both, full direction maps in place of the 3 direction series, 60 s window.
- **Crossed test:** the first network trained on the new data, after the inputs it needs (VLF, direction maps).
- **Training:** leave out the passages with no visible sign, then weigh pistons 3 times more. Dropped: 16 passes, the average with
  LightGBM, training again on our own false alarms. The work is on the CNN.
- **Final model:** 5 folds, 3 seeds averaged in each, one threshold per fold, one fold picked in advance for IAV. Later: the
  models are still being improved.
- **Order of the loop:** new references, summer 2025, passages with no visible sign left out, pistons weighed 3 times more, VLF,
  1 Hz, both, full direction maps, 60 s window, the first network on the new data, then a TCN and a two-stage model.
- **Chaining:** a change that is kept becomes the base of the next experiments.
- **Both stations protected:** a change is refused if one station loses more than 0.03 (safeguard of the first approach).
- **Stop:** at the end of the list, or after 3 experiments in a row without gain. The final stack is then trained with 3 seeds
  and compared with the first reference, because some gains among many tries are luck.
- **Shown for information:** the share of aircraft detected that stay between 5 and 10 km. It is not part of the score.
- **Common rule:** alarms at most 5 s apart are merged, those under 3 s dropped, each counted once; an
  alarm detects a passage (5 km, 5° or more) when it touches it, with 10 s of tolerance. Recall at 15° or more is shown next to
  it. Why not any time within 10 km: that window lasts about 5 minutes and gives 12% of hits by chance, against 5%.

### R87. New reference models: how they were built

Choices made while building step 0, all reversible:

- **Two split files.** `src/acras_v2/resources/splits.json` has the 61 validation days and is used by every new run; `src/acras_v2/resources/splits_44days.json`
  is the earlier one, kept so that the first 23 runs can be scored again on their own days. The test days are the same.
- **Draw of the winter days:** shuffled with a fixed seed, each to the fold with the fewest scored days. Neighbouring days may
  land in different folds; the one-day gap keeps them out of each other's training, at the price of 2 to 11 training days per
  fold (out of about 420).
- **The common alarm rule is the default everywhere** (scores, thresholds, error tables, final test). Every earlier run was
  scored again; no earlier decision changes (details in experiment 18). Old table: `artifacts/tables/v2/runs_old_alarm_rule.csv`.
- **Score of a station,** used by the safeguard of 0.03: its passages against its own false alarms, which is the average of its
  own detection curve at 1, 2, 5, 10 and 20 false alarms per day.
- **`keep_rule` column** in `artifacts/tables/v2/runs.csv`: what the agreed rule says (yes, no, second seed). The verdict stays ours.
- **Earlier partial files of the 17 days** are kept in `data/v2/before_winter_folds` (and `packs_before_winter` on Kuma).

### R88. Holes in the flight data, summer 2025

- **Holes in the flight data are don't-care** (seen first on 2025-11-18, applied as a rule to every day; label rule 5).
  A hole is 10 minutes or more without a position of any aircraft, between 05:00 and 21:00 UTC; the part before 05:00 or after
  21:00 does not count, because an empty sky is normal at night. Why: the labels said "no propeller" without knowing, and 7 of
  the 514 false alarms of `cnn_61days` at 5 per day fell in the hole of 2025-11-18 (13:00 to 14:36 and 11:50 to 12:09). 64 days
  have one, among them 2 test days (11 and 12 minutes). Labels of these days rebuilt: only negative seconds changed, no passage
  did. Every run was scored again: the CNN gains 0.002 to 0.003, LightGBM 0.001.
- **Hours before 2025-08-08 need no VLF** (the stations sent none): a second is valid with the three LF blocks. The compact files
  store 0 where there is no VLF, which no real level reaches.
- **Dead microphone:** an hour whose median level between 40 and 500 Hz is under -105 dB is dropped. Why -105: the quietest winter
  night at Tannay is at -103, the dead hours are at about -119.
- **Summer 2025 is not kept** (experiment 19, agreed rule). The code stays, behind `summer = true` in a run config.
- **Second seed:** once two seeds are there, their mean decides, also when the gain is under 0.02.
- **Two seeds from now on** for every experiment, trained at the same time: the GPUs are free and it saves a round trip.

### R89. Results of the experiment loop

Kept or refused by the keep rule of R84. These results were not confirmed one by one by the group.

- **New base of the loop: `tcn_average`,** a sequence network (TCN, 135 s of context, one output per second) whose weights are averaged
  over about the last 1,000 steps. Over three seeds it beats the first reference by 0.012 (0.005 to 0.022), 5/5 folds, both
  stations (experiments 25, 27 and 30).
- **1 Hz passes the rule on the CNN** (+0.011, experiment 29) and gives +0.004 on the new base, which is not enough there.
- **Not kept:** summer 2025, leaving faint passages out, pistons weighed 3 times, VLF, direction maps, 60 s window, two-stage model,
  4 or 16 passes, a decaying learning rate, more dropout.
- **The stop rule was reached after experiment 21** (three experiments in a row without gain). The loop went on to the end of the plan all the same; without that, the gains of experiments 27 and 29 would not have been found.
- **Added to the plan:** steadier training (experiment 27), because two seeds disagreed more than any change we tested; then
  shorter training and more dropout (experiment 30), because the sequence network learned by heart.
- **A flaw found and repaired:** the dense layer of the CNN can give one constant to all the clearest windows. It hit 4 folds in the
  history of the project, in runs that were not kept. `leaky_head = true` removes it at no cost.
- **Open then:** the final model (proposal: two CNN and two TCN at 1 Hz, averaged, 30 s mean: 0.877 on validation;
  experiment 31), whether to add summer 2025, then the operating point.
- **How sure:** 49 trainings since experiment 20 were judged on the same 61 days. The rule limits luck without removing it; the third
  seed of the new base was lower than the first two. The closed test days stay closed.

### R90. The average of four networks is fixed as the reference

- **Fixed for now:** the mean of four networks, `cnn_1hz`, `cnn_1hz_seed1`, `tcn_1hz` and `tcn_1hz_seed1` (log-odds, then a 30 s
  mean): 0.877 on the 61 validation days (experiment 31). It finds 69% of the pistons and 93% of the turboprops on average over the five
  false alarm rates; at 5 per station-day, 72% and 94%.
- **What is left to gain on pistons:** at 5 false alarms per station-day, 92% of the 222 pistons with a visible sign (`signs.py`) are
  found, and 30% of the 109 without any. 76 of the 94 missed pistons have no visible sign; 50 of the 94 are found by the other
  station within 2 min.
- Any later model has to beat this one on the same days with the same rule. Weights, detections and configs are kept in
  the local data folder (not in git), and the code is a tag of the separate repository. The 12 test days stay closed.

### R91. What changes in the models: the new recipe

Kept or refused by the keep rule of R84. These results were not confirmed one by one by the group.

- **Passage weights** (`closest_km = 1.0`): a positive second counts less when the aircraft is further than at its closest approach,
  by a factor e per km, never under 0.1. Why: one alarm is enough to find a passage, and the network was made to be right
  when the aircraft is still 5 km away, where nothing may be heard.
- **Logarithmic frequencies** (`inputs = ["log", "d"]`): 152 bands that grow by 2%, from 40 to 800 Hz, in place of 5 Hz bands. Why:
  an engine that turns faster is the same picture moved along the axis, which is what a convolution recognizes.
- **Direction maps** (`inputs = ["log", "dir"]`): the full maps of azimuth and elevation instead of three numbers per second. They did
  not pass at first; with harder examples they do, above all for the window CNN (+0.022), which keeps them. The azimuth is still turned
  around the main direction of the sound, so the networks never see the true one.
- **Harder examples and a long training** (`mix = 0.5, stretch = 0.05, mask = 1, shift_db = 3.0, epochs = 64`): half of the sequences are weakened and
  mixed with another one, with small changes of frequency and level and one hidden part, new at each pass. The networks no longer
  learn their examples by heart, so 64 passes are better than 8, and the sequence network can have twice the filters
  (`width = 128, channels = [32, 64, 64, 64]`).
- **Side tasks** (`side`: jets, helicopters, distance of the propeller as extra outputs in training): they helped the first network by 0.005, and nothing is left of it
  on the recipe above. Not used; the setting stays, off.
- **Two stations together: not kept,** although the score rose by 0.035. The gain vanishes when an alarm for an aircraft that stays between 5
  and 10 km of a station counts as false: the sum only rings more often where nothing is counted.
- **Ordinary hours live apart** (`data/v2/ordinary`), and a run uses them only with `ordinary = true`: no earlier run changes.
- **Raw sound:** the API gives the eight microphones as WAV. Used for clips of the false alarms to listen to, and for one test. It can
  hold voices: it stays on the laptop, in the ignored data folder (to be named in the ethics section).
- **A later answer** (`late`) is measured, not adopted: the rule of R60 is to use the past only. An answer 30 s later still runs
  live and gives one network 0.009 to 0.015 more; left open.
- **The proposed final model, written down before its networks had finished training:** the same form as the fixed reference, two
  sequence networks and two window CNNs averaged, 30 s mean, each with the full recipe above (`tcn_big64_maps`,
  `cnn_recipe64_maps`, seeds 0 and 1). Why then: many averages had been tried on the same 61 days, and picking the best of them
  would flatter the score.
  **Result:** 0.906 as written. The maps lose on the larger sequence network (-0.005, 1 fold out of 5 better, 2 seeds), so by the keep
  rule it goes back to the three direction numbers (`tcn_big64`): **0.910**, against 0.877 for the fixed reference. That is the proposal.

### R92. The final model is frozen, and how the test days are scored

Written before any label of these days was read.

- **Final model:** `tcn_big64` and `cnn_recipe64_maps`, two seeds each, mean of the log-odds, then the mean of the last 30 s. Validation score 0.910. The late answer (0.916) is not
  taken: the model answers at once, with the past only.
- **Form scored:** the five fold models, one by one, each on the 24 test station-days with its own thresholds; their mean and spread are reported (R78). The average of the five folds is
  another form: it was never scored and is not used here.
- **Fixed in `artifacts/tables/v2/test_days/final_model.json`,** from the validation days only and committed before the scoring: the thresholds of each fold for 1, 2, 5, 10 and 20 false alarms
  per station-day, the calibration (Platt, after the 30 s mean), and the fingerprints of the weights.
- **Two readings:** at the fixed thresholds, the passages found and the false alarm rate really obtained, with a 95% interval over the 12 days; and the detection curve, whose score compares
  with the 0.910 of the validation days. A second reading leaves out Tannay on 2026-04-25 and 2026-04-28 (50 Hz hum), as planned.
- **Also scored, for the graph:** the two families alone (two sequence networks, two window CNNs). They choose nothing.
- **No single operating point** (decided before the scoring): the result is the whole curve, with the five fixed rates on it.
- **Counting rule unchanged:** the common rule, label version 5, every passage counted, also the few that rest on one received position.
- **Once:** `acras-v2 final score` refuses to run when its result exists, and stops before any label is read when a station-day or a second is missing for one network.
- **Checked before the scoring:** the detection code gives again the saved detections of a validation fold (difference 0, four networks); the inputs of the test days come from the same code
  as the training ones; a separate count of the passages and false alarms on a validation fold agrees.
