# ACRAS Propeller-Aircraft Detector — Constraints and Rulings

Companion to [the plan](2026-11-26-acras-prop-detector.md). The rulings R1–R32 were made while implementing Tasks 1–13; where they conflict with the plan text (notably the Task 3/6/7/8 contracts and the NONE formula), **the rulings win**. Copied from the local subagent-driven-development ledger.

## Global constraints

- Python `>=3.12,<3.13`, managed with uv (`uv sync`, `uv run pytest`, `uv run acras ...`).
- Runtime deps only: numpy, pandas, pyarrow, scikit-learn, torch, matplotlib. Dev: pytest, pytest-cov, ruff. Adding one needs team agreement.
- Every tunable number comes from `CFG` in `src/acras/config.py`; no literals for radii, margins, thresholds, dates elsewhere.
- Type hints on every signature; frozen dataclasses for data containers; `logging`, not `print`.
- API key: from env `ACRAS_API_KEY` or `.env`; never printed, logged, put in an exception message, a URL, or a `repr`.
- API: one request at a time per key; on HTTP 429 sleep `Retry-After` then retry; `to` is exclusive; ≤ 1 h per call for flights and sound, ≤ 1 day for meteo.
- All times UTC. Internal time = int64 epoch seconds (`ts`). Sound second = `startTime // 1000`.
- Data lives under `CFG.data_dir()` (default `<repo>/data`, override `ACRAS_DATA_DIR`); nothing under `data/`, `models/`, `results/` is committed; never inside a cloud-synced folder.
- Each person downloads with their own key; data files are never shared (terms of use).
- Never hold more than one hour of raw flight JSON or one sound slot of raw JSON in memory.
- Tests run offline with synthetic data; coverage ≥ 80 % on `src/acras` (`uv run pytest --cov=acras`).
- Report: aggregate tables and curves only; no spectrogram images or noise maps until IAV approves.
- Branch per task (`feat/<task-slug>`), conventional commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`), PR into `main`.


**Test helpers:** names in the test snippets that are not listed under a task's *Produces* (e.g. `straight_track`, `synthetic_block`, `FakeClient`, `ST1`, `NOON`, `tiny_study`) are synthetic-data builders and fixtures. Each task adds the ones it needs to `tests/helpers.py` (shared builders) or `tests/conftest.py` (fixtures), with the behaviour the assertions imply.

## Controller rulings (binding)
- R1: `Config` gets field `data_root: Path | None = None` and method `data_dir(self) -> Path` (returns `data_root` if set, else module `data_dir()`, which reads `ACRAS_DATA_DIR` or defaults to `<repo>/data`). All stage code uses `cfg.data_dir()`. Test fixture `tmp_cfg = dataclasses.replace(CFG, data_root=tmp_path)`. — Both plan statements satisfied, tests need no env mutation. — Cost if wrong: rename a method.
- R2: The function is `chunks(start_ts, end_ts, max_s)` (Interfaces block governs; File Structure comment is a typo). — Cost if wrong: rename.
- R3: `test_prop_slot_has_hum_history` uses `replace(CFG, none_slots_per_day=0, other_slots_per_day=0)`. — Keeps the test deterministic. — Cost: none.
- R4: A none slot `[s − hum_window_s, s + none_slot_s]` is drawn so it lies entirely inside its own UTC hour (s ∈ [hour + hum_window_s, hour + 3600 − none_slot_s]); none slots in different hours therefore never overlap. — Makes the count test exact. — Cost if wrong: slightly less uniform start times.
- R5: All day-range arguments (CLI `--start/--end`, `download_meteo(start_day, end_day)`) are end-exclusive, matching `download-flights`. — Consistency. — Cost: off-by-one day if someone expected inclusive.
- R6 (mle audit #4): `Config` gains `val_days: tuple[str, ...] = ("2025-08-13", "2025-08-23", "2025-08-27", "2026-07-18", "2026-07-22", "2026-01-14", "2026-01-24", "2026-01-28", "2026-02-07", "2026-02-11")` — one continuous day per study week (Wed/Sat alternating) used to fit thresholds on continuous data. `SoundSlot.kind` adds `"val"`; `plan_eval_slots(days, cfg, kind="eval")` takes the kind; CLI `download-eval` downloads `eval_days` (kind "eval") and `val_days` (kind "val"). — Validation FA/h must come from continuous seconds. — Cost if wrong: ~1.5 GB extra download per person.
- R7 (mle audit #5): `fault_flag(block, cfg) -> bool | None` returns None when the block has no seconds in `fault_hours_utc`. `quality_report` covers study, val and eval station-days with columns `station, day, kind ("study"|"val"|"eval"), n_records, complete_hours, fault`. New `check_eval_days(cfg) -> pd.DataFrame`: eval/val station-days with `fault == True` or `complete_hours < 24`; CLI `acras quality` prints them and returns exit code 1 if any. `select_days` drops only `fault == True`. — Eval days must pass the gate (Tannay fault fading Jul–Sep 2026). — Cost if wrong: a stricter gate than needed.

## Final-review rulings (foundation) — binding, override plan text where they conflict
- R8 (I1 vs Task 3 text "other HTTP errors → RuntimeError"): transport errors and HTTP 500/502/503/504 are RETRIED; other 4xx (except 429) raise RuntimeError for that unit; HTTP 401/403 raise a distinct `AuthError(RuntimeError)` that aborts the whole run. — Spec requires an unattended, resumable download.
- R9 (I5 vs Task 8 text "default_rng(seed)"): slot planning uses one generator per (station, day, kind): `np.random.default_rng([cfg.seed, station_index, day.toordinal(), kind_index])` with station_index from sorted station names and kind_index none=0, other=1. — Spec §6.1 "same config gives the same files" across teammates whose flight downloads may differ slightly.
- R10 (I6): `fault_flag` per-second level = energy mean `10*log10(mean(10**(x/10)))` over LF columns in `cfg.fault_band_hz` (new Config field, `(400, 800)` inclusive), then median over night seconds vs `cfg.fault_db`. — The −95 dB threshold came from an energy-mean statistic in the audit.
- R11: the plan's reference to `spikes/` (line ~13, "Throwaway reference code from the data audit: `spikes/`") is removed; spikes stay local and untracked (teammates don't have them).

## Run-2 rulings (Tasks 10–20), from the pre-flight scan — binding, override plan text where they conflict
- R12: `tests/helpers.py::historic_payload(start_ts, n, drop=(), **overrides)` removes the `drop` offsets from every stream. Task 16's gappy test asserts `iloc[150:150+W-1]` is NaN and `iloc[150+W-1]` is finite (only windows containing the gap are unscorable).
- R13: `ModelBundle.kind: str` is resolved through `detector.MODEL_TYPES: dict[str, type]` ("baseline", "energy", "cnn" — CnnModel imported lazily); tests register test models with `monkeypatch.setitem(MODEL_TYPES, ...)`; helper `bundle_with(model, ..., fitted=False)`.
- R14: `Config` gains `out_root: Path | None = None` and methods `models_dir()`, `results_dir()`, `report_dir()` (default under the repo root: `models/`, `results/`, `report/`); Tasks 16/18/20 write only there; fixtures set `out_root=tmp_path`. Never write into the real repo from tests.
- R15: Task 20 adds `robustness_days: tuple[str, ...] = ()` to Config (and Task 19's config test) if missing; Task 19 only fills it.
- R16: `truth_passes` keeps only airborne PROP/JET/HELI passes; events over other aircraft fall to untracked / false_alarm by the sweep rule.
- R17: Task 11 writes `data/interim/inaudible.parquet` with columns `station, pass_id, icao24, start_ts, end_ts` (sound time). Task 10's `apply_audibility(labels, inaudible)` filters by station; `acras label` reads that file if present.
- R18: Task 10 ships the sweep veto as `sweep=None` (parameter + test only); Task 12 wires noise maps into `acras label` (lazy import, only when the map files exist).
- R19: `acras label` takes each aircraft's `cls` from `passes.parquet` (join on station + icao24 + time within the pass) so labels and truth agree; tracks' own `cls` is the fallback outside passes.
- R20: `tests/helpers.py::block_following(track, station, delta_s, temp_c, az_noise=False, level_rise_db=0.0)`.
- R21: `spy` (tests/helpers.py) stays generic (records call args/kwargs); Task 18 tests derive groups with `groups_of(call, cfg)` / `group_of(seg, cfg)` and take segments from `call.args[0]`.
- R22: Shared test builders are defined by the first task in run order, with a signature covering all later callers: `synthetic_block` (Task 12), `random_windows`, `separable_window_sets(n=200)`, `spy` (Task 14), `tiny_study` (Task 18; writes slots, labels, windows, tracks, passes, meteo; `tiny_study_with_eval` = same fixture with eval days). `download.py` gains public `slot_path(cfg, slot)` and `save_slots(cfg, slots)` (cli.py uses them).
- R23: One home per shared piece: `threshold_candidates(scores, cfg)` and `is_daytime(ts, cfg)` in evaluate.py with Config `day_hours_utc=(6, 22)`, `n_thresholds=200`, `threshold_q=(0.5, 0.9999)`; `load_delta(cfg) -> dict[str, float]` in labels.py (reads `data/interim/calibration.json`, falls back to `cfg.delay_offset_s`) — reused by Tasks 11/18/20; the eval-day guard `assert_not_eval(ts_or_days, cfg)` in download.py; `evaluate_segments(...)` in models/cv.py, reused by report.py.
- R24: `unmatched_for_review` returns `station, start_utc, end_utc, outcome` (seed `cfg.seed`); its test and Task 18's threshold test assert non-empty results (`len(seen) == n_groups`). Task 10 parametrises Review Focus 3: PROP with NaN altitude, and UNKNOWN with valid altitude, both → UNSURE.
- R25: transfer file name `transfer_{kind}_{train}_to_{test}.csv`; `day_rng` uses the sorted station index (as R9); CNN head `Linear(cnn_channels[-1] + 32, 32)`; File Structure includes `report.py`; new CLI handlers have signature `(args, cfg) -> int` and use cli.py's existing `_missing_stage` helper for out-of-order stages.
- R26: OTHER requires that no PROP **and no UNKNOWN** aircraft is in `near` (an untyped aircraft may be a prop; OTHER seconds are training negatives) → otherwise UNSURE.
- R27: Commits carry NO `Co-Authored-By` trailer (user's global git rule: attribution disabled). Already-pushed commits stay as they are (no force push).
- R15 (amended): `robustness_days: tuple[str, ...] = ()` and Task 19's config test (disjoint from eval/val/study days, no outage day) are added in Task 11 (not Task 20) so the data laptop can use them in Task 19 step 3 before the model tasks land.
- R28 (Task 12): when the sweep veto is wired into `acras label`, the sweep mask is dilated by `margin_s` on both sides before it turns NONE into UNSURE (NONE seconds next to an untracked overhead source must not stay negatives).
- R29 (Task 12): labels.py may be edited to accept the sweep veto explicitly — the label-building entry point used by `acras label` takes an optional `sweep_for: Callable[[str, date], np.ndarray | None] | None = None`; no monkeypatching/context-manager swapping of module functions.
- R30 (Task 13): a window is valid only if all W seconds exist AND all W seconds have hum_ok (stricter than 'hum_ok[end]': the first floor bin after a long gap is 0 and warm-up floors are weak) — cost: lose ~20 s after each warm-up.
- R31 (Task 13, overrides the brief's per-day NONE quota): the NONE quota is computed per station-week (neg_pos_ratio × #PROP ends − #OTHER ends of the week, floored at 0, capped by candidates) and allocated to the week's days in proportion to each day's valid all-NONE candidates (largest-remainder rounding, deterministic); within a day, ends are drawn with day_rng(cfg, station, day). Days without PROP still contribute negatives.
- R32 (replaces R31's NONE formula, keeps its allocation): per station-week NONE = min(neg_pos_ratio × #PROP, candidates), OTHER capped at min(other_pos_ratio × #PROP, candidates) with Config other_pos_ratio=2, both allocated across days by candidates and drawn with independent day_rng streams; per-station-week INFO log.

## Data-run rulings (Task 19) — binding, override plan text where they conflict
- R33 (amends R7's completeness rule): an eval/val station-day is incomplete when fewer than `cfg.min_day_coverage` (0.99) of its expected seconds are present (86 400 minus `missing_hours_utc` hours), not when `complete_hours < 24`. The fault rule is unchanged. — ACRAS1-8 never reached 24 complete hours on any of 27 whole days scanned (2025-06 to 2026-07): every day has 2–5 dropouts of 2–6 min (≈ 99.4–99.9 % of seconds present), and several days at both stations lose 5 s at local midnight, which spoils two hours. Scoring already skips windows that contain a gap (R12). — Cost if wrong: eval/val days with up to ≈ 14 min of missing sound.
- R34 (Task 19 step 3 outcome): `eval_days` = 2025-07-02, 2025-07-19, 2025-12-16, 2026-02-21 (the summer days moved to summer 2025 because ACRAS2-8 carries the Tannay fault in summer 2026); `robustness_days` = 2026-07-29, 2026-08-01; `val_days` unchanged. Six val station-days stay failing and unreplaceable: ACRAS1-8 on 2025-08-13, 2025-08-23, 2025-08-27, 2026-07-18, 2026-07-22 (83–97 % coverage; no day of those weeks reaches 99 % at ACRAS1-8) and ACRAS2-8 on 2026-07-22 (fault). So `acras quality` exits 1 listing exactly these six, which Task 19 step 3 accepts.
