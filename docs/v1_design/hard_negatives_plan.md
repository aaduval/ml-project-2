# Hard Negatives and Motion Inputs Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Four pre-registered CNN arms against the R54 `x0_cnn` (motion channels, hard negatives from a jet pool, hard negatives from all candidates, noise density), selected by the W-screen with a new airport-path guard, read once on the test folds.

**Architecture:** Config flags switch everything; flags off reproduce today's outputs. A new `models/hardneg.py` mines windows from the training groups' val days with a round-1 model; `cv.fit_model` runs round 1, mining and round 2 for CV, the research runner and `train-final` alike. The CNN computes three motion channels from the raw direction arrays at input time. `stage0 --pair` gains a by-kind false-alarm table and the airport-path guard.

**Tech Stack:** Python 3.12, numpy, pandas, PyTorch, scikit-learn (HGB), pytest; Kuma (SCITAS) for the runs.

**Spec:** `docs/v1_design/hard_negatives_design.md` (approved 2026-12-08). Rulings: `report/5_decisions.md` (R1-R54).

## Global Constraints

- R36: no absolute bearing reaches any model. Motion channels are differences; bearings computed from tracks serve only the evaluation slice.
- R39: noise maps of a fold come from its training groups only. R40: training windows (stored and mined) get a time-reversed copy; early-stopping windows, threshold days and test slots never do. R41: every mined end passes `assert_not_eval`. R45: threshold rule unchanged.
- Mining source: whole val days (`cv.val_day_slots(train_groups, cfg)`) of the fold's training groups only, on the side's stations. Never the fold's val group or test group. For `train-final`: val days of groups 0..n_groups-2.
- Candidate window: end on the `train_stride_s` (5 s) grid, valid (R30), its `window_s` (20) labels all NONE or OTHER, none of its seconds flagged by the fold sweep mask, sharing no second with a stored training window of the same station.
- Jet pool: a candidate whose sound direction agrees with one tracked JET or HELI on at least half of the window's seconds (calibration's per-second rule). All pool: every candidate.
- Selection: per station, highest round-1 score first, mined ends at least `window_s` apart, quota = round(`hard_neg_ratio` x that station's PROP training windows counted before time reversal), `hard_neg_ratio` default 1.0.
- Round 1 is the arm's own model with `hard_negatives` off; round 2 is a fresh `make(cfg)` with the same seed and settings.
- Motion channels: azimuth-peak velocity (deg/s, from `azimuth_peak`, wrapped to [-180, 180), 0 when either second has no peak), elevation-peak velocity (deg/s, elevation argmax), a 0/1 "azimuth peak present" flag; direction input 225 -> 228 channels.
- Flags: `hard_negatives: bool = False`, `hard_neg_pool: str = "jet"` ("jet" | "all"), `hard_neg_ratio: float = 1.0`, `cnn_motion: bool = False`. Suffixes after `_nd` and `_norev`: `_hn_jet` / `_hn_all`, then `_mo`.
- W-screen: recall_core and causal recall both up >= 0.01; no station's recall_core or causal recall down > 0.03; airport-path guard: core recall of ACRAS2-8 propeller passes with bearing 30-150 deg at closest approach not down > 0.03.
- Commits: conventional messages, no Co-Authored-By trailer. Fast-forward merges on green only. No data, scores or report text in commits.
- Runs on Kuma: account `cs-433`, partition `l40s`, at most 8 cores per GPU and 46G; binaries from `~/acras/repo/.venv/bin` (no `uv` on compute nodes).

## Review Focus

- A training group's val day whose 600 s lead-in touches an eval or robustness day: scoring must raise (`assert_not_eval`), never mine. Test in Task 3.
- A station with no PROP training windows in a fold: quota 0, nothing mined for it, no error. Test in Task 3.
- A val day with no tracks (jet pool): zero jet candidates that day, no error. Test in Task 3.
- `use_noise_density` together with hard negatives (the combined arm): mined windows must get `nd` from the fold maps like stored ones. Test in Task 4.
- A propeller pass with no track point near `tmin_ts`: bearing NaN, left out of the airport-path slice, never counted as in or out. Test in Task 6.

---

### Task 1: Flags, run names, provenance and flag checks

**Files:**
- Modify: `src/acras_v1/config.py` (fields next to `augment_time_reverse`, line ~107)
- Modify: `src/acras_v1/detector.py:112-126` (`make_provenance`)
- Modify: `src/acras_v1/models/cv.py:275-279` (`run_suffix`), `:428-435` (`_check_flags`)
- Test: `tests/v1/test_cv.py`, `tests/v1/test_detector.py`

**Interfaces:**
- Produces: `Config.hard_negatives`, `Config.hard_neg_pool`, `Config.hard_neg_ratio`, `Config.cnn_motion`; `config.FLAG_FIELDS: tuple[str, ...] = ("use_noise_density", "augment_time_reverse", "hard_negatives", "hard_neg_pool", "hard_neg_ratio", "cnn_motion")`; `make_provenance(...)` dict gains every `FLAG_FIELDS` key (except `use_noise_density`, already in the scoring config); `cv.run_suffix(cfg) -> str`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("flags, suffix", [
    ({}, ""),
    ({"hard_negatives": True}, "_hn_jet"),
    ({"hard_negatives": True, "hard_neg_pool": "all"}, "_hn_all"),
    ({"hard_neg_pool": "all"}, ""),  # the pool means nothing without hard_negatives
    ({"cnn_motion": True}, "_mo"),
    ({"use_noise_density": True, "augment_time_reverse": False, "hard_negatives": True,
      "hard_neg_pool": "all", "cnn_motion": True}, "_nd_norev_hn_all_mo"),
])
def test_run_suffix_names_every_flag(flags, suffix):
    assert run_suffix(dataclasses.replace(CFG, **flags)) == suffix

def test_provenance_records_training_flags():
    p = make_provenance(dataclasses.replace(CFG, hard_negatives=True, cnn_motion=True), [0], [1], {})
    assert (p["hard_negatives"], p["hard_neg_pool"], p["hard_neg_ratio"], p["cnn_motion"]) == (True, "jet", 1.0, True)

def test_check_flags_rejects_other_hard_negative_flags(...):
    # a bundle whose provenance says hard_negatives=False, checked under hard_negatives=True
    with pytest.raises(ValueError, match="hard_negatives"):
        _check_flags(bundle, path, dataclasses.replace(cfg, hard_negatives=True))
```

- [ ] **Step 2: Run them and see them fail**

Run: `uv run pytest tests/v1/test_cv.py tests/v1/test_detector.py -k "suffix or flags" -v`
Expected: FAIL (`Config` has no field `hard_negatives`).

- [ ] **Step 3: Implement**

Add the four fields with the defaults above and a comment citing the spec. `run_suffix` appends `f"_hn_{cfg.hard_neg_pool}"` when `hard_negatives`, then `"_mo"` when `cnn_motion`. `_check_flags` compares every `FLAG_FIELDS` key: `use_noise_density` from `b.config`, the rest from `b.provenance`, where a missing key reads as the field's default (bundles trained before this task).

- [ ] **Step 4: Run them and the whole suite**

Run: `uv run pytest -q`
Expected: all pass (existing `run_suffix` and `select_final` tests unchanged).

- [ ] **Step 5: Commit**

```bash
git add src/acras_v1/config.py src/acras_v1/detector.py src/acras_v1/models/cv.py tests/v1/test_cv.py tests/v1/test_detector.py
git commit -m "feat: add hard-negative and motion flags to config, run names and provenance"
```

### Task 2: Motion channels in the CNN

**Files:**
- Modify: `src/acras_v1/models/features.py` (next to `azimuth_peak`, line ~79)
- Modify: `src/acras_v1/models/cnn.py` (`_Net`, `CnnModel._make_net`, `_inputs`, `save`, `load`)
- Test: `tests/v1/test_cnn.py`

**Interfaces:**
- Consumes: `Config.cnn_motion` (Task 1).
- Produces: `features.motion_channels(az: np.ndarray, el: np.ndarray) -> np.ndarray` (float32 `[n, W, 3]` from `az [n, W, 180]`, `el [n, W, 45]`); CNN direction input of `N_AZ + N_EL + 3` channels when `cnn_motion`; `meta.json` key `"cnn_motion"`.

- [ ] **Step 1: Write the failing tests**

```python
def _moving(n_s=20, step_bins=2, start=0):
    az = np.zeros((1, n_s, N_AZ), np.float32); el = np.zeros((1, n_s, N_EL), np.float32)
    for t in range(n_s):
        az[0, t, (start + step_bins * t) % N_AZ] = 12; el[0, t, 10] = 12
    return az, el

def test_motion_fixed_source_is_still():
    m = motion_channels(*_moving(step_bins=0))
    assert np.all(m[..., :2] == 0) and np.all(m[..., 2] == 1)

def test_motion_velocity_in_deg_per_s_and_wraps_north():
    m = motion_channels(*_moving(step_bins=2, start=170))  # crosses bin 179 -> 1
    assert np.allclose(m[0, 1:, 0], 2 * DEG_PER_BIN) and m[0, 0, 0] == 0

def test_motion_is_rotation_invariant_and_flips_with_time():
    az, el = _moving(step_bins=3)
    assert np.array_equal(motion_channels(np.roll(az, 37, axis=2), el), motion_channels(az, el))
    assert np.allclose(motion_channels(az[:, ::-1], el[:, ::-1])[0, 1:, 0], -3 * DEG_PER_BIN)

def test_motion_zero_where_a_second_has_no_peak():
    az, el = _moving(step_bins=2); az[0, 5] = 0
    m = motion_channels(az, el)
    assert m[0, 5, 2] == 0 and m[0, 5, 0] == 0 and m[0, 6, 0] == 0

def test_cnn_direction_channels_follow_the_flag():
    assert _first_dir_conv(CnnModel(CFG)).in_channels == 225
    assert _first_dir_conv(CnnModel(replace(CFG, cnn_motion=True))).in_channels == 228

def test_cnn_motion_saves_loads_and_scores_identically(tmp_path, tiny_windows):
    m = CnnModel(replace(CFG, cnn_motion=True, cnn_max_epochs=1)); m.fit(tiny_windows, tiny_windows)
    m.save(tmp_path); back = CnnModel.load(tmp_path)
    assert json.loads((tmp_path / "meta.json").read_text())["cnn_motion"] is True
    assert np.array_equal(back.predict_proba(tiny_windows.x), m.predict_proba(tiny_windows.x))

def test_cnn_meta_without_motion_key_loads_as_off(tmp_path): ...
```

(`_first_dir_conv` and `tiny_windows` reuse what `tests/v1/test_cnn.py` already builds.)

- [ ] **Step 2: Run them and see them fail**

Run: `uv run pytest tests/v1/test_cnn.py -k motion -v`
Expected: FAIL (`motion_channels` not defined).

- [ ] **Step 3: Implement**

`motion_channels`: azimuth velocity = per-second difference of `azimuth_peak(az)[0]`, wrapped into [-180, 180) as R36 wraps, set to 0 at second 0 and wherever either second lacks a peak; elevation velocity = difference of `el.argmax(axis=2) * DEG_PER_BIN`, 0 at second 0; flag = `azimuth_peak(az)[1]`. `CnnModel._inputs` appends `motion_channels(x.az[idx], x.el[idx]) / 10.0` (fixed scale, a constant in `cnn.py`) to the direction channels when `self._cfg.cnn_motion`; the raw `az` passed to `motion_channels` is the unrotated array (the result is rotation-invariant). `_Net` takes the direction input width as a parameter. `save` writes `"cnn_motion"`; `load` reads it with default `False`. `CrnnModel` is out of scope and keeps 225 inputs.

- [ ] **Step 4: Run the CNN, CRNN and detector tests**

Run: `uv run pytest tests/v1/test_cnn.py tests/v1/test_crnn.py tests/v1/test_detector.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/acras_v1/models/features.py src/acras_v1/models/cnn.py tests/v1/test_cnn.py
git commit -m "feat: add motion channels to the CNN direction input"
```

### Task 3: Hard-negative mining

**Files:**
- Create: `src/acras_v1/models/hardneg.py`
- Modify: `src/acras_v1/calibrate.py:118-135` (extract the per-second rule from `_evaluate`)
- Test: `tests/v1/test_hardneg.py`, `tests/v1/test_calibrate.py`

**Interfaces:**
- Consumes: `Config.hard_neg_pool`, `Config.hard_neg_ratio` (Task 1); `cv.val_day_slots`, `cv.score_slots`, `cv._Study` (type only: import under `TYPE_CHECKING`; `hardneg.py` never imports `cv` at module level, because `cv` imports it).
- Produces:
  - `calibrate.agreement_mask(m: pd.DataFrame, cfg: Config) -> np.ndarray` (bool per row of a `_merged` frame; `_evaluate` uses it, so calibration outputs do not change).
  - `hardneg.select_hard(ends: np.ndarray, scores: np.ndarray, quota: int, window_s: int) -> np.ndarray` (sorted int64 ends).
  - `hardneg.candidate_ends(labels: pd.DataFrame, f: Features1s, sweep_ts: np.ndarray, stored: np.ndarray, cfg: Config) -> np.ndarray`.
  - `hardneg.jet_agreeing(ends: np.ndarray, app: pd.DataFrame, meas: pd.DataFrame, cfg: Config) -> np.ndarray` (bool per end).
  - `hardneg.mine_hard_negatives(segs: list[ScoredSegment], train: WindowSet, study: "_Study", cfg: Config) -> tuple[WindowSet, dict[str, Any]]`: mined windows (`y` 0, `label` NONE or OTHER, `ts`, `station`, `week`, `group` of their day, `nd` zeros) and `{"pool": ..., "ratio": ..., "n_mined": {station: n}, "labels": {station: {"NONE": n, "OTHER": n}}}`.

- [ ] **Step 1: Write the failing tests**

```python
def test_select_hard_takes_highest_first_spaced_and_capped():
    ends = np.array([100, 105, 110, 140, 200]); scores = np.array([.9, .99, .5, .8, .7])
    assert select_hard(ends, scores, quota=2, window_s=20).tolist() == [105, 140]
    assert select_hard(ends, scores, quota=10, window_s=20).tolist() == [105, 140, 200]
    assert select_hard(ends, scores, quota=0, window_s=20).size == 0

def test_candidates_need_none_or_other_labels_no_sweep_no_overlap(...):
    # one synthetic day: labels NONE except PROP on [300, 310] and UNSURE on [500, 505];
    # sweep on 700; a stored window ending at 900
    c = candidate_ends(labels, f, sweep_ts=np.array([700]), stored=np.array([900]), cfg)
    assert all(e % cfg.train_stride_s == 0 for e in c)
    for bad in (300, 310, 329, 500, 524, 700, 719, 881, 900, 919):
        assert bad not in c
    assert 335 in c and 880 in c and 920 in c

def test_jet_agreeing_needs_half_the_window_on_a_tracked_jet(...):
    # app: one JET whose azimuth matches the measured azimuth on seconds 0-11 of a 20 s window,
    # one PROP that matches all 20 seconds
    assert jet_agreeing(np.array([end]), app, meas, cfg).tolist() == [True]
    assert jet_agreeing(np.array([end]), app_jet_matching_9_s, meas, cfg).tolist() == [False]
    assert jet_agreeing(np.array([end]), app_prop_only, meas, cfg).tolist() == [False]

def test_mining_reads_only_training_groups_val_days(tiny_study):  # all pool
    mined, info = _mine_fold(tiny_study, k=0, pool="all")
    days = {day_of(int(t)) for t in mined.ts}
    assert days and days <= _val_days_of(train_groups_of(0), tiny_study)
    assert not days & _val_days_of([val_group_of(0), test_group_of(0)], tiny_study)
    assert set(mined.label.tolist()) <= {Label.NONE, Label.OTHER} and not mined.y.any()
    for st in ("ACRAS1-8", "ACRAS2-8"):
        assert info["n_mined"].get(st, 0) <= round(1.0 * _n_prop(train, st))

def test_jet_pool_mines_nothing_without_tracked_jets(tiny_study):
    mined, info = _mine_fold(tiny_study, k=0, pool="jet")
    assert len(mined) == 0

def test_mining_stops_at_eval_days(tiny_study_with_eval):
    # a training group's val day moved next to an eval day
    with pytest.raises(RuntimeError, match="eval"):
        _mine_fold(cfg_with_val_day_after_eval, k=0, pool="all")

def test_station_without_prop_windows_mines_nothing(tiny_study):
    mined, info = _mine_fold(tiny_study, k=0, pool="all", drop_prop_of="ACRAS2-8")
    assert info["n_mined"].get("ACRAS2-8", 0) == 0

def test_unknown_pool_is_refused(tiny_study):
    with pytest.raises(ValueError, match="hard_neg_pool"):
        _mine_fold(tiny_study, k=0, pool="planes")

def test_agreement_mask_matches_evaluate(...):  # in tests/v1/test_calibrate.py
    assert agreement_mask(m, cfg).sum() == _evaluate(m, cfg)[0].n_agree
```

`_mine_fold` (test helper) trains the energy or baseline model on fold k's training windows, scores `val_day_slots(train_groups)` with `score_slots`, and calls `mine_hard_negatives`.

- [ ] **Step 2: Run them and see them fail**

Run: `uv run pytest tests/v1/test_hardneg.py tests/v1/test_calibrate.py -v`
Expected: FAIL (no module `acras_v1.models.hardneg`).

- [ ] **Step 3: Implement**

`candidate_ends`: as `dataset.end_candidates` (stride grid, `_valid_ends`), keeping ends whose `window_s` labels are all NONE or OTHER (cumulative-count trick of `_whole_none`), with no second in `sweep_ts`, and no stored end within `window_s - 1` seconds. `jet_agreeing`: for each JET or HELI aircraft in `app`, `agreement_mask` over `_merged(aircraft_rows, meas)` gives its agreeing sound seconds; an end qualifies when one aircraft agrees on at least `window_s / 2` seconds of `[end - window_s + 1, end]`. `mine_hard_negatives` raises `ValueError` naming `hard_neg_pool` for a pool other than "jet" or "all", then works in two passes to bound memory:
1. Per station-day of `segs`: labels (`labels.load_labels`), features (`load_sound` with `hum_window_s` lead-in, `preprocess`), sweep seconds (the segment's `sweep`), stored ends of that station from `train.ts`; candidates; for the jet pool, `load_day_inputs` + `classes_from_passes` + `apparent_geometry` (tracks) and `measured_direction` (sound) feed `jet_agreeing`. Keep (station, end, score).
2. Per station: `select_hard` with quota `round(cfg.hard_neg_ratio * n_prop)`, where `n_prop = (train.y[train.station == st] == 1).sum()`; `assert_not_eval` on the selected ends; reload only the days holding them and cut windows with `sliding_windows`.

- [ ] **Step 4: Run them and the suite**

Run: `uv run pytest -q`
Expected: all pass; the calibration tests unchanged.

- [ ] **Step 5: Commit**

```bash
git add src/acras_v1/models/hardneg.py src/acras_v1/calibrate.py tests/v1/test_hardneg.py tests/v1/test_calibrate.py
git commit -m "feat: mine hard negatives from training groups' val days"
```

### Task 4: Two-round fit for CV, research and train-final

**Files:**
- Modify: `src/acras_v1/models/cv.py:249-272` (`_fit_bundle`) and add `fit_model`, `_concat`
- Modify: `src/acras_v1/research/run.py:233-262` (`_fold`)
- Test: `tests/v1/test_cv.py`, `tests/v1/research/test_research_run.py`

**Interfaces:**
- Consumes: `mine_hard_negatives` (Task 3), flags (Task 1).
- Produces: `cv.fit_model(study: _Study, make: Callable[[Config], WindowModel], train_groups: list[int], val_group: int, side: Filter, maps: dict[tuple[str, str], NoiseMap], kind: str) -> tuple[WindowModel, dict[str, Any]]` (trained model, mining info; `{}` when `hard_negatives` is off); `cv._concat(a: WindowSet, b: WindowSet) -> WindowSet`. Bundle provenance and research `provenance.json` gain `"hard_negatives_mined"`: the info dict.

- [ ] **Step 1: Write the failing tests**

```python
class _Recorder:  # make(cfg) -> a model that records every fit, scores by spectrum energy
    ...

def test_fit_model_without_flag_fits_once_as_before(tiny_study):
    model, info = fit_model(study, recorder.make, [1, 2, 3], 4, every, maps, "baseline")
    assert recorder.n_made == 1 and info == {}
    assert recorder.fits[0].n_train == 2 * len(load_windows(cfg, [1, 2, 3]))  # R40 copy

def test_fit_model_with_hard_negatives_retrains_on_stored_plus_mined(tiny_study):
    cfg = replace(tiny_study, hard_negatives=True, hard_neg_pool="all")
    model, info = fit_model(...)
    n_mined = sum(info["n_mined"].values())
    assert recorder.n_made == 2 and n_mined > 0
    assert recorder.fits[1].n_train == 2 * (len(load_windows(cfg, [1, 2, 3])) + n_mined)
    assert recorder.fits[1].n_val == recorder.fits[0].n_val  # same early-stopping windows
    assert model is recorder.models[1]

def test_mined_windows_get_noise_density_when_the_site_option_is_on(tiny_study):
    cfg = replace(tiny_study, hard_negatives=True, hard_neg_pool="all", use_noise_density=True)
    fit_model(...)
    assert np.any(recorder.fits[1].train.x.nd[-n_mined:] != 0)

def test_research_fold_records_mining_in_provenance(tiny_study, tmp_path):
    # run_experiment on fold 0 with hard_negatives on; provenance.json has hard_negatives_mined
```

- [ ] **Step 2: Run them and see them fail**

Run: `uv run pytest tests/v1/test_cv.py tests/v1/research/test_research_run.py -k "fit_model or mining" -v`
Expected: FAIL (`fit_model` not defined).

- [ ] **Step 3: Implement**

`fit_model`: `train = _windows(study, train_groups, side, maps)`, `val = _windows(study, [val_group], side, maps)`; round 1 = `make(cfg)` fitted on `train` (time-reversed copy when R40 is on) and `val`. Flag off: return it with `{}`. Flag on: score `[s for s in val_day_slots(train_groups, cfg) if side.keeps(s.station, s.start_ts)]` with `score_slots(ModelBundle(round1, kind, maps, nan, scoring_config(cfg), {}), ...)`, mine with `mine_hard_negatives(segs, train, study, cfg)`, fill the mined `nd` with `fill_noise_density(..., maps)` when `use_noise_density`, and return a fresh `make(cfg)` fitted on `_concat(train, mined)` (time-reversed when R40 is on) and the same `val`. `_fit_bundle` and `research.run._fold` call `fit_model` instead of fitting inline (`_fold` wraps the returned model in `_Heads` afterwards); both record the info as `"hard_negatives_mined"`. `train_final` gets it through `_fit_bundle`.

- [ ] **Step 4: Run the suite**

Run: `uv run pytest -q`
Expected: all pass; existing CV and research tests unchanged (flags off).

- [ ] **Step 5: Commit**

```bash
git add src/acras_v1/models/cv.py src/acras_v1/research/run.py tests/v1/test_cv.py tests/v1/research/test_research_run.py
git commit -m "feat: fit in two rounds with mined hard negatives when the flag is on"
```

### Task 5: Arms, runner flags and promotion

**Files:**
- Modify: `src/acras_v1/research/run.py:84-102` (experiments), `:364-385` (`main`), `_fold` provenance
- Modify: `src/acras_v1/cli.py:306-330` (`train-final`, `select-final`), `:444-450` (arguments)
- Modify: `src/acras_v1/models/cv.py:448-470` (`select_final`)
- Test: `tests/v1/research/test_research_run.py`, `tests/v1/test_cv.py`

**Interfaces:**
- Consumes: flags (Task 1), `fit_model` (Task 4).
- Produces:
  - `run.EXPERIMENT_FLAGS: dict[str, dict[str, Any]]` = `{"x22a_cnn_mo": {"cnn_motion": True}, "x22b_cnn_hn_jet": {"hard_negatives": True, "hard_neg_pool": "jet"}, "x22c_cnn_hn_all": {"hard_negatives": True, "hard_neg_pool": "all"}, "x22d_cnn_nd": {"use_noise_density": True}}`; the four names in `EXPERIMENTS`, each `_cnn`.
  - `run.FINAL_EXPERIMENTS: dict[str, str]`: experiment -> model kind it trains as (`x20*_crnn` -> "crnn", `x22*_cnn_*` -> "cnn").
  - `run.experiment_config(exp: str, cfg: Config) -> Config` (`dataclasses.replace(cfg, **EXPERIMENT_FLAGS.get(exp, {}))`).
  - `cv.select_final(cfg, force=None, reason=None, promote=False) -> Path`: with `promote` (needs `force` and `reason`) the bundle goes to `models/final` whatever `run_suffix(cfg)`.
  - CLI: `train-final --model cnn --exp x22b_cnn_hn_jet`; `select-final --exp NAME --force cnn --reason R5x --promote`.

- [ ] **Step 1: Write the failing tests**

```python
def test_arm_runs_are_named_by_the_arm_only(monkeypatch):
    # main(["--exp", "x22b_cnn_hn_jet", "--folds", "0"]) calls run_experiment with
    # name "x22b_cnn_hn_jet" and a cfg with hard_negatives=True, hard_neg_pool="jet"
    assert called["name"] == "x22b_cnn_hn_jet" and called["cfg"].hard_negatives

def test_arm_with_another_seed_keeps_the_seed_suffix(monkeypatch):
    assert called["name"] == "x22a_cnn_mo_seed7"

def test_provenance_records_the_run_flags(tiny_study, tmp_path):
    prov = json.loads((cache / "provenance.json").read_text())
    assert prov["flags"]["cnn_motion"] is True

def test_promote_writes_models_final_from_a_flagged_bundle(tmp_cfg):
    cfg = replace(tmp_cfg, hard_negatives=True)  # models/final_cnn_hn_jet exists with these flags
    path = select_final(cfg, force="cnn", reason="R56", promote=True)
    assert path == cfg.models_dir() / "final"
    assert load_bundle(path).provenance["selected_by"] == {"forced": "cnn", "reason": "R56"}

def test_promote_needs_force_and_reason(tmp_cfg):
    with pytest.raises(ValueError, match="promote"):
        select_final(tmp_cfg, promote=True)

def test_train_final_exp_must_match_its_model_kind():
    assert cli_main(["train-final", "--model", "crnn", "--exp", "x22a_cnn_mo"]) == 2
```

- [ ] **Step 2: Run them and see them fail**

Run: `uv run pytest tests/v1/research/test_research_run.py tests/v1/test_cv.py -k "arm or promote or exp" -v`
Expected: FAIL.

- [ ] **Step 3: Implement**

`main`: `name = args.exp + seed_part + cv.run_suffix(cfg)` with `cfg` the CLI config before the arm's flags, then `run_experiment(name, EXPERIMENTS[args.exp], experiment_config(args.exp, cfg), ...)`. `_fold` writes `prov["flags"] = {k: getattr(cfg, k) for k in FLAG_FIELDS}`. CLI `train-final --exp` and `select-final --exp` apply `experiment_config`; `train-final` refuses (exit 2) an experiment whose `FINAL_EXPERIMENTS` kind differs from `--model`. `select-final --promote` without `--force` and `--reason` exits 2.

- [ ] **Step 4: Run the suite**

Run: `uv run pytest -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/acras_v1/research/run.py src/acras_v1/cli.py src/acras_v1/models/cv.py tests/
git commit -m "feat: register the x22 arms, run them under their flags and allow promotion"
```

### Task 6: By-kind false alarms and the airport-path guard

**Files:**
- Create: `src/acras_v1/research/airport.py`
- Modify: `src/acras_v1/research/attribution.py` (add `fa_kinds`)
- Modify: `src/acras_v1/research/stage0.py:424-474` (`w_screen`, `pair`)
- Test: `tests/v1/research/test_stage0_airport.py`, `tests/v1/research/test_stage0_attribution.py`, `tests/v1/research/test_stage0_paired.py`

**Interfaces:**
- Consumes: `FoldSplit` (stage0), `pass_table`, `events_at`, `passes.parquet` (`tmin_ts`), `load_tracks`, `station_geometry`.
- Produces:
  - `airport.AIRPORT_PATH: dict[str, tuple[float, float]] = {"ACRAS2-8": (30.0, 150.0)}`.
  - `airport.pass_bearings(truth: pd.DataFrame, cfg: Config) -> pd.Series` (degrees, index of `truth`; bearing of the aircraft's track point nearest in time to the pass's `tmin_ts`, seen from its station; NaN without a point within 60 s).
  - `airport.airport_path_recall(splits: list[FoldSplit], cfg: Config, inaudible: pd.DataFrame | None) -> pd.DataFrame` (columns `level`, `n_core`, `n_core_hit`, `recall_core`; one row per `AIRPORT_PATH` entry, level `"ACRAS2-8 30-150"`; each fold read at its val threshold, as `station_recall`).
  - `attribution.fa_kinds(events: list[Event], truth: pd.DataFrame, segs: list[ScoredSegment], cfg: Config) -> dict[str, int]` (false-alarm events, not rows, by kind: `"jet_overlap"` with a wrong_type row, else `"untracked"` with an untracked row, else `"no_aircraft"`; an event with any hit row is not a false alarm).
  - `stage0.w_screen(paired, stations, path) -> bool`; `pair(...)` returns two more tables, `"airport_path"` (with `d_core` against the reference) and `"fa_kinds"` (per method: events per 24 h of each kind, over scored hours).

- [ ] **Step 1: Write the failing tests**

```python
def test_pass_bearing_east_of_station(tmp_cfg):
    # one track point 2 km due east of ACRAS2-8 at tmin_ts
    assert pass_bearings(truth, tmp_cfg).iloc[0] == pytest.approx(90, abs=1)

def test_pass_without_track_point_has_no_bearing_and_leaves_the_slice(tmp_cfg):
    assert np.isnan(pass_bearings(truth_no_points, tmp_cfg).iloc[0])
    assert airport_path_recall(splits_with_that_pass_only, tmp_cfg, None)["n_core"].iloc[0] == 0

def test_fa_kinds_counts_events_by_kind():
    # three FA events: one overlapping a JET window, one untracked, one with nothing; one hit
    assert fa_kinds(events, truth, segs, cfg) == {"jet_overlap": 1, "untracked": 1, "no_aircraft": 1}

def test_w_screen_fails_on_the_airport_path_drop():
    path = pd.DataFrame({"level": ["ACRAS2-8 30-150"], "d_core": [-0.031]})
    assert not w_screen(paired_ok, stations_ok, path)
    assert w_screen(paired_ok, stations_ok, path.assign(d_core=-0.029))
```

- [ ] **Step 2: Run them and see them fail**

Run: `uv run pytest tests/research -k "airport or fa_kinds or w_screen" -v`
Expected: FAIL.

- [ ] **Step 3: Implement**

`pass_bearings` loads each pass's tracks once per day (`load_tracks` over the day, filter by `icao24`), takes the point nearest `tmin_ts` (from `passes.parquet` by `pass_id`), and applies `station_geometry`. `airport_path_recall` restricts `pass_table` rows to the station and bearing interval (bounds inclusive). `pair` builds both tables for each method; the airport-path `d_core` uses the reference's recall. `w_screen` adds `path["d_core"] >= -W_SCREEN_STATION_DROP - _BOUND_TOL`. The CLI writes the two new tables next to the others.

- [ ] **Step 4: Run the suite**

Run: `uv run pytest -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/acras_v1/research/airport.py src/acras_v1/research/attribution.py src/acras_v1/research/stage0.py tests/research
git commit -m "feat: report false alarms by kind and guard ACRAS2-8 airport-path recall"
```

### Task 7: Registration ruling and the run sequence

**Files:**
- Modify: `report/5_decisions.md` (append R55)

This task is documentation, committed before any arm runs; the run sequence is carried out after the merge, with the user's review between stages (the user's request: check for changes at every stage).

- [ ] **Step 1: Append R55** — registration before any arm result: the four arms and their flags (Task 5), the jet and all pools, quota 1.0 per station, round-1 rule, the W-screen with the airport-path guard, the combined arm rule (spec 5.7: with two or more passing arms, `x22e_cnn_combo` with every passing arm's flags; both hard-negative arms passing: the one with the better min-rule value), registration of the best by the min rule, W-final with the same guard, promotion through `select-final --exp NAME --force cnn --reason R5x --promote`, the Task 20 fallback (R54 CNN if W-final is not read by 12 Dec evening), and the report limit (transfer to another airport's geometry cannot be tested). Commit:

```bash
git add report/5_decisions.md
git commit -m "docs: register the x22 arms and their selection rules (R55)"
```

- [ ] **Step 2: Run sequence on Kuma (after merge; one stage at a time, results shown to the user before the next)**

1. Stage 1 (running): labels and delay fit; compare `snapshot_after_s1` with `snapshot_before`.
2. `acras-v1 build-dataset`, then `acras-v1 cv --model baseline`, `acras-v1 cv --model cnn`, `python -m acras_v1.research.run --exp x0_cnn --folds 0,1,2,3,4`, `--exp x0_hgb`; compare with R46.
3. `python -m acras_v1.research.run --exp {x22a_cnn_mo,x22b_cnn_hn_jet,x22c_cnn_hn_all,x22d_cnn_nd} --folds 0,1,2,3,4`; `python -m acras_v1.research.stage0 --pair --runs x0_cnn,ARM --split val` for each; show the screen tables (paired, stations, airport path, false alarms by kind) to the user.
4. Combined arm if the rule says so; register the best (ruling); W-final once with `--unseal`; ruling with the verdict.
5. Win: `acras-v1 train-final --model cnn --exp ARM`, `acras-v1 select-final --exp ARM --force cnn --reason R5x --promote`, `acras-v1 calibrate-bundle --model-dir models/final`. Lose: `models/final` stays.
6. Task 20 once on `models/final`.
