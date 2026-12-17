# CRNN candidate, detection curve and readable scores — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a 20 s convolutional-recurrent model (`crnn`) selected on val days and read once on
the test folds, the supervisors' detection-rate-against-false-alarms graph, and calibrated 0-1
output scores.

**Architecture:** `CrnnModel` subclasses `CnnModel` (same inputs, training loop, save format) with
its own network; it plugs into the existing bundle, CV and research harness by kind name. A new
stage0 tool `--pair` compares two cached runs (paired statistics plus a per-station table) for
W-screen and W-final. `research/curves.py` turns cached val or test scores into the graph. Platt
scaling is stored in the bundle and applied only to the user-facing output (`predict`), so every
evaluation keeps using raw scores and no event can change.

**Tech Stack:** Python 3.12, uv, PyTorch (CUDA, MPS or CPU), scikit-learn, pandas, matplotlib,
pytest, ruff. Optional: SCITAS Kuma (Slurm).

**Spec:** `docs/v1_design/crnn_design.md` (revised 2026-12-08,
approved). Parent spec `docs/v1_design/detector_design.md`; rulings
`report/5_decisions.md` (R1-R50).

**Plan-level ruling (recorded as R51 in Task 6):** the spec's section 8.2 says calibration is
"applied after the model in `score_sound`" with the threshold re-expressed. Events use
`scores >= threshold` (evaluate.py `events_from_scores`), and a float32 calibrated score can tie
with the calibrated threshold where the raw scores did not, so calibrated evaluation could change
events. The plan applies calibration in `predict` only (the per-second output a person reads) and
stores the calibrated threshold beside the raw one for display. Same user-visible result, no risk
to any metric.

## Global Constraints

- Window: `window_s = 20` everywhere; stored windows, labels and ends are reused unchanged; no
  second after the scored one is read (parent spec 6.7).
- No absolute bearing reaches a model: azimuth goes through `rotate_azimuth` (R36).
- Time-reversed training copies on (R40); `nd` unused (R37).
- Threshold rule unchanged: <= 1 FA/h daytime on continuous val days, refined search (R45).
- Selection: W-screen on val (recall_core and causal recall both >= +0.01 against `x0_cnn`, no
  station down by more than 0.03); at most 3 variants, pre-registered here: `x20_crnn`,
  `x20b_crnn`, `x20c_crnn`; the best by min(change in recall_core, change in causal recall) is
  registered before any test readout; W-final once, all six conditions of gate W on both recalls
  (`docs/v1_design/three_aircraft_types_plan.md` lines 377-384); nothing tuned after it.
- Reference: the existing `results/research/x0_cnn/` caches (seed 0); not rerun.
- Deadline: registration by 2026-12-11; otherwise Task 20 runs the CNN.
- Data only on the laptop and in the private SCITAS home `~/acras/` (R50); never `/work/cs-433`;
  the API key never leaves the laptop.
- Commits carry no `Co-Authored-By` trailer (R27). Gate before any merge: `uv run pytest -q -W
  error` and `uv run ruff check src tests`, both exit 0 on the exact head.
- The project report is the students' own work: code may produce tables and figures, never report
  prose.

## Review Focus

1. A bundle saved before this change (no `calibration` key in `meta.json`) loads and `predict`
   returns its raw scores unchanged — test in Task 5.
2. A window with no azimuth peak in any second gives a finite CRNN score (no NaN from the
   rotation or the recurrent layer) — test in Task 1.
3. Seconds `predict` cannot score stay NaN after calibration — test in Task 5.
4. A false-alarm level no fold's thresholds can reach (for example 1 per day on a noisy fold) is
   reported with `reached = False`, never as a fake point — test in Task 4.
5. `--pair --split test` without `--unseal` refuses before reading any test cache — test in
   Task 3.

## File structure

- Create `src/acras_v1/models/crnn.py`: `CrnnSettings`, `CrnnModel` (network and save format).
- Modify `src/acras_v1/models/cnn.py`: CUDA in `device()`; a `_make_net()` hook in `CnnModel`.
- Modify `src/acras_v1/detector.py`: lazy `crnn` kind; `ModelBundle.calibration`; `predict` applies it.
- Modify `src/acras_v1/cli.py`: `crnn` in model kinds; `select-final --force/--reason`;
  `calibrate-bundle`.
- Modify `src/acras_v1/models/cv.py`: `select_final(..., force, reason)`; `_fit_bundle` fits Platt.
- Create `src/acras_v1/models/platt.py`: fit and apply Platt scaling; per-second targets from labels.
- Modify `src/acras_v1/research/run.py`: the three CRNN experiments.
- Modify `src/acras_v1/research/stage0.py`: the `--pair` tool.
- Create `src/acras_v1/research/curves.py`: detection curve, figure, CLI.
- Tests: `tests/v1/test_crnn.py`, `tests/v1/test_platt.py`, `tests/v1/research/test_curves.py`, additions to
  `tests/v1/test_cnn.py`, `tests/v1/test_detector.py`, `tests/v1/test_cv.py`,
  `tests/v1/research/test_research_run.py`, `tests/v1/research/test_stage0_cli.py`.

---

### Task 1: CRNN model and kind

**Files:**
- Create: `src/acras_v1/models/crnn.py`
- Modify: `src/acras_v1/models/cnn.py` (`device`, `CnnModel.__init__`), `src/acras_v1/detector.py`
  (`_ModelTypes.__missing__`, `BUILTIN_KINDS`), `src/acras_v1/cli.py` (`_MODEL_KINDS`,
  `_FINAL_KINDS`), `src/acras_v1/models/cv.py` (`select_final`)
- Test: `tests/v1/test_crnn.py`, `tests/v1/test_cnn.py`, `tests/v1/test_cv.py`

**Interfaces:**
- Produces: `CrnnSettings(frozen dataclass)`: `hidden: int = 64`, `bidirectional: bool = False`,
  `enc_channels: int = 32`, `dropout: float = 0.1`, `as_dict() -> dict`.
  `CrnnModel(cfg: Config = CFG, settings: CrnnSettings = CrnnSettings())`, a `CnnModel`
  subclass with `.settings: dict` (the settings as a dict) and the `WindowModel` methods.
  `MODEL_TYPES["crnn"] is CrnnModel`. `cnn.device() -> torch.device` (cuda, then mps, then cpu).
  `select_final(cfg, force: str | None = None, reason: str | None = None) -> Path`.

- [ ] **Step 1: Write the failing tests** in `tests/v1/test_crnn.py`, mirroring `tests/v1/test_cnn.py`:

```python
def test_forward_shape_and_range():
    p = CrnnModel().predict_proba(random_windows(n=5))
    assert p.shape == (5,) and np.all((p >= 0) & (p <= 1))

def test_quiet_window_scores_finite():
    x = random_windows(n=2)
    x = replace(x, az=np.zeros_like(x.az))  # no azimuth peak anywhere
    assert np.isfinite(CrnnModel().predict_proba(x)).all()

@pytest.mark.parametrize("bi", [False, True])
def test_crnn_sees_no_absolute_bearing(bi):
    x = quiet_start_ramps()  # import from test_cnn or move it to helpers
    m = CrnnModel(settings=CrnnSettings(bidirectional=bi))
    p = m.predict_proba(x)
    for k in (37, 170):
        assert np.allclose(m.predict_proba(replace(x, az=np.roll(x.az, k, axis=2))), p, atol=1e-6)

def test_crnn_learns_separable_data():
    tr, va, te = separable_window_sets(n=400)
    m = CrnnModel(replace(CFG, cnn_max_epochs=5))
    m.fit(tr, va)
    assert roc_auc_score(te.y, m.predict_proba(te.x)) > 0.9

def test_crnn_save_load_keeps_settings(tmp_path):
    tr, va, te = separable_window_sets(n=200)
    m = CrnnModel(replace(CFG, cnn_max_epochs=1), CrnnSettings(hidden=32, bidirectional=True))
    m.fit(tr, va)
    m.save(tmp_path / "c")
    back = CrnnModel.load(tmp_path / "c")
    assert back.settings == m.settings
    assert np.allclose(back.predict_proba(te.x), m.predict_proba(te.x), atol=1e-5)

def test_same_seed_same_scores():
    x = random_windows(n=4)
    assert np.array_equal(CrnnModel().predict_proba(x), CrnnModel().predict_proba(x))

def test_detector_resolves_crnn_kind():
    assert MODEL_TYPES["crnn"] is CrnnModel and "crnn" in BUILTIN_KINDS
```

In `tests/v1/test_cnn.py` add:

```python
def test_device_prefers_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert device().type == "cuda"
```

In `tests/v1/test_cv.py` add `test_select_final_force` (a forced kind is copied to `models/final`
whatever the CV means say, with `provenance["selected_by"] == {"forced": "crnn", "reason":
"R52"}`; an unknown forced kind or a missing `final_crnn` bundle raises `ValueError`). Use the
existing select_final test's fixture and bundle helpers.

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/v1/test_crnn.py tests/v1/test_cnn.py::test_device_prefers_cuda tests/v1/test_cv.py -k "crnn or cuda or force" -v`
Expected: FAIL (`ModuleNotFoundError: acras_v1.models.crnn`, device not cuda, unexpected keyword
`force`).

- [ ] **Step 3: Implement**

- `cnn.device()`: cuda if `torch.cuda.is_available()`, else mps, else cpu.
- `CnnModel.__init__`: build the network through `self._make_net()` (returns `_Net(cfg.cnn_channels)`),
  after `torch.manual_seed(cfg.seed)`; `CrnnModel` sets `self._settings` before calling
  `super().__init__(cfg)` and overrides `_make_net`, `save` (meta `{"model": "crnn",
  "settings": ...}`) and `load` (rebuilds settings from meta, weights with `weights_only=True`).
- `_CrnnNet.forward(spec [b,1,W,163], direction [b,225,W]) -> logits [b]` (the CNN's input
  layout, so `CnnModel._inputs` is reused unchanged):
  spectrum: three `Conv2d(·, enc_channels, kernel=(1,5), padding=(0,2))` + BatchNorm + ReLU +
  `MaxPool2d((1,2))` blocks, then a mean over frequency -> `[b, W, enc_channels]` (kernels never
  span time, so each second is encoded alone); direction: `Linear(225, 32)` + ReLU per second;
  concatenate -> `GRU(enc_channels + 32, hidden, batch_first=True, bidirectional=...)`; take the
  final hidden state of each direction (`h_n`, concatenated when bidirectional); dropout; then
  `Linear(·, 32)` + ReLU + `Linear(32, 1)`.
- `cv.make_model(kind, cfg)` passes `cfg` to "crnn" as it does to "cnn" (default settings).
- `detector._ModelTypes.__missing__` also resolves "crnn" lazily; `BUILTIN_KINDS` gains "crnn";
  `cli._MODEL_KINDS` and `_FINAL_KINDS` gain "crnn" (`cv.FINAL_KINDS` stays baseline and cnn:
  the CRNN reaches `models/final` only through `force`).
- `select_final(cfg, force=None, reason=None)`: with `force`, skip the CV ranking, load
  `models/final_{force}{suffix}`, check its flags as today, save it to `models/final{suffix}` with
  `selected_by = {"forced": force, "reason": reason}`. CLI: `acras-v1 select-final --force crnn
  --reason R52`.

- [ ] **Step 4: Run the tests and the full gate**

Run: `uv run pytest -q -W error && uv run ruff check src tests`
Expected: all pass, ruff clean.

- [ ] **Step 5: Commit**

```bash
git add src/acras_v1/models/crnn.py src/acras_v1/models/cnn.py src/acras_v1/detector.py src/acras_v1/cli.py src/acras_v1/models/cv.py tests/v1/test_crnn.py tests/v1/test_cnn.py tests/v1/test_cv.py
git commit -m "feat: add the 20 s CRNN model kind and a forced final selection"
```

### Task 2: Pre-registered CRNN experiments

**Files:**
- Modify: `src/acras_v1/research/run.py` (`EXPERIMENTS`), `src/acras_v1/models/cv.py` (`train_final`, `_fit_bundle`), `src/acras_v1/cli.py` (`train-final --exp`)
- Test: `tests/v1/research/test_research_run.py`, `tests/v1/test_cv.py`

**Interfaces:**
- Consumes: `CrnnModel`, `CrnnSettings` (Task 1).
- Produces: `EXPERIMENTS["x20_crnn"]` = `CrnnSettings()`; `EXPERIMENTS["x20b_crnn"]` =
  `CrnnSettings(bidirectional=True)`; `EXPERIMENTS["x20c_crnn"]` =
  `CrnnSettings(hidden=128, bidirectional=True, enc_channels=64)`. Each is a
  `Callable[[Config], CrnnModel]` that imports torch lazily, like `_cnn`. Sealed by the existing
  rule (names not starting with `x0_`).
  `cv.train_final(kind, cfg, make: Callable[[Config], WindowModel] | None = None)` and
  `cv._fit_bundle(..., make=None)`: `make` replaces `make_model(kind, cfg)` when given. CLI:
  `acras-v1 train-final --model crnn --exp x20b_crnn` passes `EXPERIMENTS[exp]` (`--exp` is only
  accepted with `--model crnn` and only names a `crnn` experiment), so the final bundle is the
  registered variant.

- [ ] **Step 1: Write the failing test**

```python
@pytest.mark.parametrize("name, settings", [
    ("x20_crnn", CrnnSettings()),
    ("x20b_crnn", CrnnSettings(bidirectional=True)),
    ("x20c_crnn", CrnnSettings(hidden=128, bidirectional=True, enc_channels=64)),
])
def test_crnn_experiments_are_preregistered(name, settings):
    m = EXPERIMENTS[name](CFG)
    assert isinstance(m, CrnnModel) and m.settings == settings.as_dict()

def test_crnn_run_is_sealed_and_records_settings(tiny_study):
    cfg = dataclasses.replace(tiny_study, cnn_max_epochs=1)
    run_experiment("x20_crnn", EXPERIMENTS["x20_crnn"], cfg, folds=[0], allow_dirty=True)
    out = cfg.results_dir() / "research"
    assert (out / "sealed" / "x20_crnn.csv").exists()
    prov = json.loads((out / "x20_crnn" / "fold0" / "provenance.json").read_text())
    assert prov["settings"] == CrnnSettings().as_dict()
```

In `tests/v1/test_cv.py`, `test_train_final_uses_the_given_factory(tiny_study)`: `train_final("crnn",
cfg, make=EXPERIMENTS["x20b_crnn"])` with `cnn_max_epochs=1` writes `models/final_crnn` whose
loaded model has `settings == CrnnSettings(bidirectional=True).as_dict()`; and in the CLI tests,
`train-final --model cnn --exp x20b_crnn` exits with a usage error.

- [ ] **Step 2: Run to verify they fail**

Run: `uv run pytest tests/v1/research/test_research_run.py tests/v1/test_cv.py -k "crnn or factory" -v`
Expected: FAIL with `KeyError: 'x20_crnn'` and an unexpected keyword `make`.

- [ ] **Step 3: Add the three entries to `EXPERIMENTS`, the `make` parameter and the `--exp`
  flag.**

- [ ] **Step 4: Run the gate** — `uv run pytest -q -W error && uv run ruff check src tests`, all pass.

- [ ] **Step 5: Commit**

```bash
git add src/acras_v1/research/run.py src/acras_v1/models/cv.py src/acras_v1/cli.py tests/v1/research/test_research_run.py tests/v1/test_cv.py
git commit -m "feat: pre-register the three CRNN research experiments"
```

### Task 3: stage0 `--pair` (paired comparison with station guard)

**Files:**
- Modify: `src/acras_v1/research/stage0.py` (parser, `main`, new `pair`, `station_recall`, `w_screen`)
- Test: `tests/v1/research/test_stage0_cli.py`

**Interfaces:**
- Produces: `pair(ref: list[Fold], other: list[Fold], names: tuple[str, str], cfg, inaudible, a)
  -> dict[str, pd.DataFrame]` with tables `readouts` (one `readout()` row per arm and fold plus
  pooled rows and deltas, as `x5`'s `average` table with `method` = run name), `paired`
  (`paired_stats(ref, other)` summary with `comparison = "{ref} vs {other}"` and `p_holm` = the
  bootstrap p, the family being this one comparison), `paired_folds`, and `stations`
  (`station_recall` of both arms with `d_core`, `d_causal` against the reference).
  `station_recall(splits: list[FoldSplit], cfg, inaudible) -> pd.DataFrame`: per station, pooled
  over folds, `n_core`, `n_core_hit`, `n_causal_hit`, `recall_core`, `recall_causal`, each fold's
  threshold chosen on its val segments (as `readout`). `w_screen(paired, stations) -> bool`:
  recall_core and recall_causal deltas both >= 0.01 and every station's `d_core` and `d_causal`
  >= -0.03. Files: `pair_{readouts|paired|paired_folds|stations}_{ref}_{other}_{split}.csv`, the
  provenance JSON as the other tools, and the W-screen verdict logged and stored as a
  `w_screen` column in the `paired` table (val split only).
  CLI: `python -m acras_v1.research.stage0 --pair --runs x0_cnn,x20_crnn [--split test --unseal]`.

- [ ] **Step 1: Write the failing tests** (module fixture `study` as the existing tests):

```python
def test_pair_of_identical_arms_changes_nothing(study):
    # same cached run twice under two names (copy the cache dir), split val
    t = stage0.pair(folds_a, folds_b, ("a", "b"), cfg, None, args)
    core = t["paired"].set_index("metric").loc["recall_core"]
    assert core["delta"] == 0 and core["ci_lo"] <= 0 <= core["ci_hi"]
    assert set(t["stations"]["level"]) == {"ACRAS1-8", "ACRAS2-8"}
    assert (t["stations"]["d_core"] == 0).all()

def test_w_screen_rule():
    paired = pd.DataFrame({"metric": ["recall_core", "recall_causal"], "delta": [0.011, 0.010]})
    ok = pd.DataFrame({"d_core": [0.02, -0.03], "d_causal": [0.0, -0.03]})
    assert stage0.w_screen(paired, ok)
    assert not stage0.w_screen(paired.assign(delta=[0.011, 0.009]), ok)
    assert not stage0.w_screen(paired, ok.assign(d_core=[0.02, -0.031]))

def test_pair_test_split_needs_unseal(study, monkeypatch):
    opened = spy(monkeypatch, "acras_v1.research.stage0.load_folds")
    with pytest.raises(PermissionError):
        stage0.main(["--pair", "--runs", "x0_hgb,x0_hgb_copy", "--split", "test"])
    assert not opened
```

- [ ] **Step 2: Run to verify they fail**

Run: `uv run pytest tests/v1/research/test_stage0_cli.py -k "pair or w_screen" -v`
Expected: FAIL (`AttributeError: module 'acras_v1.research.stage0' has no attribute 'pair'`).

- [ ] **Step 3: Implement** `pair`, `station_recall` (`strata_recall` station rows over the
pooled `pass_table`s; logic as `/Users/anthonin/.claude/jobs/af28ac61/tmp/x5_station.py`,
generalised to `FoldSplit`s), `w_screen`, and the `--pair` parser and `main` branch (two runs,
reference first, as `--x5`; the existing sealed check already runs before `load_folds`).

- [ ] **Step 4: Run the gate** — all pass, ruff clean.

- [ ] **Step 5: Commit**

```bash
git add src/acras_v1/research/stage0.py tests/v1/research/test_stage0_cli.py
git commit -m "feat: add the stage0 paired comparison with its station guard"
```

### Task 4: Detection-rate against false-alarms curve

**Files:**
- Create: `src/acras_v1/research/curves.py`
- Test: `tests/v1/research/test_curves.py`

**Interfaces:**
- Consumes: `stage0.load_folds`, `FoldSplit`, `events_at`, `pass_table`, `recall_counts`,
  `fa_readout`, `threshold_for_far`.
- Produces: `LEVELS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)` (false alarms per 24 h);
  `detection_curve(splits: list[FoldSplit], cfg, inaudible, levels=LEVELS, n_candidates=45) ->
  pd.DataFrame` with columns `target_fa_day, fa_day, recall_core, n_core, n_core_hit, n_fa,
  hours, reached`; `operating_point(splits, cfg, inaudible) -> dict` (`fa_day`, `recall_core`
  at each fold's R45 threshold, pooled); `plot_curves(curves: dict[str, pd.DataFrame], points:
  dict[str, dict], path: Path) -> None`; CLI `python -m acras_v1.research.curves --runs
  x0_hgb,x0_cnn[,...] [--split val|test --unseal]` writing
  `results/research/curves/det_{split}.csv` and `det_{split}.png`.
- Algorithm (fixed, not the builder's choice): per fold, candidate thresholds are the float32
  quantiles of its finite readout scores at `1 - 10**linspace(-0.3, -5.5, n_candidates)`; for
  each candidate, hits from `recall_counts(pass_table(...))` and false alarms from `fa_readout`
  (all hours, so per 24 h = `n_fa / hours * 24`). For each level, each fold scans its
  candidates from high to low and keeps the last one before its own FA/day first exceeds the
  level (R45's rule; R51 replaced "the lowest candidate at or under it", since merged alarms make
  FA/day non-monotone in the threshold); a fold whose highest candidate exceeds it takes that one
  and marks the level `reached = False`. Counts are summed over folds; `recall_core` in percent.
  Figure: log x axis "False alarms per day", y axis "Detection rate (%)" from 0 to 100, one line
  per run, an x at each run's operating point, legend by run name. No report text.

- [ ] **Step 1: Write the failing tests**

```python
def test_curve_is_monotone_and_within_levels(study):
    c = curves.detection_curve(splits, cfg, None)
    assert list(c["target_fa_day"]) == list(curves.LEVELS)
    assert c["recall_core"].is_monotonic_increasing
    r = c[c["reached"]]
    assert (r["fa_day"] <= r["target_fa_day"] + 1e-9).all()

def test_unreachable_level_is_flagged():
    # one fold whose every candidate gives > 1 FA/day (synthetic segments: constant noise
    # scores above all quantiles with frequent alarms) -> level 1 has reached == False
    ...

def test_perfect_scores_give_full_recall_without_alarms():
    # synthetic FoldSplit: score 1 inside every core pass, 0 elsewhere
    ...
    assert (c["recall_core"] == 100).all() and (c["n_fa"] == 0).all()

def test_cli_writes_csv_and_png_and_seals_test(study, tmp_path):
    assert curves.main(["--runs", "x0_hgb", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "det_val.csv").exists() and (tmp_path / "det_val.png").exists()
    with pytest.raises(PermissionError):
        curves.main(["--runs", "x0_hgb", "--split", "test", "--out", str(tmp_path)])
```

The two synthetic tests build `ScoredSegment`s and a truth frame with `TRUTH_COLS` by hand (the
`tests/v1/research/stage0_data.py` builders where they fit); the builder writes their bodies.

- [ ] **Step 2: Run to verify they fail** — `uv run pytest tests/v1/research/test_curves.py -v`,
  FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `curves.py`** (matplotlib with the `Agg` backend).

- [ ] **Step 4: Run the gate** — all pass, ruff clean.

- [ ] **Step 5: Commit**

```bash
git add src/acras_v1/research/curves.py tests/v1/research/test_curves.py
git commit -m "feat: add the detection-rate against false-alarms curve"
```

### Task 5: Readable 0-1 scores (Platt scaling)

**Files:**
- Create: `src/acras_v1/models/platt.py`
- Modify: `src/acras_v1/detector.py` (`ModelBundle`, `save_bundle`, `load_bundle`, `predict`),
  `src/acras_v1/models/cv.py` (`_fit_bundle`), `src/acras_v1/cli.py` (`calibrate-bundle`)
- Test: `tests/v1/test_platt.py`, `tests/v1/test_detector.py`

**Interfaces:**
- Produces: `fit_platt(scores: np.ndarray, y: np.ndarray) -> tuple[float, float] | None`
  (logistic regression of `y` on `logit(clip(scores, 1e-7, 1 - 1e-7))`, near-unregularised;
  returns `(a, b)` with `a > 0`, or None with a warning when `y` has one class or `a <= 0`);
  `apply_platt(scores: np.ndarray, ab: tuple[float, float]) -> np.ndarray` (float32,
  `sigmoid(a * logit + b)`, NaN stays NaN); `second_targets(segs: list[ScoredSegment], cfg) ->
  tuple[np.ndarray, np.ndarray]` (finite scores and their 0/1 targets: 1 where the second's label
  in `load_labels(cfg, station, day)` is PROP, 0 for NONE or OTHER, UNSURE seconds and days
  without a label file dropped, the latter with a warning).
  `ModelBundle.calibration: tuple[float, float] | None = None` (last field, default None);
  `meta.json` gains `"calibration": [a, b]` or null and `"threshold_calibrated"` (the threshold
  through `apply_platt`, display only). `predict` returns `apply_platt(raw)` when the bundle has a
  calibration, else raw. `score_sound` and every evaluation stay on raw scores.
  `add_calibration(path: Path, cfg: Config) -> ModelBundle`: loads a saved bundle, scores its
  threshold group's val days (`provenance["threshold_groups"]`, via `cv.val_day_slots` and
  `cv.score_slots`), fits Platt, re-saves it. CLI: `acras-v1 calibrate-bundle --model-dir
  models/final`.
  `_fit_bundle` fits the calibration on the same val-day segments it thresholds on.

- [ ] **Step 1: Write the failing tests**

```python
def test_fit_platt_is_increasing_and_calibrated():
    rng = np.random.default_rng(0)
    y = rng.random(20_000) < 0.1
    logit = np.where(y, 3.0, -3.0) + rng.normal(0, 1.5, y.size)
    s = 1 / (1 + np.exp(-(logit + 4)))  # scores pushed up, as class weighting does
    a, b = fit_platt(s, y)
    assert a > 0
    p = apply_platt(s, (a, b))
    assert abs(p.mean() - y.mean()) < 0.01  # calibrated to the base rate
    order = np.argsort(s, kind="stable")
    assert np.all(np.diff(p[order]) >= 0)

def test_fit_platt_refuses_one_class():
    assert fit_platt(np.array([0.2, 0.9]), np.array([0, 0])) is None

def test_apply_platt_keeps_nan():
    out = apply_platt(np.array([np.nan, 0.5], dtype=np.float32), (1.0, 0.0))
    assert np.isnan(out[0]) and out[1] == pytest.approx(0.5)
```

In `tests/v1/test_detector.py`:

```python
def test_old_bundle_without_calibration_predicts_raw(tmp_path):
    # save a bundle, strip "calibration" and "threshold_calibrated" from meta.json, load it
    assert b.calibration is None
    assert np.array_equal(predict(payload, st, path).to_numpy(), raw, equal_nan=True)

def test_predict_applies_calibration_and_score_sound_does_not(tmp_path):
    # bundle with calibration (2.0, -1.0): predict == apply_platt(raw); score_sound == raw
    ...

def test_calibration_round_trips(tmp_path):
    # save_bundle/load_bundle keep (a, b); meta has threshold_calibrated == apply_platt(th)
    ...
```

Use the existing detector-test bundle and payload builders; the builder writes the bodies.

- [ ] **Step 2: Run to verify they fail** — `uv run pytest tests/v1/test_platt.py tests/v1/test_detector.py -k "platt or calibrat" -v`, FAIL with `ModuleNotFoundError: acras_v1.models.platt`.

- [ ] **Step 3: Implement** `platt.py`, the bundle field and meta keys, `predict`, the
  `_fit_bundle` fit, `add_calibration` and the CLI command.

- [ ] **Step 4: Run the gate** — all pass, ruff clean.

- [ ] **Step 5: Commit**

```bash
git add src/acras_v1/models/platt.py src/acras_v1/detector.py src/acras_v1/models/cv.py src/acras_v1/cli.py tests/v1/test_platt.py tests/v1/test_detector.py
git commit -m "feat: calibrate output scores with Platt scaling"
```

### Task 6: Runs, registration and the single test readout (operations, no new code)

All commands from the main clone `/Users/anthonin/Developer/ml-project-2` on `development` after
Tasks 1-5 are merged, with `ACRAS_DATA_DIR=/Users/anthonin/Developer/ml-project-2/data`. Every
result below is aggregate; nothing raw leaves the laptop or the private SCITAS home.

- [x] **Step 1: Ruling R51** in the rulings file (calibration in `predict` only, the plan-level
  ruling above; the three pre-registered variants; the curve's first-exceed pick). Written with
  the whole-branch review fix; check it is present.

- [ ] **Step 2: Time one fold on the laptop**

Run: `uv run python -m acras_v1.research.run --exp x20_crnn --folds 0`
Expected: rc 0, `results/research/x20_crnn/fold0/` written. If this fold took more than 25 min
(5 folds over about 2 h), do Step 3; otherwise skip it and run Step 4 on the laptop.

- [ ] **Step 3 (only if slow): Kuma**

1. `ssh kuma 'mkdir -p ~/acras && chmod 700 ~ ~/acras'`
2. Code with history (code_version needs git), no data or outputs:
   `rsync -a --exclude .venv --exclude data --exclude results --exclude models ./ kuma:~/acras/repo/`
3. Data, mtimes kept: `rsync -a --exclude 'acras.duckdb*' data/ kuma:~/acras/data/`
4. On Kuma: install uv in the home directory, `cd ~/acras/repo && uv sync`; check
   `git status --porcelain src` is empty.
5. Fingerprint check: the value of
   `uv run python -c "from acras_v1.config import CFG; from acras_v1.research.provenance import data_fingerprint; print(data_fingerprint(CFG))"`
   must be identical on the laptop and on Kuma (`ACRAS_DATA_DIR=~/acras/data`). If not, stop and
   record a ruling before any run.
6. Batch script (kept in the job's tmp directory, not in git):
   `#SBATCH --account=cs-433 --partition=l40s --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=06:00:00`,
   body `cd ~/acras/repo && ACRAS_DATA_DIR=~/acras/data uv run python -m acras_v1.research.run --exp $EXP --folds 0,1,2,3,4`.
   Check with `sbatch --test-only`; submit one job per variant.
7. Copy back: `rsync -a kuma:~/acras/repo/results/research/{x20_crnn,x20b_crnn,x20c_crnn} results/research/`
   plus the three `{name}.csv` tables and `sealed/` files.

- [ ] **Step 4: Run the three variants, all 5 folds** (`--exp x20_crnn`, `x20b_crnn`,
  `x20c_crnn`, `--folds 0,1,2,3,4`). Expected: rc 0 each; sealed tables under
  `results/research/sealed/`.

- [ ] **Step 5: W-screen on val** for each variant:
  `uv run python -m acras_v1.research.stage0 --pair --runs x0_cnn,<variant>`.
  Expected: `pair_paired_x0_cnn_<variant>_val.csv` with a `w_screen` column. Pick the passing
  variant with the largest min(delta recall_core, delta recall_causal). If none passes, record
  that (ruling R52: the CNN stays, the CRNN is reported as an extra model on val numbers) and go
  to Step 8.

- [ ] **Step 6: Register** ruling R52 before any test readout: the chosen variant, its val
  numbers, the single comparison against `x0_cnn`, the six W-final conditions. Commit (push when
  the gh account allows).

- [ ] **Step 7: W-final, once**:
  `uv run python -m acras_v1.research.stage0 --pair --runs x0_cnn,<chosen> --split test --unseal`.
  Read the six conditions on both recalls from `sealed/pair_*` tables; record ruling R53 with
  the result. If it passes: `uv run acras-v1 train-final --model crnn --exp <chosen>`, then
  `uv run acras-v1 select-final --force crnn --reason R53`.

- [ ] **Step 8: Readable scores on the delivered bundles**: `uv run acras-v1 calibrate-bundle
  --model-dir models/final`, and the same for `models/final_cnn`, `models/final_baseline` (and
  `models/final_crnn` if it exists). Check: the stage0 `--pair` val readout of `x0_cnn` against
  itself is unchanged (calibration never touches evaluation). `--pair` refuses the same run
  twice, so copy the cache under a second name first:
  `cp -r results/research/x0_cnn results/research/x0_cnn_copy`, then
  `uv run python -m acras_v1.research.stage0 --pair --runs x0_cnn,x0_cnn_copy`; every delta is 0.

- [ ] **Step 9: The graph on val days**:
  `uv run python -m acras_v1.research.curves --runs x0_hgb,x0_cnn,<chosen or best CRNN variant>`.
  Expected: `results/research/curves/det_val.csv` and `det_val.png`. Hand the figure and the
  numbers to the user; write no report text.

- [ ] **Step 10: Ledger and memory**: add the outcomes (R51-R53, the curve numbers) to the ledger
  and the project memory file.
