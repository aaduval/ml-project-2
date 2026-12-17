import json
import logging
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from helpers import (
    MeanModel,
    MeanNdModel,
    bundle_with,
    historic_payload,
    last_record,
    synthetic_block,
)

from acras_v1.background import NoiseMap
from acras_v1.config import CFG, season_of
from acras_v1.dataset import build_dataset, fill_noise_density, load_windows
from acras_v1.detector import (
    MODEL_TYPES,
    SCORING_FIELDS,
    load_bundle,
    make_provenance,
    predict,
    save_bundle,
    score_sound,
)
from acras_v1.download import load_sound
from acras_v1.models.baseline import BaselineModel, EnergyModel
from acras_v1.models.cnn import CnnModel
from acras_v1.sound import parse_sonic_payload


@pytest.fixture(autouse=True)
def _test_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(MODEL_TYPES, "mean", MeanModel)
    monkeypatch.setitem(MODEL_TYPES, "mean_nd", MeanNdModel)


def peaked_noise_map(station: str, season: str) -> NoiseMap:
    """Density 1e-3 at (az 0, el 0), where synthetic sound without a source peaks; 0 elsewhere."""
    density = np.zeros((180, 45), dtype=np.float32)
    density[0, 0] = 1e-3
    return NoiseMap(station, season, density)


def test_scores_align_with_seconds(tmp_path):
    b = bundle_with(MeanModel())
    seg = score_sound(b, synthetic_block(n=200))
    assert len(seg.ts) == 200 and np.isnan(seg.scores[: CFG.hum_min_history_s]).all()
    assert np.isfinite(seg.scores[CFG.hum_min_history_s + CFG.window_s :]).all()


def test_chunking_does_not_change_scores():
    b = bundle_with(MeanModel())
    blk = synthetic_block(n=900)
    assert np.allclose(
        score_sound(b, blk, chunk_s=100).scores,
        score_sound(b, blk, chunk_s=3600).scores,
        equal_nan=True,
    )


def test_predict_short_and_gappy_input(tmp_path):
    save_bundle(bundle_with(MeanModel()), tmp_path / "m")
    one = predict(last_record(1_784_340_000), "ACRAS1-8", tmp_path / "m")
    gappy = predict(historic_payload(1_784_340_000, n=300, drop=[150]), "ACRAS1-8", tmp_path / "m")
    W = CFG.window_s
    assert one.isna().all() and len(gappy) == 299
    assert gappy.iloc[150 : 150 + W - 1].isna().all() and np.isfinite(gappy.iloc[150 + W - 1])
    assert str(gappy.index.tz) == "UTC" and gappy.index[0].timestamp() == 1_784_340_000


def test_unknown_station_raises(tmp_path):
    save_bundle(bundle_with(MeanModel()), tmp_path / "m")
    with pytest.raises(ValueError, match="station"):
        predict(last_record(0), "NOPE", tmp_path / "m")


# CnnModel is imported, not looked up in MODEL_TYPES: bundle_with must resolve "cnn" itself.
ROUNDTRIP_MODELS = {
    "baseline": BaselineModel,
    "energy": EnergyModel,
    "cnn": lambda: CnnModel(replace(CFG, cnn_max_epochs=1)),
}


@pytest.mark.parametrize("kind", sorted(ROUNDTRIP_MODELS))
def test_bundle_roundtrip(tmp_path, kind):
    b = bundle_with(ROUNDTRIP_MODELS[kind](), fitted=True)
    save_bundle(b, tmp_path / "m")
    c = load_bundle(tmp_path / "m")
    blk = synthetic_block(n=300)
    assert b.kind == c.kind == kind and c.threshold == b.threshold
    assert np.allclose(
        score_sound(c, blk).scores, score_sound(b, blk).scores, atol=1e-5, equal_nan=True
    )


def test_saving_over_a_bundle_leaves_only_its_own_maps(tmp_path):
    k1, k2 = ("ACRAS1-8", "summer"), ("ACRAS2-8", "winter")
    maps = {k: NoiseMap(*k, np.zeros((180, 45), dtype=np.float32)) for k in (k1, k2)}
    save_bundle(bundle_with(MeanModel(), noise_maps=maps), tmp_path / "m")
    save_bundle(bundle_with(MeanModel(), noise_maps={k1: maps[k1]}), tmp_path / "m")
    assert list(load_bundle(tmp_path / "m").noise_maps) == [k1]
    assert [p.name for p in tmp_path.iterdir()] == ["m"]  # no temporary directory left behind


def test_score_sound_matches_training_windows(one_slot_study):
    cfg, slot = one_slot_study
    build_dataset(cfg)
    ws = load_windows(cfg, groups=range(cfg.n_groups))
    key = (slot.station, season_of(slot.start_ts))
    maps = {key: peaked_noise_map(*key)}
    seg = score_sound(
        bundle_with(MeanNdModel(), noise_maps=maps, config={"use_noise_density": True}),
        load_sound(cfg, slot.station, slot.start_ts, slot.end_ts),
    )
    want = MeanNdModel().predict_proba(fill_noise_density(ws.x, ws.station, ws.ts, maps))
    assert len(ws.ts) > 0
    assert np.allclose(seg.scores[np.searchsorted(seg.ts, ws.ts)], want, atol=1e-6)


def test_site_free_bundle_ignores_noise_maps():
    blk = synthetic_block(n=300)  # no source: every second peaks at (az 0, el 0)
    key = (blk.station, season_of(int(blk.t[0])))
    maps = {key: peaked_noise_map(*key)}

    def scores(**kw: object) -> np.ndarray:
        return score_sound(bundle_with(MeanNdModel(), **kw), blk).scores

    assert np.allclose(scores(noise_maps=maps), scores(), equal_nan=True)
    on = scores(noise_maps=maps, config={"use_noise_density": True})
    assert not np.allclose(on, scores(), equal_nan=True)  # the maps do matter once switched on


def test_score_sound_uses_bundle_config():
    # CFG default is 60: a window needs hum_min_history_s present seconds before its first second
    seg = score_sound(
        bundle_with(MeanModel(), config={"hum_min_history_s": 120}), synthetic_block(n=300)
    )
    first = 120 + CFG.window_s - 1
    assert np.isnan(seg.scores[:first]).all() and np.isfinite(seg.scores[first:]).all()


def test_bundle_meta_has_provenance(tmp_path):
    p = make_provenance(CFG, [0, 1, 2, 3], [4], {"ACRAS1-8": -2.0, "ACRAS2-8": -1.0})
    save_bundle(bundle_with(MeanModel(), provenance=p), tmp_path / "m")
    meta = json.loads((tmp_path / "m" / "meta.json").read_text())
    assert {
        "git_sha", "delta_s", "train_groups", "threshold_groups", "seed", "sklearn_version",
        "torch_version",
    } <= set(meta["provenance"])
    assert load_bundle(tmp_path / "m").provenance["threshold_groups"] == [4]


def test_bundle_keeps_noise_maps_and_sweep_uses_them(tmp_path):
    key = ("ACRAS1-8", season_of(1_784_340_000))
    blk = synthetic_block(n=300, az_ramp_deg_s=2.0, el_bin=20)  # a high source sweeping 2 deg/s
    assert score_sound(bundle_with(MeanModel()), blk).sweep[100:].all()
    swept_on_map = {key: NoiseMap(*key, np.ones((180, 45), dtype=np.float32))}
    save_bundle(bundle_with(MeanModel(), noise_maps=swept_on_map), tmp_path / "m")
    c = load_bundle(tmp_path / "m")
    assert np.array_equal(c.noise_maps[key].density, swept_on_map[key].density)
    assert not score_sound(c, blk).sweep.any()  # on the noise map: not an off-map source


def test_saving_over_a_bundle_stores_the_new_one(tmp_path):
    save_bundle(replace(bundle_with(MeanModel()), threshold=0.25), tmp_path / "m")
    save_bundle(replace(bundle_with(MeanModel()), threshold=0.75), tmp_path / "m")
    assert load_bundle(tmp_path / "m").threshold == 0.75


def test_a_failed_replace_puts_the_old_bundle_back(tmp_path, monkeypatch):
    path = tmp_path / "m"
    save_bundle(replace(bundle_with(MeanModel()), threshold=0.25), path)
    real_rename = Path.rename

    def fail_into_place(self: Path, target: Path) -> Path:
        if self.name.endswith(".saving"):
            raise OSError("disk went away")
        return real_rename(self, target)

    with monkeypatch.context() as m:
        m.setattr(Path, "rename", fail_into_place)
        with pytest.raises(OSError, match="disk went away"):
            save_bundle(replace(bundle_with(MeanModel()), threshold=0.75), path)
    assert load_bundle(path).threshold == 0.25
    assert not (tmp_path / ".m.old").exists()


def test_a_failed_rollback_logs_both_paths_and_keeps_the_original_error(
    tmp_path, monkeypatch, caplog
):
    path = tmp_path / "m"
    save_bundle(bundle_with(MeanModel()), path)
    real_rename = Path.rename

    def fail_into_place_and_back(self: Path, target: Path) -> Path:
        if self.name.endswith(".saving"):
            raise OSError("disk went away")
        if self.name.endswith(".old"):
            raise OSError("rollback refused")
        return real_rename(self, target)

    with monkeypatch.context() as m, caplog.at_level(logging.ERROR):
        m.setattr(Path, "rename", fail_into_place_and_back)
        with pytest.raises(OSError, match="disk went away"):
            save_bundle(bundle_with(MeanModel()), path)
    assert ".m.old" in caplog.text and str(path) in caplog.text and "rollback refused" in caplog.text


def test_save_restores_a_bundle_stranded_by_a_failed_rollback(tmp_path, caplog):
    path = tmp_path / "m"
    save_bundle(replace(bundle_with(MeanModel()), threshold=0.25), path)
    path.rename(tmp_path / ".m.old")  # what a failed rollback leaves: only the .old copy
    with caplog.at_level(logging.WARNING):
        save_bundle(replace(bundle_with(MeanModel()), threshold=0.75), path)
    assert "restor" in caplog.text and load_bundle(path).threshold == 0.75
    assert not (tmp_path / ".m.old").exists()


def test_save_keeps_a_stranded_bundle_when_the_new_save_fails(tmp_path, monkeypatch):
    path = tmp_path / "m"
    save_bundle(replace(bundle_with(MeanModel()), threshold=0.25), path)
    path.rename(tmp_path / ".m.old")
    real_rename = Path.rename

    def fail_into_place(self: Path, target: Path) -> Path:
        if self.name.endswith(".saving"):
            raise OSError("disk went away")
        return real_rename(self, target)

    with monkeypatch.context() as m:
        m.setattr(Path, "rename", fail_into_place)
        with pytest.raises(OSError, match="disk went away"):
            save_bundle(bundle_with(MeanModel()), path)
    assert load_bundle(path).threshold == 0.25  # the stranded copy was put back first


def test_a_failed_cleanup_of_the_old_bundle_is_logged(tmp_path, monkeypatch, caplog):
    save_bundle(bundle_with(MeanModel()), tmp_path / "m")
    real_rmtree = shutil.rmtree

    def fail_on_old(p, *a, **kw):
        if str(p).endswith(".old"):
            raise OSError("busy")
        return real_rmtree(p, *a, **kw)

    monkeypatch.setattr("acras_v1.detector.shutil.rmtree", fail_on_old)
    with caplog.at_level(logging.WARNING):
        save_bundle(bundle_with(MeanModel()), tmp_path / "m")
    assert ".m.old" in caplog.text and load_bundle(tmp_path / "m").kind


def test_saving_over_a_non_bundle_raises_and_keeps_it(tmp_path):
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "precious.txt").write_text("keep")
    with pytest.raises(ValueError, match="not a model bundle"):
        save_bundle(bundle_with(MeanModel()), tmp_path / "m")
    assert (tmp_path / "m" / "precious.txt").read_text() == "keep"


def test_saving_over_a_bundle_leaves_no_siblings(tmp_path):
    save_bundle(bundle_with(MeanModel()), tmp_path / "m")
    (tmp_path / ".m.old").mkdir()  # left by a save that died
    save_bundle(bundle_with(MeanModel()), tmp_path / "m")
    assert [p.name for p in tmp_path.iterdir()] == ["m"]
    assert sorted(p.name for p in (tmp_path / "m").iterdir()) == [
        "meta.json", "model", "noise_maps"
    ]


def _rewrite_config(path, edit):
    meta = json.loads((path / "meta.json").read_text())
    edit(meta["config"])
    (path / "meta.json").write_text(json.dumps(meta))


def test_load_rejects_an_unknown_config_key(tmp_path):
    save_bundle(bundle_with(MeanModel()), tmp_path / "m")
    _rewrite_config(tmp_path / "m", lambda c: c.update(bogus_key=1))
    with pytest.raises(ValueError, match="bogus_key"):
        load_bundle(tmp_path / "m")


def test_load_warns_on_a_missing_config_key(tmp_path, caplog):
    save_bundle(bundle_with(MeanModel()), tmp_path / "m")
    _rewrite_config(tmp_path / "m", lambda c: c.pop("sweep_min_peak"))
    with caplog.at_level(logging.WARNING, logger="acras_v1.detector"):
        b = load_bundle(tmp_path / "m")
    assert [r.getMessage() for r in caplog.records if "sweep_min_peak" in r.getMessage()]
    assert "sweep_min_peak" not in b.config
    assert set(b.config) < set(SCORING_FIELDS)


@pytest.mark.parametrize("field,value", [("lf_band_hz", [35, 700]), ("lf_bin_hz", 10),
                                         ("vlf_bin_hz", 2)])
def test_load_rejects_another_spectral_layout(tmp_path, field, value):
    save_bundle(bundle_with(MeanModel()), tmp_path / "m")
    _rewrite_config(tmp_path / "m", lambda c: c.update({field: value}))
    with pytest.raises(ValueError, match=field):
        load_bundle(tmp_path / "m")


PAYLOAD = historic_payload(1_784_340_000, n=300)


def raw_scores() -> np.ndarray:
    """score_sound of an uncalibrated MeanModel bundle on PAYLOAD, the input `predict` gets."""
    return score_sound(bundle_with(MeanModel()), parse_sonic_payload(PAYLOAD, "ACRAS1-8")).scores


def test_old_bundle_without_calibration_predicts_raw(tmp_path):
    path = tmp_path / "m"
    save_bundle(bundle_with(MeanModel()), path)
    meta = json.loads((path / "meta.json").read_text())
    del meta["calibration"], meta["threshold_calibrated"]
    (path / "meta.json").write_text(json.dumps(meta))
    b = load_bundle(path)
    assert b.calibration is None
    raw = raw_scores()
    assert np.isnan(raw).any() and np.isfinite(raw).any()
    out = predict(PAYLOAD, "ACRAS1-8", path).to_numpy()
    assert np.array_equal(out, raw, equal_nan=True)


def test_predict_applies_calibration_and_score_sound_does_not(tmp_path):
    b = replace(bundle_with(MeanModel()), calibration=(2.0, -1.0))
    save_bundle(b, tmp_path / "m")
    raw = raw_scores()
    assert np.isnan(raw).any()  # so the NaN check below means something
    block = parse_sonic_payload(PAYLOAD, "ACRAS1-8")
    assert np.array_equal(score_sound(load_bundle(tmp_path / "m"), block).scores, raw,
                          equal_nan=True)
    with np.errstate(invalid="ignore"):  # NaN seconds stay NaN
        logit = np.log(raw.astype(np.float64) / (1 - raw))
    want = 1 / (1 + np.exp(-(2.0 * logit - 1.0)))  # sigmoid(a * logit + b), by hand
    out = predict(PAYLOAD, "ACRAS1-8", tmp_path / "m")
    assert np.isnan(out.to_numpy()).sum() == np.isnan(raw).sum()
    assert np.allclose(out.to_numpy(), want, atol=1e-6, equal_nan=True)
    assert not np.allclose(out.to_numpy(), raw, equal_nan=True)


def test_calibration_round_trips(tmp_path):
    save_bundle(replace(bundle_with(MeanModel()), threshold=0.75, calibration=(2.0, -1.0)),
                tmp_path / "m")
    assert load_bundle(tmp_path / "m").calibration == (2.0, -1.0)
    meta = json.loads((tmp_path / "m" / "meta.json").read_text())
    z = 2.0 * np.log(0.75 / 0.25) - 1.0
    assert meta["calibration"] == [2.0, -1.0]
    assert meta["threshold_calibrated"] == pytest.approx(1 / (1 + np.exp(-z)), abs=1e-6)
    save_bundle(bundle_with(MeanModel()), tmp_path / "m")
    meta = json.loads((tmp_path / "m" / "meta.json").read_text())
    assert meta["calibration"] is None and meta["threshold_calibrated"] is None
    assert load_bundle(tmp_path / "m").calibration is None


def test_provenance_records_training_flags():
    p = make_provenance(replace(CFG, hard_negatives=True, cnn_motion=True), [0], [1], {})
    assert (p["hard_negatives"], p["hard_neg_pool"], p["hard_neg_ratio"], p["cnn_motion"]) == (
        True, "jet", 1.0, True)


@pytest.mark.parametrize("stdout,expected", [("M a.py\n", True), ("", False), (None, None)])
def test_provenance_git_dirty(monkeypatch, stdout, expected):
    def fake_run(cmd, **kw):
        if stdout is None:
            raise OSError("no git")
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout if "status" in cmd else "abc\n")

    monkeypatch.setattr("acras_v1.detector.subprocess.run", fake_run)
    assert make_provenance(CFG, [0], [1], {})["git_dirty"] is expected
