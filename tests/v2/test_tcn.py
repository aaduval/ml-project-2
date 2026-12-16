"""The sequence network (TCN): one output per second, from the past only."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from acras_v2.models import cnn, tcn  # noqa: E402
from v2.test_cnn import _pack  # noqa: E402

SMALL = tcn.DEFAULTS | {"channels": [4, 4, 4, 4], "width": 8, "dilations": [1, 2, 4], "epochs": 1}
DAY = "2026-01-01"


def sequence(n=200):
    g = torch.Generator().manual_seed(0)
    x = {"z": torch.randn(1, n, 152, generator=g), "d": torch.randn(1, n, 3, generator=g)}
    x |= {k: torch.randint(60, 120, (1, n, b), generator=g).float() for k, b in cnn.BINS.items()}
    return x, torch.ones(1, n)


@pytest.mark.parametrize("inputs", [["z", "d"], ["z", "d", "vlf"], ["lf1", "d"], ["lf1", "d", "vlf"], ["z", "dir"],
                                    ["z", "d", "lines"], ["z", "d", "comb"], ["log", "d"], ["log1", "d"]])  # fmt: skip
def test_an_output_never_depends_on_later_seconds(inputs):
    torch.manual_seed(0)
    model = tcn.model_of(SMALL | {"inputs": inputs}).eval()
    x, there = sequence()
    before = model(x, there)
    assert before.shape == (1, 200)
    for k in inputs:  # every block counts, from its own second on
        y = {**x, k: x[k].clone()}
        y[k][:, 120:] += 5
        after = model(y, there)
        assert torch.equal(before[:, :120], after[:, :120]), k
        assert not torch.equal(before[:, 120:], after[:, 120:]), k


def test_the_absolute_azimuth_is_never_seen():
    torch.manual_seed(0)
    model = tcn.model_of(SMALL | {"inputs": ["z", "dir"]}).eval()
    x, there = sequence()
    x["dir"][0, torch.arange(200), 40 + torch.arange(200) // 5] += 200  # one clear direction that moves by 80°
    turned = torch.cat([x["dir"][:, :, :180].roll(77, 2), x["dir"][:, :, 180:]], dim=2)
    still = x["dir"].clone()
    still[:, :, :180] = x["dir"][:, :1, :180]
    out = model(x, there)
    assert torch.allclose(out, model({**x, "dir": turned}, there), atol=1e-5)
    assert not torch.allclose(out, model({**x, "dir": still}, there), atol=1e-5)


def test_hidden_vlf_is_the_same_as_no_vlf():
    """In training the VLF of some sequences is hidden: they must look like the hours of summer 2025 (none)."""
    torch.manual_seed(0)
    model = tcn.model_of(SMALL | {"inputs": ["z", "d", "vlf"], "vlf_hide": 1.0, "dropout": 0.0}).train()
    x, there = sequence()
    hidden = model(x, there)
    assert torch.equal(hidden, model({**x, "vlf": torch.zeros_like(x["vlf"])}, there))


def test_hidden_maps_are_the_same_as_no_direction_in_training_and_always_seen_in_detection():
    torch.manual_seed(0)
    model = tcn.model_of(SMALL | {"inputs": ["log", "d", "dir"], "dir_hide": 1.0, "dropout": 0.0}).train()
    x, there = sequence()
    without = {**x, "dir": torch.zeros_like(x["dir"])}
    assert torch.equal(model(x, there), model(without, there))
    model.eval()
    assert not torch.equal(model(x, there), model(without, there))


def test_an_output_depends_on_the_whole_context_and_on_nothing_before_it():
    torch.manual_seed(0)
    model = tcn.model_of(SMALL).eval()
    x, there = sequence()
    before = model(x, there)
    n = tcn.context_s(SMALL)
    for back, seen in ((n - 1, True), (n, False)):
        y = {k: v.clone() for k, v in x.items()}
        y["z"][0, 199 - back] += 50
        assert (model(y, there)[0, 199] != before[0, 199]).item() == seen


def store_of(folder, hours, positives=(), loud=()):
    _pack(folder, "ACRAS1-8", DAY, hours, positives=positives, loud=loud)
    return cnn.Store([("ACRAS1-8", DAY)], "cpu", folder)


def test_hours_that_do_not_follow_each_other_are_not_context(tmp_path):
    """Hours 5 and 9 are neighbours in the store. What was heard in hour 5 must not change hour 9."""
    torch.manual_seed(0)
    model = tcn.model_of(SMALL)
    quiet = tcn.detections(model, store_of(tmp_path / "a", [5, 9]), [DAY], "cpu", SMALL)
    loud = tcn.detections(model, store_of(tmp_path / "b", [5, 9], loud=[(3500, 3600)]), [DAY], "cpu", SMALL)
    hour = quiet["t"].to_numpy() % 86_400 // 3600
    assert np.array_equal(quiet["t"], loud["t"])
    same = quiet["probability"].to_numpy() == loud["probability"].to_numpy()
    assert same[hour == 9].all() and not same[hour == 5].all()


def test_it_scores_the_same_seconds_as_the_window_cnn(tmp_path):
    s = store_of(tmp_path, [5, 6, 9])
    small = cnn.DEFAULTS | {"channels": [2, 2, 2, 2], "hidden": 2}
    a = tcn.detections(tcn.model_of(SMALL), s, [DAY], "cpu", SMALL)
    b = cnn.detections(cnn.model_of(small), s, [DAY], "cpu", small)
    assert a[["station", "t"]].equals(b[["station", "t"]]) and len(a) == 2 * 3600 - 29 + 3600 - 29


def test_detections_do_not_depend_on_how_the_hours_are_cut(tmp_path):
    torch.manual_seed(0)
    model = tcn.model_of(SMALL)
    s = store_of(tmp_path, [5, 6], loud=[(700, 760), (3580, 3600)])
    a = tcn.detections(model, s, [DAY], "cpu", SMALL, chunk=500)["probability"].to_numpy()
    b = tcn.detections(model, s, [DAY], "cpu", SMALL, chunk=2000)["probability"].to_numpy()
    assert np.allclose(a, b, atol=1e-5)


def test_training_learns_to_tell_loud_seconds_from_quiet_ones(tmp_path):
    spans = [(a, a + 60) for a in range(400, 3500, 300)]
    s = store_of(tmp_path, [5], positives=spans, loud=spans)
    settings = SMALL | {"epochs": 4, "chunks": 400, "supervised": 120, "batch": 8, "lr": 5e-3}
    model, history, pool = tcn.train_fold(s, [DAY], settings, 0, "cpu")
    d = tcn.detections(model, s, [DAY], "cpu", settings)
    second = d["t"].to_numpy() % 3600
    inside = np.any([(second >= a + 10) & (second < b) for a, b in spans], axis=0)
    outside = np.all([(second < a) | (second >= b + 20) for a, b in spans], axis=0)
    p = d["probability"].to_numpy()
    assert history[-1]["loss"] < history[0]["loss"]
    assert np.median(p[inside]) > 0.5 > np.median(p[outside])


def test_the_context_covers_the_main_direction(tmp_path):
    """The maps are turned with the last minute before each second: a sequence must bring that minute too."""
    torch.manual_seed(0)
    settings = SMALL | {"inputs": ["z", "dir"]}
    model = tcn.model_of(settings).eval()
    x, _ = sequence(400)
    x["dir"][0, torch.arange(400), torch.arange(400) % 180] += 100
    n = tcn.context_s(settings)
    whole = model(x, torch.ones(1, 400))[0, -1]
    part = model({k: v[:, -n:] for k, v in x.items()}, torch.ones(1, n))[0, -1]
    assert torch.allclose(whole, part, atol=1e-5)


def test_harder_examples_still_teach(tmp_path):
    spans = [(a, a + 60) for a in range(400, 3500, 300)]
    s = store_of(tmp_path, [5], positives=spans, loud=spans)
    settings = SMALL | {"epochs": 4, "chunks": 400, "supervised": 120, "batch": 8, "lr": 5e-3}
    settings |= {"mix": 0.5, "stretch": 0.05, "mask": 1, "shift_db": 2.0}
    model, history, _ = tcn.train_fold(s, [DAY], settings, 0, "cpu")
    d = tcn.detections(model, s, [DAY], "cpu", settings)
    second = d["t"].to_numpy() % 3600
    inside = np.any([(second >= a + 10) & (second < b) for a, b in spans], axis=0)
    p = d["probability"].to_numpy()
    assert history[-1]["loss"] < history[0]["loss"] and np.median(p[inside]) > 2 * np.median(p[~inside])


def test_a_late_answer_listens_that_many_seconds_more_and_no_further(tmp_path):
    """late = 10: the probability of second t is given at t + 10, from everything heard until then."""
    torch.manual_seed(0)
    late = SMALL | {"late": 10}
    model = tcn.model_of(late)
    base = tcn.detections(model, store_of(tmp_path / "a", [5]), [DAY], "cpu", late).set_index("t")["probability"]
    loud = tcn.detections(model, store_of(tmp_path / "b", [5], loud=[(2000, 2060)]), [DAY], "cpu", late)
    changed = loud.set_index("t")["probability"] != base
    assert changed.index[changed.to_numpy()][0] % 86_400 == 5 * 3600 + 1990
    on_time = tcn.detections(model, store_of(tmp_path / "c", [5]), [DAY], "cpu", SMALL).set_index("t")["probability"]
    np.testing.assert_allclose(base.to_numpy()[100:3000], on_time.to_numpy()[110:3010], atol=1e-5)  # same, 10 s later
    assert len(base) == len(on_time)  # the same seconds are scored


def test_a_late_answer_is_trained_on_the_labels_of_the_past(tmp_path):
    spans = [(a, a + 60) for a in range(400, 3500, 300)]
    s = store_of(tmp_path, [5], positives=spans, loud=spans)
    settings = SMALL | {"epochs": 4, "chunks": 400, "supervised": 120, "batch": 8, "lr": 5e-3, "late": 10}
    model, _, _ = tcn.train_fold(s, [DAY], settings, 0, "cpu")
    d = tcn.detections(model, s, [DAY], "cpu", settings)
    second, p = d["t"].to_numpy() % 3600, d["probability"].to_numpy()
    start = np.any([(second >= a) & (second < a + 5) for a, _ in spans], axis=0)
    after = np.any([(second >= b + 2) & (second < b + 7) for _, b in spans], axis=0)
    assert np.median(p[start]) > np.median(p[after])  # it knows the first seconds and has seen the end


def test_a_mix_refuses_what_it_cannot_define(tmp_path):
    s = store_of(tmp_path, [5], positives=[(600, 660)])
    with pytest.raises(ValueError, match="mix"):
        tcn.train_fold(s, [DAY], SMALL | {"mix": 0.5, "side": 0.3}, 0, "cpu")


@pytest.mark.parametrize("memory", ["gru", "attention"])
def test_the_other_memories_look_at_the_past_only_and_learn(tmp_path, memory):
    torch.manual_seed(0)
    settings = SMALL | {"memory": memory}
    model = tcn.model_of(settings).eval()
    x, there = sequence()
    y = {**x, "z": x["z"].clone()}
    y["z"][:, 120:] += 5
    before, after = model(x, there), model(y, there)
    assert torch.allclose(before[:, :120], after[:, :120], atol=1e-5)
    assert not torch.allclose(before[:, 120:], after[:, 120:], atol=1e-3)
    spans = [(a, a + 60) for a in range(400, 3500, 300)]
    s = store_of(tmp_path, [5], positives=spans, loud=spans)
    settings |= {"epochs": 4, "chunks": 400, "supervised": 120, "batch": 8, "lr": 5e-3}
    model, history, _ = tcn.train_fold(s, [DAY], settings, 0, "cpu")
    d = tcn.detections(model, s, [DAY], "cpu", settings)
    second, p = d["t"].to_numpy() % 3600, d["probability"].to_numpy()
    inside = np.any([(second >= a + 10) & (second < b) for a, b in spans], axis=0)
    assert np.median(p[inside]) > 2 * np.median(p[~inside])


def test_harmonics_reach_the_network_and_need_the_log_scale():
    torch.manual_seed(0)
    model = tcn.model_of(SMALL | {"inputs": ["log", "d"], "harmonics": [2, 3, 4]}).eval()
    x, there = sequence()
    assert model(x, there).shape == (1, 200)
    assert model.frequency[0].net[0].in_channels == 4
    with pytest.raises(ValueError, match="log scale"):
        tcn.model_of(SMALL | {"harmonics": [2]})
    window = {k: v[:, :30] for k, v in x.items()}
    small = cnn.DEFAULTS | {"channels": [2, 2, 2, 2], "hidden": 2, "inputs": ["log", "d"], "harmonics": [2, 3, 4]}
    assert cnn.model_of(small)(window).shape == (1,)
