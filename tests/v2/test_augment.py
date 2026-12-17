"""Harder training examples made from real ones: what each change does to the sound and to the labels."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from acras_v2.models.augment import DEFAULTS, augment, mix, stretch  # noqa: E402


def batch(level_db, n=4, seconds=50):
    """Sequences at a constant level above their background, one level each."""
    z = torch.tensor(level_db, dtype=torch.float32)[:, None, None].expand(n, seconds, 152) / 10
    return {"z": z.clone(), "d": torch.arange(n, dtype=torch.float32)[:, None, None].expand(n, seconds, 3).clone()}


def test_nothing_changes_and_no_random_number_is_drawn_when_everything_is_off():
    x, there = batch([0, 5, 10, 20]), torch.ones(4, 50)
    y, w = torch.zeros(4, 30), torch.ones(4, 30)
    state = torch.get_rng_state()
    out = augment(x, there, y, w, DEFAULTS)
    assert torch.equal(out[0]["z"], x["z"]) and torch.equal(out[2], y)
    assert torch.equal(torch.get_rng_state(), state)  # runs without this option stay identical


def test_mixing_adds_the_powers_and_keeps_the_background_at_zero():
    """A 20 dB passage weakened by 10 dB over a quiet background: (10 + 1) / (0.1 + 1) = 10 in power, so 10 dB."""
    x, there = batch([20, 0], n=2), torch.ones(2, 50)
    y, w = torch.tensor([[1.0], [0.0]]).expand(2, 30), torch.ones(2, 30)
    out, _, label, weight = mix(x, there, y, w, other=torch.tensor([1, 0]), gain_db=torch.tensor([-10.0, 0.0]))
    assert torch.allclose(out["z"][0] * 10, torch.tensor(10.0), atol=1e-3)
    assert label[0].eq(1).all() and weight[0].eq(1).all()
    silent = batch([0, 0], n=2)
    still = mix(silent, there, y, w, torch.tensor([1, 0]), torch.tensor([-10.0, 0.0]))[0]["z"]
    assert torch.allclose(still, torch.zeros(()), atol=1e-5)  # two backgrounds make a background


def test_a_mix_is_positive_when_either_is_and_unknown_when_one_is_unknown():
    x, there = batch([0, 0, 0], n=3), torch.ones(3, 50)
    y = torch.tensor([[1.0], [0.0], [0.0]]).expand(3, 30)
    w = torch.tensor([[1.0], [0.0], [1.0]]).expand(3, 30)  # the second one is don't-care
    _, _, label, weight = mix(x, there, y, w, torch.tensor([1, 2, 0]), torch.zeros(3))
    assert label[:, 0].tolist() == [1, 0, 1]
    assert weight[:, 0].tolist() == [1, 0, 1]  # positive + unknown: a propeller is there anyway


def test_the_direction_comes_from_the_louder_sound_and_a_missing_second_stays_missing():
    x, there = batch([20, 3], n=2), torch.ones(2, 50)
    there[1, 10] = 0
    x["dir"] = x["d"][:, :, :1].expand(2, 50, 225).clone()
    y, w = torch.zeros(2, 30), torch.ones(2, 30)
    out, both, _, _ = mix(x, there, y, w, torch.tensor([1, 0]), torch.zeros(2))
    assert out["dir"][:, 11].eq(0).all()
    assert out["d"][0, 11].tolist() == out["d"][1, 11].tolist() == [0, 0, 0]  # the louder one is sequence 0
    assert both[0, 10] == 0 and out["z"][0, 10].eq(0).all()


def test_stretching_moves_a_line_by_the_same_share_of_its_frequency():
    z = torch.zeros(1, 5, 152)
    z[:, :, 32] = 2.0  # the band from 200 to 205 Hz
    out = stretch({"z": z}, torch.tensor([1.10]))["z"]
    assert out[0, 0].argmax().item() in (36, 37)  # about 222 Hz
    fine = torch.zeros(1, 5, 760)
    fine[:, :, 160] = 130.0  # 200 Hz, bytes: 0 is missing, 90 the background
    out = stretch({"lf1": fine}, torch.tensor([1.10]))["lf1"]
    assert out[0, 0].argmax().item() == 180  # 220 Hz


def test_on_the_log_scale_a_stretch_moves_the_whole_picture():
    x = torch.full((1, 5, 152), 90.0)
    x[:, :, [30, 65]] = 130.0
    out = stretch({"log": x}, torch.tensor([1.08]))["log"][0, 0]
    assert sorted(out.topk(2).indices.tolist()) == [34, 69]  # log(1.08) / log(20) * 152 = 3.9 bands


@pytest.mark.parametrize("name", ["lf1", "log"])
def test_masks_also_work_on_bytes(name):
    torch.manual_seed(0)
    x = {name: torch.full((4, 200, {"lf1": 760, "log": 152}[name]), 120.0)}
    out = augment(x, torch.ones(4, 200), torch.ones(4, 30), torch.ones(4, 30), DEFAULTS | {"mask": 1})[0][name]
    assert 0.02 < out.eq(90).float().mean().item() < 0.6 and set(out.unique().tolist()) == {90, 120}


def test_masked_parts_are_at_the_background_level_and_labels_do_not_move():
    torch.manual_seed(0)
    x, there = batch([20, 20, 20, 20], seconds=200), torch.ones(4, 200)
    y, w = torch.ones(4, 30), torch.ones(4, 30)
    out, _, label, _ = augment(x, there, y, w, DEFAULTS | {"mask": 2})
    hidden = (out["z"] == 0).float().mean().item()
    assert 0.02 < hidden < 0.5 and torch.equal(label, y)


def test_a_mix_of_two_passages_keeps_the_weight_of_the_clearer_one():
    x, there = batch([0, 0], n=2), torch.ones(2, 50)
    y, w = torch.ones(2, 30), torch.tensor([[0.1], [1.0]]).expand(2, 30)
    _, _, _, weight = mix(x, there, y, w, torch.tensor([1, 0]), torch.zeros(2))
    assert weight.eq(1).all()


def test_with_a_late_answer_the_missing_seconds_are_those_the_labels_are_about():
    """60 s of sound, labels of the seconds 20 to 49 (answers 10 s late): a missing second 25 is the label number 5."""
    x, there = batch([0, 0], n=2, seconds=60), torch.ones(2, 60)
    there[1, 25] = 0
    y, w = torch.zeros(2, 30), torch.ones(2, 30)
    _, _, _, weight = mix(x, there, y, w, torch.tensor([1, 0]), torch.zeros(2), late=10)
    assert (weight[0] == 0).nonzero().ravel().tolist() == [5]
