"""Steadier training: a learning rate that decays, and weights averaged along the way."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from acras_v2.models.training import Fitter  # noqa: E402


def noisy_steps(fitter, model, n, seed=0):
    """Pulls the only weight towards 1 with a large noise at each step."""
    g = torch.Generator().manual_seed(seed)
    for _ in range(n):
        target = 1 + 3 * torch.randn((), generator=g)
        fitter.step((model.weight - target).pow(2).sum())


def one_weight():
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(model.weight)
    return model


def test_by_default_it_is_plain_adam():
    a, b = one_weight(), one_weight()
    fitter, adam = Fitter(a, {"lr": 0.1}, 50), torch.optim.Adam(b.parameters(), lr=0.1)
    noisy_steps(fitter, a, 50)
    g = torch.Generator().manual_seed(0)
    for _ in range(50):
        adam.zero_grad()
        (b.weight - (1 + 3 * torch.randn((), generator=g))).pow(2).sum().backward()
        adam.step()
    assert torch.equal(fitter.result().weight, b.weight)


def test_the_learning_rate_goes_down_to_zero_with_decay():
    model = one_weight()
    fitter = Fitter(model, {"lr": 0.1, "decay": True}, 100)
    noisy_steps(fitter, model, 99)
    before = model.weight.clone()
    noisy_steps(fitter, model, 1, seed=1)
    assert (model.weight - before).abs().item() < 1e-4


def test_averaged_weights_are_steadier_than_the_last_ones():
    last, mean = [], []
    for seed in range(12):
        model = one_weight()
        fitter = Fitter(model, {"lr": 0.1, "average": 0.995}, 1500)
        noisy_steps(fitter, model, 1500, seed)
        last.append(model.weight.item())
        mean.append(fitter.result().weight.item())
    assert torch.tensor(mean).std() < 0.6 * torch.tensor(last).std()
    assert abs(torch.tensor(mean).mean().item() - 1) < 0.2


def test_the_average_also_covers_the_batch_normalization():
    model = torch.nn.Sequential(torch.nn.BatchNorm1d(1))
    fitter = Fitter(model, {"lr": 0.01, "average": 0.5}, 10)
    for k in range(10):
        fitter.step(model(torch.randn(16, 1) + 5 * (k % 2)).pow(2).sum())
    assert not torch.equal(fitter.result()[0].running_mean, model[0].running_mean)


def test_a_leaky_head_still_ranks_windows_when_all_its_units_are_off():
    """With plain ReLU units, the clearest passages can switch every unit off: they all get the same output, and no
    threshold can tell them apart (seen in 1 fold out of 5 of the 60 s window)."""
    from acras_v2.models.cnn import DEFAULTS, model_of

    g = torch.Generator().manual_seed(0)
    x = {"z": torch.randn(4, 30, 152, generator=g), "d": torch.randn(4, 30, 3, generator=g)}
    for leaky, outputs in ((False, 1), (True, 4)):
        torch.manual_seed(0)
        model = model_of(DEFAULTS | {"leaky_head": leaky}).eval()
        with torch.no_grad():
            model.head[0].bias.fill_(-1e3)  # every unit off
        assert len(model(x).unique()) == outputs
