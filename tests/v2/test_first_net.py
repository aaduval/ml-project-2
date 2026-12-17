"""The network of the first approach, rebuilt to be trained on the new data (crossed test)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from acras_v2.models.cnn import DEFAULTS, model_of  # noqa: E402

SETTINGS = DEFAULTS | {"network": "first", "inputs": ["z", "vlf", "dir"], "window": 20, "vlf_hide": 0.0}


def inputs(n=2):
    g = torch.Generator().manual_seed(0)
    return {
        "z": torch.randn(n, 20, 152, generator=g),
        "vlf": torch.randint(1, 255, (n, 20, 200), generator=g).to(torch.uint8),
        "dir": torch.randint(0, 6, (n, 20, 225), generator=g).to(torch.uint8),
    }


def test_it_has_the_number_of_weights_of_the_first_approach():
    assert sum(p.numel() for p in model_of(SETTINGS).parameters()) == 48_289


def test_it_reads_40_to_650_hz_and_the_vlf():
    torch.manual_seed(0)
    model, x = model_of(SETTINGS).eval(), inputs()
    out = model(x)
    assert out.shape == (2,)
    above = {**x, "z": x["z"].clone()}
    above["z"][:, :, 122:] += 5  # bands above 650 Hz
    assert torch.equal(model(above), out)
    for k, part in (("z", slice(0, 122)), ("vlf", slice(0, 200)), ("dir", slice(180, 225))):
        other = {**x, k: x[k].clone()}
        other[k][:, :, part] = 1
        assert not torch.equal(model(other), out), k


def test_it_never_sees_the_absolute_azimuth():
    torch.manual_seed(0)
    model, x = model_of(SETTINGS).eval(), inputs(1)
    x["dir"][0, :, 60] = 40  # one clear direction
    turned = torch.cat([x["dir"][:, :, :180].roll(50, 2), x["dir"][:, :, 180:]], dim=2)
    assert torch.allclose(model(x), model({**x, "dir": turned}), atol=1e-4)
