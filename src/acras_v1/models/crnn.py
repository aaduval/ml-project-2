"""Convolutional-recurrent model: each second of the window encoded alone, then a GRU over the
seconds in order (CRNN spec 2026-12-07, section 5). Inputs, training and early stopping are the
CNN's; only the network and its saved settings differ."""

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from acras_v1.background import N_AZ, N_EL
from acras_v1.config import CFG, Config
from acras_v1.models.cnn import _META_FILE, _WEIGHTS_FILE, CnnModel

_ENC_BLOCKS = 3
_ENC_KERNEL = 5  # frequency bins; one second tall, so no kernel mixes seconds
_DIR_UNITS = 32  # fixed, as the CNN's direction branch
_HEAD_UNITS = 32


@dataclass(frozen=True)
class CrnnSettings:
    """The CRNN's architecture; its training settings (lr, batch, epochs) stay the CNN's Config."""

    hidden: int = 64  # GRU units per direction
    bidirectional: bool = False  # both directions read only seconds at or before the scored one
    enc_channels: int = 32
    dropout: float = 0.1

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


class _CrnnNet(nn.Module):
    def __init__(self, s: CrnnSettings) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        c_in = 1
        for _ in range(_ENC_BLOCKS):
            conv = nn.Conv2d(c_in, s.enc_channels, (1, _ENC_KERNEL), padding=(0, _ENC_KERNEL // 2))
            blocks += [conv, nn.BatchNorm2d(s.enc_channels), nn.ReLU(), nn.MaxPool2d((1, 2))]
            c_in = s.enc_channels
        self.spectral = nn.Sequential(*blocks)
        self.direction = nn.Sequential(nn.Linear(N_AZ + N_EL, _DIR_UNITS), nn.ReLU())
        self.gru = nn.GRU(s.enc_channels + _DIR_UNITS, s.hidden, batch_first=True,
                          bidirectional=s.bidirectional)
        self.head = nn.Sequential(
            nn.Dropout(s.dropout),
            nn.Linear(s.hidden * (2 if s.bidirectional else 1), _HEAD_UNITS), nn.ReLU(),
            nn.Linear(_HEAD_UNITS, 1),
        )

    def forward(self, spec: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
        """spec [b, 1, W, 163], direction [b, 225, W] (the CNN's layout) -> logits [b]."""
        sound = self.spectral(spec).mean(dim=3).transpose(1, 2)  # [b, W, enc_channels]
        bearing = self.direction(direction.transpose(1, 2))  # [b, W, _DIR_UNITS]
        _, h_n = self.gru(torch.cat([sound, bearing], dim=2))  # h_n [directions, b, hidden]
        return self.head(torch.cat(list(h_n), dim=1)).squeeze(1)


class CrnnModel(CnnModel):
    """CnnModel with the CRNN network; saves its settings beside the weights."""

    def __init__(self, cfg: Config = CFG, settings: CrnnSettings = CrnnSettings()) -> None:
        self._settings = settings  # _make_net reads it inside super().__init__
        if cfg.cnn_motion:
            raise ValueError("CrnnModel does not take motion inputs: set cnn_motion=False")
        if cfg.use_noise_density:
            raise ValueError("CrnnModel does not take noise-density inputs: set "
                             "use_noise_density=False")
        super().__init__(cfg)

    @property
    def settings(self) -> dict:
        """The architecture settings, as meta.json stores them."""
        return self._settings.as_dict()

    def _make_net(self) -> nn.Module:
        return _CrnnNet(self._settings)

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self._net.state_dict(), path / _WEIGHTS_FILE)
        (path / _META_FILE).write_text(json.dumps({"model": "crnn", "settings": self.settings}))

    @classmethod
    def load(cls, path: Path) -> "CrnnModel":
        meta = json.loads((path / _META_FILE).read_text())
        model = cls(CFG, CrnnSettings(**meta["settings"]))
        state = torch.load(path / _WEIGHTS_FILE, map_location="cpu", weights_only=True)
        model._net.load_state_dict(state)
        return model
