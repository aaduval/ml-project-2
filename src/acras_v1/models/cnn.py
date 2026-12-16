"""Small two-branch CNN: a spectral image branch and a direction branch, joined by a small head."""

import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from acras_v1.background import DEG_PER_BIN, N_AZ, N_EL
from acras_v1.config import CFG, Config
from acras_v1.dataset import WindowArrays, WindowSet
from acras_v1.models.features import azimuth_peak, motion_channels

log = logging.getLogger(__name__)

_WEIGHTS_FILE = "weights.pt"
_META_FILE = "meta.json"
_DIR_CHANNELS = 32  # fixed architecture (brief), not a tunable
_HEAD_UNITS = 32
_N_MOTION = 3  # motion_channels per second
# Fixed divisor, keeps deg/s velocities near the counts' range. Saved _mo bundles depend on it:
# changing it changes their inputs (meta.json does not record it).
_MOTION_SCALE = 10.0
# Fixed factor on x.nd: a noise map's density sums to 1 over its N_AZ * N_EL cells, so a uniform
# map reads 1 (raw values, ~1e-4 to 1e-3, would vanish beside the counts). Saved _nd CNN bundles
# depend on it: changing it changes their inputs (meta.json does not record it).
_ND_SCALE = float(N_AZ * N_EL)


def device() -> torch.device:
    """CUDA if available, else Apple MPS, else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def rotate_azimuth(az: np.ndarray) -> np.ndarray:
    """az [n, W, 180] rolled per window (wrapping) so the window's first peak sits at bin 0.

    The first peak is `azimuth_peak` of the first second that has one (the circular mean of its
    tied maximum bins, rounded to the nearest bin), so tied counts cannot make the rotation
    depend on where north is; a window with no peak is left as it is. Spec 6.7: no absolute
    bearing reaches the model.
    """
    deg, peaked = azimuth_peak(az)
    first = peaked.argmax(axis=1)  # 0 for a window with no peak
    peak_deg = deg[np.arange(len(az)), first]
    peak = np.floor(peak_deg / DEG_PER_BIN + 0.5).astype(np.int64) % az.shape[2]
    peak = np.where(peaked.any(axis=1), peak, 0)
    bins = (np.arange(az.shape[2]) + peak[:, None]) % az.shape[2]
    return np.take_along_axis(az, bins[:, None, :], axis=2)


class _Net(nn.Module):
    def __init__(self, channels: tuple[int, ...], dir_in: int = N_AZ + N_EL) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        c_in = 1
        for c in channels:
            conv = nn.Conv2d(c_in, c, 3, padding=1)
            blocks += [conv, nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d(2)]
            c_in = c
        self.spectral = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.direction = nn.Sequential(
            nn.Conv1d(dir_in, _DIR_CHANNELS, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(channels[-1] + _DIR_CHANNELS, _HEAD_UNITS), nn.ReLU(),
            nn.Linear(_HEAD_UNITS, 1),
        )

    def forward(self, spec: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
        """spec [b, 1, W, 163], direction [b, 225 (+3 motion, +1 noise density), W] -> logits."""
        joined = torch.cat([self.spectral(spec), self.direction(direction)], dim=1)
        return self.head(joined).squeeze(1)


class CnnModel:
    """WindowModel on spec, bearing-free az and el (and x.nd under use_noise_density); early
    stopping on val AP."""

    def __init__(self, cfg: Config = CFG) -> None:
        self._cfg = cfg
        self._dev = device()
        torch.manual_seed(cfg.seed)
        self._net = self._make_net().to(self._dev)

    def _make_net(self) -> nn.Module:
        """The network, built right after the seed is set; subclasses swap in their own."""
        extra = (_N_MOTION if self._cfg.cnn_motion else 0) + int(self._cfg.use_noise_density)
        return _Net(self._cfg.cnn_channels, N_AZ + N_EL + extra)

    def _inputs(
        self, x: WindowArrays, idx: np.ndarray | slice
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One batch cast from float16: spec as a 1-channel image, az|el (then the motion
        channels under cnn_motion, then x.nd x _ND_SCALE under use_noise_density) as channels
        over time.

        Azimuth goes through `rotate_azimuth` here, so x keeps the raw arrays.
        """
        spec = torch.from_numpy(x.spec[idx].astype(np.float32)).unsqueeze(1)
        parts = [rotate_azimuth(x.az[idx]), x.el[idx]]
        if self._cfg.cnn_motion:  # from the raw az: velocities are rotation-invariant
            parts.append(motion_channels(x.az[idx], x.el[idx]) / _MOTION_SCALE)
        if self._cfg.use_noise_density:
            parts.append(x.nd[idx][..., None] * _ND_SCALE)
        az_el = np.concatenate(parts, axis=2).astype(np.float32)
        direction = torch.from_numpy(az_el).transpose(1, 2)
        return spec.to(self._dev), direction.to(self._dev)

    def fit(self, train: WindowSet, val: WindowSet) -> None:
        n_pos = int(train.y.sum())
        n_neg = len(train.y) - n_pos
        if n_pos == 0 or n_neg == 0:
            raise ValueError(f"CNN training needs both classes; got {n_pos} PROP, {n_neg} other")
        cfg = self._cfg
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / n_pos, device=self._dev))
        opt = torch.optim.Adam(self._net.parameters(), lr=cfg.cnn_lr)
        shuffle = torch.Generator().manual_seed(cfg.seed)
        y = torch.from_numpy(train.y.astype(np.float32))
        best_ap, best_state, stale = -np.inf, None, 0
        for epoch in range(cfg.cnn_max_epochs):
            self._net.train()
            order = torch.randperm(len(y), generator=shuffle).numpy()
            for lo in range(0, len(order), cfg.cnn_batch):
                idx = order[lo : lo + cfg.cnn_batch]
                opt.zero_grad()
                loss = loss_fn(self._net(*self._inputs(train.x, idx)), y[idx].to(self._dev))
                loss.backward()
                opt.step()
            ap = average_precision_score(val.y, self.predict_proba(val.x))
            log.info("cnn epoch %d: val AP %.4f", epoch + 1, ap)
            if ap > best_ap:
                best_ap, stale = ap, 0
                best_state = {k: v.detach().clone() for k, v in self._net.state_dict().items()}
            else:
                stale += 1
                if stale >= cfg.cnn_patience:
                    break
        if best_state is None:
            raise ValueError(
                f"CNN fit kept no epoch: none of cnn_max_epochs={cfg.cnn_max_epochs} gave a "
                "finite validation AP"
            )
        self._net.load_state_dict(best_state)
        log.info("cnn: kept the epoch with val AP %.4f (%d train windows)", best_ap, len(y))

    @torch.no_grad()
    def predict_proba(self, x: WindowArrays) -> np.ndarray:
        if len(x) == 0:
            return np.zeros(0, dtype=np.float32)  # torch.cat refuses an empty list
        self._net.eval()
        step = self._cfg.cnn_batch
        batches = (slice(lo, lo + step) for lo in range(0, len(x), step))
        logits = [self._net(*self._inputs(x, b)) for b in batches]
        return torch.sigmoid(torch.cat(logits)).cpu().numpy()

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self._net.state_dict(), path / _WEIGHTS_FILE)
        (path / _META_FILE).write_text(
            json.dumps(
                {
                    "model": "cnn",
                    "cnn_channels": list(self._cfg.cnn_channels),
                    "cnn_motion": self._cfg.cnn_motion,
                    "use_noise_density": self._cfg.use_noise_density,
                }
            )
        )

    @classmethod
    def load(cls, path: Path) -> "CnnModel":
        meta = json.loads((path / _META_FILE).read_text())
        cfg = replace(
            CFG, cnn_channels=tuple(meta["cnn_channels"]), cnn_motion=meta.get("cnn_motion", False),
            use_noise_density=meta.get("use_noise_density", False),
        )
        model = cls(cfg)
        state = torch.load(path / _WEIGHTS_FILE, map_location="cpu", weights_only=True)
        model._net.load_state_dict(state)
        return model
