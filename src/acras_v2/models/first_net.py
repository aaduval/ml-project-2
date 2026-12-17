"""The CNN of the first approach (src/acras_v1/models/cnn.py), rebuilt to be trained on the new data with the new
procedure (crossed test, entry 26 of report/3_all_experiments.md). It answers one question: does the gain come from the
data or from the network?

Two branches. Spectral: 3 blocks [3×3 convolution, batch normalization, ReLU, 2×2 max pooling] with 16, 32 and 64
channels, then the mean over time and frequency. Direction: one convolution over time with the 225 angles as channels,
then the mean over time. Both meet in a dense layer of 32. 48,289 weights.

What follows the first approach: the architecture, the window of 20 s, the bands of 5 Hz up to 650 Hz with 40 bands of
1 Hz below 40 Hz, the azimuth turned in each window, the raw counts of the direction. What differs: the bands start at
40 Hz instead of 35, the background is the median of the past 10 minutes, the azimuth is turned around the main
direction of the window instead of its first peak, and the training (cnn.train_fold).
"""

from __future__ import annotations

from acras_v2.wide import CENTRE, STEP_DB

TOP_BAND = 122  # bands of 5 Hz from 40 Hz: up to 650 Hz
VLF_BINS_PER_HZ = 5


def make_first_net(channels: tuple[int, ...] = (16, 32, 64), direction: int = 32, hidden: int = 32):
    import torch
    from torch import nn

    from acras_v2.models.cnn import turned_azimuth

    class FirstNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            blocks, c_in = [], 1
            for c in channels:
                blocks += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d(2)]
                c_in = c
            self.spectral = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.direction = nn.Sequential(
                nn.Conv1d(225, direction, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten()
            )
            self.head = nn.Sequential(nn.Linear(c_in + direction, hidden), nn.ReLU(), nn.Linear(hidden, 1))

        def forward(self, x):
            vlf = x["vlf"].float()
            vlf = torch.where(vlf > 0, (vlf - CENTRE) * (STEP_DB / 10), 0.0)
            vlf = vlf.reshape(*vlf.shape[:2], -1, VLF_BINS_PER_HZ).mean(dim=3)  # 0.2 Hz -> 1 Hz
            spectrum = torch.cat([x["z"][:, :, :TOP_BAND], vlf], dim=2)
            angles = x["dir"].float()
            angles = torch.cat([turned_azimuth(angles[:, :, :180]), angles[:, :, 180:]], dim=2)
            parts = [self.spectral(spectrum[:, None]), self.direction(angles.transpose(1, 2))]
            return self.head(torch.cat(parts, dim=1)).squeeze(1)

    return FirstNet()
