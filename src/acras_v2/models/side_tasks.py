"""Four more things to learn at each second, from the distances of the aircraft (wide.py, "air"); not used in detection.

Why: the false alarms are mostly other aircraft, and an aircraft just outside the zone is don't-care for the main task.
Asked to say what is around and how close, the network has to tell these sounds apart. Both networks use them with the
setting `side`, the weight of these tasks next to the main one.
"""

from __future__ import annotations

from acras_v2.wide import AIR_STEP_M

N_SIDE = 4


def side_targets(air):
    """(B, seconds, 3) distances in steps of 50 m -> (B, seconds, 4): propeller within 10 km, jet and helicopter within
    5 km (0 or 1), closeness of the propeller (1 overhead, 0 from 10 km on)."""
    import torch

    km = air * AIR_STEP_M / 1000
    near = [(km[..., 0] < 10).float(), (km[..., 1] < 5).float(), (km[..., 2] < 5).float()]
    return torch.stack([*near, (1 - km[..., 0] / 10).clamp(min=0)], dim=-1)


def side_loss(out, target):
    """Mean loss of the four side tasks, for each second. out: (..., 4) log-odds, and the closeness."""
    import torch

    f = torch.nn.functional
    known = f.binary_cross_entropy_with_logits(out[..., :3], target[..., :3], reduction="none").sum(dim=-1)
    return (known + f.mse_loss(out[..., 3], target[..., 3], reduction="none")) / N_SIDE
