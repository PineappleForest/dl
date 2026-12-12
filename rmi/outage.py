"""Simulated sensor outages and the causal-fill baseline.

Scenario of the project: one forearm or shank IMU stops sending data for 100-500 ms (6-30 frames
at 60 fps) while pelvis and head keep reporting. Outages are applied to the 72 TransPose input
features; a silent sensor loses its 3 acceleration and 9 orientation values.
"""

import torch
import torch.nn.functional as F

from . import layout


def sample_valid_mask(batch, frames, generator, gap_min=6, gap_max=30, n_gaps=3, sensors=(0, 1, 2, 3)):
    """Random outages. Returns ``valid`` (batch, frames, 6), 1 = the sensor reported, on the CPU.

    The window is cut into ``n_gaps`` equal segments with one outage each, so outages never overlap
    in time (one sensor is silent at a time) and every outage is preceded by a reported frame.
    """
    n_gaps = max(1, min(int(n_gaps), frames // (gap_min + 2)))
    segment = frames // n_gaps
    lengths = torch.randint(gap_min, gap_max + 1, (batch, n_gaps), generator=generator)
    lengths = lengths.clamp(max=segment - 1)
    room = (segment - lengths).float()                       # possible start offsets inside the segment
    offsets = (torch.rand(batch, n_gaps, generator=generator) * room).floor().long()
    starts = torch.arange(n_gaps).unsqueeze(0) * segment + 1 + offsets
    choices = torch.tensor(list(sensors), dtype=torch.long)
    which = choices[torch.randint(0, len(choices), (batch, n_gaps), generator=generator)]

    t = torch.arange(frames).view(1, 1, frames)
    in_gap = (t >= starts.unsqueeze(-1)) & (t < (starts + lengths).unsqueeze(-1))       # (B, K, T)
    onehot = F.one_hot(which, layout.N_SENSORS).bool()                                 # (B, K, 6)
    missing = (in_gap.unsqueeze(-1) & onehot.unsqueeze(2)).any(dim=1)                   # (B, T, 6)
    return (~missing).float()


def causal_fill(x, valid):
    """Hold the last reported reading of every silent sensor.

    x: (B, T, 72) true features, valid: (B, T, 6). Returns the filled features and the gap age
    (B, T, 6): number of frames since the sensor last reported (0 while it reports). A sensor that
    has not reported yet in the window gets zeros and an age of T.
    """
    batch, frames, _ = x.shape
    device = x.device
    steps = torch.arange(frames, device=device).view(1, frames, 1).expand(batch, frames, layout.N_SENSORS)
    reported = torch.where(valid > 0.5, steps, torch.full_like(steps, -1))
    last = torch.cummax(reported, dim=1).values                                        # (B, T, 6)
    never = last < 0
    age = (steps - last.clamp(min=0)).float()
    age = torch.where(never, torch.full_like(age, float(frames)), age)
    sensor_of_feature = torch.tensor(layout.SENSOR_OF_FEATURE, device=device)
    index = last.clamp(min=0)[:, :, sensor_of_feature]                                  # (B, T, 72)
    filled = torch.gather(x, 1, index)
    filled = torch.where(never[:, :, sensor_of_feature], torch.zeros_like(filled), filled)
    return filled, age


def reading_errors(pred, target):
    """Per sensor reading errors between two feature tensors (B, T, 72).

    Returns (acceleration error in m/s^2, orientation error in degrees), both (B, T, 6). The
    acceleration features are scaled by 1 / ACC_SCALE, which is undone here.
    """
    from .rotation import rotation_angle
    batch, frames, _ = pred.shape
    acc = (pred[..., :18] - target[..., :18]).reshape(batch, frames, 6, 3).norm(dim=-1) * layout.ACC_SCALE
    rot_p = pred[..., 18:].reshape(batch, frames, 6, 3, 3)
    rot_t = target[..., 18:].reshape(batch, frames, 6, 3, 3)
    ori = torch.rad2deg(rotation_angle(rot_p, rot_t))
    return acc, ori
