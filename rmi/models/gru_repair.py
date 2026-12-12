"""GRU sensor repair: reconstructs the readings of an IMU that stopped reporting.

Input per frame: the 72 TransPose input features with the silent sensor causally filled (last
reported reading held), a 6-value mask (1 = sensor reported) and the 6-value gap age (frames since
each sensor last reported). The GRU is causal (unidirectional) and predicts a correction to the
causal fill: acceleration as an additive offset, orientation as an offset in 6D rotation space that
is mapped back to a valid rotation matrix. Valid readings are passed through unchanged, so the GRU
fills only the missing ones. With its zero-initialised output layer the model starts exactly at
the causal-fill baseline.
"""

import torch
import torch.nn as nn

from .. import layout
from ..rotation import matrix_to_r6d, r6d_to_matrix


class GRURepair(nn.Module):
    def __init__(self, hidden=128, layers=2, age_scale=30.0):
        super().__init__()
        self.hidden, self.layers, self.age_scale = int(hidden), int(layers), float(age_scale)
        self.gru = nn.GRU(layout.N_IMU + 2 * layout.N_SENSORS, self.hidden, self.layers, batch_first=True)
        self.head = nn.Linear(self.hidden, 18 + 36)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer('sensor_of_feature', torch.tensor(layout.SENSOR_OF_FEATURE), persistent=False)

    def forward(self, filled, valid, age, state=None):
        """filled: (B, T, 72) causally filled input; valid: (B, T, 6); age: (B, T, 6) in frames.
        Returns (repaired (B, T, 72), GRU state)."""
        batch, frames, _ = filled.shape
        age = (age / self.age_scale).clamp(max=4.0)
        hidden, state = self.gru(torch.cat((filled, valid, age), dim=-1), state)
        delta = self.head(hidden)
        acc = filled[..., :18] + delta[..., :18]
        held = filled[..., 18:].reshape(batch, frames, 6, 3, 3)
        rot = r6d_to_matrix(matrix_to_r6d(held) + delta[..., 18:].reshape(batch, frames, 6, 6))
        predicted = torch.cat((acc, rot.reshape(batch, frames, 54)), dim=-1)
        keep = valid[..., self.sensor_of_feature]
        return keep * filled + (1.0 - keep) * predicted, state

    def spec(self):
        return {'hidden': self.hidden, 'layers': self.layers, 'age_scale': self.age_scale}
