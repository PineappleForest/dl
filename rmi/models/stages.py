"""One network stage: input projection -> sequence core -> output projection.

Two cores are available and are otherwise built the same way, so that a Transformer stage and an
LSTM stage differ only in the sequence model:

* ``lstm``         Linear -> ReLU -> (bi)LSTM -> Linear. This is the layout of TransPose's ``RNN``
                   module (same attribute names, so the parameter count is identical).
* ``transformer``  Linear -> sinusoidal positions -> pre-norm Transformer encoder -> Linear.

The Transformer core has two switches for the ablations (rmi/ablations.py); their defaults are the
design that is compared with the LSTMs:

* ``positions``    'random' (sinusoidal frame positions that start at a random place during
                   training), 'fixed' (they always start at frame 0) or 'none' (no positions)
* ``past``, ``future``   how many frames back / ahead a frame may attend to in every layer;
                   -1 = no limit. past=0, future=0: its own frame only; future=0: the past only.

All tensors are batch-first: (batch, frames, features).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_table(max_len, dim):
    position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    table = torch.zeros(max_len, dim)
    table[:, 0::2] = torch.sin(position * div)
    table[:, 1::2] = torch.cos(position * div)
    return table


def transformer_stage_params(n_in, n_out, width, layers, ff):
    """Parameter count of a Transformer SeqStage (checked against the real module in build_spec)."""
    per_layer = 4 * width * width + 9 * width + ff * (2 * width + 1)
    return (n_in * width + width) + layers * per_layer + 2 * width + (width * n_out + n_out)


def solve_ff(n_in, n_out, width, layers, target):
    """Feed-forward width that brings a Transformer stage closest to ``target`` parameters."""
    base = transformer_stage_params(n_in, n_out, width, layers, 0)
    ff = int(round((target - base) / float(layers * (2 * width + 1))))
    return max(8, ff)


class SeqStage(nn.Module):
    def __init__(self, n_in, n_out, core='lstm', width=256, layers=2, bidirectional=True, heads=4, ff=1024,
                 dropout=0.1, input_dropout=0.2, window=200, max_len=4096, positions='random', past=-1, future=-1):
        super().__init__()
        self.n_in, self.n_out, self.core = int(n_in), int(n_out), core
        self.window = int(window)
        self.positions, self.past, self.future = str(positions), int(past), int(future)
        if self.positions not in ('random', 'fixed', 'none'):
            raise ValueError('positions must be "random", "fixed" or "none"')
        if self.past < -1 or self.future < -1:
            raise ValueError('past and future must be -1 (no limit) or a number of frames')
        self.dropout = nn.Dropout(input_dropout)
        if core == 'lstm':
            self.linear1 = nn.Linear(n_in, width)
            self.rnn = nn.LSTM(width, width, layers, bidirectional=bidirectional, batch_first=True)
            self.linear2 = nn.Linear(width * (2 if bidirectional else 1), n_out)
        elif core == 'transformer':
            if width % 2 or width % heads:
                raise ValueError('Transformer width must be even and divisible by the number of heads')
            if self.window > max_len:
                raise ValueError('window is longer than the positional table')
            self.linear1 = nn.Linear(n_in, width)
            layer = nn.TransformerEncoderLayer(width, heads, ff, dropout, activation='gelu',
                                               batch_first=True, norm_first=True)
            try:
                self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(width),
                                                     enable_nested_tensor=False)
            except TypeError:      # older PyTorch without the enable_nested_tensor argument
                self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(width))
            self.linear2 = nn.Linear(width, n_out)
            self.register_buffer('pe', sinusoidal_table(max_len, width), persistent=False)
        else:
            raise ValueError('unknown core "%s"' % core)

    def forward(self, x, state=None):
        """x: (B, T, n_in). Returns (y: (B, T, n_out), recurrent state or None)."""
        if self.core == 'lstm':
            out, state = self.rnn(F.relu(self.linear1(self.dropout(x))), state)
            return self.linear2(out), state
        if x.shape[1] <= self.window:
            return self._encode(x), None
        return self._encode_long(x), None

    def span_mask(self, frames, device):
        """Attention mask (frames, frames) for ``past`` / ``future``: True where a frame (row) may not
        attend to another frame (column). None when there is no limit."""
        if self.past < 0 and self.future < 0:
            return None
        index = torch.arange(frames, device=device)
        ahead = index.unsqueeze(0) - index.unsqueeze(1)      # [row, column]: how far the column lies after the row
        blocked = torch.zeros(frames, frames, dtype=torch.bool, device=device)
        if self.future >= 0:
            blocked = blocked | (ahead > self.future)
        if self.past >= 0:
            blocked = blocked | (ahead < -self.past)
        return blocked                                       # the diagonal is never blocked

    def _encode(self, x):
        batch, frames, _ = x.shape
        hidden = self.linear1(self.dropout(x))
        if self.positions != 'none':
            if self.training and self.positions == 'random':
                # random absolute offset: the stage cannot rely on where a window starts, only on
                # relative timing, so short windows (online inference) behave like long ones
                offset = torch.randint(0, self.pe.shape[0] - frames + 1, (batch, 1), device=x.device)
            else:
                offset = torch.zeros(batch, 1, dtype=torch.long, device=x.device)
            position = offset + torch.arange(frames, device=x.device).unsqueeze(0)
            hidden = hidden + self.pe[position]
        return self.linear2(self.encoder(hidden, mask=self.span_mask(frames, x.device)))

    def _encode_long(self, x, chunk_batch=64):
        """Sequences longer than the context window: overlapping windows (50 % hop), keeping the
        central half of each window, plus the outer edge of the first and last window."""
        batch, frames, _ = x.shape
        window = self.window
        hop = max(1, window // 2)
        quarter = window // 4
        starts = list(range(0, frames - window + 1, hop))
        if starts[-1] != frames - window:
            starts.append(frames - window)
        out = x.new_zeros(batch, frames, self.n_out)
        for first in range(0, len(starts), chunk_batch):
            part = starts[first:first + chunk_batch]
            chunks = torch.stack([x[:, s:s + window] for s in part], dim=1).flatten(0, 1)
            y = self._encode(chunks).view(batch, len(part), window, self.n_out)
            for k, s in enumerate(part):
                index = first + k
                lo = 0 if index == 0 else quarter
                hi = window if index == len(starts) - 1 else window - quarter
                out[:, s + lo:s + hi] = y[:, k, lo:hi]
        return out
