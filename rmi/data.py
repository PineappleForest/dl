"""Loading of the processed AMASS shards and window sampling.

A shard (written by rmi.preprocess) holds all sequences of one AMASS subset for one split as a
single (frames, 236) feature matrix plus the sequence lengths. All shards of a split are packed
into one tensor; windows are gathered from it by index, on the GPU when the data fits there.
"""

import glob
import os

import torch

from . import layout
from .utils import load_json, torch_load


class ShardData:
    def __init__(self, data_dir, split, columns=None):
        self.split = split
        shard_dir = os.path.join(data_dir, 'shards')
        paths = sorted(glob.glob(os.path.join(shard_dir, '%s__*.pt' % split)))
        if not paths:
            raise FileNotFoundError('no "%s" shards in %s - run runpod/01_preprocess.sh first' % (split, shard_dir))
        cols = columns if columns is not None else slice(0, layout.FEAT_DIM)
        dim = len(range(*cols.indices(layout.FEAT_DIM)))

        index = {}
        index_file = os.path.join(shard_dir, 'index.json')
        if os.path.isfile(index_file):
            index = load_json(index_file)
        names = [os.path.basename(p) for p in paths]
        seq_len, self.names, self.datasets = [], [], []
        if all(n in index for n in names):
            # sizes are known: fill one preallocated tensor shard by shard (no 2x memory peak)
            total = sum(int(index[n]['frames']) for n in names)
            self.feat = torch.empty(total, dim)
            offset = 0
            for path in paths:
                shard = torch_load(path)
                part = shard['feat'][:, cols]
                if offset + part.shape[0] > total:
                    raise RuntimeError('shards/index.json is out of date - rerun preprocessing with --force')
                self.feat[offset:offset + part.shape[0]] = part
                offset += part.shape[0]
                seq_len.append(shard['seq_len'].long())
                self.names.extend(shard['seq_name'])
                self.datasets.extend([shard.get('dataset', '')] * len(shard['seq_name']))
                del shard, part
            if offset != total:
                raise RuntimeError('shards/index.json is out of date - rerun preprocessing with --force')
        else:
            parts = []
            for path in paths:
                shard = torch_load(path)
                parts.append(shard['feat'][:, cols].clone())
                seq_len.append(shard['seq_len'].long())
                self.names.extend(shard['seq_name'])
                self.datasets.extend([shard.get('dataset', '')] * len(shard['seq_name']))
                del shard
            self.feat = torch.cat(parts)
        self.seq_len = torch.cat(seq_len)
        self.seq_start = torch.cumsum(self.seq_len, dim=0) - self.seq_len
        self.num_frames = int(self.seq_len.sum())
        self._window_index = {}

    @property
    def nbytes(self):
        return self.feat.numel() * self.feat.element_size()

    def to(self, device):
        self.feat = self.feat.to(device)
        return self

    def _index(self, seq_len):
        if seq_len not in self._window_index:
            n_valid = (self.seq_len - seq_len + 1).clamp(min=0)
            self._window_index[seq_len] = (n_valid, torch.cumsum(n_valid, dim=0))
        return self._window_index[seq_len]

    def num_windows(self, seq_len):
        """Number of distinct window start positions for this length."""
        return int(self._index(seq_len)[1][-1])

    def windows(self, starts, seq_len):
        """starts: LongTensor (B,) of global frame indices -> (B, seq_len, D) on the data device."""
        device = self.feat.device
        idx = starts.to(device).unsqueeze(1) + torch.arange(seq_len, device=device).unsqueeze(0)
        return self.feat[idx]

    def sample(self, seq_len, batch_size, generator):
        """Uniformly random windows of ``seq_len`` frames that lie inside one sequence."""
        n_valid, cum = self._index(seq_len)
        total = int(cum[-1])
        if total == 0:
            raise RuntimeError('no sequence in the "%s" split has %d frames' % (self.split, seq_len))
        u = torch.randint(0, total, (batch_size,), generator=generator)
        seq = torch.searchsorted(cum, u, right=True)
        starts = self.seq_start[seq] + (u - (cum[seq] - n_valid[seq]))
        return self.windows(starts, seq_len)

    def eval_windows(self, seq_len, batch_size):
        """Deterministic, non-overlapping windows covering every sequence (remainders are dropped)."""
        starts = []
        for start, length in zip(self.seq_start.tolist(), self.seq_len.tolist()):
            starts.extend(range(start, start + length - seq_len + 1, seq_len))
        starts = torch.tensor(starts, dtype=torch.long)
        for i in range(0, len(starts), batch_size):
            yield self.windows(starts[i:i + batch_size], seq_len)


def has_split(data_dir, split):
    return bool(glob.glob(os.path.join(data_dir, 'shards', '%s__*.pt' % split)))
