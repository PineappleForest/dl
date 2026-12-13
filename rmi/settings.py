"""Shared settings.

One JSON file (configs/default.json) is read by every script, so the three backbones are trained
with exactly the same data, schedule and optimisation settings. Paths come from environment
variables (see runpod/env.sh) and can be overridden on the command line.
"""

import dataclasses
import json
import os
from dataclasses import dataclass, field
from typing import List

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _env(name, default):
    value = os.environ.get(name, '')
    return value if value else default


def _workspace():
    return _env('WORKSPACE', '/workspace')


@dataclass
class Paths:
    # raw AMASS (SMPL+H) folder, e.g. <amass_dir>/TotalCapture/s1/acting1_poses.npz
    amass_dir: str = field(default_factory=lambda: _env('AMASS_DIR', os.path.join(_workspace(), 'AMASS')))
    # official SMPL model ("SMPL for Python" v1.0.0, male, 10 shape PCs)
    smpl_file: str = field(default_factory=lambda: _env(
        'SMPL_FILE', os.path.join(_workspace(), 'smpl', 'basicmodel_m_lbs_10_207_0_v1.0.0.pkl')))
    # where runpod/00_setup.sh clones https://github.com/Xinyu-Yi/TransPose
    transpose_dir: str = field(default_factory=lambda: _env('TRANSPOSE_DIR', os.path.join(_workspace(), 'TransPose')))
    # everything this project writes (processed data, checkpoints, results, videos)
    work_dir: str = field(default_factory=lambda: _env('WORK_DIR', os.path.join(_workspace(), 'rmi_work')))

    @property
    def data_dir(self):
        return os.path.join(self.work_dir, 'data')

    @property
    def runs_dir(self):
        return os.path.join(self.work_dir, 'runs')

    @property
    def eval_dir(self):
        return os.path.join(self.work_dir, 'eval')

    @property
    def vis_dir(self):
        return os.path.join(self.work_dir, 'vis')

    @property
    def clean_smpl(self):
        """chumpy-free copy of the SMPL model, written once by rmi.smpl_tools."""
        return os.path.join(self.work_dir, 'models', 'SMPL_male_clean.pkl')


@dataclass
class DataCfg:
    fps: int = 60
    # AMASS subsets held out as the test set (matched against folder names, case-insensitive)
    test_datasets: List[str] = field(default_factory=lambda: ['TotalCapture'])
    # share of the remaining *subjects* held out for validation (split by subject, before windowing)
    val_percent: float = 5.0
    # only used when none of test_datasets exists on disk: share of subjects held out as test
    fallback_test_percent: float = 10.0
    # frame rates that are not a multiple of 60 fps: 'interp' (slerp / lerp to 60 fps) or 'skip'
    resample: str = 'interp'
    min_frames: int = 30
    smooth_n: int = 4                  # acceleration smoothing of TransPose's preprocess.py
    contact_threshold: float = 0.008   # foot displacement per frame (m) below which the foot is "in contact"
    limit_files: int = 0               # > 0: only use this many files per dataset (smoke tests)


@dataclass
class ModelCfg:
    # TransPose's LSTM widths for Pose-S1 / S2 / S3. The matched LSTM backbone uses them directly and
    # they define the per-stage parameter budget of the Transformer backbone.
    hidden: List[int] = field(default_factory=lambda: [256, 64, 128])
    lstm_layers: int = 2
    # Transformer stages (leaf joints, all joints, rotations)
    tf_width: List[int] = field(default_factory=lambda: [256, 64, 128])
    tf_layers: List[int] = field(default_factory=lambda: [4, 4, 4])
    tf_heads: List[int] = field(default_factory=lambda: [4, 4, 4])
    # feed-forward width per stage; 0 = solve it so the stage has the same parameter count as the LSTM stage
    tf_ff: List[int] = field(default_factory=lambda: [0, 0, 0])
    tf_dropout: float = 0.1
    # Switches for the ablations of the Transformer stages (rmi/ablations.py). These defaults are the
    # design that is compared with the LSTMs.
    tf_positions: str = 'random'       # frame positions: 'random' start in training | 'fixed' (from frame 0) | 'none'
    tf_past: int = -1                  # frames a frame may attend back to in every layer (-1 = no limit)
    tf_future: int = -1                # frames it may attend ahead to in every layer (-1 = no limit, 0 = past only)
    input_dropout: float = 0.2         # TransPose applies dropout 0.2 to every sub-network input
    # retained translation heads: Trans-B1 (contact, biLSTM) and Trans-B2 (velocity, uniLSTM)
    trans_hidden: List[int] = field(default_factory=lambda: [64, 256])


@dataclass
class TrainCfg:
    epochs: int = 100
    steps_per_epoch: int = 0           # 0 = one pass over the training frames per epoch
    batch_size: int = 256              # sequences per batch at seq_lens[0]; frames per batch stay constant
    # window lengths (frames). The first one is the main length and the Transformer's context size.
    # 26 = TransPose's online window (20 past + 5 future frames).
    seq_lens: List[int] = field(default_factory=lambda: [200, 100, 26])
    seq_len_probs: List[float] = field(default_factory=lambda: [0.7, 0.15, 0.15])
    lr: float = 1e-3
    min_lr: float = 1e-5
    warmup_frac: float = 0.03
    weight_decay: float = 0.0
    grad_clip: float = 1.0             # per sub-network gradient-norm clip
    joint_noise_std: float = 0.04      # Gaussian noise on ground-truth joint positions fed to S2 / S3
    stage_inputs: str = 'gt_noise'     # inputs of S2 / S3 during training: 'gt_noise' (TransPose paper) or 'predicted'
    trans_inputs: str = 'predicted'    # inputs of the translation heads: 'predicted' (proposal) or 'gt_noise'
    vel_windows: List[int] = field(default_factory=lambda: [1, 3, 9, 27])
    seed: int = 0
    data_device: str = 'auto'          # 'auto' | 'cuda' | 'cpu': where the training tensors live
    val_batch_size: int = 256
    log_every: int = 50


@dataclass
class GruCfg:
    hidden: int = 128
    layers: int = 2
    epochs: int = 30
    steps_per_epoch: int = 0
    batch_size: int = 256
    seq_len: int = 200
    lr: float = 1e-3
    min_lr: float = 1e-5
    warmup_frac: float = 0.03
    grad_clip: float = 1.0
    gap_min: int = 6                   # 100 ms at 60 fps
    gap_max: int = 30                  # 500 ms at 60 fps
    gaps_per_window: int = 3           # non-overlapping outages per training window (one sensor silent at a time)
    # sensors that may fail: 0/1 = left/right forearm, 2/3 = left/right shank. Head (4) and pelvis (5) always report.
    sensors: List[int] = field(default_factory=lambda: [0, 1, 2, 3])
    curriculum_frac: float = 0.5       # the longest allowed gap grows from gap_min to gap_max over this share of training
    acc_weight: float = 1.0
    ori_weight: float = 1.0
    seed: int = 0
    data_device: str = 'auto'
    log_every: int = 50


@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    gru: GruCfg = field(default_factory=GruCfg)

    def to_dict(self):
        return dataclasses.asdict(self)


def settings_changes(saved, current, sections=('model', 'train'), ignore=()):
    """Settings that differ between a saved settings dict (the ``config`` of a checkpoint) and another
    one: ['model.tf_layers: [4, 4, 4] -> [2, 2, 2]', ...]. A setting that the saved dict does not have
    yet, because it was added to the project later, counts with its default value."""
    defaults = Config().to_dict()
    lines = []
    for section in sections:
        old = dict(defaults.get(section, {}))
        old.update((saved or {}).get(section, {}))
        new = dict(defaults.get(section, {}))
        new.update((current or {}).get(section, {}))
        for key in sorted(set(old) | set(new)):
            if key not in ignore and old.get(key) != new.get(key):
                lines.append('%s.%s: %r -> %r' % (section, key, old.get(key), new.get(key)))
    return lines


def _update(obj, values, prefix=''):
    names = {f.name for f in dataclasses.fields(obj)}
    for key, value in values.items():
        if key.startswith('_'):          # "_comment" style keys are allowed in the JSON file
            continue
        if key not in names:
            raise KeyError('unknown setting "%s%s"' % (prefix, key))
        current = getattr(obj, key)
        if dataclasses.is_dataclass(current):
            _update(current, value, prefix + key + '.')
        else:
            setattr(obj, key, value)


def _override(cfg, item):
    key, sep, raw = item.partition('=')
    if not sep:
        raise ValueError('--set expects key=value, got "%s"' % item)
    try:
        value = json.loads(raw)
    except ValueError:
        value = raw
    obj = cfg
    parts = key.strip().split('.')
    for part in parts[:-1]:
        obj = getattr(obj, part)
    if not hasattr(obj, parts[-1]):
        raise KeyError('unknown setting "%s"' % key)
    setattr(obj, parts[-1], value)


def add_common_args(parser):
    parser.add_argument('--config', default=_env('CONFIG', os.path.join(PROJECT_DIR, 'configs', 'default.json')),
                        help='JSON settings file shared by all scripts')
    parser.add_argument('--set', dest='overrides', nargs='*', default=[], metavar='KEY=VALUE',
                        help='override single settings, e.g. --set train.epochs=50 train.lr=5e-4')
    parser.add_argument('--work-dir', default=None)
    parser.add_argument('--amass-dir', default=None)
    parser.add_argument('--smpl-file', default=None)
    parser.add_argument('--transpose-dir', default=None)
    return parser


def load_config(args=None):
    cfg = Config()
    if args is None:
        return cfg
    path = getattr(args, 'config', None)
    if path:
        if not os.path.isfile(path):
            raise FileNotFoundError('settings file not found: %s' % path)
        with open(path, 'r', encoding='utf-8') as f:
            _update(cfg, json.load(f))
    for name in ('work_dir', 'amass_dir', 'smpl_file', 'transpose_dir'):
        value = getattr(args, name, None)
        if value:
            setattr(cfg.paths, name, value)
    for item in getattr(args, 'overrides', None) or []:
        _override(cfg, item)
    return cfg
