"""The pose / translation pipeline shared by all three backbones.

Every backbone has the five sub-networks of TransPose, with the same names and interfaces:

    pose_s1   IMU (72)                     -> leaf joint positions (15)
    pose_s2   leaf joints (15) + IMU (72)  -> all joint positions (69)
    pose_s3   all joints (69) + IMU (72)   -> 6D rotations of 15 joints (90)
    tran_b1   leaf joints (15) + IMU (72)  -> foot-contact logits (2)
    tran_b2   all joints (69) + IMU (72)   -> root velocity (3)

* ``transpose``    the unmodified ``TransPoseNet`` class from the cloned repository
* ``lstm``         CascadeBackbone with LSTM pose stages of TransPose's sizes (matched reference)
* ``transformer``  CascadeBackbone with Transformer pose stages, each sized to the parameter count
                   of the LSTM stage it replaces

The translation heads (tran_b1 / tran_b2) are the retained TransPose LSTMs in all three.

``mix_backbone`` builds a CascadeBackbone from the stages of two trained runs (ablations).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import count_params
from .stages import SeqStage, solve_ff, transformer_stage_params

POSE_STAGES = ('pose_s1', 'pose_s2', 'pose_s3')
TRAN_STAGES = ('tran_b1', 'tran_b2')
STAGES = POSE_STAGES + TRAN_STAGES
STAGE_IO = {'pose_s1': (72, 15), 'pose_s2': (87, 69), 'pose_s3': (141, 90), 'tran_b1': (87, 2), 'tran_b2': (141, 3)}


def run_stage(module, x, state=None):
    """Batched forward (B, T, D) of one sub-network: a SeqStage, or TransPose's ``RNN`` module.

    TransPose's ``RNN.forward`` only accepts one unbatched sequence, so for that class the same
    layers are called here directly (dropout -> linear1 -> ReLU -> LSTM -> linear2).
    """
    if isinstance(module, SeqStage):
        return module(x, state)
    hidden = F.relu(module.linear1(module.dropout(x))).transpose(0, 1).contiguous()
    out, state = module.rnn(hidden, state)
    return module.linear2(out.transpose(0, 1)), state


def cascade(net, imu, rnn_state=None):
    """Inference pass on batched input (B, T, 72): every stage consumes the previous prediction.
    Mirrors ``TransPoseNet.forward`` and returns the same six values."""
    leaf, _ = run_stage(net.pose_s1, imu)
    full, _ = run_stage(net.pose_s2, torch.cat((leaf, imu), dim=-1))
    pose, _ = run_stage(net.pose_s3, torch.cat((full, imu), dim=-1))
    contact, _ = run_stage(net.tran_b1, torch.cat((leaf, imu), dim=-1))
    velocity, rnn_state = run_stage(net.tran_b2, torch.cat((full, imu), dim=-1), rnn_state)
    return leaf, full, pose, contact, velocity, rnn_state


def build_spec(core, model_cfg, window):
    """Keyword arguments of the five stages for the ``lstm`` or ``transformer`` backbone."""
    if core not in ('lstm', 'transformer'):
        raise ValueError('core must be "lstm" or "transformer"')
    m = model_cfg
    spec = {}
    for i, name in enumerate(POSE_STAGES):
        n_in, n_out = STAGE_IO[name]
        reference = dict(n_in=n_in, n_out=n_out, core='lstm', width=int(m.hidden[i]), layers=int(m.lstm_layers),
                         bidirectional=True, input_dropout=float(m.input_dropout))
        if core == 'lstm':
            spec[name] = reference
            continue
        width, layers = int(m.tf_width[i]), int(m.tf_layers[i])
        ff = int(m.tf_ff[i])
        if ff <= 0:
            target = count_params(SeqStage(**reference))
            ff = solve_ff(n_in, n_out, width, layers, target)
        spec[name] = dict(n_in=n_in, n_out=n_out, core='transformer', width=width, layers=layers,
                          heads=int(m.tf_heads[i]), ff=ff, dropout=float(m.tf_dropout),
                          input_dropout=float(m.input_dropout), window=int(window),
                          positions=str(m.tf_positions), past=int(m.tf_past), future=int(m.tf_future))
    for name, width, bidirectional in (('tran_b1', m.trans_hidden[0], True), ('tran_b2', m.trans_hidden[1], False)):
        n_in, n_out = STAGE_IO[name]
        spec[name] = dict(n_in=n_in, n_out=n_out, core='lstm', width=int(width), layers=int(m.lstm_layers),
                          bidirectional=bidirectional, input_dropout=float(m.input_dropout))
    return spec


class CascadeBackbone(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        for name in STAGES:
            setattr(self, name, SeqStage(**spec[name]))

    def forward(self, imu, rnn_state=None):
        return cascade(self, imu, rnn_state)


def mix_backbone(sources, pattern):
    """A CascadeBackbone whose pose stages come from different trained runs (the stage swap of
    rmi/ablations.py).

    sources: {letter: checkpoint dict of a run with 'spec' and 'model'}; pattern: one letter per pose
    stage, e.g. 'TLL' = Pose-S1 of run T, Pose-S2 and Pose-S3 of run L. The two translation heads
    come from the run that supplies Pose-S1. This is sound because every sub-network is trained on
    its own loss and the pose stages are fed ground-truth joints with noise (train.stage_inputs =
    gt_noise): no pose stage was fitted to the output of another one.
    """
    if len(pattern) != len(POSE_STAGES):
        raise ValueError('the pattern needs one letter per pose stage, got "%s"' % pattern)
    owner = dict(zip(POSE_STAGES, pattern))
    for name in TRAN_STAGES:
        owner[name] = pattern[0]
    spec, state = {}, {}
    for name in STAGES:
        source = sources[owner[name]]
        spec[name] = dict(source['spec'][name])
        for key, value in source['model'].items():
            if key.startswith(name + '.'):
                state[key] = value
    model = CascadeBackbone(spec)
    model.load_state_dict(state)
    return model


def param_table(net):
    """Parameter counts per sub-network, for the pose branch, the translation branch and in total."""
    table = {name: count_params(getattr(net, name)) for name in STAGES}
    table['pose'] = sum(table[name] for name in POSE_STAGES)
    table['translation'] = sum(table[name] for name in TRAN_STAGES)
    table['total'] = table['pose'] + table['translation']
    return table


def check_transformer_formula(spec):
    """True when the closed-form parameter count used by solve_ff matches the real modules."""
    ok = True
    for name in POSE_STAGES:
        s = spec[name]
        if s['core'] != 'transformer':
            continue
        expected = transformer_stage_params(s['n_in'], s['n_out'], s['width'], s['layers'], s['ff'])
        ok = ok and (expected == count_params(SeqStage(**s)))
    return ok
