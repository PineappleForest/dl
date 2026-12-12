"""The interface to the cloned TransPose repository (https://github.com/Xinyu-Yi/TransPose).

This is the only module that imports the repository. Nothing from it is copied into this project:
runpod/00_setup.sh clones it on the RunPod machine and the code below imports it from there
(``articulate`` body model + evaluators, ``net.TransPoseNet``, ``utils.normalize_and_concat``,
``evaluate.PoseEvaluator``).

The repository ships no training code and its network constructor always loads pretrained weights,
so two small adapters are needed:

* ``build_transpose_net(tp)`` builds ``TransPoseNet`` with random weights for training.
* ``wrap_for_repo(tp, model)`` puts another backbone behind ``TransPoseNet.forward`` so that the
  repository's own ``forward_offline`` / ``forward_online`` turn its outputs into poses and
  translations. All three backbones therefore share TransPose's post-processing and evaluation.
"""

import contextlib
import importlib
import os
import subprocess
import sys
import types

import torch

from . import layout
from .compat import apply_compat_shims
from .models.backbone import STAGES, cascade

_TP = None
_REPO_MODULES = ('articulate', 'config', 'utils', 'net', 'evaluate')


def load(transpose_dir, smpl_file):
    """Import the repository and point its config at our SMPL file. Returns a namespace with the
    imported modules (art, config, utils, net, evaluate)."""
    global _TP
    transpose_dir = os.path.abspath(transpose_dir)
    smpl_file = os.path.abspath(smpl_file)
    if _TP is not None:
        if _TP.dir != transpose_dir:
            raise RuntimeError('TransPose was already imported from %s' % _TP.dir)
        _TP.config.paths.smpl_file = smpl_file
        _TP.smpl_file = smpl_file
        return _TP

    if not os.path.isfile(os.path.join(transpose_dir, 'net.py')):
        raise FileNotFoundError('TransPose repository not found at %s. Run "bash runpod/00_setup.sh" '
                                '(it clones the repository) or set TRANSPOSE_DIR.' % transpose_dir)
    if not os.path.isfile(smpl_file):
        raise FileNotFoundError('SMPL model not found: %s' % smpl_file)
    for name in _REPO_MODULES:
        if name in sys.modules:
            raise RuntimeError('a module called "%s" is already imported (%s); it would hide TransPose\'s module '
                               'of the same name' % (name, getattr(sys.modules[name], '__file__', '?')))
    if transpose_dir not in sys.path:
        sys.path.insert(0, transpose_dir)
    apply_compat_shims()

    modules = {}
    for name in _REPO_MODULES:
        module = importlib.import_module(name)
        origin = os.path.abspath(getattr(module, '__file__', '') or '')
        if not origin.startswith(transpose_dir):
            raise RuntimeError('"import %s" picked up %s instead of the TransPose repository' % (name, origin))
        modules[name] = module
        if name == 'config':
            module.paths.smpl_file = smpl_file      # before net / evaluate build a body model

    config = modules['config']
    tp = types.SimpleNamespace(dir=transpose_dir, smpl_file=smpl_file, art=modules['articulate'], config=config,
                               utils=modules['utils'], net=modules['net'], evaluate=modules['evaluate'],
                               acc_scale=config.acc_scale, vel_scale=config.vel_scale)
    _check_constants(tp)
    _TP = tp
    return tp


def load_from_cfg(cfg):
    """Same as load(), creating the chumpy-free SMPL file first if it does not exist yet."""
    from . import smpl_tools
    clean = cfg.paths.clean_smpl
    if not os.path.isfile(clean):
        how = smpl_tools.make_clean(cfg.paths.smpl_file, clean)
        print('SMPL model converted (%s) -> %s' % (how, clean), flush=True)
    return load(cfg.paths.transpose_dir, clean)


def _check_constants(tp):
    js = tp.config.joint_set
    problems = []
    if list(js.leaf) != layout.LEAF_JOINTS:
        problems.append('joint_set.leaf')
    if list(js.reduced) != layout.REDUCED_JOINTS:
        problems.append('joint_set.reduced')
    if list(js.ignored) != layout.IGNORED_JOINTS:
        problems.append('joint_set.ignored')
    if tp.acc_scale != layout.ACC_SCALE:
        problems.append('acc_scale')
    if tp.vel_scale != layout.VEL_SCALE:
        problems.append('vel_scale')
    if problems:
        raise RuntimeError('the cloned TransPose repository differs from the version this project was written '
                           'for (%s in config.py); update rmi/layout.py accordingly' % ', '.join(problems))


def body_model(tp, device=None):
    """TransPose's SMPL body model (articulate.ParametricModel)."""
    device = torch.device('cpu') if device is None else device
    return tp.art.ParametricModel(tp.smpl_file, device=device)


@contextlib.contextmanager
def _skip_weight_loading(tp):
    """TransPoseNet.__init__ ends with ``self.load_state_dict(torch.load(paths.weights_file))``.
    For training from scratch both calls are switched off while the network is constructed."""
    cls = tp.net.TransPoseNet
    had_own = 'load_state_dict' in cls.__dict__
    original = cls.__dict__.get('load_state_dict')
    real_load = torch.load
    cls.load_state_dict = lambda self, *args, **kwargs: None
    torch.load = lambda *args, **kwargs: {}
    try:
        yield
    finally:
        torch.load = real_load
        if had_own:
            cls.load_state_dict = original
        else:
            del cls.load_state_dict


def build_transpose_net(tp, weights_file=None, **kwargs):
    """The repository's TransPoseNet: randomly initialised (weights_file=None, for training) or with
    the given weight file loaded by the repository's own constructor."""
    if weights_file is None:
        with _skip_weight_loading(tp):
            return tp.net.TransPoseNet(**kwargs)
    tp.config.paths.weights_file = os.path.abspath(str(weights_file))
    return tp.net.TransPoseNet(**kwargs)


def wrap_for_repo(tp, model, **kwargs):
    """A TransPoseNet whose five sub-networks are replaced by ``model`` (a CascadeBackbone).

    ``forward_offline`` and ``forward_online`` are TransPose's unmodified methods; they call
    ``self.forward``, which is redirected to the given backbone.
    """
    shell = build_transpose_net(tp, **kwargs)
    for name in STAGES:
        delattr(shell, name)

    def forward(imu, rnn_state=None):
        out = cascade(model, imu.unsqueeze(0), rnn_state)
        return tuple(o.squeeze(0) for o in out[:5]) + (out[5],)

    shell.forward = forward
    shell.eval()
    return shell


def repo_commit(tp):
    try:
        out = subprocess.run(['git', '-C', tp.dir, 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or 'unknown'
    except Exception:
        return 'unknown'
