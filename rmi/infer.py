"""Loading trained backbones and running them through TransPose's own inference code.
Shared by rmi.evaluate, rmi.evaluate_outage, rmi.ablations and rmi.visualize."""

import collections
import os

import torch

from . import layout, tp_bridge
from .models import CascadeBackbone, GRURepair, param_table
from .utils import atomic_torch_save, count_params, load_json, log, torch_load

OFFICIAL_LABEL = 'TransPose (official weights)'


def parse_named(items):
    """['name=path', ...] -> OrderedDict(name -> path)."""
    out = collections.OrderedDict()
    for item in items or []:
        name, sep, path = item.partition('=')
        if not sep or not name.strip() or not path.strip():
            raise SystemExit('expected NAME=PATH, got "%s"' % item)
        out[name.strip()] = path.strip()
    return out


def default_runs(cfg):
    """The run folders of the three backbones that exist in <WORK_DIR>/runs."""
    runs = collections.OrderedDict()
    for name in layout.BACKBONES:
        path = os.path.join(cfg.paths.runs_dir, name)
        if os.path.isfile(os.path.join(path, 'last.pt')) or os.path.isfile(os.path.join(path, 'best.pt')):
            runs[name] = path
    return runs


def find_test_sets(cfg):
    """Test sets written by rmi.preprocess: <WORK_DIR>/data/test/<name>/test.pt."""
    root = os.path.join(cfg.paths.data_dir, 'test')
    sets = collections.OrderedDict()
    if os.path.isdir(root):
        for name in sorted(os.listdir(root)):
            if os.path.isfile(os.path.join(root, name, 'test.pt')):
                sets[name] = os.path.join(root, name)
    return sets


def load_test_set(path, max_seqs=0, max_frames=0):
    """Reads a test.pt in the format of TransPose's evaluate.py: lists 'acc' [N, 6, 3],
    'ori' [N, 6, 3, 3], 'pose' [N, 24, 3] (axis-angle) and 'tran' [N, 3] with one entry per motion."""
    file = path if os.path.isfile(path) else os.path.join(path, 'test.pt')
    if not os.path.isfile(file):
        raise SystemExit('test set not found: %s' % file)
    data = torch_load(file)
    count = len(data['acc'])
    names_file = os.path.join(os.path.dirname(file), 'names.json')
    names = load_json(names_file) if os.path.isfile(names_file) else []
    if len(names) != count:
        names = ['motion %03d' % i for i in range(count)]
    chosen = list(range(count))
    if max_seqs and count > max_seqs:       # evenly spread over the set, not just its first motions
        chosen = sorted({int(round(i * (count - 1) / float(max(1, max_seqs - 1)))) for i in range(max_seqs)})
    seqs = []
    for i in chosen:
        end = max_frames if max_frames else None
        tran = data['tran'][i] if 'tran' in data and data['tran'][i] is not None else None
        seq = {'index': i, 'name': names[i],
               'acc': data['acc'][i][:end].float().contiguous(), 'ori': data['ori'][i][:end].float().contiguous(),
               'pose': data['pose'][i][:end].float().contiguous()}
        seq['tran'] = tran[:end].float().contiguous() if tran is not None else torch.zeros(seq['pose'].shape[0], 3)
        if seq['pose'].shape[0] >= 8:
            seqs.append(seq)
    return seqs


def checkpoint_file(path, checkpoint='best'):
    """The checkpoint file of a run folder: <checkpoint>.pt, or the other one of best / last when it
    is missing. None when the folder has neither."""
    for name in (checkpoint, 'last' if checkpoint == 'best' else 'best'):
        file = os.path.join(path, '%s.pt' % name)
        if os.path.isfile(file):
            return file
    return None


def load_model(tp, name, path, checkpoint, device):
    """Loads a trained backbone and returns a dict with ``net``: an object with TransPose's
    ``forward_offline`` / ``forward_online`` / ``reset`` (the repository's network class itself for
    the TransPose backbone, the repository's network class wrapped around ours otherwise)."""
    if os.path.isfile(path):                # a plain weight file: TransPose's released weights
        net = tp_bridge.build_transpose_net(tp, weights_file=path).to(device)
        net.eval()
        return {'name': name, 'kind': 'official', 'label': OFFICIAL_LABEL if name == 'official' else name,
                'net': net, 'params': param_table(net), 'source': path, 'config': None, 'epoch': None,
                'trained_epochs': None, 'best': None, 'spec': None}
    used = checkpoint
    file = os.path.join(path, '%s.pt' % used)
    if not os.path.isfile(file):
        used = 'last' if checkpoint == 'best' else 'best'
        file = os.path.join(path, '%s.pt' % used)
        if not os.path.isfile(file):
            raise SystemExit('no checkpoint in %s - train this backbone first' % path)
        log('WARNING: %s has no %s.pt, using %s.pt' % (path, checkpoint, used))
    ckpt = torch_load(file)
    kind = ckpt['backbone']
    if kind == 'transpose':
        weights = os.path.join(path, 'transpose_weights_%s.pt' % used)
        if not os.path.isfile(weights):
            atomic_torch_save(ckpt['model'], weights)
        net = tp_bridge.build_transpose_net(tp, weights_file=weights).to(device)
        net.eval()
        params = param_table(net)
    else:
        model = CascadeBackbone(ckpt['spec'])
        model.load_state_dict(ckpt['model'])
        model.to(device).eval()
        net = tp_bridge.wrap_for_repo(tp, model)
        params = param_table(model)
    label = layout.BACKBONE_LABELS[kind] if name == kind else name
    return {'name': name, 'kind': kind, 'label': label, 'net': net, 'params': params, 'source': file,
            'config': ckpt.get('config'), 'epoch': ckpt.get('epoch'), 'trained_epochs': len(ckpt.get('history', [])),
            'best': ckpt.get('best'), 'spec': ckpt.get('spec')}


def load_gru(path, checkpoint, device):
    """Loads the trained GRU repair. ``path`` is its run folder (<WORK_DIR>/runs/gru) or one of its
    checkpoint files. Returns a dict with ``model`` (a GRURepair in eval mode on ``device``)."""
    file = path
    if not os.path.isfile(file):
        used = checkpoint
        file = os.path.join(path, '%s.pt' % used)
        if not os.path.isfile(file):
            used = 'last' if checkpoint == 'best' else 'best'
            file = os.path.join(path, '%s.pt' % used)
            if not os.path.isfile(file):
                raise SystemExit('no GRU checkpoint in %s - run runpod/03_train_gru.sh first' % path)
            log('WARNING: %s has no %s.pt, using %s.pt' % (path, checkpoint, used))
    ckpt = torch_load(file)
    model = GRURepair(**ckpt['spec'])
    model.load_state_dict(ckpt['model'])
    model.to(device).eval()
    return {'model': model, 'source': file, 'epoch': ckpt.get('epoch'), 'parameters': count_params(model),
            'config': ckpt.get('config')}


@torch.no_grad()
def predict(net, x, mode='offline', num_future_frame=5):
    """x: normalised IMU input [N, 72] on the model's device. Returns pose [N, 24, 3, 3] (local
    rotation matrices) and root translation [N, 3] on the CPU. Same calls as TransPose's evaluate.py."""
    if mode == 'offline':
        return net.forward_offline(x)
    if mode != 'online':
        raise ValueError('mode must be "offline" or "online"')
    net.reset()
    results = [net.forward_online(frame) for frame in torch.cat((x, x[-1].repeat(num_future_frame, 1)))]
    pose, tran = [torch.stack(part)[num_future_frame:] for part in zip(*results)]
    return pose, tran
