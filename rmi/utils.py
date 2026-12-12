"""Small helpers used by every script."""

import collections
import json
import math
import os
import random
import time

import numpy as np
import torch


def log(*args):
    print(time.strftime('[%H:%M:%S]'), *args, flush=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name='auto'):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    return torch.device(name)


def torch_load(path, map_location='cpu'):
    """torch.load for our own files (dicts with lists / strings), on old and new PyTorch."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:       # PyTorch < 1.13 has no weights_only argument
        return torch.load(path, map_location=map_location)


def atomic_torch_save(obj, path):
    """Write to a temporary file first, so an interrupted pod never leaves a broken checkpoint."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def count_params(module):
    return sum(p.numel() for p in module.parameters())


def cpu_state_dict(module):
    return collections.OrderedDict((k, v.detach().cpu().clone()) for k, v in module.state_dict().items())


def fmt_time(seconds):
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return '%dh%02dm' % (h, m) if h else '%dm%02ds' % (m, s)


def lr_at(step, total_steps, base_lr, min_lr, warmup_steps):
    """Linear warm-up followed by a cosine decay to min_lr."""
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, progress)))


def choose_data_device(nbytes, device, wanted='auto'):
    """Keep the training tensors on the GPU when they comfortably fit, otherwise on the CPU."""
    if wanted in ('cpu', 'cuda'):
        return torch.device(wanted if (wanted == 'cpu' or torch.cuda.is_available()) else 'cpu')
    if device.type != 'cuda':
        return torch.device('cpu')
    try:
        free, _ = torch.cuda.mem_get_info()
    except Exception:
        return torch.device('cpu')
    return device if nbytes < 0.45 * free else torch.device('cpu')
