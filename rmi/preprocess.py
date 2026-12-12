"""AMASS (SMPL+H) -> synthetic IMU data at the six TransPose sensor positions.

    python -m rmi.preprocess            (runpod/01_preprocess.sh)

Follows TransPose's preprocess.py (process_amass): the hand joints are dropped, the AMASS frame is
rotated to the DIP frame, sensor orientations are the global rotations of six joints and sensor
accelerations are finite differences of six mesh vertices (smooth_n = 4). The body model, the
kinematics and the input normalisation are the repository's own code, imported from the clone.

What is different from the repository's script (all of it needed for training):
* motions are split by subject into train / validation, and the test datasets are held out
* every frame also gets the training targets of the five sub-networks
* frame rates that are not a multiple of 60 fps are resampled instead of dropped
* only the six sensor vertices are skinned (same numbers as the full mesh; checked at start)

Output in <WORK_DIR>/data:
    shards/<split>__<dataset>.pt   feature matrix (frames, 236) + sequence lengths, see rmi/layout.py
    shards/index.json              frames per shard
    test/<dataset>/test.pt         test sequences in the format of TransPose's evaluate.py
    summary.json                   what was processed and what was skipped
"""

import argparse
import collections
import dataclasses
import hashlib
import os
import re
import shutil
import time

import numpy as np
import torch

from . import layout, tp_bridge
from .rotation import (axis_angle_to_matrix, axis_angle_to_quaternion, matrix_to_axis_angle, matrix_to_r6d,
                       quaternion_to_matrix, slerp)
from .settings import add_common_args, load_config
from .utils import atomic_torch_save, fmt_time, get_device, load_json, log, save_json

AMASS_TO_DIP = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]     # "amass_rot" of TransPose's preprocess.py
CHUNK = 8192                                                          # frames per forward-kinematics call
SPLITS = ('train', 'val', 'test')
HOLDOUT = 'AMASS_holdout'
FOOT_JOINTS = [10, 11]


# ----------------------------------------------------------------------------------------------
# which files, which split
# ----------------------------------------------------------------------------------------------

def _key(text):
    return re.sub(r'[^a-z0-9]', '', text.lower())


def _hash01(text):
    return int(hashlib.md5(text.encode('utf-8')).hexdigest()[:8], 16) / 4294967296.0


def safe_name(text):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', text) or 'dataset'


def scan(amass_dir, test_names):
    """All .npz files below ``amass_dir``. The dataset is the folder two levels above a file
    (<dataset>/<subject>/<motion>.npz), unless one of the folders is a test dataset."""
    wanted = {_key(name): name for name in test_names}
    files = []
    for root, dirs, names in os.walk(amass_dir, followlinks=True):
        dirs.sort()
        for name in sorted(names):
            if not name.lower().endswith('.npz') or name.lower() == 'shape.npz':
                continue
            path = os.path.join(root, name)
            rel = os.path.relpath(path, amass_dir).replace(os.sep, '/')
            folders = rel.split('/')[:-1]
            test_name = next((wanted[_key(f)] for f in folders if _key(f) in wanted), None)
            if test_name is not None:
                group = test_name
            elif len(folders) >= 2:
                group = folders[-2]
            elif folders:
                group = folders[0]
            else:
                group = 'AMASS'
            subject = folders[-1] if folders else 'unknown'
            files.append({'path': path, 'rel': rel, 'group': group, 'subject': group + '/' + subject,
                          'split': 'test' if test_name is not None else 'train'})
    return files


def limit_per_group(files, limit):
    """At most ``limit`` files per dataset, taken in turn from its subjects (used by the smoke test)."""
    if limit <= 0:
        return files
    groups = collections.OrderedDict()
    for f in files:
        groups.setdefault(f['group'], collections.OrderedDict()).setdefault(f['subject'], []).append(f)
    kept = []
    for subjects in groups.values():
        queues = [list(v) for v in subjects.values()]
        taken = 0
        while taken < limit and any(queues):
            for queue in queues:
                if queue and taken < limit:
                    kept.append(queue.pop(0))
                    taken += 1
    return kept


def assign_splits(files, data_cfg):
    """Marks every file as train / val / test. Subjects are never shared between splits."""
    notes = []
    rest = [f for f in files if f['split'] == 'train']
    subjects = sorted({f['subject'] for f in rest})

    if not any(f['split'] == 'test' for f in files):
        share = data_cfg.fallback_test_percent / 100.0
        ranked = sorted(subjects, key=lambda s: _hash01('test:' + s))
        chosen = {s for s in ranked if _hash01('test:' + s) < share}
        if not chosen and share > 0 and len(ranked) >= 3:
            chosen = {ranked[0]}
        for f in rest:
            if f['subject'] in chosen:
                f['split'], f['group'] = 'test', HOLDOUT
        notes.append('WARNING: none of the test datasets %s was found below the AMASS folder. %d randomly chosen '
                     'subjects (%.0f %%) are held out as the test set "%s" instead.'
                     % (list(data_cfg.test_datasets), len(chosen), data_cfg.fallback_test_percent, HOLDOUT))
        rest = [f for f in rest if f['split'] == 'train']
        subjects = sorted({f['subject'] for f in rest})

    share = data_cfg.val_percent / 100.0
    if share > 0 and rest:
        ranked = sorted(subjects, key=lambda s: _hash01('val:' + s))
        chosen = {s for s in ranked if _hash01('val:' + s) < share}
        if not chosen and len(ranked) >= 2:
            chosen = {ranked[0]}
        if chosen and len(chosen) < len(ranked):
            for f in rest:
                if f['subject'] in chosen:
                    f['split'] = 'val'
        elif len(rest) >= 2:
            ordered = sorted(rest, key=lambda f: _hash01('valseq:' + f['rel']))
            for f in ordered[:max(1, int(round(share * len(ordered))))]:
                f['split'] = 'val'
            notes.append('WARNING: only one training subject - validation uses held-out motions of that subject.')
    return notes


def group_signature(members):
    text = '\n'.join(sorted('%s:%s' % (f['rel'], f['split']) for f in members))
    return hashlib.md5(text.encode('utf-8')).hexdigest()


# ----------------------------------------------------------------------------------------------
# one motion
# ----------------------------------------------------------------------------------------------

def resample(pose, tran, rate, target):
    """Slerp the joint rotations / lerp the translation from ``rate`` to ``target`` frames per second.
    pose: (N, 24, 3) axis-angle. Returns rotation matrices (M, 24, 3, 3) and the translation (M, 3)."""
    n_src = pose.shape[0]
    n_dst = int((n_src - 1) * target / rate + 1e-6) + 1
    position = torch.arange(n_dst, dtype=torch.float64) * (rate / target)        # in source frames
    lower = position.floor().long().clamp(max=n_src - 1)
    upper = (lower + 1).clamp(max=n_src - 1)
    weight = (position - lower.double()).float()
    quat = axis_angle_to_quaternion(pose)                                       # (N, 24, 4)
    rot = quaternion_to_matrix(slerp(quat[lower], quat[upper], weight.view(-1, 1, 1)))
    w = weight.view(-1, 1)
    return rot, tran[lower] * (1.0 - w) + tran[upper] * w


def load_motion(path, data_cfg):
    """Reads one AMASS file. Returns (local rotations (N, 24, 3, 3), translation (N, 3), shape (10,)) at
    the target frame rate, still in the AMASS frame - or a string saying why the file is skipped."""
    try:
        with np.load(path, allow_pickle=False) as data:
            keys = set(data.files)
            if 'poses' not in keys or 'trans' not in keys:
                return 'not a motion file'
            rate_key = 'mocap_framerate' if 'mocap_framerate' in keys else 'mocap_frame_rate'
            if rate_key not in keys:
                return 'no frame rate'
            rate = float(np.asarray(data[rate_key]).reshape(-1)[0])
            poses = np.asarray(data['poses'], dtype=np.float32)
            trans = np.asarray(data['trans'], dtype=np.float32)
            betas = np.asarray(data['betas'], dtype=np.float32).reshape(-1) if 'betas' in keys else np.zeros(0)
    except Exception as error:
        return 'unreadable (%s)' % type(error).__name__
    if poses.ndim != 2 or poses.shape[1] != 156:
        return 'not SMPL+H (pose size %s)' % (poses.shape[1] if poses.ndim == 2 else 'unknown')
    if trans.shape != (poses.shape[0], 3):
        return 'pose / translation length mismatch'
    if not (np.isfinite(poses).all() and np.isfinite(trans).all() and np.isfinite(betas).all()):
        return 'contains NaN'
    shape = np.zeros(10, np.float32)
    shape[:min(10, betas.size)] = betas[:10]

    pose = torch.from_numpy(np.ascontiguousarray(poses)).view(-1, 52, 3)
    pose = torch.cat((pose[:, :23], pose[:, 37:38]), dim=1)     # the 24 SMPL joints; joint 23 <- SMPL+H joint 37
    tran = torch.from_numpy(np.ascontiguousarray(trans))
    target = float(data_cfg.fps)
    ratio = rate / target
    step = int(round(ratio))
    if step >= 1 and abs(ratio - step) < 0.02:                  # 60, 120, 240 fps, ...: keep every step-th frame
        rot = axis_angle_to_matrix(pose[::step])
        tran = tran[::step]
    elif rate < target:
        return 'frame rate below %d fps' % data_cfg.fps
    elif data_cfg.resample == 'interp':
        rot, tran = resample(pose, tran, rate, target)
    else:
        return 'frame rate is not a multiple of %d fps' % data_cfg.fps
    if rot.shape[0] < data_cfg.min_frames:
        return 'shorter than %d frames' % data_cfg.min_frames
    return rot.contiguous(), tran.contiguous(), torch.from_numpy(shape)


def synth_acc(position, smooth_n=4, fps=60.0):
    """Accelerations from positions (N, K, 3) by finite differences: TransPose's preprocess._syn_acc."""
    acc = torch.zeros_like(position)
    n = position.shape[0]
    scale = fps * fps
    if n >= 3:
        acc[1:-1] = (position[:-2] + position[2:] - 2 * position[1:-1]) * scale
    if smooth_n // 2 != 0 and n > 2 * smooth_n:
        s = smooth_n
        acc[s:-s] = (position[:-2 * s] + position[2 * s:] - 2 * position[s:-s]) * scale / (s * s)
    return acc


class SensorVertices:
    """Positions of the six sensor vertices, by linear blend skinning of only those vertices.
    (TransPose skins the whole mesh and then picks them; the numbers are the same.)"""

    def __init__(self, body, device):
        self.body = body
        self.index = torch.tensor(layout.VI_MASK, device=device)
        self.weights = body._skinning_weights[self.index]                                  # (6, 24)

    def __call__(self, grot, joint, shape):
        rest_joint, rest_vertex = self.body.get_zero_pose_joint_and_vertex(shape)         # (1, 24, 3), (1, 6890, 3)
        offset = rest_vertex[0, self.index].unsqueeze(1) - rest_joint[0].unsqueeze(0)     # (6, 24, 3)
        moved = torch.einsum('nkab,ikb->nika', grot, offset) + joint.unsqueeze(1)         # (N, 6, 24, 3)
        return torch.einsum('ik,nika->nia', self.weights, moved)

    def check(self, rot, tran, shape):
        """Largest difference (m) to the vertices of the repository's full mesh."""
        n = min(8, rot.shape[0])
        grot, joint, vertex = self.body.forward_kinematics(rot[:n], shape, tran[:n], calc_mesh=True)
        return (vertex[:, self.index] - self(grot, joint[:, :24], shape)).abs().max().item()


def sequence_data(tp, body, sensors, rot, tran, shape, data_cfg, with_test_arrays=False):
    """Features of one motion.

    rot: (N, 24, 3, 3) local joint rotations, tran: (N, 3), shape: (10,), in the DIP frame, all on
    the compute device. Returns a dict with ``feat`` (N, 236) and - for test motions - the arrays
    of TransPose's test.pt (global accelerations, global orientations, axis-angle pose, translation).
    """
    grot, joint = [], []
    for start in range(0, rot.shape[0], CHUNK):
        g, j = body.forward_kinematics(rot[start:start + CHUNK], shape, tran[start:start + CHUNK], calc_mesh=False)
        grot.append(g)
        joint.append(j[:, :24])
    grot, joint = torch.cat(grot), torch.cat(joint)
    fps = float(data_cfg.fps)

    vacc = synth_acc(sensors(grot, joint, shape), int(data_cfg.smooth_n), fps)      # (N, 6, 3) global accelerations
    vrot = grot[:, layout.JI_MASK].contiguous()                                     # (N, 6, 3, 3) global orientations
    imu = tp.utils.normalize_and_concat(vacc, vrot)                                 # (N, 72) network input

    root = grot[:, 0]
    joint_rel = (joint[:, 1:] - joint[:, :1]).bmm(root)                             # R_root^T (p - p_root): (N, 23, 3)
    pose = matrix_to_r6d(root.transpose(1, 2).unsqueeze(1).matmul(grot[:, layout.REDUCED_JOINTS]))     # (N, 15, 6)
    foot = joint[:, FOOT_JOINTS]
    still = ((foot[1:] - foot[:-1]).norm(dim=-1) < data_cfg.contact_threshold).float()                # (N - 1, 2)
    contact = torch.cat((still[:1], still))
    step = (tran[1:] - tran[:-1]).unsqueeze(1).bmm(root[1:]).squeeze(1)             # root-frame displacement per frame
    velocity = torch.cat((step[:1], step)) * fps / layout.VEL_SCALE

    feat = torch.cat((imu, joint_rel.flatten(1), pose.flatten(1), contact, velocity), dim=1)
    if feat.shape[1] != layout.FEAT_DIM:
        raise RuntimeError('feature size %d, expected %d' % (feat.shape[1], layout.FEAT_DIM))
    out = {'feat': feat.float().cpu()}
    if with_test_arrays:
        out.update(acc=vacc.cpu(), ori=vrot.cpu(), pose=matrix_to_axis_angle(rot.double()).float().cpu(),
                   tran=tran.cpu())
    return out


def to_dip_frame(rot, tran, device):
    """Moves a motion to the compute device and rotates it from the AMASS frame to the DIP frame."""
    amass_to_dip = torch.tensor(AMASS_TO_DIP, device=device)
    rot, tran = rot.to(device), tran.to(device)
    rot[:, 0] = amass_to_dip.matmul(rot[:, 0])
    return rot, tran.matmul(amass_to_dip.t())


# ----------------------------------------------------------------------------------------------
# one dataset
# ----------------------------------------------------------------------------------------------

def process_group(tp, body, sensors, members, cfg, device, state):
    out = {split: {'feat': [], 'len': [], 'name': []} for split in SPLITS}
    test = {'acc': [], 'ori': [], 'pose': [], 'tran': [], 'name': []}
    skipped = collections.Counter()
    last_log = time.time()
    for k, f in enumerate(members):
        motion = load_motion(f['path'], cfg.data)
        if isinstance(motion, str):
            skipped[motion] += 1
            continue
        rot, tran = to_dip_frame(motion[0], motion[1], device)
        shape = motion[2].to(device)
        if not state['checked']:
            diff = sensors.check(rot, tran, shape)
            if diff > 1e-4:
                raise RuntimeError('the six sensor vertices differ from the full TransPose mesh by %.2e m' % diff)
            log('sensor vertices match the full mesh of the repository (max difference %.1e m)' % diff)
            state['checked'] = True
        is_test = f['split'] == 'test'
        data = sequence_data(tp, body, sensors, rot, tran, shape, cfg.data, with_test_arrays=is_test)
        if not torch.isfinite(data['feat']).all():
            skipped['non-finite result'] += 1
            continue
        part = out[f['split']]
        part['feat'].append(data['feat'])
        part['len'].append(data['feat'].shape[0])
        part['name'].append(f['rel'])
        if is_test:
            for key in ('acc', 'ori', 'pose', 'tran'):
                test[key].append(data[key])
            test['name'].append(f['rel'])
        if time.time() - last_log > 30:
            log('    %d / %d files' % (k + 1, len(members)))
            last_log = time.time()
    return out, test, skipped


def write_group(group, out, test, data_dir, index):
    """Writes the shards of one dataset. Returns per-split statistics."""
    safe = safe_name(group)
    info = {'frames': {}, 'sequences': {}, 'shards': []}
    for split in SPLITS:
        part = out[split]
        name = '%s__%s.pt' % (split, safe)
        path = os.path.join(data_dir, 'shards', name)
        if not part['feat']:
            if os.path.isfile(path):
                os.remove(path)
            index.pop(name, None)
            continue
        feat = torch.cat(part['feat'])
        atomic_torch_save({'feat': feat, 'seq_len': torch.tensor(part['len'], dtype=torch.long),
                           'seq_name': part['name'], 'dataset': group, 'split': split}, path)
        index[name] = {'frames': int(feat.shape[0]), 'sequences': len(part['len']), 'dataset': group, 'split': split}
        info['frames'][split] = int(feat.shape[0])
        info['sequences'][split] = len(part['len'])
        info['shards'].append(name)
    test_dir = os.path.join(data_dir, 'test', safe)
    if test['acc']:
        atomic_torch_save({'acc': test['acc'], 'ori': test['ori'], 'pose': test['pose'], 'tran': test['tran']},
                          os.path.join(test_dir, 'test.pt'))
        save_json(test['name'], os.path.join(test_dir, 'names.json'))
        info['test_dir'] = test_dir
    elif os.path.isdir(test_dir):
        shutil.rmtree(test_dir)
    return info


def is_done(record, signature, data_dir):
    if not record or not record.get('done') or record.get('signature') != signature:
        return False
    if any(not os.path.isfile(os.path.join(data_dir, 'shards', name)) for name in record.get('shards', [])):
        return False
    return not record.get('test_dir') or os.path.isfile(os.path.join(record['test_dir'], 'test.pt'))


def remove_group_files(record, data_dir, index):
    for name in record.get('shards', []):
        path = os.path.join(data_dir, 'shards', name)
        if os.path.isfile(path):
            os.remove(path)
        index.pop(name, None)
    if record.get('test_dir') and os.path.isdir(record['test_dir']):
        shutil.rmtree(record['test_dir'])


def totals(summary):
    out = {split: {'sequences': 0, 'frames': 0} for split in SPLITS}
    for record in summary['groups'].values():
        for split in SPLITS:
            out[split]['sequences'] += record.get('sequences', {}).get(split, 0)
            out[split]['frames'] += record.get('frames', {}).get(split, 0)
    return out


def main():
    parser = argparse.ArgumentParser(description='AMASS (SMPL+H) -> synthetic IMU training / test data.')
    add_common_args(parser)
    parser.add_argument('--force', action='store_true', help='delete the processed data and start again')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    cfg = load_config(args)
    device = get_device(args.device)
    data_dir = cfg.paths.data_dir
    amass_dir = os.path.abspath(cfg.paths.amass_dir)
    if not os.path.isdir(amass_dir):
        raise SystemExit('AMASS folder not found: %s (set AMASS_DIR in runpod/env.sh)' % amass_dir)
    if int(cfg.data.fps) != 60:
        raise SystemExit('TransPose works at 60 fps; data.fps must stay 60')

    settings = {'data': dataclasses.asdict(cfg.data), 'amass_dir': amass_dir}
    summary_file = os.path.join(data_dir, 'summary.json')
    index_file = os.path.join(data_dir, 'shards', 'index.json')
    if args.force:
        for folder in ('shards', 'test'):
            shutil.rmtree(os.path.join(data_dir, folder), ignore_errors=True)
        if os.path.isfile(summary_file):
            os.remove(summary_file)
    summary = {'settings': settings, 'groups': {}}
    if os.path.isfile(summary_file):
        old = load_json(summary_file)
        if old.get('settings') != settings:
            raise SystemExit('The processed data in %s was made with different data settings or another AMASS '
                             'folder. Run again with --force to rebuild it, or use another WORK_DIR.' % data_dir)
        summary['groups'] = old.get('groups', {})
    index = load_json(index_file) if os.path.isfile(index_file) else {}

    log('scanning %s' % amass_dir)
    files = limit_per_group(scan(amass_dir, cfg.data.test_datasets), int(cfg.data.limit_files))
    if not files:
        raise SystemExit('no .npz files below %s' % amass_dir)
    notes = assign_splits(files, cfg.data)
    for note in notes:
        log(note)
    groups = collections.OrderedDict()
    for f in files:
        groups.setdefault(f['group'], []).append(f)
    log('%d files in %d datasets: %s' % (len(files), len(groups), ', '.join(groups)))

    for group in [g for g in summary['groups'] if g not in groups]:        # datasets that are gone
        remove_group_files(summary['groups'].pop(group), data_dir, index)

    tp = tp_bridge.load_from_cfg(cfg)
    log('TransPose repository: %s (commit %s)' % (tp.dir, tp_bridge.repo_commit(tp)[:12]))
    body = tp_bridge.body_model(tp, device)
    sensors = SensorVertices(body, device)
    state = {'checked': False}
    start = time.time()
    with torch.no_grad():
        for number, (group, members) in enumerate(groups.items()):
            signature = group_signature(members)
            if is_done(summary['groups'].get(group), signature, data_dir):
                log('[%d/%d] %s: already processed' % (number + 1, len(groups), group))
                continue
            if group in summary['groups']:
                remove_group_files(summary['groups'].pop(group), data_dir, index)
            log('[%d/%d] %s: %d files' % (number + 1, len(groups), group, len(members)))
            out, test, skipped = process_group(tp, body, sensors, members, cfg, device, state)
            record = write_group(group, out, test, data_dir, index)
            record.update(done=True, signature=signature, files=len(members), skipped=dict(skipped))
            summary['groups'][group] = record
            save_json(index, index_file)
            save_json(summary, summary_file)
            used = sum(record['sequences'].values())
            log('    used %d motions (%s)%s' % (
                used, ', '.join('%s %.1f min' % (s, record['frames'][s] / 3600.0) for s in record['frames']) or 'none',
                ('; skipped: ' + ', '.join('%d %s' % (n, why) for why, n in skipped.items())) if skipped else ''))
            del out, test

    summary['notes'] = notes
    summary['totals'] = totals(summary)
    summary['repo_commit'] = tp_bridge.repo_commit(tp)
    save_json(index, index_file)
    save_json(summary, summary_file)

    log('done in %s' % fmt_time(time.time() - start))
    for split in SPLITS:
        t = summary['totals'][split]
        log('  %-5s %6d motions  %9d frames  %6.2f hours' % (split, t['sequences'], t['frames'], t['frames'] / 216000.0))
    if summary['totals']['train']['frames'] == 0:
        raise SystemExit('no training data was produced - check the AMASS folder (SMPL+H files with 156 pose values)')
    if summary['totals']['test']['frames'] == 0:
        log('WARNING: there is no test data; 04_evaluate.sh will have nothing to evaluate')
    if summary['totals']['val']['frames'] == 0:
        log('WARNING: there is no validation data; the last checkpoint will be used as the best one')


if __name__ == '__main__':
    main()
