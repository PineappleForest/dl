"""Compares the trained backbones with the evaluation code of the TransPose repository.

    python -m rmi.evaluate                               (runpod/04_evaluate.sh)

For every test motion the IMU input is normalised with the repository's ``normalize_and_concat``,
each backbone runs through the repository's ``forward_offline`` and ``forward_online`` (see
rmi/tp_bridge.py) and the result is scored by the repository's ``evaluate.PoseEvaluator``:

    SIP Error (deg), Angular Error (deg), Positional Error (cm), Mesh Error (cm), Jitter Error (100m/s^3)

exactly as in the repository's ``evaluate_pose`` (mean over the motions of per-motion mean / std).
In addition (not part of the repository's evaluator) the root translation error is reported.

Output in <WORK_DIR>/eval: results.json, results.md, results.csv.
"""

import argparse
import collections
import csv
import os
import time

import torch

from . import layout, tp_bridge
from .infer import default_runs, find_test_sets, load_model, load_test_set, parse_named, predict
from .settings import Config, add_common_args, load_config
from .utils import get_device, load_json, log, save_json

DISTANCES = (1, 2, 5, 10)                                   # metres travelled
TRANSLATION_KEYS = ['1s'] + ['%dm' % d for d in DISTANCES]
TRANSLATION_TITLES = ['1 s window (cm)'] + ['after %d m (cm)' % d for d in DISTANCES]


def translation_stats(tran_p, tran_t, fps=60):
    """Root translation errors in metres as {key: (sum, count)}. Displacements are compared, so
    the start position does not matter. '1s': error of the displacement over one second (the
    measure in the repository's FullMotionEvaluator). '<d>m': drift after the subject really
    travelled d metres (the measure of the TransPose paper)."""
    out = {}
    n = tran_t.shape[0]
    if n < 2:
        return out
    step = (tran_t[1:] - tran_t[:-1]).norm(dim=1)
    if float(step.sum()) < 1e-6:                            # test set without translation (e.g. DIP-IMU)
        return out
    if n > fps:
        error = ((tran_p[fps:] - tran_p[:-fps]) - (tran_t[fps:] - tran_t[:-fps])).norm(dim=1)
        out['1s'] = (float(error.sum()), int(error.numel()))
    travelled = torch.cat((torch.zeros(1), torch.cumsum(step, dim=0)))
    starts = torch.arange(0, n, max(1, fps // 2))
    for distance in DISTANCES:
        ends = torch.searchsorted(travelled, travelled[starts] + float(distance))
        ok = ends < n
        if bool(ok.any()):
            s, e = starts[ok], ends[ok]
            error = ((tran_p[e] - tran_p[s]) - (tran_t[e] - tran_t[s])).norm(dim=1)
            out['%dm' % distance] = (float(error.sum()), int(error.numel()))
    return out


class Scorer:
    """The repository's PoseEvaluator; optionally its mesh computation is moved to the GPU."""

    def __init__(self, tp, eval_device):
        self.cpu = tp.evaluate.PoseEvaluator()
        self.gpu, self.device = None, eval_device
        if eval_device.type == 'cuda':
            try:
                self.gpu = tp.evaluate.PoseEvaluator()
                self.gpu._eval_fn = tp.art.FullMotionEvaluator(tp.smpl_file, joint_mask=torch.tensor(layout.SIP_JOINTS),
                                                               device=eval_device)
            except Exception as error:
                log('GPU evaluator not available (%s) - using the repository\'s CPU evaluator' % type(error).__name__)
                self.gpu = None

    def __call__(self, pose_p, pose_t):
        if self.gpu is not None:
            try:
                return self.gpu.eval(pose_p.to(self.device), pose_t.to(self.device)).cpu()
            except Exception as error:      # typically: not enough GPU memory for a long motion
                log('GPU scoring failed (%s: %s) - continuing with the repository\'s CPU evaluator'
                    % (type(error).__name__, str(error)[:80]))
                self.gpu = None
                torch.cuda.empty_cache()
        return self.cpu.eval(pose_p, pose_t)


def settings_differences(models):
    """Settings that differ between the trained runs (they should all be identical). A setting that a
    run does not have yet, because it was added to the project after that run, counts with its default."""
    configs = [(m['name'], m['config']) for m in models if m['config']]
    lines = []
    if len(configs) < 2:
        return lines
    defaults = Config().to_dict()
    first_name, first = configs[0]
    for name, config in configs[1:]:
        for section in ('data', 'model', 'train'):
            a, b = dict(defaults[section]), dict(defaults[section])
            a.update(first.get(section, {}))
            b.update(config.get(section, {}))
            for key in sorted(set(a) | set(b)):
                if a.get(key) != b.get(key):
                    lines.append('%s.%s: %s = %r, %s = %r' % (section, key, first_name, a.get(key), name, b.get(key)))
    return lines


def cell(pair):
    return '%.2f (± %.2f)' % (pair[0], pair[1])


def write_markdown(results, path):
    labels = {name: m['label'] for name, m in results['models'].items()}
    lines = ['# Backbone comparison', '',
             'Pose errors come from the evaluation code of the TransPose repository (`evaluate.PoseEvaluator`,',
             'commit `%s`), run on each backbone through the repository\'s own `forward_offline` /' % results['repo_commit'][:12],
             '`forward_online`. Values are mean (± standard deviation); lower is better. Checkpoint used: `%s`.'
             % results['checkpoint'], '']

    lines += ['## Models', '',
              '| Model | Pose-S1 | Pose-S2 | Pose-S3 | Pose stages | Translation heads | Total | Epoch used | Epochs trained |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, m in results['models'].items():
        p = m['params']
        lines.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            m['label'], '{:,}'.format(p['pose_s1']), '{:,}'.format(p['pose_s2']), '{:,}'.format(p['pose_s3']),
            '{:,}'.format(p['pose']), '{:,}'.format(p['translation']), '{:,}'.format(p['total']),
            m['epoch'] if m['epoch'] is not None else '-', m['trained_epochs'] if m['trained_epochs'] else '-'))
    lines.append('')
    if results['settings_differences']:
        lines += ['**The runs were NOT trained with identical settings:**', '']
        lines += ['- ' + item for item in results['settings_differences']]
    elif sum(1 for m in results['models'].values() if m['kind'] != 'official') > 1:
        lines.append('All trained runs used identical data, model-size and training settings.')
    lines.append('')

    for set_name, entry in results['test_sets'].items():
        lines += ['## Test set: %s' % set_name, '',
                  '%d motions, %d frames (%.1f minutes at 60 fps)%s' % (
                      entry['sequences'], entry['frames'], entry['frames'] / 3600.0,
                      ' - shortened by --max-seqs / --max-frames' if entry['shortened'] else ''), '']
        for mode in results['modes']:
            lines += ['### %s' % ('Offline (whole motion at once)' if mode == 'offline' else
                                  'Online (20 past + 5 future frames, 83 ms delay)'), '',
                      '| Model | ' + ' | '.join(layout.REPO_METRICS) + ' |', '|---|' + '---:|' * len(layout.REPO_METRICS)]
            for name in results['models']:
                r = entry['results'].get(name, {}).get(mode)
                if r:
                    lines.append('| %s | %s |' % (labels[name], ' | '.join(cell(r['metrics'][k]) for k in layout.REPO_METRICS)))
            lines.append('')
            rows = [(name, entry['results'][name][mode]['translation']) for name in results['models']
                    if entry['results'].get(name, {}).get(mode, {}).get('translation')]
            if rows:
                lines += ['Root translation error (extra measure, not from the repository\'s evaluator):', '',
                          '| Model | ' + ' | '.join(TRANSLATION_TITLES) + ' |', '|---|' + '---:|' * len(TRANSLATION_KEYS)]
                for name, tr in rows:
                    lines.append('| %s | %s |' % (labels[name], ' | '.join(
                        '%.1f' % tr[k] if tr.get(k) is not None else '-' for k in TRANSLATION_KEYS)))
                lines.append('')
        lines += ['Inference time per frame (this machine): ' + '; '.join(
            '%s %s' % (labels[name], ', '.join('%s %.2f ms' % (mode, entry['results'][name][mode]['ms_per_frame'])
                                                for mode in results['modes'] if mode in entry['results'].get(name, {})))
            for name in results['models']), '']
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def write_csv(results, path):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['test_set', 'mode', 'model', 'metric', 'mean', 'std'])
        for set_name, entry in results['test_sets'].items():
            for name, by_mode in entry['results'].items():
                for mode, r in by_mode.items():
                    for metric in layout.REPO_METRICS:
                        writer.writerow([set_name, mode, name, metric, '%.6f' % r['metrics'][metric][0],
                                         '%.6f' % r['metrics'][metric][1]])
                    for key, title in zip(TRANSLATION_KEYS, TRANSLATION_TITLES):
                        if r['translation'].get(key) is not None:
                            writer.writerow([set_name, mode, name, 'Translation error ' + title,
                                             '%.6f' % r['translation'][key], ''])


def main():
    parser = argparse.ArgumentParser(description='Evaluate the backbones with the TransPose repository\'s evaluator.')
    add_common_args(parser)
    parser.add_argument('--runs', nargs='*', default=None, metavar='NAME=PATH',
                        help='run folders (default: the backbones found in <WORK_DIR>/runs). A .pt file instead of '
                             'a folder is read as TransPose weights, e.g. official=/workspace/weights.pt')
    parser.add_argument('--checkpoint', default='best', choices=['best', 'last'])
    parser.add_argument('--test-set', dest='test_sets', nargs='*', default=None, metavar='NAME=PATH',
                        help='folders with a test.pt in TransPose\'s format (default: <WORK_DIR>/data/test/*)')
    parser.add_argument('--modes', nargs='*', default=['offline', 'online'], choices=['offline', 'online'])
    parser.add_argument('--max-seqs', type=int, default=0, help='only this many motions per test set (0 = all)')
    parser.add_argument('--max-frames', type=int, default=0, help='only the first frames of each motion (0 = all)')
    parser.add_argument('--out', default=None, help='default: <WORK_DIR>/eval')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--eval-device', default='cpu', choices=['cpu', 'cuda'],
                        help='where the evaluator builds the body meshes; cpu is the repository\'s own setting')
    args = parser.parse_args()
    cfg = load_config(args)
    device = get_device(args.device)
    out_dir = args.out or cfg.paths.eval_dir
    os.makedirs(out_dir, exist_ok=True)

    runs = parse_named(args.runs) if args.runs else default_runs(cfg)
    if not runs:
        raise SystemExit('no trained runs in %s - run runpod/02_train_backbones.sh first' % cfg.paths.runs_dir)
    test_sets = parse_named(args.test_sets) if args.test_sets else find_test_sets(cfg)
    if not test_sets:
        raise SystemExit('no test set in %s - run runpod/01_preprocess.sh first' % os.path.join(cfg.paths.data_dir, 'test'))
    modes = list(dict.fromkeys(args.modes))

    tp = tp_bridge.load_from_cfg(cfg)
    commit = tp_bridge.repo_commit(tp)
    log('TransPose repository: %s (commit %s)' % (tp.dir, commit[:12]))
    models = [load_model(tp, name, path, args.checkpoint, device) for name, path in runs.items()]
    for m in models:
        history_file = os.path.join(runs[m['name']], 'history.json')
        if m['kind'] != 'official' and os.path.isfile(history_file):
            m['trained_epochs'] = len(load_json(history_file))
        log('%-28s %9d parameters (pose stages %d), %s' % (m['label'], m['params']['total'], m['params']['pose'],
                                                          m['source']))
    differences = settings_differences(models)
    if differences:
        log('WARNING: the runs were not trained with identical settings:')
        for item in differences:
            log('   ' + item)
    elif len([m for m in models if m['config']]) > 1:
        log('all trained runs used identical data, model-size and training settings')
    scorer = Scorer(tp, torch.device(args.eval_device if torch.cuda.is_available() else 'cpu'))

    results = {'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'repo_commit': commit, 'checkpoint': args.checkpoint,
               'modes': modes, 'metric_names': layout.REPO_METRICS, 'settings_differences': differences,
               'models': collections.OrderedDict(), 'test_sets': collections.OrderedDict()}
    for m in models:
        results['models'][m['name']] = {key: m[key] for key in ('label', 'kind', 'params', 'source', 'epoch',
                                                                'trained_epochs', 'best')}

    for set_name, set_path in test_sets.items():
        seqs = load_test_set(set_path, args.max_seqs, args.max_frames)
        inputs, targets, kept = [], [], []
        for seq in seqs:
            x = tp.utils.normalize_and_concat(seq['acc'], seq['ori'])
            if not torch.isfinite(x).all():
                log('skipping "%s": the sensor data contains NaN' % seq['name'])
                continue
            inputs.append(x)
            targets.append(tp.art.math.axis_angle_to_rotation_matrix(seq['pose']).view(-1, 24, 3, 3))
            kept.append(seq)
        if not kept:
            log('WARNING: test set "%s" has no usable motion' % set_name)
            continue
        frames = sum(x.shape[0] for x in inputs)
        log('test set "%s": %d motions, %d frames' % (set_name, len(kept), frames))
        entry = {'path': set_path, 'sequences': len(kept), 'frames': frames, 'names': [s['name'] for s in kept],
                 'indices': [s['index'] for s in kept], 'shortened': bool(args.max_seqs or args.max_frames),
                 'results': collections.OrderedDict()}
        for m in models:
            entry['results'][m['name']] = collections.OrderedDict()
            for mode in modes:
                errors, sums, seconds = [], {}, 0.0
                started = time.time()
                for i, (x, pose_t) in enumerate(zip(inputs, targets)):
                    x = x.to(device)
                    if device.type == 'cuda':
                        torch.cuda.synchronize()
                    tick = time.perf_counter()
                    pose_p, tran_p = predict(m['net'], x, mode)
                    if device.type == 'cuda':
                        torch.cuda.synchronize()
                    seconds += time.perf_counter() - tick
                    errors.append(scorer(pose_p, pose_t))
                    for key, (total, count) in translation_stats(tran_p.float().cpu(), kept[i]['tran']).items():
                        old = sums.get(key, (0.0, 0))
                        sums[key] = (old[0] + total, old[1] + count)
                    if mode == 'online' and (i + 1) % 5 == 0:
                        log('    %s online: %d / %d motions (%.0f s)' % (m['label'], i + 1, len(inputs),
                                                                        time.time() - started))
                errors = torch.stack(errors)                # [motions, 5, 2]
                mean = errors.mean(dim=0)                   # as in the repository's evaluate_pose
                print('\n============ %s | %s | %s ============' % (set_name, m['label'], mode), flush=True)
                tp.evaluate.PoseEvaluator.print(mean)
                translation = {key: 100.0 * sums[key][0] / sums[key][1] for key in TRANSLATION_KEYS if key in sums}
                if translation:
                    print('Translation error (cm): ' + ', '.join(
                        '%s %.1f' % (title.replace(' (cm)', ''), translation[key])
                        for key, title in zip(TRANSLATION_KEYS, TRANSLATION_TITLES) if key in translation), flush=True)
                entry['results'][m['name']][mode] = {
                    'metrics': {name: [float(mean[k, 0]), float(mean[k, 1])] for k, name in enumerate(layout.REPO_METRICS)},
                    'per_sequence': errors[:, :, 0].tolist(),
                    'translation': translation,
                    'ms_per_frame': 1000.0 * seconds / frames}
        results['test_sets'][set_name] = entry
        save_json(results, os.path.join(out_dir, 'results.json'))

    if not results['test_sets']:
        raise SystemExit('nothing was evaluated')
    write_markdown(results, os.path.join(out_dir, 'results.md'))
    write_csv(results, os.path.join(out_dir, 'results.csv'))
    print('', flush=True)
    with open(os.path.join(out_dir, 'results.md'), 'r', encoding='utf-8') as f:
        print(f.read(), flush=True)
    log('wrote results.json, results.md and results.csv to %s' % out_dir)


if __name__ == '__main__':
    main()
