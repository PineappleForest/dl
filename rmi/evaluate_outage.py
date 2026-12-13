"""Sensor outages: what a silent sensor costs each backbone, and what the GRU repair wins back.

    python -m rmi.evaluate_outage                        (runpod/04b_evaluate_outages.sh)

Scenario of the project: one forearm or shank IMU is silent for 100-500 ms (6-30 frames at 60 fps)
while head and pelvis keep reporting. Every test motion gets outages the way the GRU saw them in
training (gru.gaps_per_window outages per gru.seq_len frames, one silent sensor at a time), placed
with a fixed seed per motion, so every backbone meets exactly the same outages. Each backbone then
runs through the repository's ``forward_offline`` (optionally ``forward_online``) on three versions
of its 72 input features:

    complete   nothing is missing - the reference; on all frames these are the numbers of rmi.evaluate
    hold       the silent sensor keeps its last reading (causal fill)
    gru        the trained GRU repair predicts the readings of the silent sensor

The GRU runs once over the whole motion, as it would in use, although it was trained on windows of
gru.seq_len frames. The report therefore also gives the error of the repaired readings on exactly
these outages, to be compared with <WORK_DIR>/runs/gru/gru_eval.json (measured on such windows).

Every version is scored by the repository's ``evaluate.PoseEvaluator`` (mean over the motions of
per-motion mean / std, as in rmi.evaluate) on three sets of frames - the frames inside an outage,
the first 0.5 s after the sensor returns, all frames - and, inside outages, by outage length and
by silent sensor. The jitter measure needs consecutive frames, so it is reported for all frames
only.

Rows of the proposal's evaluation plan: A = LSTM + hold, B = Transformer + hold, E = Transformer +
gru. The GRU is the sensor-only one; C and D need the task-aware GRU, which this project does not
train yet.

Output in <WORK_DIR>/eval: outage.json, outage.md, outage.csv.
"""

import argparse
import collections
import csv
import os
import time
import warnings

import torch

from . import layout, tp_bridge
from .evaluate import TRANSLATION_KEYS, TRANSLATION_TITLES, Scorer, settings_differences, translation_stats
from .infer import default_runs, find_test_sets, load_gru, load_model, load_test_set, parse_named, predict
from .outage import causal_fill, reading_errors, sample_valid_mask
from .settings import add_common_args, load_config
from .utils import get_device, log, save_json

VARIANTS = collections.OrderedDict((('complete', 'Complete readings'), ('hold', 'Last reading held'),
                                    ('gru', 'GRU repair')))
GROUPS = collections.OrderedDict((('gap', 'Frames inside an outage'),
                                  ('recovery', 'First 0.5 s after the sensor returns'),
                                  ('all', 'All frames')))
POSE_METRICS = layout.REPO_METRICS[:4]                      # without the jitter measure
CURVE_METRICS = ('Angular Error (deg)', 'Positional Error (cm)')    # shown by outage length and by silent sensor
MODE_TITLES = {'offline': 'Offline (whole motion at once)',
               'online': 'Online (20 past + 5 future frames, 83 ms delay)'}
RECOVERY_SECONDS = 0.5
MIN_FRAMES = 4                                              # a motion with fewer frames in a set is left out of it
SEED = 20261213


# ---- outages ------------------------------------------------------------------------------------

def length_bins(gap_min, gap_max, count=5):
    """The outage lengths gap_min..gap_max (frames) cut into up to ``count`` equal ranges:
    [(first, last), ...]."""
    span = gap_max - gap_min + 1
    count = max(1, min(count, span))
    edges = [gap_min + (i * span) // count for i in range(count + 1)]
    return [(edges[i], edges[i + 1] - 1) for i in range(count)]


def outage_plan(frames, generator, gcfg, recovery_frames):
    """Outages for one motion of ``frames`` frames, with the settings the GRU was trained with.

    Returns ``valid`` (frames, 6), 1 = the sensor reported, and a dict of per-frame tensors:
    ``gap`` (a sensor is silent), ``recovery`` (within ``recovery_frames`` after an outage and not
    inside one), ``length`` (length of the outage the frame lies in, 0 outside) and ``sensor`` (the
    silent sensor, -1 outside); ``outages`` is their number.
    """
    window = int(gcfg.seq_len)
    gap_min, gap_max, n_gaps = int(gcfg.gap_min), int(gcfg.gap_max), int(gcfg.gaps_per_window)
    parts = []
    full, rest = divmod(int(frames), window)
    if full:
        parts.append(sample_valid_mask(full, window, generator, gap_min, gap_max, n_gaps, gcfg.sensors)
                     .reshape(full * window, layout.N_SENSORS))
    if rest >= gap_max + 2:                                 # the tail gets outages in proportion to its length
        parts.append(sample_valid_mask(1, rest, generator, gap_min, gap_max, max(1, n_gaps * rest // window),
                                       gcfg.sensors)[0])
    elif rest:
        parts.append(torch.ones(rest, layout.N_SENSORS))
    valid = torch.cat(parts)

    # Outages never touch each other (sample_valid_mask leaves a reported frame between them), so
    # every run of silent frames is one outage of one sensor.
    silent = (valid < 0.5).any(dim=1)
    edge = torch.cat((torch.zeros(1, dtype=torch.bool), silent, torch.zeros(1, dtype=torch.bool)))
    starts = (~edge[:-1] & edge[1:]).nonzero().view(-1).tolist()
    ends = (edge[:-1] & ~edge[1:]).nonzero().view(-1).tolist()
    length = torch.zeros(valid.shape[0], dtype=torch.long)
    sensor = torch.full((valid.shape[0],), -1, dtype=torch.long)
    recovery = torch.zeros(valid.shape[0], dtype=torch.bool)
    for start, end in zip(starts, ends):
        length[start:end] = end - start
        sensor[start:end] = int(valid[start].argmin())
        recovery[end:end + recovery_frames] = True
    recovery &= ~silent
    return valid, {'gap': silent, 'recovery': recovery, 'length': length, 'sensor': sensor, 'outages': len(starts)}


def frame_groups(plan, bins, sensors):
    """The sets of frames that are scored: [(key, selector)]. The selector is a boolean tensor
    (frames,), or None for all frames."""
    groups = [('all', None), ('gap', plan['gap']), ('recovery', plan['recovery'])]
    groups += [('length_%d' % i, (plan['length'] >= first) & (plan['length'] <= last))
               for i, (first, last) in enumerate(bins)]
    groups += [('sensor_%d' % s, plan['sensor'] == s) for s in sensors]
    return groups


@torch.no_grad()
def build_inputs(x, valid, gru, device):
    """The three versions of one motion's input features.

    x: (frames, 72), valid: (frames, 6). Returns {version: (frames, 72)} on the CPU and the errors
    of the hidden readings against the true ones: {'count': hidden readings, 'hold' / 'gru':
    (sum of acceleration errors in m/s^2, sum of orientation errors in degrees)}.
    """
    x = x.to(device).unsqueeze(0)
    valid = valid.to(device).unsqueeze(0)
    filled, age = causal_fill(x, valid)
    repaired, _ = gru(filled, valid, age)
    versions = collections.OrderedDict((('complete', x), ('hold', filled), ('gru', repaired)))
    missing = valid < 0.5
    readings = {'count': int(missing.sum())}
    for name in ('hold', 'gru'):
        acc, ori = reading_errors(versions[name], x)
        readings[name] = (float(acc[missing].double().sum()), float(ori[missing].double().sum()))
    inputs = collections.OrderedDict((name, value.squeeze(0).float().cpu().contiguous())
                                     for name, value in versions.items())
    return inputs, readings


# ---- scoring ------------------------------------------------------------------------------------

def score_groups(scorer, pose_p, pose_t, groups):
    """Scores one motion on every set of frames that holds at least MIN_FRAMES of its frames:
    {key: (errors [5, 2] of the repository's PoseEvaluator, number of frames)}."""
    out = {}
    with warnings.catch_warnings():
        # The evaluator also computes measures that need a second or more of consecutive frames. They
        # are not used here, and PyTorch warns when their standard deviation is taken of nothing.
        warnings.filterwarnings('ignore', message=r'std\(\): degrees of freedom')
        for key, selector in groups:
            if selector is None:
                out[key] = (scorer(pose_p, pose_t), int(pose_p.shape[0]))
                continue
            count = int(selector.sum())
            if count >= MIN_FRAMES:
                out[key] = (scorer(pose_p[selector], pose_t[selector]), count)
    return out


def summarise(entries, metrics):
    """entries: the (errors, frames) pairs of one set of frames over the motions. Returns the report
    entry (mean over the motions, as in the repository's evaluate_pose), or None without entries."""
    if not entries:
        return None
    mean = torch.stack([errors for errors, _ in entries]).mean(dim=0)
    return {'metrics': collections.OrderedDict((name, [float(mean[k, 0]), float(mean[k, 1])])
                                               for k, name in enumerate(metrics)),
            'motions': len(entries), 'frames': int(sum(count for _, count in entries))}


def removed_percent(result, metric):
    """Share (percent) of the error an outage adds that the GRU repair removes, inside outages:
    100 = as good as complete readings, 0 = no better than holding the last reading. None when it
    cannot be told (no outage, or the outage adds no error)."""
    items = [result[version]['groups'].get('gap') for version in ('complete', 'hold', 'gru')]
    if not all(items):
        return None
    complete, hold, gru = [item['metrics'][metric][0] for item in items]
    if not hold - complete > 1e-9:
        return None
    return 100.0 * (hold - gru) / (hold - complete)


def one_line(result):
    """Short text for the log: the pose errors inside outages (all frames if no motion has one)."""
    key = 'gap' if result['groups'].get('gap') else 'all'
    item = result['groups'][key]
    return '%s: %s' % ('inside outages' if key == 'gap' else 'all frames', ', '.join(
        '%s %.2f' % (name.split(' Error')[0], item['metrics'][name][0]) for name in POSE_METRICS))


# ---- report -------------------------------------------------------------------------------------

def value_cell(item, metric, with_std=True):
    if not item:
        return '-'
    mean, std = item['metrics'][metric]
    return '%.2f (± %.2f)' % (mean, std) if with_std else '%.2f' % mean


def table(header, rows, text_columns=2):
    lines = ['| ' + ' | '.join(header) + ' |',
             '|' + '---|' * text_columns + '---:|' * (len(header) - text_columns)]
    return lines + ['| ' + ' | '.join(row) + ' |' for row in rows]


def rows_by_input(report, entry, mode, labels, cells):
    """One table row per backbone and input version; ``cells(result)`` returns its number cells."""
    rows = []
    for name in report['models']:
        result = entry['results'].get(name, {}).get(mode)
        if result:
            rows += [[labels[name], title] + cells(result[version]) for version, title in report['variants'].items()]
    return rows


def bin_titles(report):
    fps = float(report['scenario']['fps'])
    titles = []
    for first, last in report['length_bins']:
        if first == last:
            titles.append('%.0f ms' % (1000.0 * first / fps))
        else:
            titles.append('%.0f-%.0f ms' % (1000.0 * first / fps, 1000.0 * last / fps))
    return titles


def write_markdown(report, path):
    labels = {name: m['label'] for name, m in report['models'].items()}
    scenario, gru = report['scenario'], report['gru']
    fps = float(scenario['fps'])
    first, last = scenario['gap_frames']
    lines = ['# Sensor outages', '',
             'One of these sensors is silent for %d-%d frames (%.0f-%.0f ms) at a time: %s. The other sensors keep'
             % (first, last, 1000.0 * first / fps, 1000.0 * last / fps, ', '.join(scenario['sensors'])),
             'reporting. Every test motion gets %d outages per %d frames, at the same places for every backbone'
             % (scenario['gaps_per_window'], scenario['window_frames']),
             '(seed %d). Each backbone is run on three versions of its input:' % scenario['seed'], '',
             '- **%s**: nothing is missing. On all frames these are the numbers of `results.md`.'
             % report['variants']['complete'],
             '- **%s**: the silent sensor keeps its last reading.' % report['variants']['hold'],
             '- **%s**: the GRU (%s parameters, epoch %s) predicts the readings of the silent sensor.'
             % (report['variants']['gru'], '{:,}'.format(gru['parameters']), gru['epoch']), '',
             'Pose errors come from the evaluation code of the TransPose repository (`evaluate.PoseEvaluator`,',
             'commit `%s`), run on each backbone through the repository\'s own `forward_offline` /'
             % report['repo_commit'][:12],
             '`forward_online`. Values are the mean (± standard deviation) over the motions; lower is better.',
             'Backbone checkpoint used: `%s`.' % report['checkpoint'], '',
             'Rows of the proposal\'s evaluation plan: A = LSTM with the last reading held, B = Transformer with the',
             'last reading held, E = Transformer with the GRU repair. The GRU is the sensor-only one; C and D need the',
             'task-aware GRU, which this project does not train yet.', '']
    if report['settings_differences']:
        lines += ['**The backbones were NOT trained with identical settings:**', '']
        lines += ['- ' + item for item in report['settings_differences']]
        lines.append('')

    for set_name, entry in report['test_sets'].items():
        frames = max(1, entry['frames'])
        lines += ['## Test set: %s' % set_name, '',
                  '%d motions, %s frames (%.1f minutes at %.0f fps)%s. %s outages: %.1f %% of the frames lie inside an'
                  % (entry['sequences'], '{:,}'.format(entry['frames']), entry['frames'] / (60.0 * fps), fps,
                     ' - shortened by --max-seqs / --max-frames' if entry['shortened'] else '',
                     '{:,}'.format(entry['outages']), 100.0 * entry['frames_in_outages'] / frames),
                  'outage, %.1f %% in the first %.1f s after one.'
                  % (100.0 * entry['frames_after_outages'] / frames, scenario['recovery_frames'] / fps), '']
        if entry['readings']:
            held, repaired = entry['readings']['hold'], entry['readings']['gru']
            lines += ['Readings of the silent sensor, error against the true readings: orientation %.2f deg held and'
                      % held['ori_deg'],
                      '%.2f deg repaired; acceleration %.2f m/s² held and %.2f m/s² repaired.'
                      % (repaired['ori_deg'], held['acc_ms2'], repaired['acc_ms2']), '']
        for mode in report['modes']:
            lines += ['### %s' % MODE_TITLES.get(mode, mode), '']
            for key, title in report['groups'].items():
                metrics = report['metric_names'] if key == 'all' else report['pose_metrics']
                lines += ['#### %s' % title, '']
                lines += table(['Model', 'Input'] + list(metrics), rows_by_input(
                    report, entry, mode, labels, lambda r: [value_cell(r['groups'].get(key), m) for m in metrics]))
                lines.append('')

            rows = []
            for name in report['models']:
                result = entry['results'].get(name, {}).get(mode)
                if result:
                    shares = [removed_percent(result, metric) for metric in report['pose_metrics']]
                    rows.append([labels[name]] + ['%.0f %%' % s if s is not None else '-' for s in shares])
            lines += ['#### Share of the outage damage that the GRU repair removes', '',
                      'Frames inside an outage. 100 % = as good as with complete readings, 0 % = no better than holding',
                      'the last reading, below 0 % = worse than holding it.', '']
            lines += table(['Model'] + [m.split(' (')[0] for m in report['pose_metrics']], rows, text_columns=1)
            lines.append('')

            lines += ['#### By outage length', '', 'Frames inside an outage, grouped by the length of the outage.', '']
            for metric in CURVE_METRICS:
                lines += ['%s:' % metric, '']
                lines += table(['Model', 'Input'] + bin_titles(report), rows_by_input(
                    report, entry, mode, labels, lambda r: [value_cell(item, metric, False) for item in r['by_length']]))
                lines.append('')

            lines += ['#### By silent sensor', '', 'Frames inside an outage, grouped by the sensor that is silent.', '']
            for metric in CURVE_METRICS:
                lines += ['%s:' % metric, '']
                lines += table(['Model', 'Input'] + list(scenario['sensors']), rows_by_input(
                    report, entry, mode, labels,
                    lambda r: [value_cell(r['by_sensor'].get(s), metric, False) for s in scenario['sensors']]))
                lines.append('')

            rows = rows_by_input(report, entry, mode, labels, lambda r: [
                '%.1f' % r['translation'][k] if r['translation'].get(k) is not None else '-' for k in TRANSLATION_KEYS])
            if any(text != '-' for row in rows for text in row[2:]):
                lines += ['#### Root translation error', '',
                          'All frames. An extra measure, not from the repository\'s evaluator.', '']
                lines += table(['Model', 'Input'] + TRANSLATION_TITLES, rows)
                lines.append('')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def write_csv(report, path):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['test_set', 'mode', 'model', 'input', 'frames', 'metric', 'mean', 'std', 'motions',
                         'frame_count'])
        for set_name, entry in report['test_sets'].items():
            for name, by_mode in entry['results'].items():
                for mode, result in by_mode.items():
                    for version, r in result.items():
                        rows = [(key, r['groups'].get(key)) for key in report['groups']]
                        rows += [('outage of %d-%d frames' % (first, last), item)
                                 for (first, last), item in zip(report['length_bins'], r['by_length'])]
                        rows += [('silent: %s' % sensor, item) for sensor, item in r['by_sensor'].items()]
                        for where, item in rows:
                            if not item:
                                continue
                            for metric, (mean, std) in item['metrics'].items():
                                writer.writerow([set_name, mode, name, version, where, metric, '%.6f' % mean,
                                                 '%.6f' % std, item['motions'], item['frames']])
                        for key, title in zip(TRANSLATION_KEYS, TRANSLATION_TITLES):
                            if r['translation'].get(key) is not None:
                                writer.writerow([set_name, mode, name, version, 'all', 'Translation error ' + title,
                                                 '%.6f' % r['translation'][key], '', '', ''])


# ---- main ---------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Sensor outages: every backbone on complete readings, on the last '
                                                 'reading held and on the GRU repair.')
    add_common_args(parser)
    parser.add_argument('--runs', nargs='*', default=None, metavar='NAME=PATH',
                        help='run folders of the backbones (default: those found in <WORK_DIR>/runs)')
    parser.add_argument('--checkpoint', default='best', choices=['best', 'last'])
    parser.add_argument('--gru', default=None,
                        help='run folder or checkpoint file of the GRU repair (default: <WORK_DIR>/runs/gru)')
    parser.add_argument('--test-set', dest='test_sets', nargs='*', default=None, metavar='NAME=PATH',
                        help='folders with a test.pt in TransPose\'s format (default: <WORK_DIR>/data/test/*)')
    parser.add_argument('--modes', nargs='*', default=['offline'], choices=['offline', 'online'],
                        help='online feeds one frame at a time and takes much longer')
    parser.add_argument('--max-seqs', type=int, default=0, help='only this many motions per test set (0 = all)')
    parser.add_argument('--max-frames', type=int, default=0, help='only the first frames of each motion (0 = all)')
    parser.add_argument('--seed', type=int, default=SEED, help='places the outages; the same seed gives the same ones')
    parser.add_argument('--out', default=None, help='default: <WORK_DIR>/eval')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--eval-device', default='cpu', choices=['cpu', 'cuda'],
                        help='where the evaluator builds the body meshes; cpu is the repository\'s own setting, '
                             'as in rmi.evaluate')
    args = parser.parse_args()
    cfg = load_config(args)
    gcfg = cfg.gru
    device = get_device(args.device)
    out_dir = args.out or cfg.paths.eval_dir
    os.makedirs(out_dir, exist_ok=True)

    gap_min, gap_max = int(gcfg.gap_min), int(gcfg.gap_max)
    sensors = [int(s) for s in gcfg.sensors]
    if gap_min < 1 or gap_max < gap_min:
        raise SystemExit('gru.gap_min / gru.gap_max must satisfy 1 <= gap_min <= gap_max')
    if not sensors or any(s not in range(layout.N_SENSORS) for s in sensors):
        raise SystemExit('gru.sensors must list sensor indices between 0 and 5')
    bins = length_bins(gap_min, gap_max)
    recovery_frames = int(round(RECOVERY_SECONDS * float(cfg.data.fps)))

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
        log('%-28s %9d parameters, %s' % (m['label'], m['params']['total'], m['source']))
    differences = settings_differences(models)
    if differences:
        log('WARNING: the backbones were not trained with identical settings:')
        for item in differences:
            log('   ' + item)
    gru = load_gru(args.gru or os.path.join(cfg.paths.runs_dir, 'gru'), args.checkpoint, device)
    log('%-28s %9d parameters, epoch %s, %s' % ('GRU repair', gru['parameters'], gru['epoch'], gru['source']))
    trained_with = (gru['config'] or {}).get('gru', {})
    changed = [key for key in ('gap_min', 'gap_max', 'gaps_per_window', 'seq_len', 'sensors')
               if key in trained_with and trained_with[key] != getattr(gcfg, key)]
    if changed:
        log('WARNING: the GRU was trained with other outage settings than the ones used here (gru.%s)'
            % ', gru.'.join(changed))
    scorer = Scorer(tp, torch.device(args.eval_device if torch.cuda.is_available() else 'cpu'))

    report = {'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'repo_commit': commit, 'checkpoint': args.checkpoint,
              'modes': modes, 'metric_names': layout.REPO_METRICS, 'pose_metrics': POSE_METRICS,
              'variants': VARIANTS, 'groups': GROUPS, 'length_bins': [list(b) for b in bins],
              'scenario': {'gap_frames': [gap_min, gap_max], 'fps': cfg.data.fps,
                           'gaps_per_window': int(gcfg.gaps_per_window), 'window_frames': int(gcfg.seq_len),
                           'sensors': [layout.SENSOR_NAMES[s] for s in sensors],
                           'recovery_frames': recovery_frames, 'seed': int(args.seed)},
              'gru': {key: gru[key] for key in ('source', 'epoch', 'parameters')},
              'settings_differences': differences,
              'models': collections.OrderedDict(), 'test_sets': collections.OrderedDict()}
    for m in models:
        report['models'][m['name']] = {key: m[key] for key in ('label', 'kind', 'params', 'source', 'epoch')}

    generator = torch.Generator()
    for set_name, set_path in test_sets.items():
        items, counts = [], collections.Counter()
        hidden = {'count': 0, 'hold': [0.0, 0.0], 'gru': [0.0, 0.0]}
        for seq in load_test_set(set_path, args.max_seqs, args.max_frames):
            x = tp.utils.normalize_and_concat(seq['acc'], seq['ori'])
            if not torch.isfinite(x).all():
                log('skipping "%s": the sensor data contains NaN' % seq['name'])
                continue
            generator.manual_seed(int(args.seed) + int(seq['index']))    # the outages depend on the motion only
            valid, plan = outage_plan(x.shape[0], generator, gcfg, recovery_frames)
            inputs, readings = build_inputs(x, valid, gru['model'], device)
            items.append({'seq': seq, 'inputs': inputs, 'groups': frame_groups(plan, bins, sensors),
                          'pose': tp.art.math.axis_angle_to_rotation_matrix(seq['pose']).view(-1, 24, 3, 3)})
            counts.update(frames=int(x.shape[0]), outages=int(plan['outages']), gap=int(plan['gap'].sum()),
                          recovery=int(plan['recovery'].sum()))
            hidden['count'] += readings['count']
            for version in ('hold', 'gru'):
                hidden[version][0] += readings[version][0]
                hidden[version][1] += readings[version][1]
        if not items:
            log('WARNING: test set "%s" has no usable motion' % set_name)
            continue
        log('test set "%s": %d motions, %d frames, %d outages (%.1f %% of the frames inside one)' % (
            set_name, len(items), counts['frames'], counts['outages'], 100.0 * counts['gap'] / counts['frames']))
        entry = {'path': set_path, 'sequences': len(items), 'frames': counts['frames'], 'outages': counts['outages'],
                 'frames_in_outages': counts['gap'], 'frames_after_outages': counts['recovery'],
                 'names': [item['seq']['name'] for item in items],
                 'indices': [item['seq']['index'] for item in items],
                 'shortened': bool(args.max_seqs or args.max_frames), 'readings': None,
                 'results': collections.OrderedDict()}
        if hidden['count']:
            entry['readings'] = {version: {'acc_ms2': hidden[version][0] / hidden['count'],
                                           'ori_deg': hidden[version][1] / hidden['count']}
                                 for version in ('hold', 'gru')}
            entry['readings']['hidden_readings'] = hidden['count']
            log('readings of the silent sensor: orientation %.2f deg held, %.2f deg repaired; acceleration '
                '%.3f m/s^2 held, %.3f m/s^2 repaired' % (
                    entry['readings']['hold']['ori_deg'], entry['readings']['gru']['ori_deg'],
                    entry['readings']['hold']['acc_ms2'], entry['readings']['gru']['acc_ms2']))

        for m in models:
            entry['results'][m['name']] = collections.OrderedDict()
            for mode in modes:
                by_version = collections.OrderedDict()
                for version, title in VARIANTS.items():
                    collected, sums = collections.defaultdict(list), {}
                    started = time.time()
                    for i, item in enumerate(items):
                        pose_p, tran_p = predict(m['net'], item['inputs'][version].to(device), mode)
                        for key, value in score_groups(scorer, pose_p, item['pose'], item['groups']).items():
                            collected[key].append(value)
                        for key, (total, count) in translation_stats(tran_p.float().cpu(), item['seq']['tran']).items():
                            old = sums.get(key, (0.0, 0))
                            sums[key] = (old[0] + total, old[1] + count)
                        if mode == 'online' and (i + 1) % 5 == 0:
                            log('    %s, %s, online: %d / %d motions (%.0f s)' % (
                                m['label'], title, i + 1, len(items), time.time() - started))
                    by_version[version] = {
                        'groups': collections.OrderedDict(
                            (key, summarise(collected.get(key, []), layout.REPO_METRICS if key == 'all' else POSE_METRICS))
                            for key in GROUPS),
                        'by_length': [summarise(collected.get('length_%d' % b, []), POSE_METRICS)
                                      for b in range(len(bins))],
                        'by_sensor': collections.OrderedDict(
                            (layout.SENSOR_NAMES[s], summarise(collected.get('sensor_%d' % s, []), POSE_METRICS))
                            for s in sensors),
                        'translation': {key: 100.0 * sums[key][0] / sums[key][1] for key in TRANSLATION_KEYS
                                        if key in sums}}
                    log('%s | %s | %s | %-17s %s (%.0f s)' % (set_name, m['label'], mode, title,
                                                             one_line(by_version[version]), time.time() - started))
                entry['results'][m['name']][mode] = by_version
        report['test_sets'][set_name] = entry
        save_json(report, os.path.join(out_dir, 'outage.json'))

    if not report['test_sets']:
        raise SystemExit('nothing was evaluated')
    write_markdown(report, os.path.join(out_dir, 'outage.md'))
    write_csv(report, os.path.join(out_dir, 'outage.csv'))
    print('', flush=True)
    with open(os.path.join(out_dir, 'outage.md'), 'r', encoding='utf-8') as f:
        print(f.read(), flush=True)
    log('wrote outage.json, outage.md and outage.csv to %s' % out_dir)


if __name__ == '__main__':
    main()
