"""Ablations of the Transformer pose stages.

    python -m rmi.ablations                              (runpod/06_ablations.sh)

Run it after the main pipeline (runpod/run_all.sh) has finished. Each study changes one thing in
the Transformer backbone and scores the result with the TransPose repository's evaluator, the way
rmi.evaluate does:

    swap    Which pose stage gains from attention? LSTM or Transformer in each of the three pose
            stages, put together from the two finished runs. Needs no training.
    order   Frame positions: none / from frame 0 / with a random start (the current design).
    span    What a frame may attend to: itself / 20 past + 5 future frames / the past / everything
            (the current design).
    depth   2 / 4 (the current design) / 6 encoder layers at the same parameter count.

An "extra training" is one more Transformer backbone trained from scratch with one setting changed
and everything else as in the main run (data, seed, windows, epochs, steps). order needs 2, span 3
and depth 2: seven in all. The main Transformer run is the reference of every study, so it is not
trained again - unless the ablations are started with other settings (for example
--set train.epochs=30); then one reference with those settings is trained as well.

Everything is written to <WORK_DIR>/ablations:

    ablations.md / .json / .csv                        the tables
    charts/ablation_<study>_<test set>_<mode>.png      the tables as charts
    charts/ablation_<study>_training.png               validation errors of the trained variants per epoch
    runs/<variant>/                                    the trained variants (checkpoints, history.json, ...)
    scores.json                                        the scores that are computed already
    mesh_videos/                                       videos of the main run, see below
    ablations.log                                      written by runpod/06_ablations.sh

The command also makes the body-surface videos of rmi.mesh_video from the weights of the main run
(ground truth | TransPose | Transformer, red where a body is away from the ground truth), before
anything else: --videos sets how many motions (default 3, 0 = none), --video-seconds their length.
They are no ablation; they are made here so that one command gives all the evidence. If they
fail, the ablations go on.

The command can be started again at any time: finished variants are skipped, an interrupted one
continues after its last finished epoch, a model that was scored before is not scored again
(scores.json keeps the result for a checkpoint file and a test set), and videos that are there
already are kept.

When variants still have to be trained, two things come before the long trainings:

* a trial of six training steps of a variant with an attention limit. Such a limit costs GPU
  memory in training (by estimate about 2 GB more than the main run at the default sizes; not
  measured). If the trial fails, it is repeated with the training data kept in main memory
  (train.data_device=cpu), which changes no result.
* the report of what is there already. The stage swap is then on disk before any training starts,
  and a problem in the scoring shows up before the long trainings do.
"""

import argparse
import collections
import csv
import dataclasses
import os
import shutil
import subprocess
import sys
import time

import torch

from . import layout, tp_bridge
from .evaluate import Scorer
from .infer import checkpoint_file, find_test_sets, load_model, load_test_set, parse_named, predict
from .models import (POSE_STAGES, CascadeBackbone, SeqStage, build_spec, check_transformer_formula, mix_backbone,
                     param_table)
from .settings import PROJECT_DIR, Config, add_common_args, load_config, settings_changes
from .utils import cpu_state_dict, fmt_time, get_device, load_json, log, save_json, torch_load

STUDY_ORDER = ('swap', 'order', 'span', 'depth')
LETTERS = collections.OrderedDict((('T', 'transformer'), ('L', 'lstm')))   # letter in a pattern -> main run
LETTER_TITLES = {'T': 'Transformer', 'L': 'LSTM'}
PATTERNS = ('TTT', 'TTL', 'TLT', 'LTT', 'TLL', 'LTL', 'LLT', 'LLL')     # the network in Pose-S1, S2 and S3
UNIMPORTANT = ('data_device', 'log_every', 'val_batch_size')            # settings that cannot change a result
HEAVY = ('span_local', 'span_self')                                     # variants that need more GPU memory to train
ANGULAR = 1                                                             # index of the angular error in layout.REPO_METRICS
SCORES_VERSION = 1                                                      # raise it when the scoring changes


# ---- the studies ---------------------------------------------------------------------------------

def order_label(model):
    return {'random': 'Positions with a random start', 'fixed': 'Positions from frame 0',
            'none': 'No frame positions'}.get(model['tf_positions'], str(model['tf_positions']))


def span_label(model):
    past, future = int(model['tf_past']), int(model['tf_future'])
    if past < 0 and future < 0:
        return 'All frames'
    if past == 0 and future == 0:
        return 'Own frame only'
    if past < 0:
        return 'Past frames only' if future == 0 else 'All past + %d future frames per layer' % future
    if future < 0:
        return '%d past + all future frames per layer' % past
    return '%d past + %d future frames per layer' % (past, future)


def depth_label(model):
    layers = [int(n) for n in model['tf_layers']]
    if len(set(layers)) == 1:
        return '%d layers' % layers[0]
    return '%s layers' % ' / '.join(str(n) for n in layers)


SWAP = {
    'title': 'Stage swap',
    'question': 'which pose stage gains from attention?',
    'notes': ['The letters give the network in Pose-S1 (leaf joints), Pose-S2 (all joints) and Pose-S3 (joint rotations):',
              'T = Transformer, L = LSTM. Every sub-network is trained on its own loss, and Pose-S2 / S3 are fed',
              'ground-truth joints with noise during training, so no stage was fitted to the output of another one. The',
              'stages of the two finished runs can therefore be put together without any new training. T · T · T and',
              'L · L · L are the Transformer and the LSTM of `results.md`. Only pose errors are reported: the',
              'translation heads were fitted to the joints of their own run.'],
}

# the trained studies: name of the run folder of each variant and the settings it changes (the
# settings of a study are always given in full, so they also hold when a reference is trained)
TRAINED = collections.OrderedDict((
    ('order', {
        'title': 'Frame order',
        'question': 'does the Transformer have to be told the order of the frames?',
        'label': order_label,
        'variants': (('order_none', ('model.tf_positions=none',)),
                     ('order_fixed', ('model.tf_positions=fixed',))),
        'notes': ['Sinusoidal frame positions are added to the input of every Transformer stage. With a random start they',
                  'begin at a random place in every training window, so a stage can use how far apart two frames are but',
                  'not where a frame lies in its window. From frame 0 they always begin at 0. Without positions a stage',
                  'gets no information about the order of the frames; attention alone cannot tell it.'],
    }),
    ('span', {
        'title': 'Attention span',
        'question': 'how much do the other frames add, and what does a model without look-ahead lose?',
        'label': span_label,
        'variants': (('span_self', ('model.tf_past=0', 'model.tf_future=0')),
                     ('span_local', ('model.tf_past=20', 'model.tf_future=5')),
                     ('span_past', ('model.tf_past=-1', 'model.tf_future=0'))),
        'notes': ['The limit holds in every encoder layer, so with N layers a stage is still influenced by frames up to N',
                  'times as far away (4 layers: 80 past and 20 future frames for the 20 + 5 variant). The three stages',
                  'follow one another, so for the pose it adds up again: a pose can depend on readings up to 240 frames',
                  'before and 60 frames after its own frame. "Own frame only" turns every pose stage into a network that',
                  'looks at one frame at a time. With "Past frames only" no pose depends on a later frame.'],
    }),
    ('depth', {
        'title': 'Depth at equal size',
        'question': 'do more layers or wider layers help?',
        'label': depth_label,
        'variants': (('depth_2', ('model.tf_layers=[2,2,2]', 'model.tf_ff=[0,0,0]')),
                     ('depth_6', ('model.tf_layers=[6,6,6]', 'model.tf_ff=[0,0,0]'))),
        'notes': ['The feed-forward width of every stage is solved so that the stage keeps the parameter count of the LSTM',
                  'stage it replaces. Only the split between depth and width changes.'],
    }),
))


def model_settings(config):
    """The model section of a saved settings dict, with defaults for settings added to the project later."""
    out = dict(Config().to_dict()['model'])
    out.update((config or {}).get('model', {}))
    return out


# ---- self-check ----------------------------------------------------------------------------------

@torch.no_grad()
def check_switches(cfg):
    """A quick check of what the ablations rely on, with small random networks on the CPU: the
    frame-order and attention-span switches of the Transformer stage, the equal-size depth variants
    and the stage swap. Raises AssertionError naming what is wrong; returns a one-line summary."""
    rng = torch.get_rng_state()
    try:
        torch.manual_seed(11)

        def stage(**kwargs):
            return SeqStage(12, 5, core='transformer', width=16, layers=2, heads=2, ff=24, dropout=0.0,
                            input_dropout=0.0, window=64, **kwargs).eval()

        # frame order
        x = torch.randn(2, 40, 12)
        order = torch.randperm(40)

        def order_effect(net):                               # how much the output depends on the order of the frames
            return float((net(x[:, order])[0] - net(x)[0][:, order]).abs().max())

        assert order_effect(stage(positions='none')) < 1e-4, 'without frame positions the frame order must not matter'
        for name in ('fixed', 'random'):
            assert order_effect(stage(positions=name)) > 1e-4, 'frame positions "%s" have no effect' % name
        still, moving = stage(positions='fixed').train(), stage(positions='random').train()
        assert float((still(x)[0] - still(x)[0]).abs().max()) < 1e-5, 'positions from frame 0 moved during training'
        first = moving(x)[0]
        shift = max(float((moving(x)[0] - first).abs().max()) for _ in range(4))
        assert shift > 1e-5, 'the random start of the positions does not change during training'

        # attention span: which outputs change when frame 20 of the input changes
        bumped = x.clone()
        bumped[:, 20] += 1.0

        def moved(net):
            return (net(bumped)[0] - net(x)[0]).abs().amax(dim=(0, 2)) > 1e-5

        for training in (False, True):                       # PyTorch computes attention by another route in training
            def span(**kwargs):
                return stage(positions='fixed', **kwargs).train(training)

            m = moved(span(past=0, future=0))
            assert bool(m[20]) and int(m.sum()) == 1, 'attention span "own frame only": another frame is used'
            m = moved(span(future=0))
            later, earlier = bool(m[21:].any()), bool(m[:20].any())
            assert bool(m[20]) and later and not earlier, 'attention span "past frames only": a later frame is used'
            m = moved(span(past=3, future=1))                # two layers: 6 frames back and 2 frames ahead in all
            outside = bool(m[:18].any()) or bool(m[27:].any())
            assert bool(m[20]) and not outside, 'attention span of 3 past + 1 future frames per layer reaches too far'
            assert int(moved(span()).sum()) > 9, 'without a limit the other frames must be used'
        motion = torch.randn(1, 150, 12)                     # longer than the window of 64 frames
        for kwargs in ({}, {'past': 3, 'future': 1}, {'positions': 'none'}):
            out = stage(**kwargs)(motion)[0]
            assert out.shape == (1, 150, 5) and bool(torch.isfinite(out).all()), 'a motion longer than the window'

        # the settings reach the stages
        window = int(cfg.train.seq_lens[0])
        spec = build_spec('transformer', dataclasses.replace(cfg.model, tf_positions='none', tf_past=20, tf_future=5),
                          window)
        assert all((spec[name]['positions'], spec[name]['past'], spec[name]['future']) == ('none', 20, 5)
                   for name in POSE_STAGES), 'the ablation settings do not reach the Transformer stages'

        # depth at equal size
        lstm = param_table(CascadeBackbone(build_spec('lstm', cfg.model, window)))
        worst = 0.0
        for layers in (2, 6):
            spec = build_spec('transformer', dataclasses.replace(cfg.model, tf_layers=[layers] * 3, tf_ff=[0, 0, 0]),
                              window)
            assert check_transformer_formula(spec), 'parameter formula of a %d-layer Transformer stage is off' % layers
            counts = param_table(CascadeBackbone(spec))
            off = max(abs(counts[name] - lstm[name]) / float(lstm[name]) for name in POSE_STAGES)
            assert off < 0.01, 'with %d layers a Transformer stage is %.1f %% away from the LSTM stage it replaces' % (
                layers, 100 * off)
            worst = max(worst, off)

        # stage swap
        nets = {'L': CascadeBackbone(build_spec('lstm', cfg.model, window)),
                'T': CascadeBackbone(build_spec('transformer', cfg.model, window))}
        sources = {letter: {'spec': net.spec, 'model': cpu_state_dict(net)} for letter, net in nets.items()}
        mixed = mix_backbone(sources, 'TLT').eval()
        kinds = [getattr(mixed, name).core for name in POSE_STAGES]
        assert kinds == ['transformer', 'lstm', 'transformer'], 'stage swap: wrong kind of stage'
        assert torch.equal(mixed.pose_s2.linear1.weight, nets['L'].pose_s2.linear1.weight), 'stage swap: Pose-S2'
        assert torch.equal(mixed.pose_s3.linear2.weight, nets['T'].pose_s3.linear2.weight), 'stage swap: Pose-S3'
        assert torch.equal(mixed.tran_b2.linear1.weight, nets['T'].tran_b2.linear1.weight), 'stage swap: translation heads'
        pose = mixed(torch.randn(1, 30, 72))[2]
        assert pose.shape == (1, 30, 90) and bool(torch.isfinite(pose).all()), 'stage swap: output'
        return ('frame order, attention span, depth at equal size (2 and 6 layers within %.2f %% of the LSTM stages) '
                'and stage swap work as intended' % (100 * worst))
    finally:
        torch.set_rng_state(rng)


# ---- training the variants -----------------------------------------------------------------------

def finished(run_dir):
    """True when rmi.train_backbone has completed all epochs of this run folder."""
    return os.path.isfile(os.path.join(run_dir, 'done.json'))


def epoch_seconds(run_dir):
    """Mean time of one epoch of a run (training steps and validation), or None."""
    try:
        history = load_json(os.path.join(run_dir, 'history.json'))
        return sum(float(item['seconds']) for item in history) / len(history)
    except Exception:
        return None


def variant_config(args, overrides):
    """The settings a variant is trained with: the settings file, then --set, then the variant's own."""
    clone = argparse.Namespace(**vars(args))
    clone.overrides = list(args.overrides or []) + list(overrides)
    return load_config(clone)


def check_run_folder(run_dir, name, overrides, args, write):
    """Stops when the folder of a variant holds a run that was made with other settings (the report
    would then mix two kinds of runs). ``write``: note the settings in a new folder."""
    wanted = variant_config(args, overrides).to_dict()
    note = os.path.join(run_dir, 'variant.json')
    if os.path.isfile(note):
        changes = settings_changes(load_json(note).get('settings'), wanted, ignore=UNIMPORTANT)
        if changes:
            raise SystemExit('%s holds a run that was made with other settings (%s).\nDelete that folder to train it '
                             'again, or keep it and write these ablations to another folder with --out.'
                             % (run_dir, '; '.join(changes)))
    elif write:
        save_json({'name': name, 'overrides': list(overrides),
                   'settings': {section: wanted[section] for section in ('model', 'train')}}, note)


def train_command(overrides, args, run_dir, extra=()):
    """The command that trains a Transformer variant in its own process (rmi.train_backbone)."""
    command = [sys.executable, '-m', 'rmi.train_backbone', '--backbone', 'transformer', '--run-dir', run_dir,
               '--resume', '--config', os.path.abspath(args.config), '--device', args.device]
    for key in ('work_dir', 'amass_dir', 'smpl_file', 'transpose_dir'):
        if getattr(args, key, None):
            command += ['--' + key.replace('_', '-'), getattr(args, key)]
    settings = list(args.overrides or []) + list(overrides) + list(extra)
    return command + (['--set'] + settings if settings else [])


def fits(overrides, args, runs_dir, extra=()):
    """A trial: six training steps of a variant at its real size, in a folder that is deleted again.
    True when they ran through (the variant fits on the GPU with these settings)."""
    folder = os.path.join(runs_dir, '_trial')
    shutil.rmtree(folder, ignore_errors=True)
    code = subprocess.call(train_command(overrides, args, folder, list(extra) + ['train.epochs=1',
                                                                                   'train.steps_per_epoch=6']),
                           cwd=PROJECT_DIR)
    shutil.rmtree(folder, ignore_errors=True)
    return code == 0


def train_variant(name, overrides, args, run_dir, position, extra=()):
    """Trains one variant; an interrupted one continues after its last finished epoch."""
    print('', flush=True)
    log('=================== training %s: %s ===================' % (position, name))
    code = subprocess.call(train_command(overrides, args, run_dir, extra), cwd=PROJECT_DIR)
    if code != 0 or not finished(run_dir):
        raise SystemExit('training "%s" stopped before it was finished (exit code %s); its messages are above.\n'
                         'Start the same command again to continue where it stopped.' % (name, code))


# ---- videos of the main run ----------------------------------------------------------------------

def make_mesh_videos(args, out_dir):
    """Body-surface videos of the main run (rmi.mesh_video: ground truth, TransPose and Transformer,
    red where a body is away from the ground truth), made in a process of their own and written to
    <out>/mesh_videos. Clips that are there already are kept. Returns the exit code of that process."""
    command = [sys.executable, '-m', 'rmi.mesh_video', '--out', os.path.join(out_dir, 'mesh_videos'),
               '--num-seqs', str(int(args.videos)), '--seconds', str(float(args.video_seconds)),
               '--checkpoint', args.checkpoint, '--config', os.path.abspath(args.config), '--device', args.device]
    for key in ('work_dir', 'amass_dir', 'smpl_file', 'transpose_dir'):
        if getattr(args, key, None):
            command += ['--' + key.replace('_', '-'), getattr(args, key)]
    if args.test_sets:
        command += ['--test-set'] + list(args.test_sets)
    if args.overrides:
        command += ['--set'] + list(args.overrides)
    return subprocess.call(command, cwd=PROJECT_DIR)


def mesh_video_clips(out_dir):
    """The clips in <out>/mesh_videos (listed in the mesh_videos.json of rmi.mesh_video), for the report."""
    try:
        index = load_json(os.path.join(out_dir, 'mesh_videos', 'mesh_videos.json'))
        return [{'video': clip['video'], 'image': clip['image'], 'motion': clip['motion'], 'models': clip['models']}
                for _, clip in sorted(index['clips'].items())]
    except Exception:
        return []


# ---- scoring -------------------------------------------------------------------------------------

def file_stamp(path):
    """Path, size and time of a file: changes whenever the file is written again."""
    info = os.stat(path)
    return '%s %d %d' % (os.path.abspath(path), info.st_size, info.st_mtime_ns)


def row_stamp(record, files, checkpoint):
    """Identifies the weights of a row, for scores.json."""
    if record['how'] == 'mix':
        used = ' + '.join(file_stamp(files[letter]) for letter in sorted(set(record['pattern'])))
        return 'stages %s of %s' % (record['pattern'], used)
    return file_stamp(checkpoint_file(record['path'], checkpoint))


def load_scores(path):
    """scores.json: {weights | test set | mode: result} of the rows that were scored before."""
    try:
        scores = load_json(path)
    except Exception:
        return {}
    return scores if isinstance(scores, dict) else {}


def usable(result, motions):
    """True when a stored result has every error measure and one entry per test motion."""
    return (isinstance(result, dict) and isinstance(result.get('metrics'), dict)
            and all(name in result['metrics'] for name in layout.REPO_METRICS)
            and len(result.get('per_sequence') or []) == motions)


def load_sets(tp, test_sets, max_seqs, max_frames):
    """The test motions, prepared once: normalised IMU input and true pose of every motion."""
    data = collections.OrderedDict()
    for set_name, set_path in test_sets.items():
        inputs, targets, names = [], [], []
        for seq in load_test_set(set_path, max_seqs, max_frames):
            x = tp.utils.normalize_and_concat(seq['acc'], seq['ori'])
            if not torch.isfinite(x).all():
                log('skipping "%s": the sensor data contains NaN' % seq['name'])
                continue
            inputs.append(x)
            targets.append(tp.art.math.axis_angle_to_rotation_matrix(seq['pose']).view(-1, 24, 3, 3))
            names.append(seq['name'])
        if not inputs:
            log('WARNING: test set "%s" has no usable motion' % set_name)
            continue
        file = set_path if os.path.isfile(set_path) else os.path.join(set_path, 'test.pt')
        data[set_name] = {'path': set_path, 'inputs': inputs, 'targets': targets, 'names': names,
                          'frames': sum(x.shape[0] for x in inputs),
                          'stamp': '%s motions %d frames %d' % (file_stamp(file), max_seqs, max_frames)}
        log('test set "%s": %d motions, %d frames' % (set_name, len(inputs), data[set_name]['frames']))
    return data


def load_row(tp, key, record, sources, files, checkpoint, device):
    """Loads the model of one row. Returns a dict with net, params, spec, config, epoch,
    trained_epochs, source and run_dir (the folder of its training run, None for mixed stages)."""
    if record['how'] == 'mix':
        pattern = record['pattern']
        model = mix_backbone(sources, pattern).to(device).eval()
        row = {'net': tp_bridge.wrap_for_repo(tp, model), 'params': param_table(model), 'spec': model.spec,
               'config': sources[pattern[0]].get('config'), 'epoch': None, 'trained_epochs': None, 'run_dir': None,
               'source': 'stages of the main runs: ' + ' / '.join(LETTERS[letter] for letter in pattern)}
        if len(set(pattern)) > 1:
            return row
        row['epoch'], row['source'] = sources[pattern[0]].get('epoch'), files[pattern[0]]    # a whole main run
        row['run_dir'] = os.path.dirname(files[pattern[0]])
    else:
        row = load_model(tp, key, record['path'], checkpoint, device)
        row['run_dir'] = record['path']
    history = os.path.join(row['run_dir'], 'history.json')
    if os.path.isfile(history):
        row['trained_epochs'] = len(load_json(history))
    return row


def score(net, data, mode, scorer, device):
    """One model on one test set, as in rmi.evaluate: for every error measure the mean over the
    motions of the per-motion mean / standard deviation, and the per-motion means."""
    errors = torch.stack([scorer(predict(net, x.to(device), mode)[0], pose_t)
                          for x, pose_t in zip(data['inputs'], data['targets'])])      # [motions, 5, 2]
    mean = errors.mean(dim=0)
    return {'metrics': collections.OrderedDict((name, [float(mean[k, 0]), float(mean[k, 1])])
                                               for k, name in enumerate(layout.REPO_METRICS)),
            'per_sequence': errors[:, :, 0].tolist()}


# ---- report --------------------------------------------------------------------------------------

def build_studies(report, studies, baseline_key, configs, sources):
    """Fills report['studies'] with the studies that have something to compare among the scored rows."""
    models = report['models']
    if 'swap' in studies and 'TTT' in models:
        labels = {pattern: ' · '.join(pattern) for pattern in PATTERNS}
        labels['transpose'] = 'TransPose'
        notes = list(SWAP['notes'])
        other = sorted({str((sources[letter].get('config') or {}).get('train', {}).get('stage_inputs', 'gt_noise'))
                        for letter in sources} - {'gt_noise'})
        if other:
            notes += ['', '**Careful:** these runs were trained with `train.stage_inputs = %s`: each stage was fitted to'
                      % ', '.join(other), 'the output of the stage before it in its own run, so a swapped stage sees '
                      'joints it was not trained on.']
        report['studies']['swap'] = {'title': SWAP['title'], 'question': SWAP['question'], 'notes': notes,
                                     'baseline': 'TTT', 'labels': labels,
                                     'rows': [key for key in PATTERNS + ('transpose',) if key in models]}
    for study in studies:
        if study not in TRAINED:
            continue
        info = TRAINED[study]
        rows = [key for key in [baseline_key] + [name for name, _ in info['variants']] if key in models]
        if baseline_key not in models or len(rows) < 2:
            log('study "%s": nothing to compare yet (no variant of it is trained)' % study)
            continue
        for key in rows[1:]:
            models[key]['changes'] = settings_changes(configs[baseline_key], configs[key], ignore=UNIMPORTANT)
        report['studies'][study] = {'title': info['title'], 'question': info['question'], 'notes': list(info['notes']),
                                    'baseline': baseline_key, 'rows': rows,
                                    'labels': {key: info['label'](model_settings(configs[key])) for key in rows}}


def cell(pair):
    return '%.2f (± %.2f)' % (pair[0], pair[1])


def table(header, rows, text_columns):
    lines = ['| ' + ' | '.join(header) + ' |',
             '|' + '---|' * text_columns + '---:|' * (len(header) - text_columns)]
    return lines + ['| ' + ' | '.join(row) + ' |' for row in rows]


def better_on(row, base):
    """On how many motions a row has a lower angular error than the current design: 'k / n'."""
    if not row or not base or row is base:
        return '-'
    mine, theirs = row['per_sequence'], base['per_sequence']
    if not mine or len(mine) != len(theirs):
        return '-'
    return '%d / %d' % (sum(1 for a, b in zip(mine, theirs) if a[ANGULAR] < b[ANGULAR]), len(mine))


def row_title(study, key):
    return study['labels'][key] + (' (current design)' if key == study['baseline'] else '')


def write_markdown(report, path):
    metrics = list(report['metric_names'])
    models = report['models']
    base = report['baseline']
    lines = ['# Ablations of the Transformer pose stages', '',
             'Every study changes one thing in the Transformer backbone and leaves the rest as it is. The rows are scored',
             'like `results.md`: by the evaluation code of the TransPose repository (`evaluate.PoseEvaluator`, commit',
             '`%s`), run on each model through the repository\'s own %s. Values are mean (± standard deviation);'
             % (report['repo_commit'][:12], ' / '.join('`forward_%s`' % mode for mode in report['modes'])),
             'lower is better. Checkpoint used: `%s`.' % report['checkpoint'], '',
             '"Better on" counts the test motions on which a row has a lower angular error than the current design.', '']
    if report['missing']:
        lines += ['**Interim report.** Not trained yet, and therefore missing below: %s.'
                  % ', '.join('`%s`' % name for name in report['missing']), '']
    if base['key'] == 'TTT':
        lines += ['The current design is the Transformer of the main run (`%s`).' % base['run'], '']
    else:
        lines += ['The ablations were started with other settings than the main Transformer run, so the current design was',
                  'trained again with them (`%s`). The differences: %s.' % (base['run'], '; '.join(base['reason'])), '']
    if 'transpose' in models and 'LLL' in models:
        lines += ['Every row is a single training run. TransPose and L · L · L in the stage swap are the same network,',
                  'trained twice (once through the repository\'s class, once through this project\'s), so the gap between',
                  'those two rows shows how much two runs differ by chance. A difference of that size is not a finding.', '']
    else:
        lines += ['Every row is a single training run, so a small difference can be chance.', '']

    for number, (study_key, study) in enumerate(report['studies'].items(), 1):
        lines += ['## %d. %s: %s' % (number, study['title'], study['question']), '']
        lines += list(study['notes']) + ['']
        for set_name, entry in report['test_sets'].items():
            for mode in report['modes']:
                keys = [key for key in study['rows'] if mode in entry['results'].get(key, {})]
                if not keys:
                    continue
                reference = entry['results'].get(study['baseline'], {}).get(mode)
                lines += ['### %s, %s inference (%d motions%s)' % (
                    set_name, mode, entry['sequences'],
                    ', shortened by --max-seqs / --max-frames' if entry['shortened'] else ''), '']
                rows = []
                for key in keys:
                    result = entry['results'][key][mode]
                    numbers = [cell(result['metrics'][name]) for name in metrics] + [better_on(result, reference)]
                    if study_key == 'swap':
                        stages = [LETTER_TITLES[letter] for letter in key] if key in PATTERNS else ['LSTM'] * 3
                        rows.append([row_title(study, key)] + stages + numbers)
                    else:
                        extra = []
                        if study_key == 'depth':
                            widths = models[key].get('feed_forward')
                            extra = [' / '.join(str(w) for w in widths) if widths else '-']
                        rows.append([row_title(study, key), '{:,}'.format(models[key]['params']['pose'])]
                                    + extra + numbers)
                if study_key == 'swap':
                    lines += table(['Row', 'Pose-S1', 'Pose-S2', 'Pose-S3'] + metrics + ['Better on'], rows, 4)
                elif study_key == 'depth':
                    lines += table(['Variant', 'Parameters of the pose stages', 'Feed-forward width (S1 / S2 / S3)']
                                   + metrics + ['Better on'], rows, 1)
                else:
                    lines += table(['Variant', 'Parameters of the pose stages'] + metrics + ['Better on'], rows, 1)
                lines.append('')
        if study_key != 'swap':
            lines += ['What was trained:', '']
            for key in study['rows']:
                info = models[key]
                changed = 'the reference' if key == study['baseline'] else '; '.join(info.get('changes') or [])
                used = 'epoch %s of %s used' % (info['epoch'], info['trained_epochs']) if info.get('epoch') else ''
                lines.append('- **%s**: %s' % (row_title(study, key),
                                               ', '.join(part for part in (changed or 'no setting changed', used) if part)))
            lines.append('')
    clips = report.get('mesh_videos') or []
    if clips:
        lines += ['## Videos of the main run', '',
                  'The ground truth and the backbones of the main run as body surfaces, side by side. A body is gray where',
                  'it lies on the ground truth and turns red with the distance from it. These are the trained backbones of',
                  '`results.md`, not an ablation. The mesh error is the mean over the surface and over the clip.', '']
        rows = [[clip['motion'], '`mesh_videos/%s`' % clip['video'],
                 ', '.join('%s %.1f cm' % (m['label'], m['mesh_error_cm']) for m in clip['models'])] for clip in clips]
        lines += table(['Motion', 'Video', 'Mesh error in the clip'], rows, 3) + ['']
    lines += ['## Files', '',
              '- `charts/ablation_<study>_<test set>_<mode>.png`: the tables above as charts',
              '- `charts/ablation_<study>_training.png`: validation errors of the trained variants per epoch',
              '- `runs/<variant>/`: the trained variants (`best.pt`, `last.pt`, `history.json`, `params.json`)',
              '- `ablations.json`, `ablations.csv`: the numbers; the json also holds the error of every single test motion']
    if clips:
        lines.append('- `mesh_videos/`: the videos above, one picture per video (`.png`) and `mesh_videos.json`')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def write_csv(report, path):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['study', 'test_set', 'mode', 'row', 'label', 'metric', 'mean', 'std'])
        for study_key, study in report['studies'].items():
            for set_name, entry in report['test_sets'].items():
                for key in study['rows']:
                    for mode, result in entry['results'].get(key, {}).items():
                        for metric, (mean, std) in result['metrics'].items():
                            writer.writerow([study_key, set_name, mode, key, row_title(study, key), metric,
                                             '%.6f' % mean, '%.6f' % std])


# ---- main ----------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Ablations of the Transformer pose stages (run after the main '
                                                 'pipeline has finished).')
    add_common_args(parser)
    parser.add_argument('--studies', nargs='*', default=list(STUDY_ORDER), choices=STUDY_ORDER,
                        help='swap needs no training; order, span and depth train 2, 3 and 2 Transformer variants')
    parser.add_argument('--no-train', action='store_true', help='train nothing: report what is there already')
    parser.add_argument('--checkpoint', default='best', choices=['best', 'last'])
    parser.add_argument('--test-set', dest='test_sets', nargs='*', default=None, metavar='NAME=PATH',
                        help='folders with a test.pt in TransPose\'s format (default: <WORK_DIR>/data/test/*)')
    parser.add_argument('--modes', nargs='*', default=['offline'], choices=['offline', 'online'],
                        help='online feeds one frame at a time and takes much longer')
    parser.add_argument('--max-seqs', type=int, default=0, help='only this many motions per test set (0 = all)')
    parser.add_argument('--max-frames', type=int, default=0, help='only the first frames of each motion (0 = all)')
    parser.add_argument('--out', default=None, help='default: <WORK_DIR>/ablations')
    parser.add_argument('--videos', type=int, default=3,
                        help='body-surface videos of the main run (ground truth, TransPose, Transformer; red where a '
                             'body is away from the ground truth): this many motions, 0 = none')
    parser.add_argument('--video-seconds', type=float, default=10.0, help='length of each of these videos')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--eval-device', default='cpu', choices=['cpu', 'cuda'],
                        help='where the evaluator builds the body meshes; cpu is the repository\'s own setting')
    args = parser.parse_args()
    cfg = load_config(args)
    device = get_device(args.device)
    out_dir = os.path.abspath(args.out or os.path.join(cfg.paths.work_dir, 'ablations'))
    runs_dir = os.path.join(out_dir, 'runs')
    os.makedirs(out_dir, exist_ok=True)
    studies = [study for study in STUDY_ORDER if study in args.studies]
    if not studies:
        raise SystemExit('no study selected: --studies takes any of %s' % ' '.join(STUDY_ORDER))
    trained = [study for study in studies if study in TRAINED]
    modes = list(dict.fromkeys(args.modes)) or ['offline']
    log('ablation studies: %s. Everything is written to %s' % (', '.join(studies), out_dir))
    log('self-check: ' + check_switches(cfg))

    # ---- the finished main runs ----------------------------------------------------------
    main_runs = {kind: os.path.join(cfg.paths.runs_dir, kind) for kind in layout.BACKBONES}
    sources, files = {}, {}
    for letter, kind in LETTERS.items():
        if letter == 'L' and 'swap' not in studies:
            continue
        file = checkpoint_file(main_runs[kind], args.checkpoint)
        if file is None or not finished(main_runs[kind]):
            raise SystemExit('the %s run in %s is not finished. The ablations build on the main pipeline: let '
                             'runpod/run_all.sh finish first.' % (layout.BACKBONE_LABELS[kind], main_runs[kind]))
        sources[letter], files[letter] = torch_load(file), file
        if sources[letter].get('backbone') != kind:
            raise SystemExit('%s holds a "%s" run, not "%s"' % (file, sources[letter].get('backbone'), kind))
    test_sets = parse_named(args.test_sets) if args.test_sets else find_test_sets(cfg)
    if not test_sets:
        raise SystemExit('no test set in %s - run runpod/01_preprocess.sh first' % os.path.join(cfg.paths.data_dir, 'test'))

    # ---- the reference of the trained studies, and what has to be trained -----------------
    baseline_key, reason, jobs = 'TTT', [], []
    if trained:
        reason = settings_changes(sources['T'].get('config'), cfg.to_dict(), ignore=UNIMPORTANT)
        if reason:
            baseline_key = 'baseline'
            jobs.append(('baseline', ()))
            log('the settings of this command differ from the main Transformer run: %s' % '; '.join(reason))
            log('so a reference with these settings is trained as well ("baseline")')
        else:
            log('reference of the trained studies: the Transformer of the main run')
        for study in trained:
            jobs += list(TRAINED[study]['variants'])
    for name, overrides in jobs:
        check_run_folder(os.path.join(runs_dir, name), name, overrides, args, write=not args.no_train)

    # ---- videos of the main run: they need no ablation, so they come before the long part ---
    if args.videos > 0:
        log('first the videos of the main run (body surfaces: ground truth, TransPose, Transformer); this takes '
            'some minutes')
        if make_mesh_videos(args, out_dir) != 0:
            log('WARNING: the videos could not be made (the messages are above). The ablations go on without them; '
                'runpod/05b_mesh_videos.sh makes them alone')

    if not args.no_train:
        todo = [(name, overrides) for name, overrides in jobs if not finished(os.path.join(runs_dir, name))]
        if todo:
            log('%d of %d variants still have to be trained: %s' % (len(todo), len(jobs),
                                                                    ', '.join(name for name, _ in todo)))
            seconds = epoch_seconds(main_runs['transformer'])
            if seconds:
                log('one epoch of the main Transformer run took %s: expect roughly %s for them (%d epochs each)' % (
                    fmt_time(seconds), fmt_time(seconds * int(cfg.train.epochs) * len(todo)), int(cfg.train.epochs)))
            # A limit on the attention span costs GPU memory in training (PyTorch keeps a copy of the
            # limit for every layer and window). Whether such a variant fits is tried now, not hours later.
            heavy = next((job for job in todo if job[0] in HEAVY), None)
            off_gpu = []
            if heavy:
                log('first a trial of six training steps of "%s": a limit on the attention span needs more GPU '
                    'memory than the main run' % heavy[0])
                if not fits(heavy[1], args, runs_dir):
                    off_gpu = ['train.data_device=cpu']
                    if str(cfg.train.data_device) == 'cpu' or not fits(heavy[1], args, runs_dir, off_gpu):
                        raise SystemExit('the trial of "%s" failed (its messages are above), so nothing was trained. If '
                                         'the GPU ran out of memory, leave this study out, for example with\n'
                                         '    --studies swap order depth' % heavy[0])
                    log('the trial ran through with the training data kept in main memory (train.data_device=cpu). '
                        'The variants with an attention limit are trained that way: it changes no result')
                else:
                    log('the trial ran through')
            log('next the report of what is there already; the trainings start after it')
            interim = [sys.executable, '-m', 'rmi.ablations'] + sys.argv[1:] + ['--no-train', '--videos', '0']
            code = subprocess.call(interim, cwd=PROJECT_DIR)
            if code != 0:
                raise SystemExit('the report could not be written (its messages are above), so no training was started')
            for i, (name, overrides) in enumerate(todo):
                train_variant(name, overrides, args, os.path.join(runs_dir, name), '%d of %d' % (i + 1, len(todo)),
                              off_gpu if name in HEAVY else ())

    # ---- the rows to score ---------------------------------------------------------------
    records, missing = collections.OrderedDict(), []
    if 'swap' in studies:
        for pattern in PATTERNS:
            records[pattern] = {'how': 'mix', 'pattern': pattern, 'slot': None,
                                'role': 'current' if pattern == 'TTT' else 'lstm' if pattern == 'LLL' else 'mixed'}
        if checkpoint_file(main_runs['transpose'], args.checkpoint):
            records['transpose'] = {'how': 'run', 'path': main_runs['transpose'], 'role': 'transpose', 'slot': None}
    if trained:
        if baseline_key == 'TTT':
            records.setdefault('TTT', {'how': 'mix', 'pattern': 'TTT', 'role': 'current', 'slot': None})
        elif finished(os.path.join(runs_dir, 'baseline')):
            records['baseline'] = {'how': 'run', 'path': os.path.join(runs_dir, 'baseline'), 'role': 'current',
                                   'slot': None}
        else:
            missing.append('baseline')
        for study in trained:
            for slot, (name, _) in enumerate(TRAINED[study]['variants']):
                if finished(os.path.join(runs_dir, name)):
                    records[name] = {'how': 'run', 'path': os.path.join(runs_dir, name), 'role': 'variant', 'slot': slot}
                else:
                    missing.append(name)
    if missing:
        log('not trained yet, so left out of the report: %s' % ', '.join(missing))
    if not records:
        log('nothing to report yet')
        return

    # ---- scoring -------------------------------------------------------------------------
    tp = tp_bridge.load_from_cfg(cfg)
    commit = tp_bridge.repo_commit(tp)
    log('TransPose repository: %s (commit %s)' % (tp.dir, commit[:12]))
    data = load_sets(tp, test_sets, args.max_seqs, args.max_frames)
    if not data:
        raise SystemExit('nothing to score: no usable test motion')
    scorer = Scorer(tp, torch.device(args.eval_device if torch.cuda.is_available() else 'cpu'))
    report = {'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'repo_commit': commit, 'checkpoint': args.checkpoint,
              'modes': modes, 'metric_names': list(layout.REPO_METRICS), 'missing': missing,
              'baseline': {'key': baseline_key, 'reason': reason,
                           'run': main_runs['transformer'] if baseline_key == 'TTT' else os.path.join(runs_dir, 'baseline')},
              'models': collections.OrderedDict(), 'studies': collections.OrderedDict(),
              'test_sets': collections.OrderedDict()}
    for set_name, d in data.items():
        report['test_sets'][set_name] = {'path': d['path'], 'sequences': len(d['inputs']), 'frames': d['frames'],
                                         'names': d['names'], 'shortened': bool(args.max_seqs or args.max_frames),
                                         'results': collections.OrderedDict()}
    scores_file = os.path.join(out_dir, 'scores.json')
    scores = load_scores(scores_file)
    configs = {}
    for i, (key, record) in enumerate(records.items()):
        m = load_row(tp, key, record, sources, files, args.checkpoint, device)
        configs[key] = m.get('config')
        spec = m.get('spec') or {}
        widths = [spec[name].get('ff') for name in POSE_STAGES if spec.get(name, {}).get('core') == 'transformer']
        report['models'][key] = {'role': record['role'], 'slot': record['slot'], 'params': m['params'],
                                 'epoch': m.get('epoch'), 'trained_epochs': m.get('trained_epochs'),
                                 'source': m.get('source'), 'run_dir': m.get('run_dir'),
                                 'feed_forward': widths if len(widths) == len(POSE_STAGES) else None, 'changes': []}
        weights = row_stamp(record, files, args.checkpoint)
        for set_name, d in data.items():
            for mode in modes:
                entry_key = ' | '.join(('v%d' % SCORES_VERSION, weights, d['stamp'], mode))
                result, how = scores.get(entry_key), 'scored earlier'
                if not usable(result, len(d['inputs'])):
                    started = time.time()
                    result = score(m['net'], d, mode, scorer, device)
                    scores[entry_key] = result
                    save_json(scores, scores_file)
                    how = '%.0f s' % (time.time() - started)
                report['test_sets'][set_name]['results'].setdefault(key, collections.OrderedDict())[mode] = result
                log('%2d / %d  %-12s %s, %s: %s  (%s)' % (
                    i + 1, len(records), key, set_name, mode,
                    ', '.join('%s %.2f' % (name.split(' Error')[0], result['metrics'][name][0])
                              for name in layout.REPO_METRICS), how))
        del m
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    # ---- report --------------------------------------------------------------------------
    build_studies(report, studies, baseline_key, configs, sources)
    if not report['studies']:
        log('nothing to report yet')
        return
    report['mesh_videos'] = mesh_video_clips(out_dir)
    save_json(report, os.path.join(out_dir, 'ablations.json'))
    write_markdown(report, os.path.join(out_dir, 'ablations.md'))
    write_csv(report, os.path.join(out_dir, 'ablations.csv'))
    print('', flush=True)
    with open(os.path.join(out_dir, 'ablations.md'), 'r', encoding='utf-8') as f:
        print(f.read(), flush=True)
    log('wrote ablations.md, ablations.json and ablations.csv to %s' % out_dir)

    from . import visualize                                  # imported late: it needs matplotlib
    charts_dir = os.path.join(out_dir, 'charts')
    os.makedirs(charts_dir, exist_ok=True)
    for path in visualize.plot_ablations(report, charts_dir):
        log('wrote %s' % path)


if __name__ == '__main__':
    main()
