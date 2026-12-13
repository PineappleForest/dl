"""Charts and videos that compare the three backbones.

    python -m rmi.visualize                              (runpod/05_visualize.sh)

Written to <WORK_DIR>/vis (everything is rendered off-screen, no display needed):

    metrics_<test set>_<mode>.png     the five error measures of TransPose's evaluator, one panel each
    training_validation.png           validation errors per epoch
    training_loss.png                 training loss of each sub-network per epoch
    gru_repair.png                    GRU repair vs. holding the last reading, by outage age
    outage_<test set>_<mode>.png      pose errors inside sensor outages: complete readings, last reading
                                      held, GRU repair - for every backbone
    outage_length_<test set>_<mode>.png   the same, against the length of the outage
    motion_<test set>_<n>.mp4         ground truth | TransPose | Transformer | LSTM, side by side
    trajectory_<test set>_<n>.png     root trajectory seen from above

Colours are fixed per backbone in every chart and video: TransPose blue, Transformer orange,
LSTM aqua; the ground truth is gray. In the outage charts the colour stands for the input a
backbone gets instead: complete readings dark gray, last reading held gray, GRU repair violet.

``plot_ablations`` draws the charts of rmi.ablations (written to <WORK_DIR>/ablations/charts by
runpod/06_ablations.sh): the current Transformer design orange, every trained variant in a colour
of its own, rows put together from the stages of two runs gray.
"""

import argparse
import collections
import math
import os
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
import numpy as np                                                   # noqa: E402
import torch                                                         # noqa: E402
from matplotlib import animation                                     # noqa: E402
from matplotlib.colors import to_rgb                                 # noqa: E402
from matplotlib.lines import Line2D                                  # noqa: E402
from matplotlib.patches import Patch, PathPatch                      # noqa: E402
from matplotlib.path import Path                                     # noqa: E402
from matplotlib.ticker import MaxNLocator                            # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection   # noqa: E402

from . import layout                                                 # noqa: E402
from .infer import default_runs, find_test_sets, load_test_set, parse_named   # noqa: E402
from .settings import add_common_args, load_config                   # noqa: E402
from .utils import get_device, load_json, log                        # noqa: E402

# ---- look -------------------------------------------------------------------------------------
INK, MUTED, GRID, AXIS, SURFACE = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#ffffff'
SERIES = {'transpose': '#257de0', 'transformer': '#f47230', 'lstm': '#00b894'}     # fixed colour per backbone
EXTRA_SERIES = ['#f2a600', '#ee7fac', '#008a17', '#ec4647']                        # further models, in this order
REFERENCE = '#8c8c8c'                                                              # ground truth / baseline
GHOST = '#c9c9c9'                                                                  # ground truth drawn behind a model
GRU_COLOR = '#6a4ce2'
COMPLETE_COLOR = '#4d4d4d'                                                         # a backbone fed complete readings
# the inputs of the outage evaluation: (key in outage.json, name, colour), in the order they are drawn
OUTAGE_SERIES = (('complete', 'Complete readings', COMPLETE_COLOR), ('hold', 'Last reading held', REFERENCE),
                 ('gru', 'GRU repair', GRU_COLOR))
OUTAGE_CURVES = ('Angular Error (deg)', 'Positional Error (cm)')                   # measures drawn against outage length
# ablation charts: a whole backbone keeps its colour, every trained variant of a study gets one of its own (the
# same in the bar chart and in the training curves), rows put together from the stages of two runs are gray
ABLATION_BACKBONES = {'current': ('Current design', SERIES['transformer']),
                      'lstm': ('LSTM in all three stages', SERIES['lstm']),
                      'transpose': ('TransPose', SERIES['transpose'])}
ABLATION_VARIANTS = ('#ee7fac', '#008a17', GRU_COLOR, '#f2a600')                   # by the variant's place in its study
ABLATION_CURVES = (('pose_deg', 'Joint rotation error (deg)'), ('joint_cm', 'Joint position error (cm)'),
                   ('leaf_cm', 'Leaf-joint position error (cm)'), ('vel_cm_s', 'Root velocity error (cm/s)'))
RADIUS_IN = 0.042                                                                  # rounded bar end (inches)

BONE_CHILD = np.array([i for i, p in enumerate(layout.SMPL_PARENTS) if p >= 0])
BONE_PARENT = np.array([p for p in layout.SMPL_PARENTS if p >= 0])
UNPREDICTED_JOINTS = [j for j in layout.IGNORED_JOINTS if j != 0]                   # wrists, hands, ankles, feet


def assign_colors(kinds):
    """kinds: ordered dict name -> backbone kind. The colour follows the backbone, not its position."""
    colors, extra = {}, list(EXTRA_SERIES)
    for name, kind in kinds.items():
        if kind in SERIES and SERIES[kind] not in colors.values():
            colors[name] = SERIES[kind]
        else:
            colors[name] = extra.pop(0) if extra else REFERENCE
    return colors


def new_figure(width, height, dpi=150):
    fig = plt.figure(figsize=(width, height), dpi=dpi)
    fig.patch.set_facecolor(SURFACE)
    return fig


def style_axes(ax, grid_axis='y'):
    ax.set_facecolor(SURFACE)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8, linestyle='-')
    ax.set_axisbelow(True)


def heading(fig, title, subtitle):
    width, height = fig.get_figwidth(), fig.get_figheight()
    fig.text(0.25 / width, 1.0 - 0.16 / height, title, ha='left', va='top', fontsize=12.5, fontweight='bold', color=INK)
    fig.text(0.25 / width, 1.0 - 0.45 / height, subtitle, ha='left', va='top', fontsize=9.5, color=MUTED)


def legend(fig, handles, columns, below=False):
    """Legend in the top right corner, or (narrow figures) in a row below the subtitle."""
    width, height = fig.get_figwidth(), fig.get_figheight()
    if below:
        where = dict(loc='upper left', bbox_to_anchor=(0.12 / width, 1.0 - 0.66 / height))
    else:
        where = dict(loc='upper right', bbox_to_anchor=(1.0 - 0.2 / width, 1.0 - 0.08 / height))
    box = fig.legend(handles=handles, ncol=columns, frameon=False, fontsize=9, handlelength=1.3, columnspacing=1.4,
                     **where)
    for text in box.get_texts():
        text.set_color(MUTED)


def rounded_bar(ax, y, value, height, rx, ry, color):
    """Horizontal bar from 0 to ``value``: square at the baseline, rounded at the data end."""
    rx, ry = min(rx, value), min(ry, height / 2.0)
    y0, y1 = y - height / 2.0, y + height / 2.0
    verts = [(0, y0), (value - rx, y0), (value, y0), (value, y0 + ry), (value, y1 - ry), (value, y1),
             (value - rx, y1), (0, y1), (0, y0)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3,
             Path.LINETO, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, edgecolor='none', linewidth=0))


def file_name(text):
    return ''.join(c if c.isalnum() or c in '-_.' else '_' for c in text)


# ---- charts -----------------------------------------------------------------------------------

def plot_metrics(results, out_dir):
    """Small multiples: one panel per error measure, one bar per backbone."""
    written = []
    colors = assign_colors(collections.OrderedDict((name, m['kind']) for name, m in results['models'].items()))
    labels = {name: m['label'] for name, m in results['models'].items()}
    metrics = results['metric_names']
    pitch, thick, panel, gap = 0.34, 0.16, 2.35, 0.4          # inches
    top, bottom, right = 1.15, 0.45, 0.3
    for set_name, entry in results['test_sets'].items():
        for mode in results['modes']:
            names = [name for name in results['models'] if mode in entry['results'].get(name, {})]
            if not names:
                continue
            n = len(names)
            left = 0.3 + 0.085 * max(len(labels[name]) for name in names)
            width = left + len(metrics) * panel + (len(metrics) - 1) * gap + right
            height = top + n * pitch + bottom
            fig = new_figure(width, height)
            for k, metric in enumerate(metrics):
                ax = fig.add_axes([(left + k * (panel + gap)) / width, bottom / height, panel / width,
                                   n * pitch / height])
                values = [entry['results'][name][mode]['metrics'][metric][0] for name in names]
                finite = [v for v in values if v == v and v > 0]
                xmax = 1.3 * max(finite) if finite else 1.0
                style_axes(ax, grid_axis='x')
                ax.spines['bottom'].set_visible(False)
                ax.set_xlim(0, xmax)
                ax.set_ylim(-0.5, n - 0.5)
                for i, (name, value) in enumerate(zip(names, values)):
                    y = n - 1 - i
                    if value == value and value > 0:
                        rounded_bar(ax, y, value, thick / pitch, RADIUS_IN * xmax / panel, RADIUS_IN / pitch, colors[name])
                        ax.text(value + 0.025 * xmax, y, '%.2f' % value, va='center', ha='left', fontsize=9, color=INK)
                    else:
                        ax.text(0.025 * xmax, y, 'n/a', va='center', ha='left', fontsize=9, color=MUTED)
                ax.set_yticks(range(n))
                ax.set_yticklabels([labels[name] for name in reversed(names)] if k == 0 else [''] * n)
                for tick in ax.get_yticklabels():
                    tick.set_color(INK)
                ax.xaxis.set_major_locator(MaxNLocator(4))
                ax.set_title(metric, loc='left', fontsize=10, color=INK, pad=6)
            heading(fig, '%s: %s inference' % (set_name, mode),
                    'Mean over %d motions, scored by the evaluator of the TransPose repository. Lower is better.'
                    % entry['sequences'])
            legend(fig, [Patch(facecolor=colors[name], edgecolor='none', label=labels[name]) for name in names], n)
            path = os.path.join(out_dir, 'metrics_%s_%s.png' % (file_name(set_name), mode))
            fig.savefig(path, dpi=150, facecolor=SURFACE)
            plt.close(fig)
            written.append(path)
    return written


def plot_curves(histories, labels, colors, panels, section, title, subtitle, path, log_y=False):
    """One panel per quantity, one line per backbone, over the epochs."""
    series = collections.OrderedDict()
    for key, _ in panels:
        for run, history in histories.items():
            points = [(h['epoch'], h.get(section, {}).get(key)) for h in history]
            points = [(x, y) for x, y in points if y is not None and y == y and (y > 0 or not log_y)]
            if points:
                series.setdefault(key, []).append((run, points))
    shown = [(key, name) for key, name in panels if key in series]
    if not shown:
        return None
    fig = new_figure(3.2 * len(shown) + 0.5, 3.7)
    for k, (key, name) in enumerate(shown):
        ax = fig.add_subplot(1, len(shown), k + 1)
        style_axes(ax, grid_axis='y')
        for run, points in series[key]:
            xs, ys = zip(*points)
            ax.plot(xs, ys, color=colors[run], linewidth=2.0, solid_capstyle='round', solid_joinstyle='round',
                    marker='o' if len(xs) == 1 else None, markersize=5)
        if log_y:
            ax.set_yscale('log')
        ax.set_title(name, loc='left', fontsize=10, color=INK, pad=6)
        ax.set_xlabel('epoch', fontsize=9, color=MUTED)
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    fig.subplots_adjust(left=0.5 / fig.get_figwidth(), right=0.985, top=0.70, bottom=0.15, wspace=0.3)
    heading(fig, title, subtitle)
    legend(fig, [Line2D([0], [0], color=colors[run], linewidth=2.0, label=labels[run]) for run in histories],
           len(histories))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_training(runs, out_dir):
    histories, kinds = collections.OrderedDict(), collections.OrderedDict()
    for name, path in runs.items():
        file = os.path.join(path, 'history.json')
        if os.path.isdir(path) and os.path.isfile(file):
            history = load_json(file)
            if history:
                histories[name] = history
                params = os.path.join(path, 'params.json')
                kinds[name] = load_json(params).get('backbone', name) if os.path.isfile(params) else name
    if not histories:
        return []
    colors = assign_colors(kinds)
    labels = {name: layout.BACKBONE_LABELS.get(name, name) for name in histories}
    written = [
        plot_curves(histories, labels, colors,
                    [('pose_deg', 'Joint rotation error (deg)'), ('joint_cm', 'Joint position error (cm)'),
                     ('leaf_cm', 'Leaf-joint position error (cm)'), ('vel_cm_s', 'Root velocity error (cm/s)'),
                     ('contact_acc', 'Foot-contact accuracy (%)')],
                    'val', 'Validation during training',
                    'Whole pipeline on held-out subjects, every stage fed by the previous one.',
                    os.path.join(out_dir, 'training_validation.png')),
        plot_curves(histories, labels, colors,
                    [('pose_s1', 'Pose-S1 loss'), ('pose_s2', 'Pose-S2 loss'), ('pose_s3', 'Pose-S3 loss'),
                     ('tran_b1', 'Trans-B1 loss'), ('tran_b2', 'Trans-B2 loss')],
                    'train', 'Training loss of each sub-network',
                    'Mean over each epoch, logarithmic scale. Same data, windows and schedule for every backbone.',
                    os.path.join(out_dir, 'training_loss.png'), log_y=True)]
    return [path for path in written if path]


def plot_gru(report, out_dir):
    """GRU repair against holding the last reading, by time since the sensor went silent."""
    split = 'test' if report.get('test') else ('val' if report.get('val') else None)
    if split is None:
        return []
    data = report[split]
    keep = [i for i, count in enumerate(data['readings_by_age']) if count > 0]
    if not keep:
        return []
    age_ms = [1000.0 * data['age_frames'][i] / 60.0 for i in keep]
    fig = new_figure(10.5, 3.9)
    for k, (key, name) in enumerate((('ori_by_age', 'Orientation error of the hidden readings (deg)'),
                                     ('acc_by_age', 'Acceleration error of the hidden readings (m/s²)'))):
        ax = fig.add_subplot(1, 2, k + 1)
        style_axes(ax, grid_axis='y')
        ax.plot(age_ms, [data['hold'][key][i] for i in keep], color=REFERENCE, linewidth=2.0, solid_capstyle='round')
        ax.plot(age_ms, [data['gru'][key][i] for i in keep], color=GRU_COLOR, linewidth=2.0, solid_capstyle='round')
        ax.set_ylim(bottom=0)
        ax.set_title(name, loc='left', fontsize=10, color=INK, pad=6)
        ax.set_xlabel('time since the sensor went silent (ms)', fontsize=9, color=MUTED)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.72, bottom=0.15, wspace=0.2)
    heading(fig, 'Repairing a silent sensor (%s data)' % ('test' if split == 'test' else 'validation'),
            'One forearm or shank sensor silent for 100-500 ms. Overall: orientation %.2f vs %.2f deg, '
            'acceleration %.2f vs %.2f m/s² (GRU vs hold).' % (data['gru']['ori_deg'], data['hold']['ori_deg'],
                                                               data['gru']['acc_ms2'], data['hold']['acc_ms2']))
    legend(fig, [Line2D([0], [0], color=GRU_COLOR, linewidth=2.0, label='GRU repair'),
                 Line2D([0], [0], color=REFERENCE, linewidth=2.0, label='Hold last reading')], 2)
    path = os.path.join(out_dir, 'gru_repair.png')
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return [path]


def outage_mean(result, version, group, metric):
    """Mean of one error measure in an entry of outage.json, or None when it is missing."""
    item = result.get(version, {}).get('groups', {}).get(group)
    if not item:
        return None
    value = item['metrics'][metric][0]
    return value if value == value else None


def plot_outage_bars(report, entry, results, labels, title, path):
    """Errors inside outages. Small multiples: one panel per error measure; for every backbone one
    bar per input (complete readings, last reading held, GRU repair)."""
    names = list(results)
    metrics = report['pose_metrics']
    titles = report.get('variants', {})
    series = [s for s in OUTAGE_SERIES
              if any(outage_mean(results[name], s[0], 'gap', metric) is not None for name in names for metric in metrics)]
    if not series:
        return None
    n, per = len(names), len(series)
    thick, step, panel, gap = 0.16, 0.22, 2.35, 0.4          # inches
    pitch = per * step + 0.2                                  # height of one backbone's group of bars
    top, bottom, right = 1.15, 0.45, 0.3
    left = 0.3 + 0.085 * max(len(labels[name]) for name in names)
    width = left + len(metrics) * panel + (len(metrics) - 1) * gap + right
    height = top + n * pitch + bottom
    fig = new_figure(width, height)
    for k, metric in enumerate(metrics):
        ax = fig.add_axes([(left + k * (panel + gap)) / width, bottom / height, panel / width, n * pitch / height])
        values = {(name, key): outage_mean(results[name], key, 'gap', metric) for name in names for key, _, _ in series}
        finite = [v for v in values.values() if v is not None and v > 0]
        xmax = 1.3 * max(finite) if finite else 1.0
        style_axes(ax, grid_axis='x')
        ax.spines['bottom'].set_visible(False)
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.5, n - 0.5)
        for i, name in enumerate(names):
            for j, (key, _, color) in enumerate(series):
                y = n - 1 - i + ((per - 1) / 2.0 - j) * step / pitch
                value = values[(name, key)]
                if value is not None and value > 0:
                    rounded_bar(ax, y, value, thick / pitch, RADIUS_IN * xmax / panel, RADIUS_IN / pitch, color)
                    ax.text(value + 0.025 * xmax, y, '%.2f' % value, va='center', ha='left', fontsize=8.5, color=INK)
                else:
                    ax.text(0.025 * xmax, y, 'n/a', va='center', ha='left', fontsize=8.5, color=MUTED)
        ax.set_yticks(range(n))
        ax.set_yticklabels([labels[name] for name in reversed(names)] if k == 0 else [''] * n)
        for tick in ax.get_yticklabels():
            tick.set_color(INK)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_title(metric, loc='left', fontsize=10, color=INK, pad=6)
    scenario = report['scenario']
    fps = float(scenario['fps'])
    heading(fig, title, 'Frames inside an outage (one sensor silent for %.0f-%.0f ms). Mean over %d motions, scored by '
                        'the evaluator of the TransPose repository. Lower is better.'
            % (1000.0 * scenario['gap_frames'][0] / fps, 1000.0 * scenario['gap_frames'][1] / fps, entry['sequences']))
    legend(fig, [Patch(facecolor=color, edgecolor='none', label=titles.get(key, text)) for key, text, color in series],
           per)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_outage_curves(report, results, labels, title, path):
    """Errors inside outages against the length of the outage. Rows: error measures; columns:
    backbones; one line per input. The panels of a row share their vertical scale."""
    names = list(results)
    titles = report.get('variants', {})
    fps = float(report['scenario']['fps'])
    centres = [1000.0 * (first + last) / 2.0 / fps for first, last in report['length_bins']]
    measures = [metric for metric in OUTAGE_CURVES if metric in report['pose_metrics']]
    curves = {}
    for metric in measures:
        for name in names:
            for key, _, _ in OUTAGE_SERIES:
                items = results[name].get(key, {}).get('by_length', [])
                points = [(x, item['metrics'][metric][0]) for x, item in zip(centres, items) if item]
                curves[(metric, name, key)] = [(x, y) for x, y in points if y == y]
    if not any(curves.values()):
        return None
    n, rows = len(names), len(measures)
    width, height = max(7.5, 3.5 * n + 0.8), 1.3 + 2.2 * rows + 0.55
    fig = new_figure(width, height)
    for r, metric in enumerate(measures):
        ceiling = max([y for (m, _, _), points in curves.items() if m == metric for _, y in points] + [1e-6])
        for c, name in enumerate(names):
            ax = fig.add_subplot(rows, n, r * n + c + 1)
            style_axes(ax, grid_axis='y')
            for key, _, color in OUTAGE_SERIES:
                points = curves[(metric, name, key)]
                if points:
                    xs, ys = zip(*points)
                    ax.plot(xs, ys, color=color, linewidth=2.0, linestyle=(0, (2.2, 1.4)) if key == 'complete' else '-',
                            marker='o', markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.0)
            ax.set_ylim(0, 1.12 * ceiling)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            if c > 0:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel(metric, fontsize=9, color=MUTED)
            if r == 0:
                ax.set_title(labels[name], loc='left', fontsize=10, color=INK, pad=6)
            if r == rows - 1:
                ax.set_xlabel('length of the outage (ms)', fontsize=9, color=MUTED)
    fig.subplots_adjust(left=0.7 / width, right=1.0 - 0.2 / width, top=1.0 - 1.3 / height, bottom=0.5 / height,
                        wspace=0.12, hspace=0.3)
    heading(fig, title, 'Frames inside an outage, grouped by the length of the outage. Lower is better.')
    legend(fig, [Line2D([0], [0], color=color, linewidth=2.0, linestyle=(0, (2.2, 1.4)) if key == 'complete' else '-',
                        label=titles.get(key, text)) for key, text, color in OUTAGE_SERIES],
           len(OUTAGE_SERIES), below=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_outage(report, out_dir):
    """Sensor outages (outage.json of rmi.evaluate_outage): two charts per test set and mode."""
    written = []
    labels = {name: m['label'] for name, m in report['models'].items()}
    for set_name, entry in report['test_sets'].items():
        for mode in report['modes']:
            results = collections.OrderedDict((name, entry['results'][name][mode]) for name in report['models']
                                              if mode in entry['results'].get(name, {}))
            if not results:
                continue
            tag = '%s_%s' % (file_name(set_name), mode)
            charts = (plot_outage_bars(report, entry, results, labels,
                                       '%s: sensor outages, %s inference' % (set_name, mode),
                                       os.path.join(out_dir, 'outage_%s.png' % tag)),
                      plot_outage_curves(report, results, labels,
                                         '%s: error by outage length, %s inference' % (set_name, mode),
                                         os.path.join(out_dir, 'outage_length_%s.png' % tag)))
            written += [path for path in charts if path]
    return written


def ablation_look(report, study):
    """Colour and legend entry of every row of an ablation study."""
    colors, titles = {}, {}
    for key in study['rows']:
        model = report['models'][key]
        role, slot = model['role'], model.get('slot')
        if role in ABLATION_BACKBONES:
            titles[key], colors[key] = ABLATION_BACKBONES[role]
        elif role == 'variant' and slot is not None and slot < len(ABLATION_VARIANTS):
            titles[key], colors[key] = study['labels'][key], ABLATION_VARIANTS[slot]
        else:
            titles[key], colors[key] = ('Stages mixed' if role == 'mixed' else 'Variant'), REFERENCE
    return colors, titles


def plot_ablations(report, out_dir):
    """Ablations (ablations.json of rmi.ablations). For every study, test set and mode one chart with
    a panel per error measure and a bar per row of the study; the dashed line marks the current
    design, so every other bar can be read against it. For every study with trained variants also
    their validation errors per epoch."""
    written = []
    metrics = report['metric_names']
    pitch, thick, panel, gap = 0.34, 0.16, 2.35, 0.4          # inches, as in plot_metrics
    top, bottom, right = 1.15, 0.45, 0.3
    for study_key, study in report['studies'].items():
        labels = study['labels']
        colors, titles = ablation_look(report, study)
        for set_name, entry in report['test_sets'].items():
            for mode in report['modes']:
                names = [key for key in study['rows'] if mode in entry['results'].get(key, {})]
                if len(names) < 2:
                    continue
                n = len(names)
                reference = entry['results'].get(study['baseline'], {}).get(mode)
                left = 0.3 + 0.085 * max(len(labels[key]) for key in names)
                width = left + len(metrics) * panel + (len(metrics) - 1) * gap + right
                height = top + n * pitch + bottom
                fig = new_figure(width, height)
                for k, metric in enumerate(metrics):
                    ax = fig.add_axes([(left + k * (panel + gap)) / width, bottom / height, panel / width,
                                       n * pitch / height])
                    values = [entry['results'][key][mode]['metrics'][metric][0] for key in names]
                    finite = [v for v in values if v == v and v > 0]
                    xmax = 1.3 * max(finite) if finite else 1.0
                    style_axes(ax, grid_axis='x')
                    ax.spines['bottom'].set_visible(False)
                    ax.set_xlim(0, xmax)
                    ax.set_ylim(-0.5, n - 0.5)
                    mark = reference['metrics'][metric][0] if reference else None
                    if mark is not None and mark == mark and 0 < mark < xmax:
                        ax.plot([mark, mark], [-0.5, n - 0.5], color=MUTED, linewidth=1.0, linestyle=(0, (2.2, 1.4)))
                    for i, (key, value) in enumerate(zip(names, values)):
                        y = n - 1 - i
                        if value == value and value > 0:
                            rounded_bar(ax, y, value, thick / pitch, RADIUS_IN * xmax / panel, RADIUS_IN / pitch,
                                        colors[key])
                            ax.text(value + 0.025 * xmax, y, '%.2f' % value, va='center', ha='left', fontsize=9, color=INK)
                        else:
                            ax.text(0.025 * xmax, y, 'n/a', va='center', ha='left', fontsize=9, color=MUTED)
                    ax.set_yticks(range(n))
                    ax.set_yticklabels([labels[key] for key in reversed(names)] if k == 0 else [''] * n)
                    for tick in ax.get_yticklabels():
                        tick.set_color(INK)
                    ax.xaxis.set_major_locator(MaxNLocator(4))
                    ax.set_title(metric, loc='left', fontsize=10, color=INK, pad=6)
                heading(fig, '%s: %s (%s inference)' % (set_name, study['title'], mode),
                        'Mean over %d motions, scored by the evaluator of the TransPose repository. Lower is better. '
                        'The dashed line marks the current design.' % entry['sequences'])
                handles, seen = [], set()
                for key in names:                            # one legend entry per colour
                    if titles[key] not in seen:
                        seen.add(titles[key])
                        handles.append(Patch(facecolor=colors[key], edgecolor='none', label=titles[key]))
                legend(fig, handles, len(handles))
                path = os.path.join(out_dir, 'ablation_%s_%s_%s.png' % (study_key, file_name(set_name), mode))
                fig.savefig(path, dpi=150, facecolor=SURFACE)
                plt.close(fig)
                written.append(path)

        # validation errors per epoch of the rows that are training runs of their own
        histories = collections.OrderedDict()
        for key in study['rows']:
            folder = report['models'][key].get('run_dir')
            if study_key != 'swap' and folder and os.path.isfile(os.path.join(folder, 'history.json')):
                histories[key] = load_json(os.path.join(folder, 'history.json'))
        if len(histories) > 1:
            names = {key: labels[key] + (' (current design)' if key == study['baseline'] else '') for key in histories}
            path = plot_curves(histories, names, colors, list(ABLATION_CURVES), 'val',
                               '%s: validation during training' % study['title'],
                               'Whole pipeline on held-out subjects, every stage fed by the previous one.',
                               os.path.join(out_dir, 'ablation_%s_training.png' % study_key))
            if path:
                written.append(path)
    return written


def plot_trajectory(tracks, title, subtitle, path):
    """tracks: list of (label, colour, positions (N, 3) in the DIP frame). Seen from above."""
    fig = new_figure(6.6, 6.6)
    ax = fig.add_axes([0.11, 0.09, 0.85, 0.72])
    style_axes(ax, grid_axis='both')
    for label, color, positions in tracks:
        ax.plot(positions[:, 0], positions[:, 2], color=color, linewidth=2.0, solid_capstyle='round',
                solid_joinstyle='round')
    start = tracks[0][2][0]
    ax.plot([start[0]], [start[2]], marker='o', markersize=7, color=INK, linestyle='none')
    ax.annotate('start', (start[0], start[2]), xytext=(7, 7), textcoords='offset points', fontsize=9, color=INK)
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xlabel('x (m)', fontsize=9, color=MUTED)
    ax.set_ylabel('z (m)', fontsize=9, color=MUTED)
    heading(fig, title, subtitle)
    legend(fig, [Line2D([0], [0], color=color, linewidth=2.0, label=label) for label, color, _ in tracks],
           min(4, len(tracks)), below=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


# ---- videos -----------------------------------------------------------------------------------

def to_plot(points):
    """DIP frame (x, y up, z) -> matplotlib axes (z, x, y): the up axis becomes the vertical one."""
    return points[..., [2, 0, 1]]


def bone_segments(joints):
    return np.stack((joints[BONE_CHILD], joints[BONE_PARENT]), axis=1)          # (23, 2, 3)


def shade(triangles, rgb, light):
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
    intensity = 0.45 + 0.55 * np.clip(normal @ light, 0.0, 1.0)
    return np.clip(intensity[:, None] * np.asarray(rgb)[None, :], 0.0, 1.0)


def open_writer(fps):
    exe = shutil.which('ffmpeg')
    if exe is None:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            exe = None
    if exe:
        matplotlib.rcParams['animation.ffmpeg_path'] = exe
        return animation.FFMpegWriter(fps=fps, codec='libx264', extra_args=['-pix_fmt', 'yuv420p', '-crf', '20']), '.mp4'
    return animation.PillowWriter(fps=fps), '.gif'


def write_video(fig, update, count, base, fps):
    writer, ext = open_writer(fps)
    try:
        with writer.saving(fig, base + ext, fig.dpi):
            for k in range(count):
                update(k)
                writer.grab_frame()
        return base + ext
    except Exception as error:
        if ext == '.gif':
            raise
        log('ffmpeg could not write the video (%s) - writing a GIF instead' % str(error)[:120])
    writer = animation.PillowWriter(fps=fps)
    with writer.saving(fig, base + '.gif', fig.dpi):
        for k in range(count):
            update(k)
            writer.grab_frame()
    return base + '.gif'


def body_points(body, pose, height, mesh):
    """Joints (N, 24, 3) or mesh vertices (N, 6890, 3) of the mean body, horizontally centred on the
    root and lifted to the true root height, in plot coordinates."""
    out = []
    for start in range(0, pose.shape[0], 256):
        result = body.forward_kinematics(pose[start:start + 256], calc_mesh=mesh)
        out.append(result[2] if mesh else result[1][:, :24])
    points = torch.cat(out)
    points[..., 1] += height.view(-1, 1)
    return to_plot(points.numpy())


def motion_video(body, seq_title, caption, clip_times, truth_pose, predictions, height, base, fps, elev, azim, mesh):
    """predictions: list of (label, colour, pose (K, 24, 3, 3)). One panel for the ground truth and
    one per model; in the model panels the ground truth is drawn in light gray behind the model."""
    truth = body_points(body, truth_pose, height, mesh)
    bodies = [body_points(body, pose, height, mesh) for _, _, pose in predictions]
    joints = truth if not mesh else body_points(body, truth_pose, height, False)
    floor = float(joints[:, [7, 8, 10, 11], 2].min()) - 0.01
    panels = [('Ground truth', REFERENCE, truth)] + [(label, color, points)
                                                    for (label, color, _), points in zip(predictions, bodies)]
    faces = np.asarray(body.face).astype(np.int64) if mesh else None
    camera = np.array([math.cos(math.radians(elev)) * math.cos(math.radians(azim)),
                       math.cos(math.radians(elev)) * math.sin(math.radians(azim)), math.sin(math.radians(elev))])
    light = camera + np.array([0.0, 0.0, 0.6])
    light /= np.linalg.norm(light)

    fig = plt.figure(figsize=(4.0 * len(panels), 4.5), dpi=100)
    fig.patch.set_facecolor(SURFACE)
    grid_lines = []
    for g in np.linspace(-1.0, 1.0, 9):
        grid_lines += [[(g, -1.0, floor), (g, 1.0, floor)], [(-1.0, g, floor), (1.0, g, floor)]]
    artists = []
    for k, (label, color, points) in enumerate(panels):
        ax = fig.add_subplot(1, len(panels), k + 1, projection='3d')
        ax.set_facecolor(SURFACE)
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_zlim(floor, floor + 2.0)
        try:
            ax.set_box_aspect((1, 1, 1))
        except AttributeError:
            pass
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        ax.set_title(label, fontsize=13, color=INK, y=0.96)
        ax.add_collection3d(Line3DCollection(grid_lines, colors=GRID, linewidths=0.8))
        entry = {'points': points, 'rgb': to_rgb(color)}
        if mesh:
            triangles = points[0][faces]
            entry['mesh'] = Poly3DCollection(triangles, facecolors=shade(triangles, entry['rgb'], light),
                                             edgecolors='none', linewidths=0)
            ax.add_collection3d(entry['mesh'])
        else:
            if k > 0:
                entry['ghost'] = Line3DCollection(bone_segments(truth[0]), colors=GHOST, linewidths=1.6)
                ax.add_collection3d(entry['ghost'])
            entry['bones'] = Line3DCollection(bone_segments(points[0]), colors=color, linewidths=2.6)
            ax.add_collection3d(entry['bones'])
        artists.append(entry)
    fig.subplots_adjust(left=0.0, right=1.0, top=0.94, bottom=0.06, wspace=0.0)
    footer = fig.text(0.5, 0.025, '', ha='center', va='bottom', fontsize=10, color=MUTED)

    def update(k):
        for entry in artists:
            if mesh:
                triangles = entry['points'][k][faces]
                entry['mesh'].set_verts(triangles)
                entry['mesh'].set_facecolor(shade(triangles, entry['rgb'], light))
            else:
                if 'ghost' in entry:
                    entry['ghost'].set_segments(bone_segments(truth[k]))
                entry['bones'].set_segments(bone_segments(entry['points'][k]))
        footer.set_text('%s   %s   t = %.1f s' % (seq_title, caption, clip_times[k]))

    path = write_video(fig, update, truth.shape[0], base, fps)
    plt.close(fig)
    return path


def make_videos(cfg, args, runs, out_dir):
    from . import tp_bridge
    from .infer import load_model, predict

    test_sets = parse_named(args.test_sets) if args.test_sets else find_test_sets(cfg)
    if not test_sets:
        log('no test set found - skipping the videos')
        return []
    set_name, set_path = next(iter(test_sets.items()))
    device = get_device(args.device)
    tp = tp_bridge.load_from_cfg(cfg)
    body = tp_bridge.body_model(tp)
    models = [load_model(tp, name, path, args.checkpoint, device) for name, path in runs.items()]
    colors = assign_colors(collections.OrderedDict((m['name'], m['kind']) for m in models))
    if args.seqs:
        seqs = [s for s in load_test_set(set_path) if s['index'] in set(args.seqs)]
    else:
        seqs = load_test_set(set_path, max_seqs=args.num_seqs)
    written = []
    for seq in seqs:
        total = seq['pose'].shape[0]
        clip = min(args.frames, total)
        start = args.start if args.start >= 0 else min(120, total - clip)
        start = max(0, min(start, total - clip))
        frames = torch.arange(start, start + clip, max(1, args.stride))
        x = tp.utils.normalize_and_concat(seq['acc'], seq['ori'])
        if not torch.isfinite(x).all():
            continue
        truth_pose = tp.art.math.axis_angle_to_rotation_matrix(seq['pose']).view(-1, 24, 3, 3)
        truth_pose[:, UNPREDICTED_JOINTS] = torch.eye(3)       # the networks do not predict these joints either
        tran_t = seq['tran']
        end = start + clip if args.mode == 'online' else total
        predictions, tracks = [], [('Ground truth', REFERENCE, (tran_t - tran_t[:1]).numpy())]
        for m in models:
            pose_p, tran_p = predict(m['net'], x[:end].to(device), args.mode)
            predictions.append((m['label'], colors[m['name']], pose_p[frames].float().contiguous()))
            tracks.append((m['label'], colors[m['name']], (tran_p - tran_p[:1]).float().numpy()))
        tag = '%s_%03d' % (file_name(set_name), seq['index'])
        elev = float(args.elev)
        if args.azim is None:                                 # look at the subject from the front left
            forward = truth_pose[start, 0, :, 2]
            azim = math.degrees(math.atan2(float(forward[0]), float(forward[2]))) + 35.0
        else:
            azim = float(args.azim)
        try:
            written.append(motion_video(body, set_name, seq['name'], (frames.float() / 60.0).tolist(),
                                        truth_pose[frames].contiguous(), predictions, tran_t[frames, 1],
                                        os.path.join(out_dir, 'motion_' + tag), 60.0 / max(1, args.stride),
                                        elev, azim, args.mesh))
            log('wrote %s' % written[-1])
        except Exception as error:
            log('WARNING: video for "%s" failed: %s: %s' % (seq['name'], type(error).__name__, error))
        if float((tran_t[1:] - tran_t[:-1]).norm(dim=1).sum()) > 1e-6:
            tracks[0] = (tracks[0][0], tracks[0][1], tracks[0][2][:end])
            written.append(plot_trajectory(
                tracks, 'Root trajectory seen from above', '%s: %s (%s inference, %.0f s)' % (
                    set_name, seq['name'], args.mode, end / 60.0),
                os.path.join(out_dir, 'trajectory_%s.png' % tag)))
    return written


def main():
    parser = argparse.ArgumentParser(description='Charts and videos comparing the backbones.')
    add_common_args(parser)
    parser.add_argument('--results', default=None, help='results.json of rmi.evaluate (default: <WORK_DIR>/eval)')
    parser.add_argument('--runs', nargs='*', default=None, metavar='NAME=PATH')
    parser.add_argument('--checkpoint', default='best', choices=['best', 'last'])
    parser.add_argument('--test-set', dest='test_sets', nargs='*', default=None, metavar='NAME=PATH',
                        help='test set for the videos (default: the first one in <WORK_DIR>/data/test)')
    parser.add_argument('--seqs', nargs='*', type=int, default=None, help='motion numbers to render')
    parser.add_argument('--num-seqs', type=int, default=3, help='how many motions to render when --seqs is not given')
    parser.add_argument('--start', type=int, default=-1, help='first frame of the clip (default: after 2 s)')
    parser.add_argument('--frames', type=int, default=600, help='clip length in frames at 60 fps')
    parser.add_argument('--stride', type=int, default=2, help='render every n-th frame (2 = 30 fps video)')
    parser.add_argument('--mode', default='offline', choices=['offline', 'online'])
    parser.add_argument('--mesh', action='store_true', help='draw the body surface instead of the skeleton (slow)')
    parser.add_argument('--elev', type=float, default=12.0)
    parser.add_argument('--azim', type=float, default=None)
    parser.add_argument('--no-video', action='store_true')
    parser.add_argument('--no-charts', action='store_true')
    parser.add_argument('--out', default=None, help='default: <WORK_DIR>/vis')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    cfg = load_config(args)
    out_dir = args.out or cfg.paths.vis_dir
    os.makedirs(out_dir, exist_ok=True)
    runs = parse_named(args.runs) if args.runs else default_runs(cfg)
    written = []

    if not args.no_charts:
        results_file = args.results or os.path.join(cfg.paths.eval_dir, 'results.json')
        if os.path.isfile(results_file):
            written += plot_metrics(load_json(results_file), out_dir)
        else:
            log('no %s - run runpod/04_evaluate.sh first to get the metric charts' % results_file)
        written += plot_training(runs, out_dir)
        gru_file = os.path.join(cfg.paths.runs_dir, 'gru', 'gru_eval.json')
        if os.path.isfile(gru_file):
            written += plot_gru(load_json(gru_file), out_dir)
        outage_file = os.path.join(cfg.paths.eval_dir, 'outage.json')
        if os.path.isfile(outage_file):
            written += plot_outage(load_json(outage_file), out_dir)
        for path in written:
            log('wrote %s' % path)

    if not args.no_video:
        if runs:
            with torch.no_grad():
                written += make_videos(cfg, args, runs, out_dir)
        else:
            log('no trained runs in %s - skipping the videos' % cfg.paths.runs_dir)
    log('%d files in %s' % (len(written), out_dir))


if __name__ == '__main__':
    main()
