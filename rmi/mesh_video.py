"""Videos of the body surface: the ground truth and the models side by side, red where a model is
away from the ground truth.

    python -m rmi.mesh_video                             (runpod/05b_mesh_videos.sh)

runpod/06_ablations.sh makes the same videos of the main run and puts them into
<WORK_DIR>/ablations/mesh_videos.

Every body is the SMPL mesh of the mean body shape (the body model and its skinning are the
TransPose repository's), posed by the ground truth or by a model: ground truth | TransPose |
Transformer by default. A body is gray where its surface lies on the ground truth and turns red
with the distance from it; at --max-cm (15 cm) and beyond it is fully red. The ground truth itself
is gray everywhere.

How the bodies are placed, so that the colour shows the pose and nothing else:

* Every body stands at its own place and keeps the true height of the pelvis (jumping and sitting
  look right); the way through the room is left out. The translation a model predicts is not shown
  here - the trajectory charts of rmi.visualize are for that.
* The distance is measured between the same point of the surface on the two bodies, with the
  pelvis of both at the same place. Its mean over the surface is the mesh error of TransPose's
  evaluator for that frame; the line below a body gives it for the frame and as the mean of the
  clip.
* None of the networks predicts wrists and ankles, so hands and feet are kept straight in every
  body, also in the ground truth (TransPose's evaluator does the same).

Which part of a motion is shown does not depend on any model: by default the --seconds (10) in
which the true pose changes most.

Written to --out (default <WORK_DIR>/vis):

    mesh_<test set>_<n>.mp4       the video (a GIF when ffmpeg is missing)
    mesh_<test set>_<n>.png       one frame of it: the one in which the models differ most
    mesh_videos.json              what was rendered, with the mesh error of every model per clip

Everything is drawn off-screen: no display, no OpenGL and no further package is needed. The bodies
are drawn by this module itself (draw() below), because matplotlib cannot hide what lies behind
something else - an arm in front of the chest needs a depth buffer. matplotlib adds the text and
writes the video.
"""

import argparse
import collections
import math
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
import numpy as np                                                   # noqa: E402
import torch                                                         # noqa: E402
from matplotlib.colors import to_rgb                                 # noqa: E402
from matplotlib.patches import Ellipse                               # noqa: E402

from . import layout, tp_bridge                                      # noqa: E402
from .infer import default_runs, find_test_sets, load_model, load_test_set, parse_named, predict   # noqa: E402
from .settings import add_common_args, load_config                   # noqa: E402
from .utils import fmt_time, get_device, load_json, log, save_json   # noqa: E402
from .visualize import INK, MUTED, SURFACE, UNPREDICTED_JOINTS, file_name, write_video   # noqa: E402

BODY_RGB = to_rgb('#c3c7cd')                     # the surface where it lies on the ground truth
FAR_RGB = to_rgb('#e02b20')                      # the surface --max-cm or more away from it
FLOOR = '#eceef1'
PX_PER_M, COLUMN_M, VIEW_M = 240, 1.6, 2.4       # scale of the picture, width of the place of one body, height shown
BAND_PX, DPI = 72, 120                           # height of the band above and of the band below the bodies
SUPER = 2                                        # the bodies are drawn this many times larger, then scaled down
LIGHT = (-0.40, 0.55, 0.73)                      # where the light comes from: (right, up, towards the viewer)
STAMP_VERSION = 1                                # raise it when the picture changes


# ---- geometry ------------------------------------------------------------------------------------

def camera_axes(azim, elev):
    """Rows: screen right, screen up and the direction towards the viewer, in the DIP frame (x, y up,
    z). azim: angle around the vertical axis, 0 = the viewer stands on the +z axis; elev: how far
    above the horizon the viewer stands. Both in degrees."""
    a, e = math.radians(azim), math.radians(elev)
    right = [math.cos(a), 0.0, -math.sin(a)]
    up = [-math.sin(a) * math.sin(e), math.cos(e), -math.cos(a) * math.sin(e)]
    toward = [math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)]
    return torch.tensor([right, up, toward], dtype=torch.float32)


def outward_faces(body):
    """The triangles of the body model as a (F, 3) tensor, corners counter-clockwise when seen from
    outside. Checked on the mesh itself (a closed surface with that order has a positive volume)
    instead of trusted."""
    faces = torch.as_tensor(np.asarray(body.face).astype(np.int64))
    rest = body.forward_kinematics(torch.eye(3).repeat(1, 24, 1, 1), calc_mesh=True)[2][0]
    a, b, c = rest[faces[:, 0]], rest[faces[:, 1]], rest[faces[:, 2]]
    volume = float((a * torch.cross(b, c, dim=1)).sum()) / 6.0
    return faces if volume > 0 else faces[:, [0, 2, 1]]


def liveliest_start(pose, clip):
    """First frame of the ``clip`` frames in which the pose changes most. pose: (N, 24, 3, 3) true
    rotations, so the choice does not depend on any model."""
    if pose.shape[0] <= clip:
        return 0
    change = (pose[1:] - pose[:-1]).flatten(1).norm(dim=1)                       # change[i]: frame i -> i + 1
    total = torch.cat((torch.zeros(1), change.cumsum(0)))                        # total[i]: change before frame i
    inside = total[clip - 1:] - total[:total.shape[0] - clip + 1]                # of the clip that starts at each frame
    return int(inside.argmax())


def pose_bodies(body, pose, height):
    """Mesh vertices (K, 6890, 3) of the mean body in the DIP frame. The pelvis stays where it is
    horizontally and is lifted to ``height`` (K,)."""
    parts = []
    for first in range(0, pose.shape[0], 128):
        parts.append(body.forward_kinematics(pose[first:first + 128], calc_mesh=True)[2])
    vertices = torch.cat(parts).float()
    vertices[..., 1] += height.view(-1, 1)
    return vertices


def shade(points, faces, base_rgb, light):
    """Light and shadow for one body. points: (V, 3) in camera coordinates (right, up, towards the
    viewer); base_rgb: (V, 3) colour of the surface. Returns the triangles that face the viewer
    (M, 3) and the colour at every vertex (V, 3)."""
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    face_normal = torch.cross(b - a, c - a, dim=1)
    normal = torch.zeros_like(points)
    for corner in range(3):                                                      # area-weighted mean around a vertex
        normal.index_add_(0, faces[:, corner], face_normal)
    normal = normal / normal.norm(dim=1, keepdim=True).clamp_min(1e-12)
    lit = 0.5 + 0.5 * (normal @ light)
    intensity = (0.40 + 0.60 * lit) * (0.72 + 0.28 * normal[:, 2].clamp(0.0, 1.0))   # darker towards the outline
    return faces[face_normal[:, 2] > 0], (base_rgb * intensity.unsqueeze(1)).clamp(0.0, 1.0)


def draw(points, faces, colours, width, height):
    """Triangles drawn into a picture of width x height pixels with a depth buffer: where several
    cover a pixel, the one nearest to the viewer shows. points: (P, 3) - pixels from the left edge,
    pixels from the top edge, distance towards the viewer; faces: (M, 3) corners; colours: (P, 3),
    blended smoothly across a triangle. Returns (height, width, 4): the colour and, in the last
    place, 1 where a triangle is and 0 elsewhere."""
    image = torch.zeros(height * width, 4)
    tri = points[faces]                                                          # (M, corner, 3)
    area = ((tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1])
            - (tri[:, 2, 0] - tri[:, 0, 0]) * (tri[:, 1, 1] - tri[:, 0, 1]))
    real = torch.isfinite(area) & (area.abs() > 1e-6)                            # not seen from its edge, no NaN
    faces, tri, area = faces[real], tri[real], area[real]
    if faces.shape[0] == 0:
        return image.view(height, width, 4)

    # every triangle is tried on the pixels of the box around it: one trial per triangle and pixel
    edge = torch.tensor([width - 1.0, height - 1.0])
    first = torch.minimum(tri[..., :2].min(dim=1).values.floor().clamp_min(0.0), edge).long()   # (M, 2): column, row
    last = torch.minimum(tri[..., :2].max(dim=1).values.floor().clamp_min(0.0), edge).long()
    size = last - first + 1
    trials = size[:, 0] * size[:, 1]
    owner = torch.repeat_interleave(torch.arange(faces.shape[0]), trials)        # the triangle of every trial
    number = torch.arange(owner.shape[0]) - (trials.cumsum(0) - trials)[owner]   # 0, 1, ... in the box, row by row
    wide = size[owner, 0]
    col = first[owner, 0] + number % wide
    row = first[owner, 1] + torch.div(number, wide, rounding_mode='floor')

    # the weight of each corner at the centre of the pixel; inside the triangle none is negative. Two
    # triangles compute the same number for the edge they share, so no pixel between them is left out.
    x, y = col.float() + 0.5, row.float() + 0.5
    corner = tri[owner]                                                          # (trials, corner, 3)
    ax, ay, az = corner[:, 0].unbind(1)
    bx, by, bz = corner[:, 1].unbind(1)
    cx, cy, cz = corner[:, 2].unbind(1)
    wa = ((bx - x) * (cy - y) - (cx - x) * (by - y)) / area[owner]
    wb = ((cx - x) * (ay - y) - (ax - x) * (cy - y)) / area[owner]
    wc = ((ax - x) * (by - y) - (bx - x) * (ay - y)) / area[owner]
    hit = (wa >= 0) & (wb >= 0) & (wc >= 0)

    depth = (wa * az + wb * bz + wc * cz)[hit]
    pixel = (row * width + col)[hit]
    nearest = torch.full((height * width,), float('-inf')).scatter_reduce(0, pixel, depth, reduce='amax')
    seen = depth >= nearest[pixel]
    pixel, owner = pixel[seen], owner[hit][seen]
    weight = torch.stack((wa, wb, wc), dim=1)[hit][seen]                         # (pixels, corner)
    image[pixel, :3] = (weight.unsqueeze(2) * colours[faces[owner]]).sum(dim=1)
    image[pixel, 3] = 1.0
    return image.view(height, width, 4)


def file_stamp(path):
    """Path, size and time of a file: changes whenever the file is written again."""
    info = os.stat(path)
    return '%s %d %d' % (os.path.abspath(path), info.st_size, info.st_mtime_ns)


# ---- one clip ------------------------------------------------------------------------------------

def mesh_video(title, caption, times, bodies, faces, max_cm, elev, ground, base, fps):
    """bodies: the ground truth first, then the models; each a dict with 'label', 'camera' (vertices
    in camera coordinates, (K, V, 3)) and 'distance' (cm from the ground truth, (K, V); None for the
    ground truth). ground: height of the floor on the screen. Returns (video file, image file,
    number of the frame in the image)."""
    count, columns = bodies[0]['camera'].shape[0], len(bodies)
    disc = max(0.02, 1.1 * math.sin(math.radians(elev)))                         # a disc of 1.1 m on the floor, as seen
    lowest = min(float(entry['camera'][..., 1].min()) for entry in bodies)
    bottom = min(lowest, ground - 0.5 * disc) - 0.12
    top = max(float(entry['camera'][..., 1].max()) for entry in bodies) + 0.08
    zoom = max(1.0, (top - bottom) / VIEW_M)                                     # a clip with a jump gets a wider view
    column, view_top = COLUMN_M * zoom, bottom + VIEW_M * zoom
    image_w, image_h = int(round(COLUMN_M * PX_PER_M)) * columns, int(round(VIEW_M * PX_PER_M))
    width_px, height_px = image_w, image_h + 2 * BAND_PX
    scale = SUPER * PX_PER_M / zoom                                              # pixels of the large picture per metre

    # 0.01 pixels more than needed: the size in pixels is cut off, not rounded, when a frame is written
    fig = plt.figure(figsize=((width_px + 0.01) / DPI, (height_px + 0.01) / DPI), dpi=DPI)
    fig.patch.set_facecolor(SURFACE)
    ax = fig.add_axes([0.0, BAND_PX / float(height_px), 1.0, 1.0 - 2.0 * BAND_PX / float(height_px)])
    ax.set_facecolor(SURFACE)
    ax.set_xlim(0.0, columns * column)
    ax.set_ylim(bottom, view_top)
    ax.set_axis_off()
    for i in range(columns):
        ax.add_patch(Ellipse(((i + 0.5) * column, ground), 1.1, disc, facecolor=FLOOR, edgecolor='none', zorder=1))
    # the bodies: one picture over the area of these axes, put there pixel for pixel (clear where no body is)
    shown = fig.figimage(np.zeros((image_h, image_w, 4), dtype=np.uint8), xo=0, yo=BAND_PX, origin='upper',
                         interpolation='nearest', zorder=1)

    def put(x_px, y_px, text, **kwargs):                                         # pixels from the left and bottom edge
        return fig.text(x_px / float(width_px), y_px / float(height_px), text, **kwargs)

    bar_px = 300
    left = width_px - 16 - bar_px
    room = max(12, int((left - 40) / 11.5))                                      # letters of the title next to the scale
    if len(title) > room:
        title = '...' + title[len(title) - room + 3:]
    put(16, height_px - 12, title, ha='left', va='top', fontsize=12.5, fontweight='bold', color=INK)
    put(16, height_px - 40, caption, ha='left', va='top', fontsize=9.5, color=MUTED)

    # the colour scale
    put(left, height_px - 8, 'Distance from the ground truth', ha='left', va='top', fontsize=9, color=MUTED)
    bar = fig.add_axes([left / float(width_px), (height_px - 38) / float(height_px), bar_px / float(width_px),
                        9 / float(height_px)])
    share = np.linspace(0.0, 1.0, 256)[:, None]
    ramp = np.asarray(BODY_RGB)[None, :] + (np.asarray(FAR_RGB) - np.asarray(BODY_RGB))[None, :] * share
    bar.imshow(ramp[None, :, :], aspect='auto', extent=(0.0, max_cm, 0.0, 1.0), interpolation='bilinear')
    bar.set_yticks([])
    bar.set_xticks([0.0, max_cm / 2.0, max_cm])
    bar.set_xticklabels(['0', '%g' % (max_cm / 2.0), '%g cm or more' % max_cm])
    bar.tick_params(axis='x', length=0, labelsize=9, colors=MUTED, pad=3)
    ticks = bar.get_xticklabels()
    ticks[0].set_ha('left')
    ticks[-1].set_ha('right')
    for spine in bar.spines.values():
        spine.set_visible(False)

    # the names below the bodies; the second line changes with the frame
    notes = []
    for i, entry in enumerate(bodies):
        centre = (i + 0.5) * width_px / float(columns)
        put(centre, 50, entry['label'], ha='center', va='center', fontsize=12, fontweight='bold', color=INK)
        notes.append(put(centre, 26, '', ha='center', va='center', fontsize=9.5, color=MUTED))

    body_rgb, far_rgb = torch.tensor(BODY_RGB), torch.tensor(FAR_RGB)
    light = torch.tensor(LIGHT)
    light = light / light.norm()
    errors = [None if entry['distance'] is None else entry['distance'].mean(dim=1) for entry in bodies]

    def update(k):
        points, triangles, colours, before = [], [], [], 0
        for i, entry in enumerate(bodies):
            camera = entry['camera'][k]
            if entry['distance'] is None:
                base_rgb = body_rgb.expand(camera.shape[0], 3)
                notes[i].set_text('t = %.1f s' % times[k])
            else:
                far = (entry['distance'][k] / max_cm).clamp(0.0, 1.0).unsqueeze(1)
                base_rgb = body_rgb + (far_rgb - body_rgb) * far
                notes[i].set_text('mesh error %.1f cm (clip mean %.1f cm)'
                                  % (float(errors[i][k]), float(errors[i].mean())))
            front, shaded = shade(camera, faces, base_rgb, light)
            points.append(torch.stack(((camera[:, 0] + (i + 0.5) * column) * scale, (view_top - camera[:, 1]) * scale,
                                       camera[:, 2]), dim=1))
            triangles.append(front + before)
            colours.append(shaded)
            before += camera.shape[0]
        large = draw(torch.cat(points), torch.cat(triangles), torch.cat(colours), SUPER * image_w, SUPER * image_h)
        small = large.view(image_h, SUPER, image_w, SUPER, 4).mean(dim=(1, 3))   # smooth outlines: the mean of each block
        small[..., :3] = small[..., :3] / small[..., 3:].clamp_min(1e-6)         # the colour of the covered part alone
        shown.set_data((small.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).numpy())
        if k % 100 == 0 and k:
            log('  frame %d of %d' % (k, count))

    video = write_video(fig, update, count, base, fps)
    models = [e for e in errors if e is not None]
    if len(models) > 1:                                                          # the frame in which the models differ most
        stacked = torch.stack(models)
        still = int((stacked.max(dim=0).values - stacked.min(dim=0).values).argmax())
    else:
        still = int(models[0].argmax()) if models else 0
    update(still)
    fig.savefig(base + '.png', dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    return video, base + '.png', still


# ---- main ----------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Videos of the body surface: the ground truth and the models side '
                                                 'by side, red where a model is away from the ground truth.')
    add_common_args(parser)
    parser.add_argument('--backbones', nargs='*', default=['transpose', 'transformer'], choices=layout.BACKBONES,
                        help='the runs of <WORK_DIR>/runs to show next to the ground truth, in this order')
    parser.add_argument('--runs', nargs='*', default=None, metavar='NAME=PATH',
                        help='other run folders to show instead, for example a variant of the ablations')
    parser.add_argument('--checkpoint', default='best', choices=['best', 'last'])
    parser.add_argument('--test-set', dest='test_sets', nargs='*', default=None, metavar='NAME=PATH',
                        help='test set to take the motions from (default: the first one in <WORK_DIR>/data/test)')
    parser.add_argument('--seqs', nargs='*', type=int, default=None, help='motion numbers to render')
    parser.add_argument('--num-seqs', type=int, default=3, help='how many motions to render when --seqs is not given')
    parser.add_argument('--start', type=int, default=-1,
                        help='first frame of the clip (default: the part of the motion in which the pose changes most)')
    parser.add_argument('--seconds', type=float, default=10.0, help='length of a clip')
    parser.add_argument('--stride', type=int, default=2, help='render every n-th frame (2 = 30 pictures per second)')
    parser.add_argument('--mode', default='offline', choices=['offline', 'online'])
    parser.add_argument('--max-cm', type=float, default=15.0, help='distance at which the surface is fully red')
    parser.add_argument('--elev', type=float, default=10.0, help='how far above the horizon the viewer stands (degrees)')
    parser.add_argument('--azim', type=float, default=None,
                        help='where the viewer stands (degrees around the vertical axis); default: 35 degrees to the '
                             'side of where the subject faces when the clip starts')
    parser.add_argument('--again', action='store_true', help='render clips again that are there already')
    parser.add_argument('--out', default=None, help='default: <WORK_DIR>/vis')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    cfg = load_config(args)
    out_dir = os.path.abspath(args.out or cfg.paths.vis_dir)
    os.makedirs(out_dir, exist_ok=True)
    if args.max_cm <= 0 or args.seconds <= 0:
        raise SystemExit('--max-cm and --seconds must be positive')

    if args.runs:
        runs = parse_named(args.runs)
    else:
        found = default_runs(cfg)
        runs = collections.OrderedDict((name, found[name]) for name in args.backbones if name in found)
        for name in args.backbones:
            if name not in found:
                log('WARNING: no trained %s in %s - it is left out' % (layout.BACKBONE_LABELS[name], cfg.paths.runs_dir))
    if not runs:
        raise SystemExit('no trained run to show - train the backbones first (runpod/02_train_backbones.sh)')
    test_sets = parse_named(args.test_sets) if args.test_sets else find_test_sets(cfg)
    if not test_sets:
        raise SystemExit('no test set in %s - run runpod/01_preprocess.sh first' % os.path.join(cfg.paths.data_dir, 'test'))
    set_name, set_path = next(iter(test_sets.items()))
    test_file = set_path if os.path.isfile(set_path) else os.path.join(set_path, 'test.pt')
    rate = float(cfg.data.fps)
    stride = max(1, int(args.stride))

    device = get_device(args.device)
    tp = tp_bridge.load_from_cfg(cfg)
    body = tp_bridge.body_model(tp)
    faces = outward_faces(body)
    models = [load_model(tp, name, path, args.checkpoint, device) for name, path in runs.items()]
    log('bodies: Ground truth, %s. Written to %s' % (', '.join(m['label'] for m in models), out_dir))
    if args.seqs:
        seqs = [s for s in load_test_set(set_path) if s['index'] in set(args.seqs)]
    else:
        seqs = load_test_set(set_path, max_seqs=args.num_seqs)
    if not seqs:
        raise SystemExit('no motion to render in %s' % set_path)

    index_file = os.path.join(out_dir, 'mesh_videos.json')
    clips = {}
    if os.path.isfile(index_file):
        try:
            clips = dict(load_json(index_file).get('clips', {}))
        except Exception:
            clips = {}
    setup = 'v%d %s %s %g s stride %d start %d max %g cm elev %g azim %s' % (
        STAMP_VERSION, args.mode, args.checkpoint, args.seconds, stride, args.start, args.max_cm, args.elev, args.azim)
    weights = ' + '.join('%s: %s' % (m['label'], file_stamp(m['source'])) for m in models)

    written, failed = [], 0
    with torch.no_grad():
        for seq in seqs:
            tag = '%s_%03d' % (file_name(set_name), seq['index'])
            stamp = ' | '.join((setup, weights, file_stamp(test_file), 'motion %d' % seq['index']))
            old = clips.get(tag) or {}
            if not args.again and old.get('stamp') == stamp and os.path.isfile(os.path.join(out_dir, old.get('video', '?'))):
                log('%s is there already (--again renders it once more)' % old['video'])
                written.append(old['video'])
                continue
            started = time.time()
            total = seq['pose'].shape[0]
            clip = max(2, min(int(round(args.seconds * rate)), total))
            x = tp.utils.normalize_and_concat(seq['acc'], seq['ori'])
            if not torch.isfinite(x).all():
                log('WARNING: "%s" has readings that are not finite - it is left out' % seq['name'])
                continue
            truth_pose = tp.art.math.axis_angle_to_rotation_matrix(seq['pose']).view(-1, 24, 3, 3)
            truth_pose[:, UNPREDICTED_JOINTS] = torch.eye(3)      # the networks do not predict these joints either
            start = liveliest_start(truth_pose, clip) if args.start < 0 else max(0, min(args.start, total - clip))
            frames = torch.arange(start, start + clip, stride)
            end = start + clip if args.mode == 'online' else total
            if args.azim is None:                                 # from the front, a little from the side
                forward = truth_pose[start, 0, :, 2]
                azim = math.degrees(math.atan2(float(forward[0]), float(forward[2]))) + 35.0
            else:
                azim = float(args.azim)
            axes = camera_axes(azim, float(args.elev))
            height = seq['tran'][frames, 1]
            truth = pose_bodies(body, truth_pose[frames].contiguous(), height)
            bodies = [{'label': 'Ground truth', 'camera': truth @ axes.T, 'distance': None}]
            numbers = []
            for m in models:
                pose_p, _ = predict(m['net'], x[:end].to(device), args.mode)
                pose_p = pose_p.reshape(-1, 24, 3, 3)[frames].float().cpu().contiguous()
                pose_p[:, UNPREDICTED_JOINTS] = torch.eye(3)
                vertices = pose_bodies(body, pose_p, height)
                distance = (vertices - truth).norm(dim=2) * 100.0
                bodies.append({'label': m['label'], 'camera': vertices @ axes.T, 'distance': distance})
                numbers.append({'label': m['label'], 'source': m['source'],
                                'mesh_error_cm': round(float(distance.mean()), 3)})
            ground = float(truth[..., 1].min()) * math.cos(math.radians(float(args.elev)))
            caption = '%s, %s inference.' % (set_name, args.mode)
            if len(bodies) >= 3:                                  # with fewer bodies the picture is too narrow for it
                caption += ' Hands and feet are kept straight in every body.'
            log('rendering "%s": %.1f s from %.1f s on, %d pictures' % (seq['name'], clip / rate, start / rate,
                                                                        frames.shape[0]))
            try:
                video, image, still = mesh_video(seq['name'], caption, (frames.float() / rate).tolist(), bodies, faces,
                                                 float(args.max_cm), float(args.elev), ground,
                                                 os.path.join(out_dir, 'mesh_' + tag), rate / stride)
            except Exception as error:
                failed += 1
                log('WARNING: the video of "%s" failed: %s: %s' % (seq['name'], type(error).__name__, error))
                continue
            clips[tag] = {'stamp': stamp, 'video': os.path.basename(video), 'image': os.path.basename(image),
                          'test_set': set_name, 'motion': seq['name'], 'motion_index': int(seq['index']),
                          'first_frame': int(start), 'frames': int(clip), 'stride': stride, 'mode': args.mode,
                          'from_second': round(start / rate, 2), 'to_second': round((start + clip) / rate, 2),
                          'image_at_second': round(float(frames[still]) / rate, 2),
                          'viewer': {'azim': round(azim, 2), 'elev': float(args.elev)}, 'models': numbers}
            save_json({'about': 'Body-surface videos of rmi.mesh_video: gray on the ground truth, fully red at max_cm '
                                'or more away from it. mesh_error_cm is the mean distance over the surface and the '
                                'pictures of the clip.',
                       'max_cm': float(args.max_cm), 'clips': clips}, index_file)
            written.append(os.path.basename(video))
            log('wrote %s and %s in %s (mesh error in this clip: %s)' % (
                video, os.path.basename(image), fmt_time(time.time() - started),
                ', '.join('%s %.1f cm' % (n['label'], n['mesh_error_cm']) for n in numbers)))
    if failed and not written:
        raise SystemExit('none of the videos could be made (the messages are above)')
    log('%d videos in %s' % (len(written), out_dir))


if __name__ == '__main__':
    main()
