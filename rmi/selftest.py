"""Quick checks that the cloned TransPose repository and this project fit together.

    python -m rmi.selftest          (run by runpod/00_setup.sh; takes well under a minute, no data needed)

Each check compares this project's code with the repository's own functions on small random
inputs, so that convention mistakes (joint order, rotation format, scaling) are found before any
GPU time is spent.
"""

import argparse
import math
import sys
import traceback

import torch

from . import evaluate_outage, layout, tp_bridge
from .evaluate import Scorer
from .infer import predict
from .losses import velocity_loss
from .models import (POSE_STAGES, STAGES, CascadeBackbone, GRURepair, build_spec, cascade, check_transformer_formula,
                     param_table, run_stage)
from .outage import causal_fill, reading_errors, sample_valid_mask
from .preprocess import SensorVertices, sequence_data, synth_acc
from .rotation import (axis_angle_to_matrix, matrix_to_axis_angle, matrix_to_r6d, r6d_to_matrix, rotation_angle)
from .settings import add_common_args, load_config
from .train_backbone import build_backbone, training_losses
from .utils import get_device


def synthetic_motion(frames=150, seed=0):
    """A smooth random motion: local rotations (frames, 24, 3, 3), translation (frames, 3), shape (10,)."""
    gen = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 2 * math.pi, frames)
    base = 0.25 * torch.randn(1, 24, 3, generator=gen)
    swing = 0.35 * torch.randn(1, 24, 3, generator=gen)
    phase = 2 * math.pi * torch.rand(1, 24, 3, generator=gen)
    pose = base + swing * torch.sin(t.view(-1, 1, 1) + phase)
    tran = torch.stack((0.6 * torch.sin(t), 0.9 + 0.03 * torch.sin(3 * t), 0.6 * torch.cos(t)), dim=1)
    shape = 0.5 * torch.randn(10, generator=gen)
    return axis_angle_to_matrix(pose), tran, shape


def check_body_model(ctx):
    body = ctx['body']
    parents = [-1 if p is None else int(p) for p in body.parent]
    assert parents == layout.SMPL_PARENTS, 'unexpected SMPL kinematic tree: %s' % parents
    pose = torch.eye(3).repeat(2, 24, 1, 1)
    grot, joint = body.forward_kinematics(pose)
    rest = body.get_zero_pose_joint_and_vertex()[0]
    assert (joint - rest).abs().max() < 1e-5 and (grot - pose).abs().max() < 1e-6
    return '24 joints, %d vertices' % body._v_template.shape[0]


def check_rotations(ctx):
    art = ctx['tp'].art
    gen = torch.Generator().manual_seed(1)
    aa = torch.randn(200, 3, generator=gen)
    aa[:5] *= 1e-6                                           # tiny rotations
    rot = axis_angle_to_matrix(aa)
    assert (rot - art.math.axis_angle_to_rotation_matrix(aa)).abs().max() < 1e-5, 'axis-angle -> matrix'
    x = torch.randn(200, 6, generator=gen)
    assert (r6d_to_matrix(x) - art.math.r6d_to_rotation_matrix(x)).abs().max() < 1e-5, '6D -> matrix'
    # checked against the repository's decoder: its own encoder (rotation_matrix_to_r6d) stops inside
    # a .view() call on current PyTorch, whatever it is given
    assert (art.math.r6d_to_rotation_matrix(matrix_to_r6d(rot)) - rot).abs().max() < 1e-5, 'matrix -> 6D'
    back = axis_angle_to_matrix(matrix_to_axis_angle(rot.double()).float())
    assert (back - rot).abs().max() < 1e-4, 'matrix -> axis-angle'
    other = axis_angle_to_matrix(torch.randn(200, 3, generator=gen))
    mine = rotation_angle(rot, other)
    theirs = art.math.angle_between(rot, other).view(-1)      # uses OpenCV
    assert (mine - theirs).abs().max() < 2e-3, 'rotation angle'
    return 'match articulate.math'


def check_stage(ctx):
    rnn = ctx['tp'].net.RNN(72, 15, 256).eval()
    x = torch.randn(40, 72)
    with torch.no_grad():
        theirs = rnn(x)[0]
        mine = run_stage(rnn, x.unsqueeze(0))[0].squeeze(0)
        batched = run_stage(rnn, torch.stack((x, x.flip(0))))[0]
    assert (mine - theirs).abs().max() < 1e-5
    assert (batched[0] - theirs).abs().max() < 1e-5
    return 'batched forward equals RNN.forward'


def check_cascade(ctx):
    net = tp_bridge.build_transpose_net(ctx['tp'])
    x = torch.randn(30, 72)
    with torch.no_grad():
        theirs = net.forward(x)
        mine = cascade(net, x.unsqueeze(0))
    for a, b in zip(theirs[:5], mine[:5]):
        assert (a - b.squeeze(0)).abs().max() < 1e-5
    return 'equals TransPoseNet.forward'


def check_parameters(ctx):
    cfg = ctx['cfg']
    tables = {}
    for name in layout.BACKBONES:
        net, spec = build_backbone(name, cfg, ctx['tp'])
        tables[name] = param_table(net)
        if name == 'transformer':
            assert check_transformer_formula(spec), 'parameter formula of the Transformer stages is off'
    print('      %-12s %s' % ('', ''.join('%12s' % key for key in STAGES + ('pose', 'total'))))
    for name in layout.BACKBONES:
        print('      %-12s %s' % (name, ''.join('%12d' % tables[name][key] for key in STAGES + ('pose', 'total'))))
    for key in STAGES:
        assert tables['lstm'][key] == tables['transpose'][key], 'LSTM stage %s differs from TransPose' % key
    worst = max(abs(tables['transformer'][k] - tables['transpose'][k]) / tables['transpose'][k] for k in POSE_STAGES)
    assert worst < 0.01, 'a Transformer stage is %.1f %% away from its TransPose stage' % (100 * worst)
    return 'LSTM identical, Transformer stages within %.2f %%' % (100 * worst)


def check_targets(ctx):
    """Ground-truth targets pushed through TransPose's decoder must give back the motion."""
    tp, body, cfg = ctx['tp'], ctx['body'], ctx['cfg']
    rot, tran, shape = synthetic_motion()
    sensors = SensorVertices(body, torch.device('cpu'))
    diff = sensors.check(rot, tran, shape)
    assert diff < 1e-4, 'sensor vertices differ from the full mesh by %.2e m' % diff
    data = sequence_data(tp, body, sensors, rot, tran, shape, cfg.data, with_test_arrays=True)
    feat = data['feat']
    assert feat.shape == (rot.shape[0], layout.FEAT_DIM) and torch.isfinite(feat).all()
    assert (tp.utils.normalize_and_concat(data['acc'], data['ori']) - feat[:, layout.IMU]).abs().max() < 1e-5
    assert (axis_angle_to_matrix(data['pose']) - rot).abs().max() < 1e-4, 'axis-angle pose of the test file'

    imu, joint = feat[:, layout.IMU].contiguous(), feat[:, layout.JOINT].contiguous()
    pose6d, velocity = feat[:, layout.POSE].contiguous(), feat[:, layout.VEL].contiguous()
    leaf = joint.reshape(-1, 23, 3)[:, layout.LEAF_IN_FULL].reshape(-1, 15)
    no_contact = torch.full((feat.shape[0], 2), -20.0)       # translation then comes from the velocity branch only
    shell = tp_bridge.build_transpose_net(tp)
    shell.forward = lambda x, rnn_state=None: (leaf, joint, pose6d, no_contact, velocity, None)
    pose_p, tran_p = shell.forward_offline(imu)
    errs = tp.evaluate.PoseEvaluator().eval(pose_p, rot)
    assert errs[0, 0] < 0.05 and errs[1, 0] < 0.05, 'rotation targets do not decode to the motion: %s' % errs[:2, 0]
    assert errs[2, 0] < 0.05 and errs[3, 0] < 0.05, 'joint / mesh positions are off: %s' % errs[2:4, 0]
    step_p = (tran_p[1:] - tran_p[:-1])[:, [0, 2]]            # the decoder corrects the height itself
    step_t = (tran[1:] - tran[:-1])[:, [0, 2]]
    assert (step_p - step_t).abs().max() < 1e-4, 'velocity target does not decode to the translation'

    acc = synth_acc(torch.arange(20.0).pow(2).view(-1, 1, 1).repeat(1, 6, 3) / 3600.0)
    assert (acc[4:-4] - 2.0).abs().max() < 1e-3, 'acceleration of x = t^2 must be 2'
    return 'targets decode to the original motion (SIP %.3f deg, position %.3f cm)' % (errs[0, 0], errs[2, 0])


def check_wrapped(ctx):
    tp, cfg = ctx['tp'], ctx['cfg']
    x = sequence_data(tp, ctx['body'], SensorVertices(ctx['body'], torch.device('cpu')),
                      *synthetic_motion(frames=260, seed=3), cfg.data)['feat'][:, layout.IMU].contiguous()
    for name in ('lstm', 'transformer'):
        model = CascadeBackbone(build_spec(name, cfg.model, window=cfg.train.seq_lens[0])).eval()
        shell = tp_bridge.wrap_for_repo(tp, model)
        pose, tran = shell.forward_offline(x)
        assert pose.shape == (x.shape[0], 24, 3, 3) and tran.shape == (x.shape[0], 3), 'offline output shapes'
        assert torch.isfinite(pose).all() and torch.isfinite(tran).all()
        shell.reset()
        out = [shell.forward_online(frame) for frame in x[:32]]
        assert out[-1][0].shape == (24, 3, 3) and out[-1][1].shape == (3,), 'online output shapes'
        errs = tp.evaluate.PoseEvaluator().eval(pose, pose)
        assert errs[:4, 0].abs().max() < 1e-3
    return 'offline (%d frames) and online inference through TransPose\'s code' % x.shape[0]


def check_training(ctx):
    cfg, device = ctx['cfg'], ctx['device']
    noise = torch.Generator(device=device)
    noise.manual_seed(0)
    for name in layout.BACKBONES:
        net, _ = build_backbone(name, cfg, ctx['tp'])
        net.to(device).train()
        for frames in (40, 26):
            batch = torch.randn(3, frames, layout.FEAT_DIM, device=device)
            batch[..., layout.CONTACT] = (batch[..., layout.CONTACT] > 0).float()
            losses = training_losses(net, batch, cfg.train, noise)
            assert set(losses) == set(STAGES)
            total = sum(losses.values())
            assert torch.isfinite(total), '%s: loss is not finite' % name
            net.zero_grad()
            total.backward()
        for stage in STAGES:
            grads = [p.grad for p in getattr(net, stage).parameters() if p.grad is not None]
            assert grads and all(torch.isfinite(g).all() for g in grads), '%s: no gradient in %s' % (name, stage)
        net.eval()
        with torch.no_grad():
            out = cascade(net, torch.randn(2, 30, 72, device=device))
        assert out[2].shape == (2, 30, 90) and out[4].shape == (2, 30, 3)
    assert abs(float(velocity_loss(torch.ones(1, 27, 3), torch.zeros(1, 27, 3))) - 3 * (1 + 9 + 81 + 729)) < 1e-2
    return 'one training step per backbone on %s' % device


def check_outage(ctx):
    gen = torch.Generator().manual_seed(0)
    cfg = ctx['cfg'].gru
    x = torch.randn(4, 120, 72)
    x[..., 18:] = axis_angle_to_matrix(torch.randn(4, 120, 6, 3)).reshape(4, 120, 54)
    valid = sample_valid_mask(4, 120, gen, cfg.gap_min, cfg.gap_max, cfg.gaps_per_window, cfg.sensors)
    assert valid.shape == (4, 120, 6) and valid[:, 0].min() == 1, 'the first frame must be reported'
    assert valid[..., 4:].min() == 1, 'head and pelvis must always report'
    assert (1 - valid).sum(dim=-1).max() <= 1, 'one silent sensor at a time'
    filled, age = causal_fill(x, valid)
    sensor = torch.tensor(layout.SENSOR_OF_FEATURE)
    for b in range(4):                                       # compare with a plain loop
        last = x[b, 0].clone()
        since = torch.zeros(6)
        for t in range(120):
            ok = valid[b, t, sensor] > 0.5
            last = torch.where(ok, x[b, t], last)
            since = torch.where(valid[b, t] > 0.5, torch.zeros(6), since + 1)
            assert torch.equal(filled[b, t], last) and torch.equal(age[b, t], since)
    model = GRURepair(cfg.hidden, cfg.layers)
    repaired, _ = model(filled, valid, age)
    assert (repaired - filled).abs().max() < 1e-4, 'an untrained GRU must reproduce the hold-last fill'
    acc_err, ori_err = reading_errors(repaired, x)
    assert acc_err.shape == (4, 120, 6) and float((acc_err.detach() * valid).max()) == 0.0
    ((repaired - x) * (1 - valid[..., sensor])).pow(2).mean().backward()
    assert model.head.weight.grad is not None and torch.isfinite(model.head.weight.grad).all()
    return 'outage masks, hold-last fill and GRU repair'


def check_outage_eval(ctx):
    """The outage evaluation on one synthetic motion, with an untrained GRU and an untrained backbone."""
    tp, cfg = ctx['tp'], ctx['cfg']
    gcfg = cfg.gru
    gap_min, gap_max = int(gcfg.gap_min), int(gcfg.gap_max)
    # two full windows and a tail that is long enough for an outage of its own
    rot, tran, shape = synthetic_motion(frames=2 * int(gcfg.seq_len) + gap_max + 40, seed=5)
    x = sequence_data(tp, ctx['body'], SensorVertices(ctx['body'], torch.device('cpu')), rot, tran, shape,
                      cfg.data)['feat'][:, layout.IMU].contiguous()
    frames = x.shape[0]
    valid, plan = evaluate_outage.outage_plan(frames, torch.Generator().manual_seed(7), gcfg, 30)
    gap = plan['gap']
    assert valid.shape == (frames, layout.N_SENSORS) and valid[0].min() == 1, 'the first frame must be reported'
    assert (1 - valid).sum(dim=1).max() <= 1, 'one silent sensor at a time'
    silent = {s for s in range(layout.N_SENSORS) if valid[:, s].min() < 0.5}
    assert silent <= {int(s) for s in gcfg.sensors}, 'a sensor outside gru.sensors is silent'
    assert plan['outages'] >= 2 and int(gap.sum()) == int((valid < 0.5).sum()), 'outages of the plan'
    lengths = plan['length'][gap]
    assert int(lengths.min()) >= gap_min and int(lengths.max()) <= gap_max, 'outage lengths'
    assert bool(plan['recovery'].any()) and not bool((gap & plan['recovery']).any()), 'frames after an outage'
    bins = evaluate_outage.length_bins(gap_min, gap_max)
    assert bins[0][0] == gap_min and bins[-1][1] == gap_max, 'outage length ranges'
    groups = evaluate_outage.frame_groups(plan, bins, [int(s) for s in gcfg.sensors])
    by_length = sum(int(selector.sum()) for key, selector in groups if key.startswith('length_'))
    by_sensor = sum(int(selector.sum()) for key, selector in groups if key.startswith('sensor_'))
    assert by_length == by_sensor == int(gap.sum()), 'every outage frame belongs to one length range and one sensor'

    gru = GRURepair(int(gcfg.hidden), int(gcfg.layers)).eval()
    inputs, readings = evaluate_outage.build_inputs(x, valid, gru, torch.device('cpu'))
    assert list(inputs) == list(evaluate_outage.VARIANTS) and torch.equal(inputs['complete'], x)
    reported = valid[:, layout.SENSOR_OF_FEATURE] > 0.5
    assert torch.equal(inputs['hold'][reported], x[reported]), 'readings of a reporting sensor must not change'
    assert (inputs['gru'] - inputs['hold']).abs().max() < 1e-4, 'an untrained GRU must reproduce the hold-last fill'
    assert readings['count'] == int(gap.sum()) and readings['hold'][1] > 0, 'errors of the hidden readings'

    scorer = Scorer(tp, torch.device('cpu'))
    model = CascadeBackbone(build_spec('lstm', cfg.model, window=cfg.train.seq_lens[0])).eval()
    shell = tp_bridge.wrap_for_repo(tp, model)
    result = {}
    for version in evaluate_outage.VARIANTS:
        pose, _ = predict(shell, inputs[version], 'offline')
        scores = evaluate_outage.score_groups(scorer, pose, rot, groups)
        assert all(key in scores for key in evaluate_outage.GROUPS), 'a set of frames was not scored'
        for key, (errors, count) in scores.items():
            assert errors.shape == (5, 2) and bool(torch.isfinite(errors[:4, 0]).all()) and count >= 4, key
        result[version] = {'groups': {
            key: evaluate_outage.summarise([scores[key]], layout.REPO_METRICS if key == 'all'
                                           else evaluate_outage.POSE_METRICS) for key in evaluate_outage.GROUPS}}
    assert list(result['hold']['groups']['all']['metrics']) == layout.REPO_METRICS
    assert result['hold']['groups']['gap']['frames'] == int(gap.sum())
    share = evaluate_outage.removed_percent(result, layout.REPO_METRICS[1])
    assert share is None or share == share
    assert evaluate_outage.one_line(result['gru']).startswith('inside outages')
    return '%d outages in %d frames; complete, held and repaired input scored by TransPose\'s evaluator' % (
        plan['outages'], frames)


CHECKS = [('SMPL body model', check_body_model),
          ('rotation helpers', check_rotations),
          ('batched sub-network forward', check_stage),
          ('five-stage pipeline', check_cascade),
          ('parameter counts', check_parameters),
          ('training targets', check_targets),
          ('inference of the wrapped backbones', check_wrapped),
          ('training step', check_training),
          ('sensor outages and GRU', check_outage),
          ('outage evaluation', check_outage_eval)]


def main():
    parser = argparse.ArgumentParser(description='Checks the setup (TransPose clone, SMPL model, this project).')
    add_common_args(parser)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    cfg = load_config(args)
    torch.manual_seed(0)
    tp = tp_bridge.load_from_cfg(cfg)
    print('TransPose repository: %s (commit %s)' % (tp.dir, tp_bridge.repo_commit(tp)[:12]))
    print('PyTorch %s, device %s' % (torch.__version__, get_device(args.device)))
    ctx = {'tp': tp, 'cfg': cfg, 'device': get_device(args.device), 'body': tp_bridge.body_model(tp)}
    failed = 0
    for title, check in CHECKS:
        try:
            print('[ ok ] %s: %s' % (title, check(ctx)))
        except Exception:
            failed += 1
            print('[FAIL] %s' % title)
            traceback.print_exc()
    if failed:
        print('\n%d of %d checks failed.' % (failed, len(CHECKS)))
        sys.exit(1)
    print('\nAll %d checks passed.' % len(CHECKS))


if __name__ == '__main__':
    main()
