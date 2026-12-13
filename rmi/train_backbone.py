"""Trains one backbone: transpose | transformer | lstm.

    python -m rmi.train_backbone --backbone transformer --resume        (runpod/02_train_backbones.sh)

All three backbones go through this one script with the same settings file, so data, window
sampling (same seed -> same windows in the same order), losses, optimiser, learning-rate schedule,
number of epochs and steps are identical. Only the network differs.

Training recipe (TransPose paper; the repository itself ships no training code):
* each of the five sub-networks is trained on its own loss; no gradient crosses a stage boundary
* Pose-S1: IMU -> leaf joint positions                                   (MSE)
* Pose-S2: leaf joints + IMU -> all joint positions                      (MSE)
* Pose-S3: all joints + IMU -> 6D rotations of 15 joints                 (MSE)
* Trans-B1: leaf joints + IMU -> foot contact                            (binary cross-entropy)
* Trans-B2: all joints + IMU -> root velocity                            (cumulative velocity loss)
* S2 / S3 are fed ground-truth joint positions with Gaussian noise (sigma 0.04), the translation
  heads the joints predicted by the pose stages (settings train.stage_inputs / train.trans_inputs)
"""

import argparse
import math
import os
import time

import torch

from . import layout, tp_bridge
from .data import ShardData, has_split
from .losses import backbone_losses
from .models import STAGES, CascadeBackbone, build_spec, cascade, param_table, run_stage
from .rotation import r6d_to_matrix, rotation_angle
from .settings import add_common_args, load_config, settings_changes
from .utils import (atomic_torch_save, choose_data_device, cpu_state_dict, fmt_time, get_device, log, lr_at,
                    save_json, set_seed, torch_load)

SELECT_METRIC = 'pose_deg'      # validation metric that decides which epoch is "best"


def build_backbone(name, cfg, tp=None):
    """Returns (network, spec). ``spec`` is None for the repository's own TransPoseNet."""
    if name == 'transpose':
        tp = tp if tp is not None else tp_bridge.load_from_cfg(cfg)
        return tp_bridge.build_transpose_net(tp), None
    spec = build_spec(name, cfg.model, window=int(cfg.train.seq_lens[0]))
    return CascadeBackbone(spec), spec


def split_targets(batch):
    """(B, T, 236) -> IMU input and the targets of the five sub-networks."""
    full = batch[..., layout.JOINT]
    leaf = full.reshape(full.shape[:-1] + (23, 3))[..., layout.LEAF_IN_FULL, :].reshape(full.shape[:-1] + (15,))
    return (batch[..., layout.IMU], leaf, full, batch[..., layout.POSE], batch[..., layout.CONTACT],
            batch[..., layout.VEL])


def training_losses(net, batch, tcfg, noise_gen=None):
    """One loss per sub-network (dict keyed by stage name)."""
    imu, leaf_t, full_t, pose_t, contact_t, vel_t = split_targets(batch)
    std = float(tcfg.joint_noise_std)

    def noisy(x):
        if std <= 0:
            return x
        return x + std * torch.randn(x.shape, generator=noise_gen, device=x.device, dtype=x.dtype)

    leaf_p, _ = run_stage(net.pose_s1, imu)
    if tcfg.stage_inputs == 'gt_noise':
        full_p, _ = run_stage(net.pose_s2, torch.cat((noisy(leaf_t), imu), dim=-1))
        pose_p, _ = run_stage(net.pose_s3, torch.cat((noisy(full_t), imu), dim=-1))
        full_chain = None
    elif tcfg.stage_inputs == 'predicted':
        full_p, _ = run_stage(net.pose_s2, torch.cat((leaf_p.detach(), imu), dim=-1))
        pose_p, _ = run_stage(net.pose_s3, torch.cat((full_p.detach(), imu), dim=-1))
        full_chain = full_p.detach()
    else:
        raise ValueError('train.stage_inputs must be "gt_noise" or "predicted"')

    if tcfg.trans_inputs == 'predicted':
        if full_chain is None:      # what S2 produces from the predicted leaf joints, as at test time
            with torch.no_grad():
                full_chain, _ = run_stage(net.pose_s2, torch.cat((leaf_p.detach(), imu), dim=-1))
        leaf_in, full_in = leaf_p.detach(), full_chain
    elif tcfg.trans_inputs == 'gt_noise':
        leaf_in, full_in = noisy(leaf_t), noisy(full_t)
    else:
        raise ValueError('train.trans_inputs must be "predicted" or "gt_noise"')
    contact_p, _ = run_stage(net.tran_b1, torch.cat((leaf_in, imu), dim=-1))
    vel_p, _ = run_stage(net.tran_b2, torch.cat((full_in, imu), dim=-1))
    return backbone_losses(leaf_p, full_p, pose_p, contact_p, vel_p, leaf_t, full_t, pose_t, contact_t, vel_t,
                           tcfg.vel_windows)


@torch.no_grad()
def validate(net, data, seq_len, batch_size, device):
    """Errors of the full pipeline (every stage fed by the previous one, as at test time)."""
    was_training = net.training
    net.eval()
    sums, frames = {}, 0
    for batch in data.eval_windows(seq_len, batch_size):
        batch = batch.to(device)
        imu, leaf_t, full_t, pose_t, contact_t, vel_t = split_targets(batch)
        leaf_p, full_p, pose_p, contact_p, vel_p, _ = cascade(net, imu)
        angle = rotation_angle(r6d_to_matrix(pose_p.reshape(-1, 15, 6)), r6d_to_matrix(pose_t.reshape(-1, 15, 6)))
        values = {
            'leaf_cm': 100.0 * (leaf_p - leaf_t).reshape(-1, 5, 3).norm(dim=-1).mean(),
            'joint_cm': 100.0 * (full_p - full_t).reshape(-1, 23, 3).norm(dim=-1).mean(),
            'pose_deg': torch.rad2deg(angle).mean(),
            'contact_acc': 100.0 * ((contact_p > 0).float() == contact_t).float().mean(),
            'vel_cm_s': 100.0 * layout.VEL_SCALE * (vel_p - vel_t).norm(dim=-1).mean(),
        }
        n = batch.shape[0] * batch.shape[1]
        for key, value in values.items():
            sums[key] = sums.get(key, 0.0) + float(value) * n
        frames += n
    net.train(was_training)
    return {key: value / frames for key, value in sums.items()} if frames else {}


def main():
    parser = argparse.ArgumentParser(description='Train one backbone.')
    parser.add_argument('--backbone', required=True, choices=layout.BACKBONES)
    parser.add_argument('--run-dir', default=None, help='default: <WORK_DIR>/runs/<backbone>')
    parser.add_argument('--resume', action='store_true', help='continue from <run-dir>/last.pt if it exists')
    parser.add_argument('--device', default='auto')
    add_common_args(parser)
    args = parser.parse_args()
    cfg = load_config(args)
    tcfg = cfg.train
    device = get_device(args.device)
    run_dir = args.run_dir or os.path.join(cfg.paths.runs_dir, args.backbone)
    os.makedirs(run_dir, exist_ok=True)
    set_seed(int(tcfg.seed))
    torch.backends.cudnn.benchmark = True

    # ---- network -------------------------------------------------------------------------
    net, spec = build_backbone(args.backbone, cfg)
    table = param_table(net)
    reference = param_table(CascadeBackbone(build_spec('lstm', cfg.model, window=int(tcfg.seq_lens[0]))))
    log('backbone: %s' % layout.BACKBONE_LABELS[args.backbone])
    for key in STAGES + ('pose', 'translation', 'total'):
        log('  %-12s %10d parameters   (TransPose layout: %10d, %+.2f %%)'
            % (key, table[key], reference[key], 100.0 * (table[key] - reference[key]) / reference[key]))
    save_json({'backbone': args.backbone, 'params': table, 'transpose_layout': reference, 'spec': spec},
              os.path.join(run_dir, 'params.json'))
    net.to(device).train()

    # ---- data ----------------------------------------------------------------------------
    train = ShardData(cfg.paths.data_dir, 'train')
    val = ShardData(cfg.paths.data_dir, 'val') if has_split(cfg.paths.data_dir, 'val') else None
    data_device = choose_data_device(train.nbytes, device, tcfg.data_device)
    train.to(data_device)
    log('train: %d motions, %.2f hours (%.1f GB on %s)' % (len(train.seq_len), train.num_frames / 216000.0,
                                                          train.nbytes / 2.0 ** 30, data_device))
    lens, probs = [], []
    for length, prob in zip(tcfg.seq_lens, tcfg.seq_len_probs):
        if train.num_windows(int(length)) > 0 and prob > 0:
            lens.append(int(length))
            probs.append(float(prob))
        else:
            log('WARNING: no training motion is %d frames long - this window length is not used' % length)
    if not lens:
        raise SystemExit('no training windows: all motions are shorter than the window lengths %s' % tcfg.seq_lens)
    probs = torch.tensor(probs) / sum(probs)
    main_len = int(tcfg.seq_lens[0])
    frames_per_batch = int(tcfg.batch_size) * main_len
    steps_per_epoch = int(tcfg.steps_per_epoch) or max(1, int(math.ceil(train.num_frames / float(frames_per_batch))))
    total_steps = int(tcfg.epochs) * steps_per_epoch
    warmup_steps = int(round(float(tcfg.warmup_frac) * total_steps))
    val_len = None
    if val is not None:
        val_len = next((n for n in sorted({int(n) for n in tcfg.seq_lens}, reverse=True)
                        if int((val.seq_len >= n).sum()) > 0), None)
        if val_len is None:
            log('WARNING: all validation motions are shorter than the windows - training without validation')
            val = None
        else:
            log('val:   %d motions, %.2f hours, windows of %d frames' % (len(val.seq_len), val.num_frames / 216000.0,
                                                                        val_len))
    log('%d epochs x %d steps, %d frames per step, window lengths %s' % (tcfg.epochs, steps_per_epoch,
                                                                        frames_per_batch, lens))

    # ---- optimiser, resume ---------------------------------------------------------------
    optimizer = torch.optim.Adam(net.parameters(), lr=float(tcfg.lr), weight_decay=float(tcfg.weight_decay))
    start_epoch, best, history = 0, None, []
    last_file, best_file = os.path.join(run_dir, 'last.pt'), os.path.join(run_dir, 'best.pt')
    if args.resume and os.path.isfile(last_file):
        ckpt = torch_load(last_file)
        if ckpt.get('backbone') != args.backbone:
            raise SystemExit('%s holds a "%s" run, not "%s"' % (last_file, ckpt.get('backbone'), args.backbone))
        changes = settings_changes(ckpt['config'], cfg.to_dict())
        if changes:
            log('WARNING: the settings differ from the ones this run was started with: ' + '; '.join(changes))
        net.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch, best, history = int(ckpt['epoch']), ckpt['best'], ckpt['history']
        log('resumed after epoch %d' % start_epoch)
        del ckpt
    if start_epoch >= int(tcfg.epochs):
        log('this run already finished its %d epochs - nothing to do' % tcfg.epochs)
        return

    sampler = torch.Generator()                      # window lengths and positions: the same for every backbone
    noise_gen = torch.Generator(device=device)       # joint noise
    seed = int(tcfg.seed)
    run_start = time.time()
    lr = float(tcfg.lr)
    for epoch in range(start_epoch, int(tcfg.epochs)):
        sampler.manual_seed(seed * 1000003 + epoch)
        noise_gen.manual_seed(seed * 1000003 + 500000 + epoch)
        torch.manual_seed(seed * 1000003 + 900000 + epoch)            # dropout, position offsets
        net.train()
        running = {name: 0.0 for name in STAGES}
        epoch_start = time.time()
        for i in range(steps_per_epoch):
            step = epoch * steps_per_epoch + i
            lr = lr_at(step, total_steps, float(tcfg.lr), float(tcfg.min_lr), warmup_steps)
            for group in optimizer.param_groups:
                group['lr'] = lr
            length = lens[int(torch.multinomial(probs, 1, generator=sampler))]
            batch = train.sample(length, max(1, int(round(frames_per_batch / float(length)))), sampler)
            batch = batch.to(device, non_blocking=True)

            losses = training_losses(net, batch, tcfg, noise_gen)
            optimizer.zero_grad(set_to_none=True)
            sum(losses.values()).backward()
            if float(tcfg.grad_clip) > 0:
                for name in STAGES:
                    torch.nn.utils.clip_grad_norm_(getattr(net, name).parameters(), float(tcfg.grad_clip))
            optimizer.step()

            for name in STAGES:
                running[name] += float(losses[name].detach())
            if not all(math.isfinite(v) for v in running.values()):
                raise SystemExit('the loss became NaN / infinite at epoch %d, step %d - lower train.lr' % (epoch + 1, i + 1))
            if (i + 1) % int(tcfg.log_every) == 0 or i + 1 == steps_per_epoch:
                done = (epoch - start_epoch) * steps_per_epoch + i + 1
                left = (total_steps - step - 1) * (time.time() - run_start) / done
                log('epoch %3d/%d step %4d/%d  lr %.2e  %s  (%s left)' % (
                    epoch + 1, tcfg.epochs, i + 1, steps_per_epoch, lr,
                    '  '.join('%s %.4f' % (name[-2:], running[name] / (i + 1)) for name in STAGES), fmt_time(left)))

        metrics = validate(net, val, val_len, int(tcfg.val_batch_size), device) if val is not None else {}
        score = metrics.get(SELECT_METRIC)
        improved = val is None or (score is not None and (best is None or score < best['score']))
        if improved:
            best = {'epoch': epoch + 1, 'score': score, 'metrics': metrics}
        history.append({'epoch': epoch + 1, 'lr': lr, 'seconds': time.time() - epoch_start,
                        'train': {name: running[name] / steps_per_epoch for name in STAGES}, 'val': metrics})
        if metrics:
            log('epoch %3d validation: %s%s' % (epoch + 1, '  '.join('%s %.3f' % kv for kv in sorted(metrics.items())),
                                               '   <- best so far' if improved else ''))

        state = cpu_state_dict(net)
        ckpt = {'backbone': args.backbone, 'model': state, 'spec': spec, 'config': cfg.to_dict(), 'epoch': epoch + 1,
                'best': best, 'history': history, 'params': table, 'steps_per_epoch': steps_per_epoch}
        if improved:
            atomic_torch_save(ckpt, best_file)
        atomic_torch_save(dict(ckpt, optimizer=optimizer.state_dict()), last_file)
        if args.backbone == 'transpose':        # plain weight files that the repository's TransPoseNet loads itself
            atomic_torch_save(state, os.path.join(run_dir, 'transpose_weights_last.pt'))
            if improved:
                atomic_torch_save(state, os.path.join(run_dir, 'transpose_weights_best.pt'))
        save_json(history, os.path.join(run_dir, 'history.json'))

    save_json({'backbone': args.backbone, 'epochs': int(tcfg.epochs), 'steps_per_epoch': steps_per_epoch,
               'best': best, 'final': history[-1], 'params': table}, os.path.join(run_dir, 'done.json'))
    log('finished %s: best %s = %s at epoch %s' % (args.backbone, SELECT_METRIC,
                                                    'n/a' if not best or best['score'] is None else '%.3f' % best['score'],
                                                    best['epoch'] if best else 'n/a'))


if __name__ == '__main__':
    main()
