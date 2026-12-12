"""Trains the GRU that repairs missing sensor readings (the sensor-only stage of the project).

    python -m rmi.train_gru --resume                    (runpod/03_train_gru.sh)

Scenario: one forearm or shank IMU is silent for 6-30 frames (100-500 ms at 60 fps); head and pelvis
always report. The 2-layer, 128-unit GRU sees the 72 input features with the silent sensor held at
its last reading, the 6-value mask and the 6-value gap age, and predicts the hidden readings. It is
causal and changes nothing but the missing readings. Outages grow from short to long during the
first part of training (curriculum).

Reported: reconstruction error of the hidden readings (acceleration in m/s^2, orientation in
degrees) for the GRU and for the causal baseline that simply holds the last reading - overall, per
sensor and by gap age. Written to <run-dir>/gru_eval.json.
"""

import argparse
import math
import os
import time

import torch

from . import layout
from .data import ShardData, has_split
from .models import GRURepair
from .outage import causal_fill, reading_errors, sample_valid_mask
from .settings import add_common_args, load_config
from .utils import (atomic_torch_save, choose_data_device, count_params, cpu_state_dict, fmt_time, get_device, log,
                    lr_at, save_json, set_seed, torch_load)

EVAL_SEED = 20261212


def outage_batch(x, generator, gcfg, gap_max):
    """Hides readings of x (B, T, 72). Returns the mask, the hold-last fill and the gap age."""
    valid = sample_valid_mask(x.shape[0], x.shape[1], generator, int(gcfg.gap_min), int(gap_max),
                              int(gcfg.gaps_per_window), gcfg.sensors).to(x.device)
    filled, age = causal_fill(x, valid)
    return valid, filled, age


def repair_losses(repaired, target, valid):
    """Mean squared error over the hidden readings only: (acceleration, orientation)."""
    batch, frames, _ = target.shape
    missing = 1.0 - valid
    count = missing.sum().clamp(min=1.0)
    acc = (repaired[..., :18] - target[..., :18]).reshape(batch, frames, 6, 3).pow(2).sum(dim=-1)
    ori = (repaired[..., 18:] - target[..., 18:]).reshape(batch, frames, 6, 9).pow(2).sum(dim=-1)
    return (acc * missing).sum() / count, (ori * missing).sum() / count


@torch.no_grad()
def evaluate_repair(model, data, gcfg, device, seed=EVAL_SEED):
    """Error of the hidden readings for the GRU and for holding the last reading."""
    was_training = model.training
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    max_age = int(gcfg.gap_max)
    methods = ('gru', 'hold')

    def zeros(n):
        return torch.zeros(n, dtype=torch.float64)

    by_age = {m: {'acc': zeros(max_age + 1), 'ori': zeros(max_age + 1)} for m in methods}
    by_sensor = {m: {'acc': zeros(layout.N_SENSORS), 'ori': zeros(layout.N_SENSORS)} for m in methods}
    age_count, sensor_count = zeros(max_age + 1), zeros(layout.N_SENSORS)
    for batch in data.eval_windows(int(gcfg.seq_len), int(gcfg.batch_size)):
        x = batch.to(device)
        valid, filled, age = outage_batch(x, generator, gcfg, gcfg.gap_max)
        repaired, _ = model(filled, valid, age)
        missing = valid < 0.5
        age_index = age[missing].long().clamp(max=max_age).cpu()
        sensor_index = missing.nonzero()[:, 2].cpu()
        ones = torch.ones(age_index.shape[0], dtype=torch.float64)
        age_count.index_add_(0, age_index, ones)
        sensor_count.index_add_(0, sensor_index, ones)
        for method, prediction in (('gru', repaired), ('hold', filled)):
            for key, error in zip(('acc', 'ori'), reading_errors(prediction, x)):
                values = error[missing].double().cpu()
                by_age[method][key].index_add_(0, age_index, values)
                by_sensor[method][key].index_add_(0, sensor_index, values)
    model.train(was_training)

    total = float(age_count.sum())
    if total == 0:
        return {}
    result = {'hidden_readings': int(total), 'age_frames': list(range(1, max_age + 1)),
              'readings_by_age': age_count[1:].tolist()}
    for method in methods:
        entry = {}
        for key, unit in (('acc', 'ms2'), ('ori', 'deg')):
            entry['%s_%s' % (key, unit)] = float(by_age[method][key].sum() / total)
            entry['%s_by_age' % key] = (by_age[method][key][1:] / age_count[1:].clamp(min=1.0)).tolist()
            entry['%s_by_sensor' % key] = {layout.SENSOR_NAMES[s]: float(by_sensor[method][key][s] / sensor_count[s])
                                           for s in range(layout.N_SENSORS) if sensor_count[s] > 0}
        result[method] = entry
    result['error_reduction_percent'] = {
        'acc': 100.0 * (1.0 - result['gru']['acc_ms2'] / max(result['hold']['acc_ms2'], 1e-12)),
        'ori': 100.0 * (1.0 - result['gru']['ori_deg'] / max(result['hold']['ori_deg'], 1e-12))}
    return result


def relative_error(metrics):
    """Selection score: GRU error relative to hold-last, summed over acceleration and orientation
    (2.0 = no better than holding the last reading)."""
    if not metrics:
        return None
    return (metrics['gru']['acc_ms2'] / max(metrics['hold']['acc_ms2'], 1e-12)
            + metrics['gru']['ori_deg'] / max(metrics['hold']['ori_deg'], 1e-12))


def describe(metrics):
    return ('acceleration %.3f vs %.3f m/s^2, orientation %.2f vs %.2f deg (GRU vs hold-last)'
            % (metrics['gru']['acc_ms2'], metrics['hold']['acc_ms2'], metrics['gru']['ori_deg'],
               metrics['hold']['ori_deg']))


def main():
    parser = argparse.ArgumentParser(description='Train the GRU sensor repair.')
    parser.add_argument('--run-dir', default=None, help='default: <WORK_DIR>/runs/gru')
    parser.add_argument('--resume', action='store_true', help='continue from <run-dir>/last.pt if it exists')
    parser.add_argument('--device', default='auto')
    add_common_args(parser)
    args = parser.parse_args()
    cfg = load_config(args)
    gcfg = cfg.gru
    device = get_device(args.device)
    run_dir = args.run_dir or os.path.join(cfg.paths.runs_dir, 'gru')
    os.makedirs(run_dir, exist_ok=True)
    set_seed(int(gcfg.seed))
    torch.backends.cudnn.benchmark = True
    if int(gcfg.gap_min) < 1 or int(gcfg.gap_max) < int(gcfg.gap_min):
        raise SystemExit('gru.gap_min / gru.gap_max must satisfy 1 <= gap_min <= gap_max')
    if any(s not in (0, 1, 2, 3, 4, 5) for s in gcfg.sensors) or not gcfg.sensors:
        raise SystemExit('gru.sensors must list sensor indices between 0 and 5')

    model = GRURepair(int(gcfg.hidden), int(gcfg.layers)).to(device).train()
    log('GRU repair: %d layers x %d units, %d parameters' % (gcfg.layers, gcfg.hidden, count_params(model)))

    seq_len, batch_size = int(gcfg.seq_len), int(gcfg.batch_size)
    train = ShardData(cfg.paths.data_dir, 'train', columns=layout.IMU)
    if train.num_windows(seq_len) == 0:
        raise SystemExit('no training motion is %d frames long (gru.seq_len)' % seq_len)
    train.to(choose_data_device(train.nbytes, device, gcfg.data_device))
    val = ShardData(cfg.paths.data_dir, 'val', columns=layout.IMU) if has_split(cfg.paths.data_dir, 'val') else None
    if val is not None and val.num_windows(seq_len) == 0:
        val = None
    log('train: %d motions, %.2f hours%s' % (len(train.seq_len), train.num_frames / 216000.0,
                                            '' if val is not None else '   (no validation data)'))
    steps_per_epoch = int(gcfg.steps_per_epoch) or max(1, int(math.ceil(train.num_frames / float(batch_size * seq_len))))
    total_steps = int(gcfg.epochs) * steps_per_epoch
    warmup_steps = int(round(float(gcfg.warmup_frac) * total_steps))
    ramp_steps = max(1, int(float(gcfg.curriculum_frac) * total_steps))

    optimizer = torch.optim.Adam(model.parameters(), lr=float(gcfg.lr))
    start_epoch, best, history = 0, None, []
    last_file, best_file = os.path.join(run_dir, 'last.pt'), os.path.join(run_dir, 'best.pt')
    if args.resume and os.path.isfile(last_file):
        ckpt = torch_load(last_file)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch, best, history = int(ckpt['epoch']), ckpt['best'], ckpt['history']
        log('resumed after epoch %d' % start_epoch)
        del ckpt

    sampler = torch.Generator()
    seed = int(gcfg.seed)
    run_start = time.time()
    for epoch in range(start_epoch, int(gcfg.epochs)):
        sampler.manual_seed(seed * 1000003 + epoch)
        torch.manual_seed(seed * 1000003 + 900000 + epoch)
        model.train()
        running = {'acc': 0.0, 'ori': 0.0}
        epoch_start = time.time()
        lr, gap_max = float(gcfg.lr), int(gcfg.gap_max)
        for i in range(steps_per_epoch):
            step = epoch * steps_per_epoch + i
            lr = lr_at(step, total_steps, float(gcfg.lr), float(gcfg.min_lr), warmup_steps)
            for group in optimizer.param_groups:
                group['lr'] = lr
            # curriculum: the longest outage grows from gap_min to gap_max
            gap_max = int(gcfg.gap_min) + int(round((int(gcfg.gap_max) - int(gcfg.gap_min))
                                                    * min(1.0, step / float(ramp_steps))))
            x = train.sample(seq_len, batch_size, sampler).to(device, non_blocking=True)
            valid, filled, age = outage_batch(x, sampler, gcfg, gap_max)
            repaired, _ = model(filled, valid, age)
            acc_loss, ori_loss = repair_losses(repaired, x, valid)
            loss = float(gcfg.acc_weight) * acc_loss + float(gcfg.ori_weight) * ori_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if float(gcfg.grad_clip) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(gcfg.grad_clip))
            optimizer.step()

            running['acc'] += float(acc_loss.detach())
            running['ori'] += float(ori_loss.detach())
            if not (math.isfinite(running['acc']) and math.isfinite(running['ori'])):
                raise SystemExit('the loss became NaN / infinite at epoch %d, step %d - lower gru.lr' % (epoch + 1, i + 1))
            if (i + 1) % int(gcfg.log_every) == 0 or i + 1 == steps_per_epoch:
                done = (epoch - start_epoch) * steps_per_epoch + i + 1
                left = (total_steps - step - 1) * (time.time() - run_start) / done
                log('epoch %3d/%d step %4d/%d  lr %.2e  gaps <= %2d frames  acc %.5f  ori %.5f  (%s left)' % (
                    epoch + 1, gcfg.epochs, i + 1, steps_per_epoch, lr, gap_max, running['acc'] / (i + 1),
                    running['ori'] / (i + 1), fmt_time(left)))

        metrics = evaluate_repair(model, val, gcfg, device) if val is not None else {}
        score = relative_error(metrics)
        improved = val is None or (score is not None and (best is None or score < best['score']))
        if improved:
            best = {'epoch': epoch + 1, 'score': score}
        history.append({'epoch': epoch + 1, 'lr': lr, 'gap_max': gap_max, 'seconds': time.time() - epoch_start,
                        'train': {key: value / steps_per_epoch for key, value in running.items()},
                        'val': {m: {k: metrics[m][k] for k in ('acc_ms2', 'ori_deg')} for m in ('gru', 'hold')}
                        if metrics else {}})
        if metrics:
            log('epoch %3d validation: %s%s' % (epoch + 1, describe(metrics), '   <- best so far' if improved else ''))
        ckpt = {'model': cpu_state_dict(model), 'spec': model.spec(), 'config': cfg.to_dict(), 'epoch': epoch + 1,
                'best': best, 'history': history}
        if improved:
            atomic_torch_save(ckpt, best_file)
        atomic_torch_save(dict(ckpt, optimizer=optimizer.state_dict()), last_file)
        save_json(history, os.path.join(run_dir, 'history.json'))

    # ---- final report with the best checkpoint ---------------------------------------------
    chosen = best_file if os.path.isfile(best_file) else last_file
    if not os.path.isfile(chosen):
        raise SystemExit('no checkpoint in %s' % run_dir)
    ckpt = torch_load(chosen)
    model.load_state_dict(ckpt['model'])
    report = {'checkpoint': chosen, 'epoch': ckpt['epoch'], 'parameters': count_params(model),
              'scenario': {'gap_frames': [int(gcfg.gap_min), int(gcfg.gap_max)], 'fps': cfg.data.fps,
                           'sensors': [layout.SENSOR_NAMES[s] for s in gcfg.sensors],
                           'gaps_per_window': int(gcfg.gaps_per_window), 'window_frames': seq_len}}
    for split in ('val', 'test'):
        if not has_split(cfg.paths.data_dir, split):
            continue
        data = ShardData(cfg.paths.data_dir, split, columns=layout.IMU)
        if data.num_windows(seq_len) == 0:
            continue
        report[split] = evaluate_repair(model, data, gcfg, device)
        log('%-4s (epoch %d): %s' % (split, ckpt['epoch'], describe(report[split])))
        log('      error reduction: acceleration %.1f %%, orientation %.1f %%' % (
            report[split]['error_reduction_percent']['acc'], report[split]['error_reduction_percent']['ori']))
    save_json(report, os.path.join(run_dir, 'gru_eval.json'))
    log('wrote %s' % os.path.join(run_dir, 'gru_eval.json'))


if __name__ == '__main__':
    main()
