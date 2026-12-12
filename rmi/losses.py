"""Training losses of the five sub-networks (the ones described in the TransPose paper)."""

import torch.nn.functional as F


def velocity_loss(pred, target, windows=(1, 3, 9, 27)):
    """Cumulative-velocity loss of Trans-B2: squared error of the velocity summed over groups of
    n consecutive frames, added up for every n in ``windows`` (n longer than the sequence is skipped).
    pred / target: (B, T, 3)."""
    batch, frames, _ = pred.shape
    total = pred.new_zeros(())
    for n in windows:
        if n > frames:
            continue
        groups = frames // n
        diff = (pred[:, :groups * n] - target[:, :groups * n]).reshape(batch, groups, n, 3).sum(dim=2)
        total = total + diff.pow(2).sum(dim=-1).mean()
    return total


def backbone_losses(leaf_p, full_p, pose_p, contact_p, vel_p, leaf_t, full_t, pose_t, contact_t, vel_t, vel_windows):
    return {
        'pose_s1': F.mse_loss(leaf_p, leaf_t),
        'pose_s2': F.mse_loss(full_p, full_t),
        'pose_s3': F.mse_loss(pose_p, pose_t),
        'tran_b1': F.binary_cross_entropy_with_logits(contact_p, contact_t),
        'tran_b2': velocity_loss(vel_p, vel_t, vel_windows),
    }
