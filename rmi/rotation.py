"""Rotation helpers in plain PyTorch (any leading batch dimensions).

The 6D representation follows TransPose's articulate.math: the six numbers are the first two
columns of the rotation matrix. rmi.selftest compares these helpers with the repository's functions.
"""

import torch
import torch.nn.functional as F


def r6d_to_matrix(x):
    """(..., 6) -> (..., 3, 3)."""
    a1, a2 = x[..., :3], x[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


def matrix_to_r6d(rot):
    """(..., 3, 3) -> (..., 6)."""
    return torch.cat((rot[..., :, 0], rot[..., :, 1]), dim=-1)


def rotation_angle(rot1, rot2):
    """Geodesic angle in radians between rotation matrices (..., 3, 3)."""
    rel = torch.matmul(rot1.transpose(-1, -2), rot2)
    cos = (rel.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.0) / 2.0
    return torch.acos(cos.clamp(-1.0 + 1e-7, 1.0 - 1e-7))


def axis_angle_to_quaternion(aa):
    """(..., 3) axis-angle -> unit quaternions (..., 4) in wxyz order."""
    angle = aa.norm(dim=-1, keepdim=True)
    half = 0.5 * angle
    scale = torch.where(angle < 1e-4, 0.5 - angle * angle / 48.0, torch.sin(half) / angle.clamp(min=1e-12))
    return torch.cat((torch.cos(half), aa * scale), dim=-1)


def quaternion_to_matrix(q):
    """(..., 4) wxyz quaternions (normalised here) -> (..., 3, 3)."""
    w, x, y, z = F.normalize(q, dim=-1).unbind(dim=-1)
    rot = torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                       2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                       2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), dim=-1)
    return rot.reshape(q.shape[:-1] + (3, 3))


def axis_angle_to_matrix(aa):
    """(..., 3) axis-angle -> (..., 3, 3)."""
    return quaternion_to_matrix(axis_angle_to_quaternion(aa))


def matrix_to_quaternion(rot):
    """(..., 3, 3) -> unit quaternions (..., 4) in wxyz order with w >= 0."""
    shape = rot.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = rot.reshape(-1, 9).unbind(dim=-1)
    # 4w^2, 4x^2, 4y^2, 4z^2: the largest one selects the numerically safest of the four solutions
    sq = torch.stack((1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22), dim=-1)
    candidates = torch.stack((
        torch.stack((sq[:, 0], m21 - m12, m02 - m20, m10 - m01), dim=-1),
        torch.stack((m21 - m12, sq[:, 1], m10 + m01, m02 + m20), dim=-1),
        torch.stack((m02 - m20, m10 + m01, sq[:, 2], m12 + m21), dim=-1),
        torch.stack((m10 - m01, m02 + m20, m12 + m21, sq[:, 3]), dim=-1)), dim=1)          # (N, 4, 4)
    best = sq.argmax(dim=-1)
    quat = F.normalize(candidates[torch.arange(best.shape[0], device=best.device), best], dim=-1)
    quat = torch.where(quat[:, :1] < 0, -quat, quat)
    return quat.reshape(shape + (4,))


def quaternion_to_axis_angle(q):
    """(..., 4) unit wxyz quaternions -> axis-angle (..., 3) with the angle in [0, pi]."""
    q = torch.where(q[..., :1] < 0, -q, q)
    vec = q[..., 1:]
    norm = vec.norm(dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(norm, q[..., :1])
    scale = torch.where(norm < 1e-6, torch.full_like(norm, 2.0), angle / norm.clamp(min=1e-12))
    return vec * scale


def matrix_to_axis_angle(rot):
    """(..., 3, 3) -> axis-angle (..., 3)."""
    return quaternion_to_axis_angle(matrix_to_quaternion(rot))


def slerp(q0, q1, weight):
    """Spherical interpolation of unit quaternions (..., 4); weight broadcasts against (..., 1)."""
    dot = (q0 * q1).sum(dim=-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)
    dot = dot.abs().clamp(max=1.0)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)
    near = sin_theta < 1e-6
    safe = sin_theta.clamp(min=1e-12)
    w0 = torch.where(near, 1.0 - weight, torch.sin((1.0 - weight) * theta) / safe)
    w1 = torch.where(near, weight, torch.sin(weight * theta) / safe)
    return w0 * q0 + w1 * q1
