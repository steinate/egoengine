"""Swing/twist projection on the rig-specific longitudinal humerus axis."""

import torch


def project_shoulder(v, axis, cap):
    n = v.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    xyz = v * (torch.sin(n / 2) / n)
    w = torch.cos(n / 2)
    twist = 2 * torch.atan2((xyz * axis).sum(-1, keepdim=True), w)
    diff = (twist.clamp(-cap, cap) - twist) / 2
    z = axis * torch.sin(diff)
    ww = torch.cos(diff)
    vp = xyz * ww + w * z + torch.linalg.cross(xyz, z)
    wp = w * ww - (xyz * z).sum(-1, keepdim=True)
    mag = vp.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    return vp * 2 * torch.atan2(mag, wp) / mag
