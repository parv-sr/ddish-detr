"""Dense class-agnostic centre supervision from a fused encoder feature map."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class CentreHeatmap(nn.Module):
    """Learned full-resolution upsampling; no decoder or query-selection changes."""
    def __init__(self, channels, stride):
        super().__init__()
        self.stride = stride
        self.proj = nn.Sequential(nn.Conv2d(channels, 64, 3, padding=1),
                                  nn.GroupNorm(8, 64), nn.SiLU(),
                                  nn.Conv2d(64, stride * stride, 1),
                                  nn.PixelShuffle(stride))
        nn.init.constant_(self.proj[3].bias, -2.19)

    def forward(self, feature):
        return self.proj(feature)


@torch.no_grad()
def centre_targets(labels, height, width, device, sigma=1.5):
    """Max-composed Gaussians centred at the pixel containing each annotated point.

    Targets use box centres only. Overlapping Gaussians never add intensity.
    Multiple centres in the same input pixel share one peak.
    """
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Heatmap sigma must be finite and positive")
    radius = math.ceil(3 * sigma)
    axis = torch.arange(-radius, radius + 1, device=device)
    dy, dx = torch.meshgrid(axis, axis, indexing="ij")
    dx, dy = dx.flatten(), dy.flatten()
    weights = torch.exp(-(dx.float().square() + dy.float().square()) / (2 * sigma**2))
    targets = torch.zeros((len(labels), 1, height, width), device=device, dtype=torch.float32)
    for b, lab in enumerate(labels):
        xy = lab["boxes"][:, :2].float().to(device)
        x = (xy[:, 0] * width).floor().long().clamp(0, width - 1)
        y = (xy[:, 1] * height).floor().long().clamp(0, height - 1)
        xx, yy = x[:, None] + dx, y[:, None] + dy
        inside = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
        index = yy.clamp(0, height-1) * width + xx.clamp(0, width-1)
        value = weights[None, :].expand_as(xx) * inside
        targets[b, 0].view(-1).scatter_reduce_(0, index.flatten(), value.flatten(),
                                               reduce="amax", include_self=True)
    return targets


def heatmap_loss(logits, target):
    """CentreNet-style modified focal loss; normalize by distinct positive pixels."""
    z = logits.float()
    p = z.sigmoid()
    positive = target.eq(1)
    pos = -F.logsigmoid(z) * (1-p).square() * positive
    neg = -F.logsigmoid(-z) * p.square() * (1-target).pow(4) * (~positive)
    return (pos.sum() + neg.sum()) / positive.sum().clamp_min(1)
