"""Normalized cxcywh geometry shared by pair and relational representations."""
import torch


def pair_geometry(a, b):
    """Broadcast boxes into dx,dy,log-ratios,IoU in at least FP32.

    Features may use autocast, but subtracting nearby corners and multiplying
    small box sizes must not inherit FP16/BF16 feature precision.
    """
    dtype = torch.promote_types(a.dtype, b.dtype)
    if dtype in (torch.float16, torch.bfloat16):
        dtype = torch.float32
    a, b = a.to(dtype), b.to(dtype)
    size_a, size_b = a[..., 2:].clamp_min(1e-5), b[..., 2:].clamp_min(1e-5)
    amin, amax = a[..., :2] - size_a / 2, a[..., :2] + size_a / 2
    bmin, bmax = b[..., :2] - size_b / 2, b[..., :2] + size_b / 2
    intersection = (torch.minimum(amax, bmax) - torch.maximum(amin, bmin)).clamp_min(0).prod(-1)
    union = size_a.prod(-1) + size_b.prod(-1) - intersection
    iou = (intersection / union.clamp_min(torch.finfo(dtype).tiny)).clamp(0, 1)

    # An extrapolated box can nearly collapse. Bound both the normalization
    # scale and the offsets before they enter trainable association logits.
    scale_a = size_a.clamp_min(1e-3)
    scale_b = size_b.clamp_min(1e-3)
    offsets = ((a[..., :2] - b[..., :2]) / scale_b).clamp(-10.0, 10.0)
    return torch.cat((offsets, (scale_a / scale_b).log(), iou[..., None]), dim=-1)
