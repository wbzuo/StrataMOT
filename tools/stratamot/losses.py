"""Geometric loss primitives for online tracking."""
import torch


def aligned_giou(boxes, targets):
    """GIoU for corresponding normalized cxcywh boxes without an NxN allocation."""
    lo1, hi1 = boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2
    lo2, hi2 = targets[:, :2] - targets[:, 2:] / 2, targets[:, :2] + targets[:, 2:] / 2
    intersection = (torch.minimum(hi1, hi2) - torch.maximum(lo1, lo2)).clamp_min(0).prod(-1)
    union = boxes[:, 2:].prod(-1) + targets[:, 2:].prod(-1) - intersection
    enclosure = (torch.maximum(hi1, hi2) - torch.minimum(lo1, lo2)).clamp_min(0).prod(-1)
    return intersection / union.clamp_min(1e-8) - (enclosure - union) / enclosure.clamp_min(1e-8)
