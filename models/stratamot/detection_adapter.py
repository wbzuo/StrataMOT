"""Select final-layer DETR observations and capture backbone features externally."""
import torch
from torch import nn

from utils.nested_tensor import NestedTensor, nested_tensor_from_tensor_list


def run_detector_with_backbone_feats(detector, samples, return_backbone_feats=False):
    """Run an unmodified Deformable DETR detector and optionally capture C2/C3/C4 via hooks.

    Keeps official ``models/deformable_detr/`` completely untouched while preserving full
    autograd connectivity through C3 (layer2) and C4 (layer3), including under
    ``torch.utils.checkpoint.checkpoint(..., use_reentrant=False)``.
    """
    backbone = getattr(detector, "backbone", None)
    body = getattr(backbone[0], "body", None) if backbone is not None and len(backbone) > 0 else None
    if not return_backbone_feats or body is None:
        return detector(samples)
    if not isinstance(samples, NestedTensor):
        samples = nested_tensor_from_tensor_list(samples)

    captured = {}
    handles = []
    for layer_name, key, detach in (("layer1", "c2", True), ("layer2", "c3", False), ("layer3", "c4", False)):
        mod = body[layer_name] if isinstance(body, nn.ModuleDict) and layer_name in body else getattr(body, layer_name, None)
        if mod is not None:
            handles.append(mod.register_forward_hook(
                lambda _m, _i, out, _k=key, _d=detach: captured.__setitem__(_k, out.detach() if _d else out)
            ))
    try:
        out = detector(samples)
    finally:
        for h in handles:
            h.remove()

    c2 = captured.get("c2")
    c3 = captured.get("c3")
    c4 = captured.get("c4")
    if detector.training and c3 is not None and c3.is_cuda and torch.is_autocast_enabled("cuda"):
        c2 = c2.to(torch.bfloat16) if c2 is not None else None
        c3 = c3.to(torch.bfloat16)
        c4 = c4.to(torch.bfloat16) if c4 is not None else None

    mask = samples.mask
    valid_h = (~mask[:, :, 0]).sum(dim=1, dtype=torch.int64)
    valid_w = (~mask[:, 0, :]).sum(dim=1, dtype=torch.int64)
    out["backbone_c2"] = c2
    out["backbone_c3"] = c3
    out["backbone_c4"] = c4
    out["valid_hw"] = torch.stack((valid_h, valid_w), dim=-1)
    out["padded_hw"] = mask.new_tensor(
        [[mask.shape[1], mask.shape[2]]] * mask.shape[0], dtype=torch.int64
    )
    return out


def resolve_max_detections(config, default=100):
    """Resolve per-frame detection cap; inherits official DETR_NUM_QUERIES when RIDE_MAX_DETECTIONS is omitted."""
    if config is not None:
        val = config.get("RIDE_MAX_DETECTIONS")
        if val is not None:
            return int(val)
        val = config.get("DETR_NUM_QUERIES")
        if val is not None:
            return int(val)
    return None if default is None else int(default)


class DetectionAdapter(nn.Module):
    def __init__(self, max_detections=100, score_threshold=0.3, config=None, detach_boxes_scores=False):
        super().__init__()
        self.motip_protocol = bool((config or {}).get("RIDE_MOTIP_PROTOCOL", False))
        if config is not None:
            max_detections = resolve_max_detections(config, default=max_detections)
            score_threshold = config.get("DET_THRESH", score_threshold)
            detach_boxes_scores = config.get("RIDE_DETACH_DET_BOXES_SCORES", detach_boxes_scores)
        if max_detections < 1:
            raise ValueError("max_detections must be positive")
        self.max_detections = int(max_detections)
        self.score_threshold = float(score_threshold)
        self.detach_boxes_scores = bool(detach_boxes_scores)

    def forward(self, outputs, batch_index=0, required_indices=None, image_hw=None, area_threshold=0.0):
        logits = outputs["pred_logits"][batch_index]
        boxes = outputs["pred_boxes"][batch_index]
        # Deformable DETR uses independent foreground logits, including when
        # the identity classifier uses a softmax.
        scores = logits.sigmoid().amax(-1)
        if self.motip_protocol:
            height, width = image_hw if image_hw is not None else (1, 1)
            areas = boxes[:, 2] * width * boxes[:, 3] * height
            keep = (scores > self.score_threshold) & (areas > area_threshold)
        else:
            keep = scores >= self.score_threshold
        if not self.motip_protocol and area_threshold > 0 and image_hw is not None:
            height, width = image_hw
            areas = (boxes[:, 2] * width) * (boxes[:, 3] * height)
            keep = keep & (areas >= area_threshold)
        return self._gather(outputs, batch_index, scores, keep.nonzero().flatten(), required_indices)

    @torch.no_grad()
    def select_context(self, frames):
        """Threshold independent context rows together. Sort each ragged row as in forward."""
        if not frames:
            return {}
        scores = torch.cat([raw["pred_logits"] for raw in frames.values()]).sigmoid().amax(-1)
        if self.motip_protocol:
            boxes = torch.cat([raw["pred_boxes"] for raw in frames.values()])
            keep = (scores > self.score_threshold) & (boxes[..., 2] * boxes[..., 3] > 0)
        else:
            keep = scores >= self.score_threshold
        lengths = keep.sum(1).tolist()
        indices = keep.nonzero(as_tuple=True)[1].split(lengths)
        rows = iter(zip(scores.unbind(), indices))
        return {
            t: [self._gather(raw, b, *next(rows)) for b in range(len(raw["pred_logits"]))]
            for t, raw in frames.items()
        }

    def _gather(self, outputs, batch_index, scores, selected, required_indices=None):
        boxes = outputs["pred_boxes"][batch_index]
        # Keep DETR query order for deterministic Object-Max ties.
        if not self.motip_protocol or len(selected) > self.max_detections:
            selected = selected[scores[selected].argsort(descending=True)[:self.max_detections]]
        natural = selected
        if required_indices is not None:
            selected = torch.unique(torch.cat((selected, required_indices.to(selected))), sorted=True)
        sel_boxes = boxes[selected]
        sel_scores = scores[selected]
        if self.detach_boxes_scores:
            sel_boxes = sel_boxes.detach()
            sel_scores = sel_scores.detach()
        return {"features": outputs["outputs"][batch_index, selected],
                "boxes": sel_boxes,
                "scores": sel_scores, "indices": selected,
                "natural_indices": natural}

    select = forward
