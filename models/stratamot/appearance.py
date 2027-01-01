"""Pillar 1: Pure-Visual Multi-Scale Appearance Head (zero external ReID, zero BatchNorm).

Reuses Deformable DETR internal ResNet backbone feature maps (C3, C4, C5) at stride-8 resolution via:
  1. True background-suppressing Semantic-Gated Multi-Scale Fusion (1x1 Conv before upsample + GroupNorm).
  2. Flip-invariant 8x8 Horizontal-Strip RoI pooling (Global + 4 horizontal body strips, Avg + Max).
  3. Foreground Gate BCE (0.1x) + Clean SupCon (0.2x, tau=0.07) supervision, scaled with det_norm_scale.

Strictly pure visual: takes zero DETR query inputs, preventing query-routing leakage.
"""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint
from torchvision.ops import roi_align


class SemanticGatedMultiScaleFusion(nn.Module):
    """True background-suppressing semantic-gated multi-scale fusion over [C3, C4, C5] (GroupNorm)."""

    def __init__(self, in_channels=(512, 1024, 2048), out_dim: int = 128):
        super().__init__()
        self.out_dim = int(out_dim)
        groups = 16 if self.out_dim % 16 == 0 else (8 if self.out_dim % 8 == 0 else 1)
        self.projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(int(c), self.out_dim, kernel_size=1, bias=False),
                nn.GroupNorm(groups, self.out_dim),
            )
            for c in in_channels
        ])
        self.gates = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.out_dim, self.out_dim, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )
            for _ in range(max(0, len(in_channels) - 1))
        ])
        self.smooth = nn.Sequential(
            nn.Conv2d(self.out_dim, self.out_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, self.out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, feats: list[torch.Tensor], return_gate: bool = False):
        if len(feats) != len(self.projs):
            raise ValueError(f"Expected {len(self.projs)} feature maps, got {len(feats)}.")
        projected = [proj(f) for proj, f in zip(self.projs, feats)]
        base = projected[0]
        target_hw = base.shape[-2:]
        if len(projected) == 1:
            out = self.smooth(base)
            return (out, base.new_ones((base.shape[0], *target_hw))) if return_gate else out
        gate = base.new_ones(base.shape)
        high_sum = base.new_zeros(base.shape)
        for p_high, gate_layer in zip(projected[1:], self.gates):
            # 1x1 conv commutes exactly with bilinear upsampling; run it at native C4/C5 resolution.
            g_logit = gate_layer[0](p_high)
            if p_high.shape[-2:] != target_hw:
                g_logit = F.interpolate(g_logit, size=target_hw, mode="bilinear", align_corners=False)
                p_high = F.interpolate(p_high, size=target_hw, mode="bilinear", align_corners=False)
            gate = gate * gate_layer[1](g_logit)
            high_sum = high_sum + p_high
        # True background suppression: both base and high-level maps are gated to ~0 on background pixels.
        out = self.smooth((base + high_sum) * gate)
        if return_gate:
            return out, gate.float().mean(dim=1)
        return out


def _resolve_hw(hw, batch_index: int = 0) -> tuple[float, float]:
    """Accept either (H, W) tuple/list or (B, 2) / (2,) tensor."""
    if isinstance(hw, torch.Tensor):
        if hw.ndim == 2:
            return float(hw[batch_index, 0].item()), float(hw[batch_index, 1].item())
        return float(hw[0].item()), float(hw[1].item())
    return float(hw[0]), float(hw[1])


def gate_foreground_bce_loss(gate_2d: torch.Tensor, gt_boxes_list, valid_hw_list, padded_hw,
                             *, stride: float = 8.0) -> torch.Tensor:
    """Class-balanced BCE encouraging semantic gate maps to focus on foreground targets."""
    del padded_hw
    bsz, fh, fw = gate_2d.shape
    stride_f = float(stride)
    losses = []
    for b in range(bsz):
        vh, vw = _resolve_hw(valid_hw_list[b] if not isinstance(valid_hw_list, torch.Tensor) else valid_hw_list, b)
        sx = min(float(fw), vw / stride_f)
        sy = min(float(fh), vh / stride_f)
        vfh = max(1, min(fh, math.ceil(sy)))
        vfw = max(1, min(fw, math.ceil(sx)))
        g = gate_2d[b, :vfh, :vfw].float().clamp(1e-5, 1.0 - 1e-5)
        boxes = gt_boxes_list[b]
        if len(boxes) == 0:
            continue
        b_t = boxes.detach().to(device=g.device, dtype=torch.float64)
        cx, cy, bw, bh = b_t.unbind(-1)
        x1 = ((cx - 0.5 * bw) * sx).floor().to(torch.long).clamp(0, vfw)
        y1 = ((cy - 0.5 * bh) * sy).floor().to(torch.long).clamp(0, vfh)
        x2 = (((cx + 0.5 * bw) * sx).floor().to(torch.long) + 1).clamp(0, vfw)
        y2 = (((cy + 0.5 * bh) * sy).floor().to(torch.long) + 1).clamp(0, vfh)
        valid_box = (x2 > x1) & (y2 > y1)
        if not valid_box.any():
            continue
        gy = torch.arange(vfh, device=g.device)[:, None]
        gx = torch.arange(vfw, device=g.device)[None, :]
        in_y = (gy[None] >= y1[valid_box, None, None]) & (gy[None] < y2[valid_box, None, None])
        in_x = (gx[None] >= x1[valid_box, None, None]) & (gx[None] < x2[valid_box, None, None])
        fg_mask = (in_y & in_x).any(dim=0)
        if not fg_mask.any() or fg_mask.all():
            continue
        fg_loss = -torch.log(g[fg_mask]).mean()
        bg_loss = -torch.log(1.0 - g[~fg_mask]).mean()
        losses.append(0.5 * (fg_loss + bg_loss))
    if not losses:
        return gate_2d.sum() * 0.0
    return torch.stack(losses).mean()


def pairwise_box_iou(boxes_cxcywh: torch.Tensor) -> torch.Tensor:
    """Return [N, N] pairwise IoU for normalized cxcywh boxes."""
    n = len(boxes_cxcywh)
    if n == 0:
        return boxes_cxcywh.new_empty((0, 0), dtype=torch.float32)
    b = boxes_cxcywh.float()
    cx, cy, w, h = b.unbind(-1)
    x1, y1 = cx - 0.5 * w, cy - 0.5 * h
    x2, y2 = cx + 0.5 * w, cy + 0.5 * h
    area = (w.clamp_min(0.0) * h.clamp_min(0.0)).clamp_min(1e-8)
    ix1 = torch.maximum(x1[:, None], x1[None, :])
    iy1 = torch.maximum(y1[:, None], y1[None, :])
    ix2 = torch.minimum(x2[:, None], x2[None, :])
    iy2 = torch.minimum(y2[:, None], y2[None, :])
    inter = (ix2 - ix1).clamp_min(0.0) * (iy2 - iy1).clamp_min(0.0)
    union = (area[:, None] + area[None, :] - inter).clamp_min(1e-8)
    return inter / union


class PureVisualAppearanceHead(nn.Module):
    """Pure-visual C3/C4/C5 Semantic-Gated Fusion (stride 8) + flip-invariant 8x8 Horizontal-Strip pooling."""

    def __init__(
        self,
        out_dim: int = 256,
        fpn_dim: int = 128,
        c3_dim: int = 512,
        c4_dim: int = 1024,
        c5_dim: int = 2048,
        fpn_stride: float = 8.0,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.out_dim = int(out_dim)
        self.fpn_dim = int(fpn_dim)
        self.fpn_stride = float(fpn_stride)
        self.use_checkpoint = bool(use_checkpoint)
        self.gated_c345 = SemanticGatedMultiScaleFusion((c3_dim, c4_dim, c5_dim), out_dim=self.fpn_dim)
        # 5 regions (Global + 4 horizontal body strips on 8x8 grid) x (Avg + Max)
        pooled_dim = 5 * 2 * self.fpn_dim
        self.proj = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Linear(pooled_dim, self.out_dim),
            nn.ReLU(inplace=True),
            nn.LayerNorm(self.out_dim),
            nn.Linear(self.out_dim, self.out_dim),
        )

    def _pool_regions(self, grid: torch.Tensor) -> torch.Tensor:
        regions = (
            grid,
            grid[:, :, 0:2, :],
            grid[:, :, 2:4, :],
            grid[:, :, 4:6, :],
            grid[:, :, 6:8, :],
        )
        feats = []
        for reg in regions:
            feats.append(reg.mean(dim=(-2, -1)))
            feats.append(reg.amax(dim=(-2, -1)))
        proj_dtype = self.proj[0].weight.dtype
        emb = self.proj(torch.cat(feats, dim=-1).to(dtype=proj_dtype))
        return F.normalize(emb.float(), dim=-1)

    def fuse_fpn(self, c3: torch.Tensor, c4: torch.Tensor, c5: torch.Tensor, return_gate: bool = False):
        if c5 is None:
            raise ValueError("PureVisualAppearanceHead requires C3, C4, and C5 backbone feature maps.")
        w_dtype = self.gated_c345.projs[0][0].weight.dtype
        return self.gated_c345(
            [c3.to(dtype=w_dtype), c4.to(dtype=w_dtype), c5.to(dtype=w_dtype)],
            return_gate=return_gate,
        )

    def forward_from_fpn(
        self,
        fpn_map: torch.Tensor,
        boxes_cxcywh: torch.Tensor,
        valid_hw,
        padded_hw,
        batch_index: int = 0,
    ) -> torch.Tensor:
        """Extract L2-normalized pure-visual strip embeddings for one frame's boxes."""
        del padded_hw
        n = len(boxes_cxcywh)
        if n == 0:
            return fpn_map.new_empty((0, self.out_dim), dtype=torch.float32)
        fpn_h, fpn_w = fpn_map.shape[-2], fpn_map.shape[-1]
        valid_h, valid_w = _resolve_hw(valid_hw, batch_index)
        sx = min(float(fpn_w), valid_w / self.fpn_stride)
        sy = min(float(fpn_h), valid_h / self.fpn_stride)
        vfh = max(1, math.ceil(sy))
        vfw = max(1, math.ceil(sx))
        valid_fpn = fpn_map[batch_index:batch_index + 1, :, :vfh, :vfw]

        boxes = boxes_cxcywh.float()
        cx, cy, bw, bh = boxes.unbind(-1)
        x1 = ((cx - 0.5 * bw) * sx).clamp(0.0, sx)
        y1 = ((cy - 0.5 * bh) * sy).clamp(0.0, sy)
        x2 = ((cx + 0.5 * bw) * sx).clamp(0.0, sx)
        y2 = ((cy + 0.5 * bh) * sy).clamp(0.0, sy)
        x2 = torch.maximum(x2, (x1 + 1e-3).clamp_max(sx))
        y2 = torch.maximum(y2, (y1 + 1e-3).clamp_max(sy))
        b_col = torch.zeros((n, 1), dtype=torch.float32, device=boxes.device)
        rois = torch.cat((b_col, torch.stack((x1, y1, x2, y2), dim=-1)), dim=-1)

        grid = roi_align(valid_fpn.float(), rois, output_size=(8, 8), spatial_scale=1.0, aligned=True)
        return self._pool_regions(grid)

    def forward(
        self,
        raw_outputs: dict,
        boxes_cxcywh: torch.Tensor,
        valid_hw,
        padded_hw,
        batch_index: int = 0,
        det_features=None,
        det_scores=None,
        return_gate: bool = False,
        detach_backbone: bool = False,
    ):
        del det_features, det_scores
        c3 = raw_outputs["backbone_c3"]
        c4 = raw_outputs["backbone_c4"]
        c5 = raw_outputs["backbone_c5"]
        if detach_backbone:
            c3, c4, c5 = c3.detach(), c4.detach(), c5.detach()
        if batch_index != 0 or c3.shape[0] > 1:
            c3_i = c3[batch_index:batch_index + 1]
            c4_i = c4[batch_index:batch_index + 1]
            c5_i = c5[batch_index:batch_index + 1]
        else:
            c3_i, c4_i, c5_i = c3, c4, c5
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            fused = _grad_checkpoint(
                lambda t_c3, t_c4, t_c5: self.fuse_fpn(t_c3, t_c4, t_c5, return_gate=return_gate),
                c3_i, c4_i, c5_i, use_reentrant=False,
            )
        else:
            fused = self.fuse_fpn(c3_i, c4_i, c5_i, return_gate=return_gate)
        fpn, gate_2d = fused if return_gate else (fused, None)
        vhw = _resolve_hw(valid_hw, batch_index)
        phw = _resolve_hw(padded_hw, batch_index)
        emb = self.forward_from_fpn(fpn, boxes_cxcywh, vhw, phw, batch_index=0)
        return (emb, gate_2d) if return_gate else emb

    def forward_batch(
        self,
        raw_outputs: dict,
        boxes_list: list[torch.Tensor],
        valid_hw_list: list[tuple[float, float]],
        padded_hw,
        batch_indices: list[int] | None = None,
        *,
        detach_backbone: bool = False,
        return_gate: bool = False,
        fpn_chunk: int = 10,
    ):
        """Batched pure-visual extraction across multiple frames in a chunk (bit-equivalent to per-frame forward)."""
        del padded_hw
        if not boxes_list:
            return ([], []) if return_gate else []
        c3 = raw_outputs["backbone_c3"]
        c4 = raw_outputs["backbone_c4"]
        c5 = raw_outputs["backbone_c5"]
        if detach_backbone:
            c3, c4, c5 = c3.detach(), c4.detach(), c5.detach()
        indices = list(range(len(boxes_list))) if batch_indices is None else [int(i) for i in batch_indices]
        results: list[torch.Tensor | None] = [None] * len(boxes_list)
        gates: list[torch.Tensor | None] = [None] * len(boxes_list) if return_gate else None
        step = max(1, int(fpn_chunk))

        for s0 in range(0, len(boxes_list), step):
            sub_pos = list(range(s0, min(s0 + step, len(boxes_list))))
            sub_idx = [indices[p] for p in sub_pos]
            idx_t = torch.tensor(sub_idx, dtype=torch.long, device=c3.device)
            c3_sub = c3.index_select(0, idx_t)
            c4_sub = c4.index_select(0, idx_t)
            c5_sub = c5.index_select(0, idx_t)
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                fused = _grad_checkpoint(
                    lambda t_c3, t_c4, t_c5: self.fuse_fpn(t_c3, t_c4, t_c5, return_gate=return_gate),
                    c3_sub, c4_sub, c5_sub, use_reentrant=False,
                )
            else:
                fused = self.fuse_fpn(c3_sub, c4_sub, c5_sub, return_gate=return_gate)
            fpn, gate_sub = fused if return_gate else (fused, None)
            if return_gate:
                for local_k, pos in enumerate(sub_pos):
                    gates[pos] = gate_sub[local_k:local_k + 1]
            fpn_h, fpn_w = fpn.shape[-2], fpn.shape[-1]

            groups: dict[tuple[int, int], list] = {}
            for local_k, pos in enumerate(sub_pos):
                if len(boxes_list[pos]) == 0:
                    results[pos] = fpn.new_empty((0, self.out_dim), dtype=torch.float32)
                    continue
                vh, vw = valid_hw_list[pos]
                sx = min(float(fpn_w), float(vw) / self.fpn_stride)
                sy = min(float(fpn_h), float(vh) / self.fpn_stride)
                vfh, vfw = max(1, math.ceil(sy)), max(1, math.ceil(sx))
                groups.setdefault((vfh, vfw), []).append((local_k, pos, sx, sy))

            for (vfh, vfw), members in groups.items():
                local_ids = torch.tensor([m[0] for m in members], dtype=torch.long, device=fpn.device)
                valid_fpn = fpn.index_select(0, local_ids)[:, :, :vfh, :vfw]
                roi_parts = []
                counts = []
                for grp_i, (_, pos, sx, sy) in enumerate(members):
                    boxes = boxes_list[pos].to(device=fpn.device, dtype=torch.float32)
                    n = len(boxes)
                    counts.append(n)
                    cx, cy, bw, bh = boxes.unbind(-1)
                    x1 = ((cx - 0.5 * bw) * sx).clamp(0.0, sx)
                    y1 = ((cy - 0.5 * bh) * sy).clamp(0.0, sy)
                    x2 = ((cx + 0.5 * bw) * sx).clamp(0.0, sx)
                    y2 = ((cy + 0.5 * bh) * sy).clamp(0.0, sy)
                    x2 = torch.maximum(x2, (x1 + 1e-3).clamp_max(sx))
                    y2 = torch.maximum(y2, (y1 + 1e-3).clamp_max(sy))
                    b_col = torch.full((n, 1), float(grp_i), dtype=torch.float32, device=fpn.device)
                    roi_parts.append(torch.cat((b_col, torch.stack((x1, y1, x2, y2), dim=-1)), dim=-1))
                rois = torch.cat(roi_parts, dim=0)
                grid = roi_align(valid_fpn.float(), rois, output_size=(8, 8), spatial_scale=1.0, aligned=True)
                embs = self._pool_regions(grid)
                for (_, pos, _, _), emb_slice in zip(members, embs.split(counts, dim=0)):
                    results[pos] = emb_slice
        return (results, gates) if return_gate else results
