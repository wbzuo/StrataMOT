"""Bidirectional identity hypotheses; GT insertion never alters recall metrics."""
import torch
from torch import nn


class CandidateBuilder(nn.Module):
    def __init__(self, topk_det=16, topk_track=16):
        super().__init__()
        if topk_det < 1 or topk_track < 1:
            raise ValueError("Candidate budgets must be positive")
        self.topk_det, self.topk_track = int(topk_det), int(topk_track)

    def forward(self, scores, forced_pairs=None, *, det_stream_ids=None, track_stream_ids=None):
        n, m = scores.shape
        mask = torch.zeros_like(scores, dtype=torch.bool)
        if n and m:
            if det_stream_ids is not None and track_stream_ids is not None:
                same_stream = det_stream_ids[:, None] == track_stream_ids[None, :]
                s = scores.detach().masked_fill(~same_stream, -torch.inf)
                mask_d = torch.zeros_like(mask)
                vals_d, idx_d = s.topk(min(m, self.topk_det), dim=1)
                mask_d.scatter_(1, idx_d, torch.isfinite(vals_d))
                mask_t = torch.zeros_like(mask)
                vals_t, idx_t = s.topk(min(n, self.topk_track), dim=0)
                mask_t.scatter_(0, idx_t, torch.isfinite(vals_t))
                mask = (mask_d | mask_t) & same_stream
            else:
                mask.scatter_(1, scores.detach().topk(min(m, self.topk_det), dim=1).indices, True)
                mask.scatter_(0, scores.detach().topk(min(n, self.topk_track), dim=0).indices, True)
        natural = mask.clone()
        if forced_pairs is not None and forced_pairs.numel():
            forced_pairs = forced_pairs.to(device=scores.device, dtype=torch.long)
            if (forced_pairs.ndim != 2 or forced_pairs.shape[1] != 2
                    or (forced_pairs < 0).any()
                    or (forced_pairs[:, 0] >= n).any() or (forced_pairs[:, 1] >= m).any()):
                raise ValueError("forced_pairs must contain valid detection/track indices")
            mask[forced_pairs[:, 0], forced_pairs[:, 1]] = True
        return mask.nonzero(), mask, natural
