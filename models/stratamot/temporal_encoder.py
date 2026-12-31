"""Per-track masked history readout (L2) with trajectory geometry, quality bias, and clean anchor."""
import torch
from torch import nn

from .track_memory import QUALITY_DIM, last_valid_indices


def _relative_trajectory_features(boxes, times, masks, current_time, *, last_idx=None, last_box=None):
    """Build 13D translation/scale-invariant trajectory features anchored at the last valid slot."""
    m, k, _ = boxes.shape
    device = boxes.device
    boxes = boxes.float()
    times = times.float()
    valid = ~masks

    if last_box is None:
        if last_idx is None:
            last_idx = last_valid_indices(masks)
        rows = torch.arange(m, device=device)
        last_box = boxes[rows, last_idx]
    else:
        last_box = last_box.float()
    w_last = last_box[:, 2:3].clamp_min(1e-4)
    h_last = last_box[:, 3:4].clamp_min(1e-4)

    dcx = (boxes[..., 0] - last_box[:, 0:1]) / h_last
    dcy = (boxes[..., 1] - last_box[:, 1:2]) / h_last
    dw = torch.log(boxes[..., 2].clamp_min(1e-4) / w_last)
    dh = torch.log(boxes[..., 3].clamp_min(1e-4) / h_last)
    rel_offset = torch.stack((dcx, dcy, dw, dh), dim=-1).clamp(-10.0, 10.0)

    scale = torch.cat((h_last, h_last, w_last, h_last), dim=-1)[:, None, :]
    vel = torch.zeros_like(boxes)
    if k > 1:
        dt = (times[:, 1:] - times[:, :-1]).clamp_min(1.0)[..., None]
        step_valid = (valid[:, 1:] & valid[:, :-1])[..., None]
        vel[:, 1:] = torch.where(step_valid, ((boxes[:, 1:] - boxes[:, :-1]) / (dt * scale)).clamp(-5.0, 5.0), 0.0)

    acc = torch.zeros_like(boxes)
    if k > 2:
        acc_valid = (valid[:, 2:] & valid[:, 1:-1] & valid[:, :-2])[..., None]
        acc[:, 2:] = torch.where(acc_valid, (vel[:, 2:] - vel[:, 1:-1]).clamp(-5.0, 5.0), 0.0)

    ct = torch.as_tensor(current_time, device=device, dtype=torch.float32)
    if ct.ndim == 1:
        ct = ct[:, None]
    delta_t = torch.log1p((ct - times).clamp_min(0.0))[..., None]
    return torch.cat((rel_offset, vel, acc, delta_t), dim=-1).masked_fill(masks[..., None], 0.0)


class TalkingHeadAttn(nn.Module):
    """Intra-track slot self-attention with Talking-Heads mixing and strict padding mask."""

    def __init__(self, dim, num_heads=8, use_talking_heads=True, dropout=0.0):
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = int(num_heads)
        self.use_talking_heads = bool(use_talking_heads)
        self.scale = (dim // self.num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(float(dropout))
        if self.use_talking_heads:
            self.proj_l = nn.Linear(self.num_heads, self.num_heads, bias=False)
            self.proj_w = nn.Linear(self.num_heads, self.num_heads, bias=False)
            nn.init.eye_(self.proj_l.weight)
            nn.init.eye_(self.proj_w.weight)
        else:
            self.proj_l = self.proj_w = None

    def forward(self, x, key_padding_mask=None):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        attn = q.float() @ k.float().transpose(-2, -1)
        if self.use_talking_heads:
            attn = torch.nn.functional.linear(
                attn.permute(0, 2, 3, 1), self.proj_l.weight.float()
            ).permute(0, 3, 1, 2)
        if key_padding_mask is not None:
            valid_k = ~key_padding_mask
            all_masked = ~valid_k.any(dim=-1, keepdim=True)
            first_col = torch.arange(n, device=x.device)[None, :] == 0
            safe_pad = key_padding_mask & ~(all_masked & first_col)
            attn = attn.masked_fill(safe_pad[:, None, None, :], -torch.inf)
        attn = attn.softmax(dim=-1)
        if key_padding_mask is not None:
            valid_mask = (~key_padding_mask)[:, None, None, :].float()
            attn = attn * valid_mask
        if self.use_talking_heads:
            attn = torch.nn.functional.linear(
                attn.permute(0, 2, 3, 1), self.proj_w.weight.float()
            ).permute(0, 3, 1, 2)
            if key_padding_mask is not None:
                attn = attn * valid_mask
        out = self.drop(self.proj((attn @ v.float()).transpose(1, 2).reshape(b, n, c).to(x.dtype)))
        if key_padding_mask is not None:
            out = out.masked_fill(key_padding_mask[..., None], 0.0)
        return out


class TrackTemporalEncoder(nn.Module):
    def __init__(self, hidden_dim=256, num_heads=8, num_layers=2, *,
                 use_geom=False, geom_keys_only=False, use_read_quality=False, use_clean_anchor=False,
                 use_slot_attn=False, use_talking_heads=True, dropout=0.0,
                 ffn_dim=0):
        super().__init__()
        self.num_heads = int(num_heads)
        self.use_geom = bool(use_geom)
        self.geom_keys_only = bool(geom_keys_only)
        self.use_read_quality = bool(use_read_quality)
        self.use_clean_anchor = bool(use_clean_anchor)
        self.use_slot_attn = bool(use_slot_attn)
        self.ffn_dim = int(ffn_dim)
        if self.ffn_dim < 0:
            raise ValueError("ffn_dim must be non-negative")
        self.layers = nn.ModuleList(
            nn.MultiheadAttention(hidden_dim, num_heads, dropout=float(dropout), batch_first=True)
            for _ in range(num_layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(num_layers))
        self.drop = nn.Dropout(float(dropout))
        self.time = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        if self.use_geom:
            self.geom_proj = nn.Linear(13, hidden_dim)
            nn.init.zeros_(self.geom_proj.weight)
            nn.init.zeros_(self.geom_proj.bias)
        if self.use_read_quality:
            self.quality_bias = nn.Linear(QUALITY_DIM, self.num_heads)
            nn.init.zeros_(self.quality_bias.weight)
            nn.init.zeros_(self.quality_bias.bias)
        if self.use_slot_attn:
            self.slot_norm1 = nn.LayerNorm(hidden_dim)
            self.slot_attn = TalkingHeadAttn(
                hidden_dim, num_heads=self.num_heads, use_talking_heads=use_talking_heads, dropout=dropout
            )
            self.slot_norm2 = nn.LayerNorm(hidden_dim)
            self.slot_bias_head = nn.Linear(hidden_dim, self.num_heads)
            nn.init.zeros_(self.slot_bias_head.weight)
            nn.init.zeros_(self.slot_bias_head.bias)
        # Placed last with zero RNG draw when ffn_dim == 0 to preserve baseline initializations.
        if self.ffn_dim > 0:
            self.ffns = nn.ModuleList()
            self.ffn_norms = nn.ModuleList()
            for _ in range(num_layers):
                block = nn.Sequential(
                    nn.Linear(hidden_dim, self.ffn_dim),
                    nn.ReLU(),
                    nn.Linear(self.ffn_dim, hidden_dim),
                )
                nn.init.zeros_(block[-1].weight)
                nn.init.zeros_(block[-1].bias)
                self.ffns.append(block)
                self.ffn_norms.append(nn.LayerNorm(hidden_dim))
        else:
            self.ffns = None
            self.ffn_norms = None

    def forward(self, query, features, masks, times, current_time, *,
                boxes=None, qualities=None, anchor=None, last_idx=None, last_box=None):
        if not len(query) or not features.shape[1]:
            return query
        all_valid = bool(anchor is not None and anchor.get("all_valid", False))
        if all_valid:
            valid = None
            safe_masks = masks
        else:
            valid = (~masks).any(-1)
            safe_masks = masks.clone()
            safe_masks[~valid, 0] = False
        history = features.masked_fill(masks[..., None], 0)
        ct = torch.as_tensor(current_time, device=times.device, dtype=torch.float32)
        ct_2d = ct[:, None] if ct.ndim == 1 else ct
        delta = (ct_2d - times).clamp_min(0)
        keys = history + self.time(torch.log1p(delta)[..., None].to(history.dtype))
        values = history
        if self.use_geom and boxes is not None and last_box is None:
            if last_idx is None:
                last_idx = last_valid_indices(masks)
            last_box = boxes.float()[torch.arange(boxes.shape[0], device=boxes.device), last_idx]
        if self.use_geom and boxes is not None:
            geom_emb = self.geom_proj(
                _relative_trajectory_features(boxes, times, masks, current_time, last_idx=last_idx, last_box=last_box).to(history.dtype)
            ).masked_fill(masks[..., None], 0)
            keys = keys + geom_emb
            if not self.geom_keys_only:
                values = values + geom_emb
        keys = keys.masked_fill(masks[..., None], 0)

        q_seq = qualities
        if self.use_clean_anchor and anchor is not None and anchor.get("anchor_features") is not None:
            anc_feat = anchor["anchor_features"].to(dtype=history.dtype)
            anc_time = anchor["anchor_times"].to(device=times.device, dtype=torch.float32)
            anc_valid = anchor["anchor_valid"].to(device=times.device, dtype=torch.bool)
            anc_delta = (ct - anc_time).clamp_min(0.0)
            anc_k = anc_feat + self.time(torch.log1p(anc_delta)[:, None].to(history.dtype))
            anc_v = anc_feat
            if self.use_geom and boxes is not None and anchor.get("anchor_boxes") is not None:
                m_cnt = boxes.shape[0]
                w_last = last_box[:, 2].clamp_min(1e-4)
                h_last = last_box[:, 3].clamp_min(1e-4)
                ab = anchor["anchor_boxes"].float()
                rel_anc = torch.stack((
                    (ab[:, 0] - last_box[:, 0]) / h_last,
                    (ab[:, 1] - last_box[:, 1]) / h_last,
                    torch.log(ab[:, 2].clamp_min(1e-4) / w_last),
                    torch.log(ab[:, 3].clamp_min(1e-4) / h_last),
                ), dim=-1).clamp(-10.0, 10.0)
                anc_geom_raw = torch.cat(
                    (rel_anc, rel_anc.new_zeros((m_cnt, 8)), torch.log1p(anc_delta)[:, None]), dim=-1
                ).to(history.dtype)
                anc_geom = self.geom_proj(anc_geom_raw)
                anc_k = anc_k + anc_geom
                if not self.geom_keys_only:
                    anc_v = anc_v + anc_geom
            anc_mask = (~anc_valid) if all_valid else ~(anc_valid & valid)
            anc_k = anc_k.masked_fill(anc_mask[:, None], 0)
            anc_v = anc_v.masked_fill(anc_mask[:, None], 0)
            keys = torch.cat((keys, anc_k[:, None, :]), dim=1)
            values = torch.cat((values, anc_v[:, None, :]), dim=1)
            safe_masks = torch.cat((safe_masks, anc_mask[:, None]), dim=1)
            if q_seq is not None and anchor.get("anchor_qualities") is not None:
                aq = anchor["anchor_qualities"].to(device=q_seq.device, dtype=q_seq.dtype)
                if aq.shape[-1] < q_seq.shape[-1]:
                    aq = torch.nn.functional.pad(aq, (0, q_seq.shape[-1] - aq.shape[-1]))
                q_seq = torch.cat((q_seq, aq[:, None, :q_seq.shape[-1]]), dim=1)

        bias = None
        if self.use_read_quality and q_seq is not None:
            q_in = q_seq.to(query.dtype)
            if q_in.shape[-1] < QUALITY_DIM:
                q_in = torch.nn.functional.pad(q_in, (0, QUALITY_DIM - q_in.shape[-1]))
            bias = self.quality_bias(q_in[..., :QUALITY_DIM])

        if self.use_slot_attn:
            slot_in = self.slot_norm1(keys).masked_fill(safe_masks[..., None], 0)
            slot_ctx = self.slot_norm2(keys + self.slot_attn(slot_in, key_padding_mask=safe_masks))
            slot_delta = self.slot_bias_head(slot_ctx)
            bias = slot_delta if bias is None else (bias + slot_delta)

        if bias is not None:
            bias = bias.clamp(-6.0, 2.0).permute(0, 2, 1)
            bias = bias.masked_fill(safe_masks[:, None, :], -torch.inf)
            attn_mask = bias.reshape(len(query) * self.num_heads, 1, -1)
            for i, (attention, norm) in enumerate(zip(self.layers, self.norms)):
                message = attention(query[:, None], keys, values, attn_mask=attn_mask, need_weights=False)[0][:, 0]
                msg = self.drop(message)
                query = norm(query + (msg if all_valid else msg.masked_fill(~valid[:, None], 0)))
                if self.ffns is not None:
                    ffn_delta = self.drop(self.ffns[i](query))
                    query = self.ffn_norms[i](query + (ffn_delta if all_valid else ffn_delta.masked_fill(~valid[:, None], 0)))
        else:
            for i, (attention, norm) in enumerate(zip(self.layers, self.norms)):
                message = attention(query[:, None], keys, values, key_padding_mask=safe_masks, need_weights=False)[0][:, 0]
                msg = self.drop(message)
                query = norm(query + (msg if all_valid else msg.masked_fill(~valid[:, None], 0)))
                if self.ffns is not None:
                    ffn_delta = self.drop(self.ffns[i](query))
                    query = self.ffn_norms[i](query + (ffn_delta if all_valid else ffn_delta.masked_fill(~valid[:, None], 0)))
        return query
