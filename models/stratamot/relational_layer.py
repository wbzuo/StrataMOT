"""Sparse multihead bipartite relational layer with null-key aggregation, interleaved L2 history, and self-attention."""
import torch
from torch import nn

from .temporal_encoder import PairHistoryCrossAttention


def segment_attention(values, logits, indices, count, null_logit=None):
    """Per-segment softmax aggregation with an optional learnable null/sink logit (zero value)."""
    if not len(indices):
        if values.ndim == 3:
            return values.new_zeros((count, values.shape[1], values.shape[2]))
        return values.new_zeros((count, values.shape[-1]))
    logits_f = logits.float()
    if logits_f.ndim == 1:
        if null_logit is not None:
            null_l = torch.as_tensor(null_logit, device=logits_f.device, dtype=torch.float32).reshape(())
            maxima = null_l.detach().expand(count).clone()
            maxima.scatter_reduce_(0, indices, logits_f.detach(), reduce="amax", include_self=True)
            weights = (logits_f - maxima[indices]).exp()
            denominator = (null_l - maxima).exp().scatter_add(0, indices, weights)
        else:
            maxima = logits_f.new_full((count,), -torch.inf)
            maxima.scatter_reduce_(0, indices, logits_f.detach(), reduce="amax", include_self=True)
            weights = (logits_f - maxima[indices]).exp()
            denominator = weights.new_zeros(count).scatter_add(0, indices, weights)
        result = logits_f.new_zeros((count, values.shape[-1]))
        result.index_add_(0, indices, values.float() * (weights / denominator[indices].clamp_min(1e-8))[:, None])
        return result.to(values.dtype)

    num_heads = logits_f.shape[1]
    idx_h = indices[:, None].expand(-1, num_heads)
    if null_logit is not None:
        null_l = torch.as_tensor(null_logit, device=logits_f.device, dtype=torch.float32).reshape(1, num_heads)
        maxima = null_l.detach().expand(count, num_heads).clone()
        maxima.scatter_reduce_(0, idx_h, logits_f.detach(), reduce="amax", include_self=True)
        weights = (logits_f - maxima[indices]).exp()
        denominator = (null_l - maxima).exp().scatter_add(0, idx_h, weights)
    else:
        maxima = logits_f.new_full((count, num_heads), -torch.inf)
        maxima.scatter_reduce_(0, idx_h, logits_f.detach(), reduce="amax", include_self=True)
        weights = (logits_f - maxima[indices]).exp()
        denominator = weights.new_zeros((count, num_heads)).scatter_add(0, idx_h, weights)
    norm_w = weights / denominator[indices].clamp_min(1e-8)
    result = logits_f.new_zeros((count, num_heads, values.shape[-1]))
    result.index_add_(0, indices, values.float() * norm_w[..., None])
    return result.to(values.dtype)


def build_group_pack(stream_ids, counts_list=None):
    """Precompute stream-isolated packing metadata once per forward to avoid per-layer GPU-CPU syncs."""
    if stream_ids is None:
        return None
    n_tot = len(stream_ids)
    if n_tot <= 1:
        return None
    device = stream_ids.device
    if counts_list is not None:
        nz_counts = [int(c) for c in counts_list if int(c) > 0]
        num_groups = len(nz_counts)
        if num_groups <= 1:
            return (1, n_tot, None, None, None, None)
        max_len = max(nz_counts)
        nz_t = torch.tensor(nz_counts, dtype=torch.long, device=device)
        starts = torch.cumsum(nz_t, dim=0) - nz_t
        group_ids = torch.repeat_interleave(torch.arange(num_groups, device=device, dtype=torch.long), nz_t)
        slot_ids = torch.arange(n_tot, device=device, dtype=torch.long) - starts[group_ids]
        pad_mask = torch.arange(max_len, device=device)[None, :] >= nz_t[:, None]
        return (num_groups, max_len, group_ids, slot_ids, pad_mask, None)
    is_sorted = bool((stream_ids[1:] >= stream_ids[:-1]).all())
    if is_sorted:
        order = None
        s_sorted = stream_ids
    else:
        order = torch.argsort(stream_ids, stable=True)
        s_sorted = stream_ids[order]
    _, counts = torch.unique_consecutive(s_sorted, return_counts=True)
    num_groups = int(len(counts))
    if num_groups <= 1:
        return (1, n_tot, None, None, None, order)
    max_len = int(counts.amax().item())
    starts = torch.cumsum(counts, dim=0) - counts
    group_ids = torch.repeat_interleave(torch.arange(num_groups, device=device, dtype=torch.long), counts)
    slot_ids = torch.arange(n_tot, device=device, dtype=torch.long) - starts[group_ids]
    pad_mask = torch.arange(max_len, device=device)[None, :] >= counts[:, None]
    return (num_groups, max_len, group_ids, slot_ids, pad_mask, order)


def _grouped_self_attn(nodes, stream_ids, attn_mod, norm_mod, drop_mod, scale_param=None, pack=None):
    """Apply stream-isolated MultiheadAttention in O(S * N_max^2) without cross-stream leakage."""
    n_tot = len(nodes)
    if n_tot == 0:
        return nodes
    scale = scale_param.to(nodes.dtype) if scale_param is not None else 1.0
    if (stream_ids is None and pack is None) or n_tot == 1:
        msg = attn_mod(nodes[None], nodes[None], nodes[None], need_weights=False)[0][0]
        return norm_mod(nodes + scale * drop_mod(msg))
    if pack is None:
        pack = build_group_pack(stream_ids)
    num_groups, max_len, group_ids, slot_ids, pad_mask, order = pack
    x_sorted = nodes if order is None else nodes[order]
    if num_groups == 1:
        msg = attn_mod(x_sorted[None], x_sorted[None], x_sorted[None], need_weights=False)[0][0]
        out_sorted = norm_mod(x_sorted + scale * drop_mod(msg))
    else:
        packed = x_sorted.new_zeros((num_groups, max_len, x_sorted.shape[-1]))
        packed[group_ids, slot_ids] = x_sorted
        attn_out = attn_mod(packed, packed, packed, key_padding_mask=pad_mask, need_weights=False)[0]
        msg = attn_out[group_ids, slot_ids]
        out_sorted = norm_mod(x_sorted + scale * drop_mod(msg))
    if order is None:
        return out_sorted
    result = torch.empty_like(out_sorted)
    result[order] = out_sorted
    return result


class UnifiedRelationalLayer(nn.Module):
    def __init__(self, dim=256, heads=8, ffn_dim=1024, *, dropout=0.0,
                 node_heads=8, node_ffn_dim=1024, use_node_self_attn=True,
                 use_pair_hist=True, use_read_quality=True, layer_scale_init=0.1):
        super().__init__()
        if dim % heads:
            raise ValueError("hidden dimension must be divisible by heads")
        node_heads = int(node_heads)
        node_ffn_dim = int(node_ffn_dim)
        if node_heads < 1 or dim % node_heads:
            raise ValueError("node_heads must be positive and divide hidden dimension")
        if node_ffn_dim < 0:
            raise ValueError("node_ffn_dim must be non-negative")
        self.dim = int(dim)
        self.heads, self.head_dim = heads, dim // heads
        self.node_heads = node_heads
        self.node_head_dim = dim // node_heads
        self.node_ffn_dim = node_ffn_dim
        self.drop = nn.Dropout(float(dropout))

        self.refresh_d, self.refresh_t = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.refresh_norm = nn.LayerNorm(dim)
        self.use_pair_hist = bool(use_pair_hist)
        self.pair_hist = (
            PairHistoryCrossAttention(
                dim, heads, dropout=dropout, use_read_quality=use_read_quality,
                layer_scale_init=layer_scale_init,
            )
            if self.use_pair_hist else None
        )
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.ReLU(), nn.Linear(ffn_dim, dim))

        self.det_value, self.track_value = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.det_weight, self.track_weight = nn.Linear(dim, self.node_heads), nn.Linear(dim, self.node_heads)
        # Learnable null/sink logits prevent unmatched newborns and missed tracks from being polluted by weak edges.
        self.det_null_logit = nn.Parameter(torch.zeros(self.node_heads))
        self.track_null_logit = nn.Parameter(torch.zeros(self.node_heads))
        self.det_norm, self.track_norm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        if self.node_heads > 1:
            self.det_out = nn.Linear(dim, dim)
            self.track_out = nn.Linear(dim, dim)
        else:
            self.det_out = self.track_out = None

        if self.node_ffn_dim > 0:
            self.det_ffn = nn.Sequential(nn.Linear(dim, self.node_ffn_dim), nn.ReLU(), nn.Linear(self.node_ffn_dim, dim))
            self.track_ffn = nn.Sequential(nn.Linear(dim, self.node_ffn_dim), nn.ReLU(), nn.Linear(self.node_ffn_dim, dim))
            self.det_ffn_scale = nn.Parameter(torch.full((dim,), float(layer_scale_init)))
            self.track_ffn_scale = nn.Parameter(torch.full((dim,), float(layer_scale_init)))
            self.det_ffn_norm = nn.LayerNorm(dim)
            self.track_ffn_norm = nn.LayerNorm(dim)
        else:
            self.det_ffn = self.track_ffn = self.det_ffn_norm = self.track_ffn_norm = None
            self.det_ffn_scale = self.track_ffn_scale = None

        self.use_node_self_attn = bool(use_node_self_attn)
        if self.use_node_self_attn:
            self.det_self_attn = nn.MultiheadAttention(dim, heads, dropout=float(dropout), batch_first=True)
            self.det_self_norm = nn.LayerNorm(dim)
            self.det_self_scale = nn.Parameter(torch.full((dim,), float(layer_scale_init)))
            self.track_self_attn = nn.MultiheadAttention(dim, heads, dropout=float(dropout), batch_first=True)
            self.track_self_norm = nn.LayerNorm(dim)
            self.track_self_scale = nn.Parameter(torch.full((dim,), float(layer_scale_init)))
        else:
            self.det_self_attn = self.det_self_norm = self.det_self_scale = None
            self.track_self_attn = self.track_self_norm = self.track_self_scale = None

    def _aggregate_nodes(self, val, weight_logits, indices, count, out_proj, null_logit):
        if self.node_heads == 1:
            return segment_attention(val, weight_logits[:, 0], indices, count, null_logit=null_logit[0])
        val_mh = val.reshape(-1, self.node_heads, self.node_head_dim)
        agg = segment_attention(val_mh, weight_logits, indices, count, null_logit=null_logit).reshape(count, self.dim)
        return out_proj(agg)

    def forward(self, det_nodes, track_nodes, pair_nodes, pairs,
                *, det_stream_ids=None, track_stream_ids=None, det_pack=None, track_pack=None,
                det_boxes=None, hist_pack=None, ti_pack=None):
        has_pairs = len(pairs) > 0
        if not has_pairs:
            if self.use_node_self_attn:
                empty_idx = pairs.new_empty((0,), dtype=torch.long)
                empty_val = det_nodes.new_empty((0, self.dim))
                empty_w = det_nodes.new_empty((0, self.node_heads))
                det_msg = self._aggregate_nodes(empty_val, empty_w, empty_idx, len(det_nodes), self.det_out, self.det_null_logit)
                trk_msg = self._aggregate_nodes(empty_val, empty_w, empty_idx, len(track_nodes), self.track_out, self.track_null_logit)
                det_nodes = self.det_norm(det_nodes + self.drop(det_msg))
                track_nodes = self.track_norm(track_nodes + self.drop(trk_msg))
                det_nodes = _grouped_self_attn(
                    det_nodes, det_stream_ids, self.det_self_attn, self.det_self_norm, self.drop,
                    scale_param=self.det_self_scale, pack=det_pack,
                )
                track_nodes = _grouped_self_attn(
                    track_nodes, track_stream_ids, self.track_self_attn, self.track_self_norm, self.drop,
                    scale_param=self.track_self_scale, pack=track_pack,
                )
                if self.det_ffn is not None:
                    det_nodes = self.det_ffn_norm(det_nodes + self.det_ffn_scale.to(det_nodes.dtype) * self.drop(self.det_ffn(det_nodes)))
                    track_nodes = self.track_ffn_norm(track_nodes + self.track_ffn_scale.to(track_nodes.dtype) * self.drop(self.track_ffn(track_nodes)))
            return det_nodes, track_nodes, pair_nodes

        d, t = pairs.unbind(-1)
        pair_nodes = self.refresh_norm(pair_nodes + self.refresh_d(det_nodes)[d] + self.refresh_t(track_nodes)[t])
        if self.pair_hist is not None and hist_pack is not None:
            pair_nodes = self.pair_hist(det_nodes, pair_nodes, d, t, det_boxes, hist_pack, ti_pack=ti_pack)
        pair_nodes = self.ffn_norm(pair_nodes + self.drop(self.ffn(pair_nodes)))

        det_message = self._aggregate_nodes(
            self.det_value(pair_nodes), self.det_weight(pair_nodes), d, len(det_nodes), self.det_out, self.det_null_logit
        )
        track_message = self._aggregate_nodes(
            self.track_value(pair_nodes), self.track_weight(pair_nodes), t, len(track_nodes), self.track_out, self.track_null_logit
        )
        det_nodes = self.det_norm(det_nodes + self.drop(det_message))
        track_nodes = self.track_norm(track_nodes + self.drop(track_message))
        if self.use_node_self_attn:
            det_nodes = _grouped_self_attn(
                det_nodes, det_stream_ids, self.det_self_attn, self.det_self_norm, self.drop,
                scale_param=self.det_self_scale, pack=det_pack,
            )
            track_nodes = _grouped_self_attn(
                track_nodes, track_stream_ids, self.track_self_attn, self.track_self_norm, self.drop,
                scale_param=self.track_self_scale, pack=track_pack,
            )
        if self.det_ffn is not None:
            det_nodes = self.det_ffn_norm(det_nodes + self.det_ffn_scale.to(det_nodes.dtype) * self.drop(self.det_ffn(det_nodes)))
            track_nodes = self.track_ffn_norm(track_nodes + self.track_ffn_scale.to(track_nodes.dtype) * self.drop(self.track_ffn(track_nodes)))
        return det_nodes, track_nodes, pair_nodes
