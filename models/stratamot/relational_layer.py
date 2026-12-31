"""Sparse multihead bipartite relational layer with intra-frame competition self-attention."""
import torch
from torch import nn


def segment_attention(values, logits, indices, count):
    if not len(indices):
        if values.ndim == 3:
            return values.new_zeros((count, values.shape[1], values.shape[2]))
        return values.new_zeros((count, values.shape[-1]))
    logits_f = logits.float()
    if logits_f.ndim == 1:
        maxima = logits_f.new_full((count,), -torch.inf)
        maxima.scatter_reduce_(0, indices, logits_f.detach(), reduce="amax", include_self=True)
        weights = (logits_f - maxima[indices]).exp()
        denominator = weights.new_zeros(count).scatter_add(0, indices, weights)
        result = logits_f.new_zeros((count, values.shape[-1]))
        result.index_add_(0, indices, values.float() * (weights / denominator[indices].clamp_min(1e-8))[:, None])
        return result.to(values.dtype)
    num_heads = logits_f.shape[1]
    idx_h = indices[:, None].expand(-1, num_heads)
    maxima = logits_f.new_full((count, num_heads), -torch.inf)
    maxima.scatter_reduce_(0, idx_h, logits_f.detach(), reduce="amax", include_self=True)
    weights = (logits_f - maxima[indices]).exp()
    denominator = weights.new_zeros((count, num_heads)).scatter_add(0, idx_h, weights)
    norm_w = weights / denominator[indices].clamp_min(1e-8)
    result = logits_f.new_zeros((count, num_heads, values.shape[-1]))
    result.index_add_(0, indices, values.float() * norm_w[..., None])
    return result.to(values.dtype)


def _grouped_self_attn(nodes, stream_ids, attn_mod, norm_mod, drop_mod):
    """Apply stream-isolated MultiheadAttention in O(S * N_max^2) without cross-stream leakage."""
    n_tot = len(nodes)
    if n_tot == 0:
        return nodes
    if stream_ids is None or n_tot == 1:
        msg = attn_mod(nodes[None], nodes[None], nodes[None], need_weights=False)[0][0]
        return norm_mod(nodes + drop_mod(msg))
    device = nodes.device
    is_sorted = bool((stream_ids[1:] >= stream_ids[:-1]).all())
    if is_sorted:
        order = None
        s_sorted = stream_ids
        x_sorted = nodes
    else:
        order = torch.argsort(stream_ids, stable=True)
        s_sorted = stream_ids[order]
        x_sorted = nodes[order]
    uniq_s, counts = torch.unique_consecutive(s_sorted, return_counts=True)
    num_groups = int(len(uniq_s))
    max_len = int(counts.amax().item())
    if num_groups == 1:
        msg = attn_mod(x_sorted[None], x_sorted[None], x_sorted[None], need_weights=False)[0][0]
        out_sorted = norm_mod(x_sorted + drop_mod(msg))
    else:
        starts = torch.cumsum(counts, dim=0) - counts
        group_ids = torch.repeat_interleave(
            torch.arange(num_groups, device=device, dtype=torch.long), counts
        )
        slot_ids = torch.arange(n_tot, device=device, dtype=torch.long) - starts[group_ids]
        packed = x_sorted.new_zeros((num_groups, max_len, x_sorted.shape[-1]))
        packed[group_ids, slot_ids] = x_sorted
        pad_mask = torch.arange(max_len, device=device)[None, :] >= counts[:, None]
        attn_out = attn_mod(packed, packed, packed, key_padding_mask=pad_mask, need_weights=False)[0]
        msg = attn_out[group_ids, slot_ids]
        out_sorted = norm_mod(x_sorted + drop_mod(msg))
    if order is None:
        return out_sorted
    result = torch.empty_like(out_sorted)
    result[order] = out_sorted
    return result


class UnifiedRelationalLayer(nn.Module):
    def __init__(self, dim=256, heads=8, ffn_dim=1024, *, dropout=0.0,
                 node_heads=8, node_ffn_dim=1024, use_node_self_attn=True):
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
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.ReLU(), nn.Linear(ffn_dim, dim))
        self.det_value, self.track_value = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.det_weight, self.track_weight = nn.Linear(dim, self.node_heads), nn.Linear(dim, self.node_heads)
        self.det_norm, self.track_norm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        if self.node_heads > 1:
            self.det_out = nn.Linear(dim, dim)
            self.track_out = nn.Linear(dim, dim)
        else:
            self.det_out = self.track_out = None
        if self.node_ffn_dim > 0:
            self.det_ffn = nn.Sequential(nn.Linear(dim, self.node_ffn_dim), nn.ReLU(), nn.Linear(self.node_ffn_dim, dim))
            self.track_ffn = nn.Sequential(nn.Linear(dim, self.node_ffn_dim), nn.ReLU(), nn.Linear(self.node_ffn_dim, dim))
            nn.init.zeros_(self.det_ffn[-1].weight)
            nn.init.zeros_(self.det_ffn[-1].bias)
            nn.init.zeros_(self.track_ffn[-1].weight)
            nn.init.zeros_(self.track_ffn[-1].bias)
            self.det_ffn_norm = nn.LayerNorm(dim)
            self.track_ffn_norm = nn.LayerNorm(dim)
        else:
            self.det_ffn = self.track_ffn = self.det_ffn_norm = self.track_ffn_norm = None
        self.use_node_self_attn = bool(use_node_self_attn)
        if self.use_node_self_attn:
            self.det_self_attn = nn.MultiheadAttention(dim, heads, dropout=float(dropout), batch_first=True)
            self.det_self_norm = nn.LayerNorm(dim)
            self.track_self_attn = nn.MultiheadAttention(dim, heads, dropout=float(dropout), batch_first=True)
            self.track_self_norm = nn.LayerNorm(dim)
            nn.init.zeros_(self.det_self_attn.out_proj.weight)
            nn.init.zeros_(self.det_self_attn.out_proj.bias)
            nn.init.zeros_(self.track_self_attn.out_proj.weight)
            nn.init.zeros_(self.track_self_attn.out_proj.bias)
        else:
            self.det_self_attn = self.det_self_norm = self.track_self_attn = self.track_self_norm = None

    def _aggregate_nodes(self, val, weight_logits, indices, count, out_proj):
        if self.node_heads == 1:
            return segment_attention(val, weight_logits[:, 0], indices, count)
        val_mh = val.reshape(-1, self.node_heads, self.node_head_dim)
        agg = segment_attention(val_mh, weight_logits, indices, count).reshape(count, self.dim)
        return out_proj(agg)

    def forward(self, det_nodes, track_nodes, pair_nodes, pairs,
                *, det_stream_ids=None, track_stream_ids=None):
        has_pairs = len(pairs) > 0
        if not has_pairs:
            if self.use_node_self_attn:
                empty_idx = pairs.new_empty((0,), dtype=torch.long)
                empty_val = det_nodes.new_empty((0, self.dim))
                empty_w = det_nodes.new_empty((0, self.node_heads))
                det_msg = self._aggregate_nodes(empty_val, empty_w, empty_idx, len(det_nodes), self.det_out)
                trk_msg = self._aggregate_nodes(empty_val, empty_w, empty_idx, len(track_nodes), self.track_out)
                det_nodes = self.det_norm(det_nodes + self.drop(det_msg))
                track_nodes = self.track_norm(track_nodes + self.drop(trk_msg))
                det_nodes = _grouped_self_attn(det_nodes, det_stream_ids, self.det_self_attn, self.det_self_norm, self.drop)
                track_nodes = _grouped_self_attn(track_nodes, track_stream_ids, self.track_self_attn, self.track_self_norm, self.drop)
                if self.det_ffn is not None:
                    det_nodes = self.det_ffn_norm(det_nodes + self.drop(self.det_ffn(det_nodes)))
                    track_nodes = self.track_ffn_norm(track_nodes + self.drop(self.track_ffn(track_nodes)))
            return det_nodes, track_nodes, pair_nodes

        d, t = pairs.unbind(-1)
        pair_nodes = self.refresh_norm(pair_nodes + self.refresh_d(det_nodes)[d] + self.refresh_t(track_nodes)[t])
        pair_nodes = self.ffn_norm(pair_nodes + self.drop(self.ffn(pair_nodes)))

        det_message = self._aggregate_nodes(
            self.det_value(pair_nodes), self.det_weight(pair_nodes), d, len(det_nodes), self.det_out
        )
        track_message = self._aggregate_nodes(
            self.track_value(pair_nodes), self.track_weight(pair_nodes), t, len(track_nodes), self.track_out
        )
        det_nodes = self.det_norm(det_nodes + self.drop(det_message))
        track_nodes = self.track_norm(track_nodes + self.drop(track_message))
        if self.use_node_self_attn:
            det_nodes = _grouped_self_attn(det_nodes, det_stream_ids, self.det_self_attn, self.det_self_norm, self.drop)
            track_nodes = _grouped_self_attn(track_nodes, track_stream_ids, self.track_self_attn, self.track_self_norm, self.drop)
        if self.det_ffn is not None:
            det_nodes = self.det_ffn_norm(det_nodes + self.drop(self.det_ffn(det_nodes)))
            track_nodes = self.track_ffn_norm(track_nodes + self.drop(self.track_ffn(track_nodes)))
        return det_nodes, track_nodes, pair_nodes
