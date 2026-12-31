"""Sparse multihead relational attention and row/column identity competition."""
import math
import torch
from torch import nn
from .temporal_encoder import TrackTemporalEncoder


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
    # Multi-head segment attention: values [E, H, Dh], logits [E, H].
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
    if stream_ids is None:
        msg = attn_mod(nodes[None], nodes[None], nodes[None], need_weights=False)[0][0]
        return norm_mod(nodes + drop_mod(msg))
    if n_tot == 1:
        msg = attn_mod(nodes[None], nodes[None], nodes[None], need_weights=False)[0][0]
        return norm_mod(nodes + drop_mod(msg))
    device = nodes.device
    # Support arbitrary stream_id ordering via stable sort while avoiding O(N_tot^2) masks.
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
    def __init__(self, dim=256, heads=8, ffn_dim=512, use_history=True,
                 *, use_memory_geom=False, memory_geom_keys_only=False, use_memory_read_quality=False,
                 use_memory_clean_anchor=False, use_memory_talking_heads=True,
                 use_virtual_tokens=False, dropout=0.0,
                 node_heads=1, node_ffn_dim=0, use_node_self_attn=False):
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
        self.use_history = use_history
        self.use_virtual_tokens = bool(use_virtual_tokens)
        self.drop = nn.Dropout(float(dropout))
        self.temporal = (
            TrackTemporalEncoder(
                dim, heads, 1,
                use_geom=use_memory_geom,
                geom_keys_only=memory_geom_keys_only,
                use_read_quality=use_memory_read_quality,
                use_clean_anchor=use_memory_clean_anchor,
                use_slot_attn=False,
                use_talking_heads=use_memory_talking_heads,
                dropout=dropout,
            )
            if use_history else None
        )
        self.refresh_d, self.refresh_t = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.refresh_norm = nn.LayerNorm(dim)
        self.pair_norm, self.ffn_norm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.ReLU(), nn.Linear(ffn_dim, dim))
        self.det_value, self.track_value = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.det_weight, self.track_weight = nn.Linear(dim, self.node_heads), nn.Linear(dim, self.node_heads)
        self.det_norm, self.track_norm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        if self.use_virtual_tokens:
            self.birth_proj, self.miss_proj = nn.Linear(dim, dim), nn.Linear(dim, dim)
            self.birth_norm, self.miss_norm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        else:
            self.birth_proj = self.miss_proj = self.birth_norm = self.miss_norm = None
        # Optional multi-head output projection and node FFNs placed last for zero RNG drift when off.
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
        # Optional MOTIP-aligned intra-frame Det-Det and Track-Track competition self-attention.
        # Placed last with zero-init output projections for zero RNG drift when off.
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

    def forward(self, det_nodes, track_nodes, pair_nodes, pairs, neighbors=None, relations=None, memory=None,
                birth_tokens=None, miss_tokens=None, natural_edge_mask=None,
                *, det_stream_ids=None, track_stream_ids=None):
        if self.use_history:
            track_nodes = self.temporal(
                track_nodes, memory["features"], memory["masks"], memory["times"], memory["current_time"],
                boxes=memory.get("boxes"), qualities=memory.get("qualities"), anchor=memory,
            )
        has_pairs = len(pairs) > 0
        if not has_pairs and not self.use_virtual_tokens:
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
        if has_pairs:
            d, t = pairs.unbind(-1)
            pair_nodes = self.refresh_norm(pair_nodes + self.refresh_d(det_nodes)[d] + self.refresh_t(track_nodes)[t])
            pair_nodes = self.pair_norm(pair_nodes)
            pair_nodes = self.ffn_norm(pair_nodes + self.drop(self.ffn(pair_nodes)))
        else:
            d = pairs.new_empty((0,), dtype=torch.long)
            t = pairs.new_empty((0,), dtype=torch.long)

        if not self.use_virtual_tokens:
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

        # URAD-B: joint row (Match vs Birth) and column (Match vs Miss) competition via segment_attention.
        # Mask forced GT training edges out of virtual-token competition to prevent train/infer leakage.
        n_det, n_trk = len(det_nodes), len(track_nodes)
        edge_d_val = self.det_value(pair_nodes) if has_pairs else det_nodes.new_empty((0, det_nodes.shape[-1]))
        edge_d_w = self.det_weight(pair_nodes) if has_pairs else det_nodes.new_empty((0, self.node_heads))
        edge_t_val = self.track_value(pair_nodes) if has_pairs else track_nodes.new_empty((0, track_nodes.shape[-1]))
        edge_t_w = self.track_weight(pair_nodes) if has_pairs else track_nodes.new_empty((0, self.node_heads))
        if has_pairs and natural_edge_mask is not None:
            edge_d_w = edge_d_w.masked_fill(~natural_edge_mask[:, None], -1e4)
            edge_t_w = edge_t_w.masked_fill(~natural_edge_mask[:, None], -1e4)

        if n_det > 0:
            all_d_val = torch.cat((edge_d_val, self.det_value(birth_tokens)), dim=0)
            all_d_w = torch.cat((edge_d_w, self.det_weight(birth_tokens)), dim=0)
            all_d_idx = torch.cat((d, torch.arange(n_det, device=det_nodes.device, dtype=torch.long)), dim=0)
            det_message = self._aggregate_nodes(all_d_val, all_d_w, all_d_idx, n_det, self.det_out)
            det_nodes = self.det_norm(det_nodes + det_message)
            if self.use_node_self_attn:
                det_nodes = _grouped_self_attn(det_nodes, det_stream_ids, self.det_self_attn, self.det_self_norm, self.drop)
            if self.det_ffn is not None:
                det_nodes = self.det_ffn_norm(det_nodes + self.drop(self.det_ffn(det_nodes)))
            birth_tokens = self.birth_norm(birth_tokens + self.birth_proj(det_message))
            birth_tokens = self.ffn_norm(birth_tokens + self.ffn(birth_tokens))
        if n_trk > 0:
            all_t_val = torch.cat((edge_t_val, self.track_value(miss_tokens)), dim=0)
            all_t_w = torch.cat((edge_t_w, self.track_weight(miss_tokens)), dim=0)
            all_t_idx = torch.cat((t, torch.arange(n_trk, device=track_nodes.device, dtype=torch.long)), dim=0)
            track_message = self._aggregate_nodes(all_t_val, all_t_w, all_t_idx, n_trk, self.track_out)
            track_nodes = self.track_norm(track_nodes + track_message)
            if self.use_node_self_attn:
                track_nodes = _grouped_self_attn(track_nodes, track_stream_ids, self.track_self_attn, self.track_self_norm, self.drop)
            if self.track_ffn is not None:
                track_nodes = self.track_ffn_norm(track_nodes + self.drop(self.track_ffn(track_nodes)))
            miss_tokens = self.miss_norm(miss_tokens + self.miss_proj(track_message))
            miss_tokens = self.ffn_norm(miss_tokens + self.ffn(miss_tokens))
        return det_nodes, track_nodes, pair_nodes, birth_tokens, miss_tokens
