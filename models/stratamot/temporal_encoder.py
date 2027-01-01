"""Per-track masked history readout (L2) and detection-conditioned pair history cross-attention."""
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from .track_memory import QUALITY_DIM, last_valid_indices


def _relative_trajectory_features(boxes, times, masks, *, last_idx=None, last_box=None):
    """Build 6D scale-invariant trajectory features anchored at the last valid slot:
    (dcx/h, dcy/h, log(w/w_last), log(h/h_last), vcx/h, vcy/h).
    """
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

    vel_xy = boxes.new_zeros((m, k, 2))
    if k > 1:
        dt = (times[:, 1:] - times[:, :-1]).clamp_min(1.0)[..., None]
        step_valid = (valid[:, 1:] & valid[:, :-1])[..., None]
        scale_xy = h_last[:, None, :]
        vel_xy[:, 1:] = torch.where(
            step_valid, ((boxes[:, 1:, :2] - boxes[:, :-1, :2]) / (dt * scale_xy)).clamp(-5.0, 5.0), 0.0
        )

    return torch.cat((rel_offset, vel_xy), dim=-1).masked_fill(masks[..., None], 0.0)


def build_history_pack(memory, *, time_enc=None, use_clean_anchor=True, use_alpha_bias=True):
    """Build shared L2 history tensors (features + clean anchor + time_emb + quality/alpha bias) once per forward."""
    features = memory["features"]
    m, k_hist, _ = features.shape
    if m == 0 or k_hist == 0:
        return None
    masks = memory["masks"]
    times = memory["times"]
    boxes = memory.get("boxes")
    q_seq = memory.get("qualities")
    all_valid = bool(memory.get("all_valid", False))
    if all_valid:
        valid_row = None
        safe_masks = masks
    else:
        valid_row = (~masks).any(-1)
        safe_masks = masks.clone()
        safe_masks[~valid_row, 0] = False

    history = features.masked_fill(masks[..., None], 0)
    max_dt = float(max(1, k_hist))
    ct = torch.as_tensor(memory["current_time"], device=times.device, dtype=torch.float32)
    ct_2d = ct[:, None] if ct.ndim == 1 else ct
    delta = (ct_2d - times).clamp(0.0, max_dt)
    time_emb = (
        time_enc(torch.log1p(delta)[..., None].to(history.dtype)).masked_fill(masks[..., None], 0)
        if time_enc is not None else None
    )
    k_time = (history + time_emb).masked_fill(masks[..., None], 0) if time_emb is not None else history
    v_raw = history
    hist_boxes = boxes.float().masked_fill(masks[..., None], 0.0) if boxes is not None else None

    anc_feat = memory.get("anchor_features") if use_clean_anchor else None
    if anc_feat is not None:
        anc_feat_t = anc_feat.to(dtype=history.dtype)
        anc_time_t = memory["anchor_times"].to(device=times.device, dtype=torch.float32)
        anc_valid_t = memory["anchor_valid"].to(device=times.device, dtype=torch.bool)
        anc_delta = (ct - anc_time_t).clamp(0.0, max_dt)
        anc_k = (
            anc_feat_t + time_enc(torch.log1p(anc_delta)[:, None].to(history.dtype))
            if time_enc is not None else anc_feat_t
        )
        anc_mask = (~anc_valid_t) if all_valid else ~(anc_valid_t & valid_row)
        anc_k = anc_k.masked_fill(anc_mask[:, None], 0)
        anc_v = anc_feat_t.masked_fill(anc_mask[:, None], 0)
        k_time = torch.cat((k_time, anc_k[:, None, :]), dim=1)
        v_raw = torch.cat((v_raw, anc_v[:, None, :]), dim=1)
        safe_masks = torch.cat((safe_masks, anc_mask[:, None]), dim=1)
        if hist_boxes is not None and memory.get("anchor_boxes") is not None:
            ab = memory["anchor_boxes"].float().masked_fill(anc_mask[:, None], 0.0)
            hist_boxes = torch.cat((hist_boxes, ab[:, None, :]), dim=1)
        if q_seq is not None and memory.get("anchor_qualities") is not None:
            aq = memory["anchor_qualities"].to(device=q_seq.device, dtype=q_seq.dtype)
            if aq.shape[-1] < q_seq.shape[-1]:
                aq = F.pad(aq, (0, q_seq.shape[-1] - aq.shape[-1]))
            q_seq = torch.cat((q_seq, aq[:, None, :q_seq.shape[-1]]), dim=1)

    log_alpha_bias = None
    if use_alpha_bias and q_seq is not None and q_seq.shape[-1] >= QUALITY_DIM:
        # Column 4 stores write_alpha in (0, 1]; log(alpha) cleanly suppresses contaminated L2 slots
        # while staying 0.0 for clean/birth slots (alpha == 1.0) and flowing grads to clean_write_gate.
        alpha_col = q_seq[..., QUALITY_DIM - 1].float().clamp(1e-4, 1.0)
        log_alpha_bias = torch.log(alpha_col)

    return dict(
        k_time=k_time,
        v_raw=v_raw,
        hist_boxes=hist_boxes,
        q_seq=q_seq,
        log_alpha_bias=log_alpha_bias,
        safe_masks=safe_masks,
        valid_row=valid_row,
        all_valid=all_valid,
        k_hist=k_hist,
    )


def build_track_edge_pack(ti, m):
    """Precompute degree-bucketed track->edge scatter indices once per forward across all decoder layers."""
    num_edges = len(ti)
    if num_edges == 0 or m == 0:
        return None
    device = ti.device
    counts = torch.bincount(ti, minlength=m)
    max_c = int(counts.max().item())
    perm = torch.argsort(ti, stable=True)
    ti_sorted = ti[perm]
    offsets = counts.cumsum(0) - counts
    slots = torch.empty_like(perm)
    slots[perm] = torch.arange(num_edges, device=device, dtype=torch.long) - offsets[ti_sorted]

    if max_c <= 8 or m <= 16:
        flat = ti * max_c + slots
        return dict(mode="dense", m=m, max_c=max_c, flat=flat)

    bounds = []
    lo, hi = 0, 4
    while lo < max_c:
        bounds.append((lo, min(hi, max_c)))
        lo = hi
        hi *= 2

    buckets = []
    idx_parts = []
    trk_to_local = torch.empty((m,), dtype=torch.long, device=device)
    for lo_b, hi_b in bounds:
        trk_b = ((counts > lo_b) & (counts <= hi_b)).nonzero(as_tuple=True)[0]
        if len(trk_b) == 0:
            continue
        mb = int(len(trk_b))
        cap_b = int(counts[trk_b].max().item())
        trk_to_local.fill_(-1)
        trk_to_local[trk_b] = torch.arange(mb, device=device, dtype=torch.long)
        edge_local_t = trk_to_local[ti]
        edge_idx = (edge_local_t >= 0).nonzero(as_tuple=True)[0]
        flat_b = edge_local_t[edge_idx] * cap_b + slots[edge_idx]
        buckets.append((trk_b, mb, cap_b, edge_idx, flat_b))
        idx_parts.append(edge_idx)
    inv = None if len(buckets) == 1 else torch.argsort(torch.cat(idx_parts, dim=0))
    return dict(mode="bucketed", buckets=buckets, inv=inv)


class TrackTemporalEncoder(nn.Module):
    def __init__(self, hidden_dim=256, num_heads=8, num_layers=2, *,
                 use_geom=True, geom_keys_only=True, use_read_quality=True, use_clean_anchor=True,
                 dropout=0.0, ffn_dim=1024, use_checkpoint=False, layer_scale_init=0.1):
        super().__init__()
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.use_geom = bool(use_geom)
        self.geom_keys_only = bool(geom_keys_only)
        self.use_read_quality = bool(use_read_quality)
        self.use_clean_anchor = bool(use_clean_anchor)
        self.ffn_dim = int(ffn_dim)
        self.use_checkpoint = bool(use_checkpoint)
        if self.ffn_dim < 0:
            raise ValueError("ffn_dim must be non-negative")
        self.layers = nn.ModuleList(
            nn.MultiheadAttention(hidden_dim, num_heads, dropout=float(dropout), batch_first=True)
            for _ in range(self.num_layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(self.num_layers))
        self.drop = nn.Dropout(float(dropout))
        self.time = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        if self.use_geom:
            self.geom_proj = nn.Linear(6, hidden_dim)
            nn.init.normal_(self.geom_proj.weight, std=0.02)
            nn.init.zeros_(self.geom_proj.bias)
        if self.use_read_quality:
            # Independent quality bias per attention layer (never shared across unrelated heads).
            self.quality_biases = nn.ModuleList()
            for _ in range(self.num_layers):
                qb = nn.Linear(QUALITY_DIM, self.num_heads)
                nn.init.normal_(qb.weight, std=0.01)
                nn.init.zeros_(qb.bias)
                self.quality_biases.append(qb)
        else:
            self.quality_biases = None
        if self.ffn_dim > 0:
            self.ffns = nn.ModuleList()
            self.ffn_norms = nn.ModuleList()
            self.ffn_scales = nn.ParameterList()
            for _ in range(self.num_layers):
                block = nn.Sequential(
                    nn.Linear(hidden_dim, self.ffn_dim),
                    nn.ReLU(),
                    nn.Linear(self.ffn_dim, hidden_dim),
                )
                self.ffns.append(block)
                self.ffn_norms.append(nn.LayerNorm(hidden_dim))
                self.ffn_scales.append(nn.Parameter(torch.full((hidden_dim,), float(layer_scale_init))))
        else:
            self.ffns = None
            self.ffn_norms = None
            self.ffn_scales = None

    def forward(self, query, features, masks, times, current_time, *,
                boxes=None, qualities=None, anchor=None, last_idx=None, last_box=None,
                hist_pack=None, use_alpha_bias=True):
        if not len(query) or not features.shape[1]:
            return query
        if hist_pack is None:
            mem_tmp = dict(
                features=features, masks=masks, times=times, current_time=current_time,
                boxes=boxes, qualities=qualities,
                all_valid=bool(anchor is not None and anchor.get("all_valid", False)),
            )
            if anchor is not None and anchor.get("anchor_features") is not None:
                for ak in ("anchor_features", "anchor_boxes", "anchor_times", "anchor_qualities", "anchor_valid"):
                    if ak in anchor:
                        mem_tmp[ak] = anchor[ak]
            hist_pack = build_history_pack(
                mem_tmp, time_enc=self.time, use_clean_anchor=self.use_clean_anchor, use_alpha_bias=use_alpha_bias
            )

        keys = hist_pack["k_time"]
        values = hist_pack["v_raw"]
        safe_masks = hist_pack["safe_masks"]
        valid = hist_pack["valid_row"]
        all_valid = hist_pack["all_valid"]
        q_seq = hist_pack["q_seq"]
        log_alpha = hist_pack["log_alpha_bias"]
        k_hist = hist_pack["k_hist"]
        has_anchor = keys.shape[1] > k_hist

        if self.use_geom and boxes is not None:
            if last_box is None:
                if last_idx is None:
                    last_idx = last_valid_indices(masks)
                last_box = boxes.float()[torch.arange(boxes.shape[0], device=boxes.device), last_idx]
            geom_emb = self.geom_proj(
                _relative_trajectory_features(boxes, times, masks, last_idx=last_idx, last_box=last_box).to(keys.dtype)
            ).masked_fill(masks[..., None], 0)
            if has_anchor:
                if anchor is not None and anchor.get("anchor_boxes") is not None:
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
                    anc_geom_raw = torch.cat((rel_anc, rel_anc.new_zeros((m_cnt, 2))), dim=-1).to(keys.dtype)
                    anc_geom = self.geom_proj(anc_geom_raw).masked_fill(safe_masks[:, -1:], 0)
                else:
                    anc_geom = geom_emb.new_zeros((boxes.shape[0], 1, geom_emb.shape[-1]))
                geom_full = torch.cat((geom_emb, anc_geom[:, None, :] if anc_geom.ndim == 2 else anc_geom), dim=1)
            else:
                geom_full = geom_emb
            keys = (keys + geom_full).masked_fill(safe_masks[..., None], 0)
            if not self.geom_keys_only:
                values = (values + geom_full).masked_fill(safe_masks[..., None], 0)

        q_in = None
        if self.use_read_quality and self.quality_biases is not None and q_seq is not None:
            q_in = q_seq.to(query.dtype)
            if q_in.shape[-1] < QUALITY_DIM:
                q_in = F.pad(q_in, (0, QUALITY_DIM - q_in.shape[-1]))
            q_in = q_in[..., :QUALITY_DIM]

        def _run_layers(q_st, k_st, v_st, q_feat, log_a):
            for i, (attention, norm) in enumerate(zip(self.layers, self.norms)):
                bias = None
                if q_feat is not None and self.quality_biases is not None:
                    bias = self.quality_biases[i](q_feat).float().clamp(-6.0, 2.0).permute(0, 2, 1)
                if log_a is not None:
                    bias = log_a[:, None, :] if bias is None else (bias + log_a[:, None, :])
                if bias is not None:
                    attn_mask = bias.masked_fill(safe_masks[:, None, :], -torch.inf).reshape(
                        len(q_st) * self.num_heads, 1, -1
                    )
                    message = attention(q_st[:, None], k_st, v_st, attn_mask=attn_mask, need_weights=False)[0][:, 0]
                else:
                    message = attention(q_st[:, None], k_st, v_st, key_padding_mask=safe_masks, need_weights=False)[0][:, 0]
                msg = self.drop(message)
                q_st = norm(q_st + (msg if all_valid else msg.masked_fill(~valid[:, None], 0)))
                if self.ffns is not None:
                    ffn_delta = self.ffn_scales[i].to(q_st.dtype) * self.drop(self.ffns[i](q_st))
                    q_st = self.ffn_norms[i](q_st + (ffn_delta if all_valid else ffn_delta.masked_fill(~valid[:, None], 0)))
            return q_st

        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return _grad_checkpoint(
                lambda q_, k_, v_, qf_, la_: _run_layers(q_, k_, v_, qf_, la_),
                query, keys, values, q_in, log_alpha, use_reentrant=False,
            )
        return _run_layers(query, keys, values, q_in, log_alpha)


class PairHistoryCrossAttention(nn.Module):
    """Detection-conditioned cross-attention into track L2 history with:
    1) Independent per-layer quality_bias + differentiable log(write_alpha) suppression,
    2) Detection-to-history relative box geometry attention bias,
    3) Learnable null/sink key (routes unmatched pairs to zero context),
    4) Per-head logsumexp match-energy readout (preserves similarity magnitude),
    5) LayerScale residual update (no dead zero-init saddle point).
    """

    def __init__(self, dim=256, num_heads=8, *, dropout=0.0, use_read_quality=True, layer_scale_init=0.1):
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.use_read_quality = bool(use_read_quality)

        self.q_proj = nn.Linear(2 * self.dim, self.dim)
        self.k_proj = nn.Linear(self.dim, self.dim)
        self.v_proj = nn.Linear(self.dim, self.dim)
        self.rel_box_bias = nn.Linear(4, self.num_heads)
        nn.init.normal_(self.rel_box_bias.weight, std=0.01)
        nn.init.zeros_(self.rel_box_bias.bias)

        if self.use_read_quality:
            self.quality_bias = nn.Linear(QUALITY_DIM, self.num_heads)
            nn.init.normal_(self.quality_bias.weight, std=0.01)
            nn.init.zeros_(self.quality_bias.bias)
        else:
            self.quality_bias = None

        self.null_k = nn.Parameter(torch.randn(1, self.num_heads, self.head_dim) * 0.02)
        self.null_bias = nn.Parameter(torch.zeros(1, self.num_heads, 1))

        self.ctx_norm = nn.LayerNorm(self.dim)
        self.energy_norm = nn.LayerNorm(self.num_heads)
        self.out_proj = nn.Linear(self.dim + self.num_heads, self.dim)
        self.gamma = nn.Parameter(torch.full((self.dim,), float(layer_scale_init)))
        self.drop = nn.Dropout(float(dropout))

    def _rel_geom_bias(self, det_b, hist_b):
        """Compute additive [mb, nh, cap_b, k_eff] attention bias from det_b [mb, cap_b, 4] vs hist_b [mb, k_eff, 4]."""
        db = det_b[:, :, None, :]
        hb = hist_b[:, None, :, :]
        hb_w = hb[..., 2:3].clamp_min(1e-3)
        hb_h = hb[..., 3:4].clamp_min(1e-3)
        db_w = db[..., 2:3].clamp_min(1e-3)
        db_h = db[..., 3:4].clamp_min(1e-3)
        rel = torch.cat((
            (db[..., 0:1] - hb[..., 0:1]) / hb_h,
            (db[..., 1:2] - hb[..., 1:2]) / hb_h,
            torch.log(db_w / hb_w),
            torch.log(db_h / hb_h),
        ), dim=-1).clamp(-10.0, 10.0)
        return self.rel_box_bias(rel.to(self.rel_box_bias.weight.dtype)).float().permute(0, 3, 1, 2)

    def _attend_block(self, q_b, k_b, v_b, mask_b, valid_b, bias_b, det_b, hist_b, flat_b, scale):
        """Attend [mb, nh, cap_b, hd] queries over [mb, k_eff, nh, hd] history + learnable null sink."""
        mb, nh, cap_b, _ = q_b.shape
        k_eff = k_b.shape[1]
        logits = (q_b.float() @ k_b.permute(0, 2, 3, 1).float()) * scale
        if bias_b is not None:
            logits = logits + bias_b[:, :, None, :]
        if det_b is not None and hist_b is not None:
            logits = logits + self._rel_geom_bias(det_b, hist_b)

        real_logits = logits.masked_fill(mask_b[:, None, None, :], -torch.inf)
        # Per-head logsumexp captures how strongly detection j matches the best history slot(s).
        energy = torch.logsumexp(real_logits, dim=-1).clamp(-20.0, 20.0)
        null_score = (
            (q_b.float() * self.null_k.float()[:, :, None, :]).sum(dim=-1, keepdim=True) * scale
            + self.null_bias.float()[:, :, None, :]
        )
        full_attn = torch.cat((real_logits, null_score), dim=-1).softmax(dim=-1)
        real_attn = full_attn[..., :k_eff]
        if valid_b is not None:
            vf = valid_b.float()
            real_attn = real_attn * vf[:, None, None, None]
            energy = energy * vf[:, None, None]
        ctx = (real_attn @ v_b.transpose(1, 2).float()).transpose(1, 2).reshape(mb * cap_b, self.dim)[flat_b]
        energy_e = energy.transpose(1, 2).reshape(mb * cap_b, nh)[flat_b]
        return ctx, energy_e

    def forward(self, d, h, di, ti, det_boxes, hist_pack, ti_pack=None):
        if len(di) == 0 or hist_pack is None:
            return h
        k_time = hist_pack["k_time"]
        v_raw = hist_pack["v_raw"]
        safe_masks = hist_pack["safe_masks"]
        valid_row = hist_pack["valid_row"]
        hist_boxes = hist_pack["hist_boxes"]
        q_seq = hist_pack["q_seq"]
        log_alpha = hist_pack["log_alpha_bias"]

        m, k_eff, dim = k_time.shape
        nh, hd = self.num_heads, self.head_dim
        k_proj = self.k_proj(k_time).reshape(m, k_eff, nh, hd)
        v_proj = self.v_proj(v_raw).reshape(m, k_eff, nh, hd)

        total_bias = None
        if self.use_read_quality and self.quality_bias is not None and q_seq is not None:
            q_in = q_seq.to(dtype=h.dtype)
            if q_in.shape[-1] < QUALITY_DIM:
                q_in = F.pad(q_in, (0, QUALITY_DIM - q_in.shape[-1]))
            total_bias = self.quality_bias(q_in[..., :QUALITY_DIM]).float().clamp(-6.0, 2.0).permute(0, 2, 1)
        if log_alpha is not None:
            total_bias = log_alpha[:, None, :] if total_bias is None else (total_bias + log_alpha[:, None, :])

        scale = hd ** -0.5
        w_q = self.q_proj.weight
        q_d = F.linear(d, w_q[:, :dim])
        q_all = (q_d[di] + F.linear(h, w_q[:, dim:], self.q_proj.bias)).reshape(len(di), nh, hd)

        if ti_pack is None:
            ti_pack = build_track_edge_pack(ti, m)

        if ti_pack["mode"] == "dense":
            max_c = ti_pack["max_c"]
            flat = ti_pack["flat"]
            q_buf = q_all.new_zeros((m * max_c, nh, hd))
            q_buf[flat] = q_all
            q_g = q_buf.view(m, max_c, nh, hd).transpose(1, 2)
            det_b = None
            if det_boxes is not None and hist_boxes is not None:
                d_buf = det_boxes.new_zeros((m * max_c, 4), dtype=torch.float32)
                d_buf[flat] = det_boxes[di].float()
                det_b = d_buf.view(m, max_c, 4)
            ctx_all, energy_all = self._attend_block(
                q_g, k_proj, v_proj, safe_masks, valid_row, total_bias, det_b, hist_boxes, flat, scale
            )
        else:
            ctx_parts, energy_parts = [], []
            for trk_b, mb, cap_b, edge_idx, flat_b in ti_pack["buckets"]:
                q_buf = q_all.new_zeros((mb * cap_b, nh, hd))
                q_buf[flat_b] = q_all[edge_idx]
                q_b = q_buf.view(mb, cap_b, nh, hd).transpose(1, 2)
                det_b = None
                hb_b = None
                if det_boxes is not None and hist_boxes is not None:
                    d_buf = det_boxes.new_zeros((mb * cap_b, 4), dtype=torch.float32)
                    d_buf[flat_b] = det_boxes[di[edge_idx]].float()
                    det_b = d_buf.view(mb, cap_b, 4)
                    hb_b = hist_boxes[trk_b]
                bias_b = total_bias[trk_b] if total_bias is not None else None
                valid_b = valid_row[trk_b] if valid_row is not None else None
                ctx_b, en_b = self._attend_block(
                    q_b, k_proj[trk_b], v_proj[trk_b], safe_masks[trk_b],
                    valid_b, bias_b, det_b, hb_b, flat_b, scale,
                )
                ctx_parts.append(ctx_b)
                energy_parts.append(en_b)
            if len(ctx_parts) == 1:
                ctx_all, energy_all = ctx_parts[0], energy_parts[0]
            else:
                inv = ti_pack["inv"]
                ctx_all = torch.cat(ctx_parts, dim=0)[inv]
                energy_all = torch.cat(energy_parts, dim=0)[inv]

        fused = torch.cat((self.ctx_norm(ctx_all.to(h.dtype)), self.energy_norm(energy_all.to(h.dtype))), dim=-1)
        return h + self.gamma.to(h.dtype) * self.drop(self.out_proj(fused))
