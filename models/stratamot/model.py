"""StrataMOT: Decoupled Three-Layer Identity Memory & Interleaved Sparse Bipartite Tracker."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from .appearance import PureVisualAppearanceHead
from .candidate_builder import CandidateBuilder
from .detection_adapter import DetectionAdapter
from .geometry import pair_geometry
from .relational_layer import UnifiedRelationalLayer, build_group_pack
from .temporal_encoder import TrackTemporalEncoder, build_history_pack, build_track_edge_pack
from .track_memory import last_valid_indices


def mlp(in_dim, out_dim, hidden_dim):
    return nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, out_dim))


def _row_top2_margin(scores, mask):
    """Return per-row (max_finite, top1 - top2) over masked entries; 0 when insufficient candidates."""
    n = scores.shape[0]
    if n == 0 or scores.shape[1] == 0:
        z = scores.new_zeros((n,), dtype=torch.float32)
        return z, z
    neg_inf = scores.new_full((), -torch.inf)
    s = torch.where(mask, scores, neg_inf)
    cnt = mask.sum(dim=1)
    k = min(2, scores.shape[1])
    top = s.topk(k, dim=1).values
    top1 = torch.where(cnt >= 1, top[:, 0], scores.new_zeros((n,), dtype=torch.float32))
    margin = (
        torch.where(cnt >= 2, (top[:, 0] - top[:, 1]).clamp_min(0.0), scores.new_zeros((n,), dtype=torch.float32))
        if k == 2 else scores.new_zeros((n,), dtype=torch.float32)
    )
    return top1, margin


def _competition_features(assoc, natural_mask, iou_mat, det_stream_ids=None, track_stream_ids=None):
    """Compute detached 4D row (Birth) and column (Miss) competition summaries (URAD-A)."""
    n, m = assoc.shape
    device = assoc.device
    if n == 0 and m == 0:
        return assoc.new_zeros((0, 4), dtype=torch.float32), assoc.new_zeros((0, 4), dtype=torch.float32)
    a = assoc.detach().float()
    nat = natural_mask & torch.isfinite(a)
    if det_stream_ids is not None and track_stream_ids is not None:
        same = det_stream_ids[:, None] == track_stream_ids[None, :]
        nat = nat & same
        iou = iou_mat.detach().float().masked_fill(~same, 0.0)
    else:
        iou = iou_mat.detach().float()

    row_top1, row_margin = _row_top2_margin(a, nat)
    row_cnt = nat.sum(dim=1).float()
    row_max_iou = iou.amax(dim=1) if m > 0 else torch.zeros(n, device=device, dtype=torch.float32)
    row_feat = torch.stack((
        torch.tanh(row_top1 / 5.0),
        torch.tanh(row_margin / 5.0),
        torch.log1p(row_cnt) / math.log(17.0),
        row_max_iou,
    ), dim=-1)

    col_top1, col_margin = _row_top2_margin(a.T, nat.T)
    col_cnt = nat.sum(dim=0).float()
    col_max_iou = iou.amax(dim=0) if n > 0 else torch.zeros(m, device=device, dtype=torch.float32)
    col_feat = torch.stack((
        torch.tanh(col_top1 / 5.0),
        torch.tanh(col_margin / 5.0),
        torch.log1p(col_cnt) / math.log(17.0),
        col_max_iou,
    ), dim=-1)
    return row_feat, col_feat


def _competition_features_batched(assoc_pad, natural_pad, iou_pad, valid_pair_pad):
    """Vectorized [S, N_max, 4] and [S, M_max, 4] URAD-A competition features."""
    s_cnt, n_max, m_max = assoc_pad.shape
    device = assoc_pad.device
    a = assoc_pad.detach().float()
    nat = natural_pad & valid_pair_pad & torch.isfinite(a)
    iou = iou_pad.detach().float().masked_fill(~valid_pair_pad, 0.0)
    neg_inf = a.new_full((), -torch.inf)

    if m_max > 0:
        sr = torch.where(nat, a, neg_inf)
        rcnt = nat.sum(dim=2)
        kr = min(2, m_max)
        rtop = sr.topk(kr, dim=2).values
        r_top1 = torch.where(rcnt >= 1, rtop[..., 0], a.new_zeros((s_cnt, n_max)))
        r_margin = (torch.where(rcnt >= 2, (rtop[..., 0] - rtop[..., 1]).clamp_min(0.0), a.new_zeros((s_cnt, n_max)))
                    if kr == 2 else a.new_zeros((s_cnt, n_max)))
        r_iou = iou.amax(dim=2)
    else:
        r_top1 = r_margin = r_iou = torch.zeros((s_cnt, n_max), device=device, dtype=torch.float32)
        rcnt = torch.zeros((s_cnt, n_max), device=device, dtype=torch.long)
    row_feat = torch.stack((
        torch.tanh(r_top1 / 5.0),
        torch.tanh(r_margin / 5.0),
        torch.log1p(rcnt.float()) / math.log(17.0),
        r_iou,
    ), dim=-1)

    if n_max > 0:
        sc = torch.where(nat, a, neg_inf)
        ccnt = nat.sum(dim=1)
        kc = min(2, n_max)
        ctop = sc.topk(kc, dim=1).values
        c_top1 = torch.where(ccnt >= 1, ctop[:, 0, :], a.new_zeros((s_cnt, m_max)))
        c_margin = (torch.where(ccnt >= 2, (ctop[:, 0, :] - ctop[:, 1, :]).clamp_min(0.0), a.new_zeros((s_cnt, m_max)))
                    if kc == 2 else a.new_zeros((s_cnt, m_max)))
        c_iou = iou.amax(dim=1)
    else:
        c_top1 = c_margin = c_iou = torch.zeros((s_cnt, m_max), device=device, dtype=torch.float32)
        ccnt = torch.zeros((s_cnt, m_max), device=device, dtype=torch.long)
    col_feat = torch.stack((
        torch.tanh(c_top1 / 5.0),
        torch.tanh(c_margin / 5.0),
        torch.log1p(ccnt.float()) / math.log(17.0),
        c_iou,
    ), dim=-1)
    return row_feat, col_feat


class StrataMOT(nn.Module):
    def __init__(self, detector=None, config=None, hidden_dim=256):
        super().__init__()
        cfg = dict(config or {})
        self.config = cfg

        self.hidden_dim = dim = int(cfg.get("DETR_HIDDEN_DIM", cfg.get("FEATURE_DIM", hidden_dim)))
        heads = int(cfg.get("DETR_NUM_HEADS", 8))
        ffn_dim = int(cfg.get("DETR_DIM_FEEDFORWARD", 1024))
        self.dropout = float(cfg.get("DETR_DROPOUT", 0.0))
        layers = int(cfg.get("NUM_ID_DECODER_LAYERS", 3))
        temporal_layers = int(cfg.get("TEMPORAL_LAYERS", 2))
        temporal_ffn_dim = int(cfg.get("TEMPORAL_FFN_DIM", ffn_dim))
        self.decoder_node_heads = int(cfg.get("DECODER_NODE_HEADS", heads))
        self.decoder_node_ffn_dim = int(cfg.get("DECODER_NODE_FFN_DIM", ffn_dim))
        self.decoder_node_self_attn = bool(cfg.get("DECODER_NODE_SELF_ATTN", True))
        self.layer_scale_init = float(cfg.get("LAYER_SCALE_INIT", 0.1))

        if dim < 1 or heads < 1 or dim % heads:
            raise ValueError("DETR_HIDDEN_DIM must be positive and divisible by DETR_NUM_HEADS")
        if layers < 1 or temporal_layers < 1:
            raise ValueError("NUM_ID_DECODER_LAYERS and TEMPORAL_LAYERS must be >= 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("DETR_DROPOUT must be in [0, 1)")

        self.use_history = bool(cfg.get("USE_HISTORY", True))
        self.use_motion = bool(cfg.get("USE_MOTION", True))
        self.recursive_query = bool(cfg.get("RECURSIVE_QUERY", True))
        self.l1_decoupled_state = True
        self.use_clean_residual_gate = bool(cfg.get("CLEAN_RESIDUAL_GATE", True))
        self.use_clean_gate_box = bool(cfg.get("CLEAN_GATE_BOX", True)) and self.use_clean_residual_gate
        self.clean_gate_init_bias = float(cfg.get("CLEAN_GATE_INIT_BIAS", 1.5))

        self.use_memory_geom = bool(cfg.get("MEMORY_GEOM", True))
        self.memory_geom_keys_only = bool(cfg.get("MEMORY_GEOM_KEYS_ONLY", True))
        self.use_memory_read_quality = bool(cfg.get("MEMORY_READ_QUALITY", True))
        self.use_memory_clean_anchor = bool(cfg.get("MEMORY_CLEAN_ANCHOR", True))
        self.use_pair_history_cross_attn = bool(cfg.get("PAIR_HISTORY_CROSS_ATTN", True))
        self.use_coarse_logit_scale = bool(cfg.get("USE_COARSE_LOGIT_SCALE", True))
        self.use_det_node_score = bool(cfg.get("DET_NODE_SCORE", True))
        self.comp_head = bool(cfg.get("COMP_HEAD", True))
        self.use_qsc_orth = bool(cfg.get("QUERY_SUPCON_ORTH", True))

        self.use_roi_reid = bool(cfg.get("USE_ROI_REID", True))
        self.roi_reid_detach_backbone = bool(cfg.get("ROI_REID_DETACH_BACKBONE", False))

        self.motion_damping = str(cfg.get("MOTION_DAMPING", "adaptive")).strip().lower()
        if self.motion_damping not in ("none", "adaptive"):
            raise ValueError(f"Unsupported MOTION_DAMPING: {self.motion_damping!r}")
        self.motion_damping_init_bias = float(cfg.get("MOTION_DAMPING_INIT_BIAS", 0.85))

        self.detector = detector
        self.detection_adapter = DetectionAdapter(config=cfg)
        self.drop = nn.Dropout(self.dropout)

        # Detection & L1 recurrent identity state
        self.det_feature, self.det_geometry = nn.Linear(dim, dim), mlp(4, dim, dim)
        self.det_score = mlp(1, dim, dim) if self.use_det_node_score else None
        self.det_norm = nn.LayerNorm(dim)
        self.query_geometry, self.query_time = mlp(4, dim, dim), mlp(1, dim, dim)
        self.query_norm, self.birth_norm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.write_feature, self.write_box = nn.Linear(dim, dim), mlp(4, dim, dim)
        self.write_time = mlp(1, dim, dim) if self.recursive_query else None
        self.query_gru = nn.GRUCell(dim, dim) if self.recursive_query else None

        # L1/L2 Clean Residual Writeback Gate: 4 orthogonal signals (max_other_iou, det_score, motion_jump, app_sim).
        self.clean_gate_columns = (0, 1, 2, 3)
        if self.use_clean_residual_gate:
            self.clean_write_gate = nn.Sequential(
                nn.Linear(len(self.clean_gate_columns), dim // 4),
                nn.ReLU(),
                nn.Linear(dim // 4, 1),
            )
            nn.init.normal_(self.clean_write_gate[-1].weight, std=0.01)
            nn.init.constant_(self.clean_write_gate[-1].bias, self.clean_gate_init_bias)
        else:
            self.clean_write_gate = None

        # L2 Temporal Memory Reader (shared time encoder + per-layer quality biases + LayerScale FFN)
        temp_enc_ckpt = bool(cfg.get("TEMP_ENC_CKPT", cfg.get("PAIR_HIST_CKPT", False)))
        self.temporal_encoder = (
            TrackTemporalEncoder(
                dim, heads, temporal_layers,
                use_geom=self.use_memory_geom,
                geom_keys_only=self.memory_geom_keys_only,
                use_read_quality=self.use_memory_read_quality,
                use_clean_anchor=self.use_memory_clean_anchor,
                dropout=self.dropout,
                ffn_dim=temporal_ffn_dim,
                use_checkpoint=temp_enc_ckpt,
                layer_scale_init=self.layer_scale_init,
            )
            if self.use_history else None
        )

        # Adaptive Damped 2D Center-Velocity Motion Predictor (box-size normalized delta, zero w/h collapse)
        self.motion_state = mlp(dim + 6, dim, dim)
        self.motion_delta = nn.Linear(dim, 4)
        nn.init.normal_(self.motion_delta.weight, std=0.01)
        nn.init.zeros_(self.motion_delta.bias)
        self.motion_damp_head = None
        if self.use_motion and self.motion_damping == "adaptive":
            self.motion_damp_head = nn.Linear(dim + 2, 1)
            nn.init.normal_(self.motion_damp_head.weight, std=0.01)
            nn.init.constant_(self.motion_damp_head.bias, self.motion_damping_init_bias)

        self.track_query, self.track_motion, self.track_geometry = (
            nn.Linear(dim, dim), nn.Linear(dim, dim), mlp(4, dim, dim)
        )
        self.track_norm = nn.LayerNorm(dim)

        # Coarse Bipartite Scorer with Learnable Cosine Temperature Scale (6D pair geometry: dx,dy,dlogw,dlogh,IoU,GIoU)
        self.coarse_d, self.coarse_t = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.coarse_geometry = mlp(6, 1, dim)
        if self.use_coarse_logit_scale:
            scale_init = float(cfg.get("COARSE_LOGIT_SCALE_INIT", 10.0))
            self.coarse_logit_scale = nn.Parameter(torch.tensor(math.log(max(scale_init, 1e-3)), dtype=torch.float32))
        else:
            self.coarse_logit_scale = None
        self.candidate_builder = CandidateBuilder(cfg.get("TOPK_DET", 16), cfg.get("TOPK_TRACK", 16))

        # Slimmed orthogonal pair features: 9D = pair_geom(6) + norm_vel_delta(2) + log1p(gap)(1)
        self.pair_d, self.pair_t, self.pair_geometry = (
            nn.Linear(dim, dim), nn.Linear(dim, dim), mlp(9, dim, dim)
        )
        self.pair_norm = nn.LayerNorm(dim)

        # L3 Pure-Visual Appearance Head (C3/C4/C5 stride-8, strictly isolated from active association)
        if self.use_roi_reid:
            self.appearance = PureVisualAppearanceHead(
                out_dim=dim,
                fpn_dim=int(cfg.get("ROI_REID_FPN_DIM", 128)),
                use_checkpoint=bool(cfg.get("ROI_REID_CKPT", True)),
            )

        # Sparse Bipartite Relational Decoder with per-layer interleaved L2 history + null-key aggregation
        self.layers = nn.ModuleList(
            UnifiedRelationalLayer(
                dim, heads, ffn_dim,
                dropout=self.dropout,
                node_heads=self.decoder_node_heads,
                node_ffn_dim=self.decoder_node_ffn_dim,
                use_node_self_attn=self.decoder_node_self_attn,
                use_pair_hist=self.use_pair_history_cross_attn,
                use_read_quality=self.use_memory_read_quality,
                layer_scale_init=self.layer_scale_init,
            )
            for _ in range(layers)
        )

        # Association & Competition-Aware Birth/Miss Heads
        self.association_head = mlp(3 * dim, 1, dim)
        extra_comp = 4 if self.comp_head else 0
        self.birth_head = mlp(dim + 1 + extra_comp, 1, dim)
        self.miss_head = mlp(dim + 2 + extra_comp, 1, dim)

    def init_query(self, features, boxes):
        return self.birth_norm(self.write_feature(features) + self.write_box(boxes.float()))

    def compute_clean_write_gate(self, quality):
        """Return per-match reliability write gate alpha in (0, 1), shape [K, 1], FP32."""
        if not self.use_clean_residual_gate or self.clean_write_gate is None:
            return None
        w_dtype = self.clean_write_gate[0].weight.dtype
        inputs = quality[..., self.clean_gate_columns].to(dtype=w_dtype)
        return torch.sigmoid(self.clean_write_gate(inputs).float())

    def _damping_gamma(self, queries, velocities):
        """Return per-track FP32 damping factor gamma in (0, 1), or None when damping is off."""
        if self.motion_damping == "adaptive" and self.motion_damp_head is not None:
            w_dtype = self.motion_damp_head.weight.dtype
            inp = torch.cat((queries.to(dtype=w_dtype), velocities[..., :2].to(dtype=w_dtype)), dim=-1)
            logit = self.motion_damp_head(inp).float().squeeze(-1).clamp(-6.0, 6.0)
            return torch.sigmoid(logit)
        return None

    def _damped_horizon(self, gap, queries, velocities):
        """Numerically stable FP32 effective horizon (1 - gamma^gap)/(1 - gamma): exact 0 at gap=0, 1 at gap=1."""
        if self.motion_damping == "adaptive" and self.motion_damp_head is not None:
            w_dtype = self.motion_damp_head.weight.dtype
            inp = torch.cat((queries.to(dtype=w_dtype), velocities[..., :2].to(dtype=w_dtype)), dim=-1)
            logit = self.motion_damp_head(inp).float().squeeze(-1).clamp(-6.0, 6.0)
            log_gamma = F.logsigmoid(logit)
            one_minus_gamma = torch.sigmoid(-logit)
            return -torch.expm1(gap.float() * log_gamma) / one_minus_gamma
        return gap.float()

    def update_query(self, features, boxes, gaps, track_nodes, quality=None, prev_queries=None, *, write_alpha=None):
        if not self.recursive_query:
            return self.init_query(features, boxes)
        gaps = torch.as_tensor(gaps, device=features.device, dtype=torch.float32).reshape(-1, 1)
        x = self.write_feature(features) + self.write_box(boxes.float()) + self.write_time(torch.log1p(gaps.clamp_min(0)))
        updated = self.query_gru(x, track_nodes)
        if self.use_clean_residual_gate and (write_alpha is not None or quality is not None):
            alpha = (write_alpha if write_alpha is not None else self.compute_clean_write_gate(quality)).to(updated.dtype)
            base_state = prev_queries.to(updated.dtype) if prev_queries is not None else track_nodes
            return base_state + alpha * (updated - base_state)
        return updated

    def _coarse_scale(self):
        if self.coarse_logit_scale is None:
            return 1.0
        return self.coarse_logit_scale.float().clamp(-4.6, 4.6).exp()

    def _encode_detections(self, det_features, det_boxes, det_scores):
        d_in = self.det_feature(det_features) + self.det_geometry(det_boxes)
        if self.det_score is not None:
            d_in = d_in + self.det_score(det_scores[:, None])
        return self.drop(self.det_norm(d_in))

    def _track_nodes(self, memory, *, last_idx=None, return_aux=False):
        q, hist_boxes = memory["queries"], memory["boxes"].float()
        m = len(q)
        if not m:
            empty_b = hist_boxes.new_empty((0, 4))
            if return_aux:
                return q, empty_b, empty_b, hist_boxes.new_empty((0,)), None
            return q, empty_b
        if hist_boxes.shape[1] < 1 or (not memory.get("all_valid", False) and (~memory["masks"]).any(-1).logical_not().any()):
            raise ValueError("Every active track must have at least one actual observation")
        last = last_valid_indices(memory["masks"]) if last_idx is None else last_idx
        rows = torch.arange(m, device=q.device)
        last_box = hist_boxes[rows, last]
        last_time = memory["times"][rows, last]
        gap = (torch.as_tensor(memory["current_time"], device=q.device, dtype=torch.float32) - last_time.float()).clamp_min(0)
        vel_xy = memory["velocities"][..., :2].float()
        if self.use_motion:
            eff_gap = self._damped_horizon(gap, q, vel_xy) if self.motion_damping != "none" else gap
            pred_xy = last_box[:, :2] + vel_xy * eff_gap[:, None]
            base_box = torch.cat((pred_xy, last_box[:, 2:].clamp_min(1e-4)), dim=-1)
        else:
            base_box = torch.cat((last_box[:, :2], last_box[:, 2:].clamp_min(1e-4)), dim=-1)

        # Build shared L2 history pack once (reused by TrackTemporalEncoder AND all decoder PairHistoryCrossAttn layers).
        hist_pack = None
        if self.use_history or self.use_pair_history_cross_attn:
            time_enc = self.temporal_encoder.time if self.temporal_encoder is not None else None
            hist_pack = build_history_pack(
                memory, time_enc=time_enc,
                use_clean_anchor=self.use_memory_clean_anchor,
                use_alpha_bias=self.use_clean_residual_gate,
            )

        query = self.query_norm(q + self.query_geometry(base_box) + self.query_time(torch.log1p(gap)[:, None]))
        if self.use_history:
            query = self.temporal_encoder(
                query, memory["features"], memory["masks"], memory["times"], memory["current_time"],
                boxes=memory.get("boxes"), qualities=memory.get("qualities"), anchor=memory,
                last_idx=last, last_box=last_box, hist_pack=hist_pack,
                use_alpha_bias=self.use_clean_residual_gate,
            )
        if self.use_motion:
            motion = self.motion_state(torch.cat((query, base_box, vel_xy), -1))
            delta = self.motion_delta(motion).float()
            pred_wh = base_box[:, 2:].clamp_min(1e-4)
            out_xy = base_box[:, :2] + 0.5 * pred_wh * delta[:, :2].tanh()
            out_wh = (pred_wh * (0.25 * delta[:, 2:].tanh()).exp()).clamp(1e-4, 2.0)
            boxes = torch.cat((out_xy, out_wh), dim=-1)
            motion_embedding = self.track_motion(motion)
        else:
            boxes, motion_embedding = base_box, torch.zeros_like(query)
        tracks = self.track_norm(self.track_query(query) + motion_embedding + self.track_geometry(boxes))
        if return_aux:
            return tracks, boxes, last_box, gap, hist_pack
        return tracks, boxes

    def project_qsc(self, features):
        """Orth-QSC: project detector queries into the orthogonal complement of class_embed.weight."""
        if self.use_qsc_orth and self.detector is not None and hasattr(self.detector, "class_embed"):
            cls_head = (
                self.detector.class_embed[-1]
                if isinstance(self.detector.class_embed, (nn.ModuleList, list, tuple))
                else self.detector.class_embed
            )
            w = cls_head.weight.detach().float()
            if w.ndim == 2 and w.shape[1] == features.shape[-1] and w.shape[0] > 0:
                f = features.float()
                if w.shape[0] == 1:
                    u = F.normalize(w.squeeze(0), dim=0)
                    return (f - (f @ u)[:, None] * u[None, :]).to(features.dtype)
                q_basis, _ = torch.linalg.qr(w.T, mode="reduced")
                return (f - (f @ q_basis) @ q_basis.T).to(features.dtype)
        return features

    def extract_roi_reid(self, raw_outputs, boxes_cxcywh, valid_hw, padded_hw, batch_index=0,
                         det_features=None, det_scores=None, return_gate=False):
        if not self.use_roi_reid:
            return (None, None) if return_gate else None
        return self.appearance(
            raw_outputs, boxes_cxcywh, valid_hw, padded_hw, batch_index=batch_index,
            det_features=det_features, det_scores=det_scores, return_gate=return_gate,
            detach_backbone=self.roi_reid_detach_backbone,
        )

    def extract_roi_reid_batch(self, raw_outputs, boxes_list, valid_hw_list, padded_hw, batch_indices=None,
                               *, return_gate=False):
        if not self.use_roi_reid:
            empty = [None] * len(boxes_list)
            return (empty, empty) if return_gate else empty
        return self.appearance.forward_batch(
            raw_outputs, boxes_list, valid_hw_list, padded_hw, batch_indices=batch_indices,
            detach_backbone=self.roi_reid_detach_backbone, return_gate=return_gate,
        )

    def _should_checkpoint_decoder(self, num_edges: int) -> bool:
        return (
            self.training
            and torch.is_grad_enabled()
            and num_edges > 0
            and bool(self.config.get("USE_DECODER_CHECKPOINT", True))
        )

    def _build_pair_features(self, d, t, det_boxes, motion_boxes, last_box, track_gap, memory, di, ti, pair_geom):
        if len(di) == 0:
            return d.new_empty((0, self.hidden_dim))
        gap = track_gap.clamp_min(1.0)
        pred_h = motion_boxes[ti, 3:4].detach().float().clamp_min(1e-3)
        observed_velocity = (det_boxes[di, :2] - last_box[ti, :2]) / gap[ti, None]
        vel_delta_norm = (
            ((observed_velocity - memory["velocities"][ti, :2].float()) / pred_h).clamp(-5.0, 5.0)
            if self.use_motion else torch.zeros_like(observed_velocity)
        )
        raw = torch.cat((
            pair_geom,
            vel_delta_norm,
            torch.log1p(gap[ti])[:, None],
        ), dim=-1)
        return self.pair_d(d)[di] + self.pair_t(t)[ti] + self.pair_geometry(raw)

    def _run_decoder_layers(self, d, t, h, pairs, det_boxes, hist_pack,
                            det_stream_ids=None, track_stream_ids=None, det_pack=None, track_pack=None):
        if self.decoder_node_self_attn:
            if det_pack is None and det_stream_ids is not None:
                det_pack = build_group_pack(det_stream_ids)
            if track_pack is None and track_stream_ids is not None:
                track_pack = build_group_pack(track_stream_ids)
        ti_pack = (
            build_track_edge_pack(pairs[:, 1], len(t))
            if (self.use_pair_history_cross_attn and hist_pack is not None and len(pairs) > 0)
            else None
        )
        use_ckpt = self._should_checkpoint_decoder(len(pairs))
        hk = hist_pack["k_time"] if hist_pack is not None else None
        hv = hist_pack["v_raw"] if hist_pack is not None else None
        hb = hist_pack["hist_boxes"] if hist_pack is not None else None
        hq = hist_pack["q_seq"] if hist_pack is not None else None
        hla = hist_pack["log_alpha_bias"] if hist_pack is not None else None

        for layer in self.layers:
            if use_ckpt:
                def _layer_fn(d_, t_, h_, hk_, hv_, hb_, hq_, hla_, _l=layer):
                    hp = (
                        dict(hist_pack, k_time=hk_, v_raw=hv_, hist_boxes=hb_, q_seq=hq_, log_alpha_bias=hla_)
                        if hist_pack is not None else None
                    )
                    return _l(
                        d_, t_, h_, pairs,
                        det_stream_ids=det_stream_ids, track_stream_ids=track_stream_ids,
                        det_pack=det_pack, track_pack=track_pack,
                        det_boxes=det_boxes, hist_pack=hp, ti_pack=ti_pack,
                    )
                d, t, h = _grad_checkpoint(_layer_fn, d, t, h, hk, hv, hb, hq, hla, use_reentrant=False)
            else:
                d, t, h = layer(
                    d, t, h, pairs,
                    det_stream_ids=det_stream_ids, track_stream_ids=track_stream_ids,
                    det_pack=det_pack, track_pack=track_pack,
                    det_boxes=det_boxes, hist_pack=hist_pack, ti_pack=ti_pack,
                )
        return d, t, h

    def forward(self, det_features, det_boxes, det_scores, memory, forced_pairs=None, det_reid=None,
                *, det_stream_ids=None, track_stream_ids=None):
        del det_reid
        if det_features.ndim != 2 or det_features.shape[-1] != self.hidden_dim:
            raise ValueError("det_features must have shape [N, DETR_HIDDEN_DIM]")
        if det_boxes.shape != (len(det_features), 4) or det_scores.shape != (len(det_features),):
            raise ValueError("Detection boxes/scores must align with features")
        det_boxes = det_boxes.float()
        d = self._encode_detections(det_features, det_boxes, det_scores)
        last_idx = last_valid_indices(memory["masks"]) if len(memory["queries"]) else None
        t, motion_boxes, last_box, track_gap, hist_pack = self._track_nodes(memory, last_idx=last_idx, return_aux=True)
        t = self.drop(t)

        geometry = pair_geometry(det_boxes[:, None], motion_boxes[None])
        if self.training and torch.is_grad_enabled() and bool(self.config.get("COARSE_GEOM_CKPT", True)) and geometry.numel():
            coarse_geom = _grad_checkpoint(lambda g_: self.coarse_geometry(g_)[..., 0], geometry, use_reentrant=False)
        else:
            coarse_geom = self.coarse_geometry(geometry)[..., 0]
        app_sim = F.normalize(self.coarse_d(d), dim=-1) @ F.normalize(self.coarse_t(t), dim=-1).T
        coarse = app_sim * self._coarse_scale() + coarse_geom
        pairs, candidate_mask, natural_mask = self.candidate_builder(
            coarse, forced_pairs, det_stream_ids=det_stream_ids, track_stream_ids=track_stream_ids
        )
        di, ti = pairs.unbind(-1)
        pair_in = self._build_pair_features(
            d, t, det_boxes, motion_boxes, last_box, track_gap, memory, di, ti, geometry[di, ti]
        )

        h = self.drop(self.pair_norm(pair_in))
        d, t, h = self._run_decoder_layers(
            d, t, h, pairs, det_boxes, hist_pack,
            det_stream_ids=det_stream_ids, track_stream_ids=track_stream_ids,
        )

        assoc = coarse.new_full(coarse.shape, -torch.inf)
        if len(pairs):
            assoc[di, ti] = self.association_head(torch.cat((h, d[di], t[ti]), -1))[:, 0] + coarse[di, ti]

        ages = memory["ages"].to(t.dtype)
        visible = memory.get("visibility", (ages <= 1)).to(t.dtype)
        birth_inputs = (d, det_scores[:, None])
        miss_inputs = (t, torch.log1p(ages)[:, None], visible[:, None])
        if self.comp_head:
            row, col = _competition_features(assoc, natural_mask, geometry[..., 4], det_stream_ids, track_stream_ids)
            birth_inputs += (row.to(d.dtype),)
            miss_inputs += (col.to(t.dtype),)
        birth = self.birth_head(torch.cat(birth_inputs, -1))[:, 0]
        miss = self.miss_head(torch.cat(miss_inputs, -1))[:, 0]

        return dict(
            assoc_logits=assoc, birth_logits=birth, miss_logits=miss,
            pair_indices=pairs, pair_features=h, det_nodes=d, track_nodes=t,
            motion_boxes=motion_boxes,
            coarse_logits=coarse, candidate_mask=candidate_mask,
            natural_candidate_mask=natural_mask,
        )

    def forward_batched_frames(self, det_features, det_boxes, det_scores, memory,
                               det_counts, track_counts, forced_pairs=None):
        """O(S * N_max * M_max) multi-frame batched forward sharing exact weights/math with forward()."""
        device = det_features.device
        det_counts_list = det_counts.tolist() if torch.is_tensor(det_counts) else [int(c) for c in det_counts]
        track_counts_list = track_counts.tolist() if torch.is_tensor(track_counts) else [int(c) for c in track_counts]
        det_counts_t = torch.tensor(det_counts_list, dtype=torch.long, device=device)
        track_counts_t = torch.tensor(track_counts_list, dtype=torch.long, device=device)
        num_streams = len(det_counts_list)
        n_tot = int(len(det_features))
        m_tot = int(len(memory["queries"]))
        if sum(det_counts_list) != n_tot or sum(track_counts_list) != m_tot:
            raise ValueError("det_counts / track_counts must sum to flat tensor lengths")

        det_offsets = torch.cumsum(det_counts_t, dim=0) - det_counts_t
        track_offsets = torch.cumsum(track_counts_t, dim=0) - track_counts_t
        stream_arange = torch.arange(num_streams, device=device, dtype=torch.long)
        det_stream_ids = torch.repeat_interleave(stream_arange, det_counts_t)
        track_stream_ids = torch.repeat_interleave(stream_arange, track_counts_t)
        det_slot_ids = torch.arange(n_tot, device=device, dtype=torch.long) - det_offsets[det_stream_ids]
        track_slot_ids = torch.arange(m_tot, device=device, dtype=torch.long) - track_offsets[track_stream_ids]

        det_boxes = det_boxes.float()
        d = self._encode_detections(det_features, det_boxes, det_scores)
        last_idx = last_valid_indices(memory["masks"]) if m_tot else None
        t, motion_boxes, last_box, track_gap, hist_pack = self._track_nodes(memory, last_idx=last_idx, return_aux=True)
        t = self.drop(t)

        n_max = max(det_counts_list) if num_streams else 0
        m_max = max(track_counts_list) if num_streams else 0
        valid_d_pad = torch.arange(n_max, device=device)[None, :] < det_counts_t[:, None]
        valid_t_pad = torch.arange(m_max, device=device)[None, :] < track_counts_t[:, None]
        valid_pair_pad = valid_d_pad[:, :, None] & valid_t_pad[:, None, :]

        if n_max > 0 and m_max > 0:
            d_coarse = F.normalize(self.coarse_d(d), dim=-1)
            t_coarse = F.normalize(self.coarse_t(t), dim=-1)
            d_c_pad = d_coarse.new_zeros((num_streams, n_max, self.hidden_dim))
            t_c_pad = t_coarse.new_zeros((num_streams, m_max, self.hidden_dim))
            d_box_pad = det_boxes.new_zeros((num_streams, n_max, 4))
            t_box_pad = motion_boxes.new_zeros((num_streams, m_max, 4))
            if n_tot:
                d_c_pad[det_stream_ids, det_slot_ids] = d_coarse
                d_box_pad[det_stream_ids, det_slot_ids] = det_boxes
            if m_tot:
                t_c_pad[track_stream_ids, track_slot_ids] = t_coarse
                t_box_pad[track_stream_ids, track_slot_ids] = motion_boxes
            d_box_pad = torch.where(valid_d_pad[..., None], d_box_pad, d_box_pad.new_tensor([0.5, 0.5, 0.1, 0.1]))
            t_box_pad = torch.where(valid_t_pad[..., None], t_box_pad, t_box_pad.new_tensor([0.5, 0.5, 0.1, 0.1]))

            geometry_pad = pair_geometry(d_box_pad[:, :, None, :], t_box_pad[:, None, :, :])
            if self.training and torch.is_grad_enabled() and bool(self.config.get("COARSE_GEOM_CKPT", True)):
                coarse_geom = _grad_checkpoint(
                    lambda g_: self.coarse_geometry(g_)[..., 0], geometry_pad, use_reentrant=False
                )
            else:
                coarse_geom = self.coarse_geometry(geometry_pad)[..., 0]
            coarse_pad = torch.bmm(d_c_pad, t_c_pad.transpose(1, 2)) * self._coarse_scale() + coarse_geom
            coarse_pad = coarse_pad.masked_fill(~valid_pair_pad, -torch.inf)

            c_det = coarse_pad.detach()
            k_d = min(m_max, self.candidate_builder.topk_det)
            k_t = min(n_max, self.candidate_builder.topk_track)
            vals_d, idx_d = c_det.topk(k_d, dim=2)
            mask_d = torch.zeros_like(valid_pair_pad)
            mask_d.scatter_(2, idx_d, torch.isfinite(vals_d))
            vals_t, idx_t = c_det.topk(k_t, dim=1)
            mask_t = torch.zeros_like(valid_pair_pad)
            mask_t.scatter_(1, idx_t, torch.isfinite(vals_t))
            natural_pad = (mask_d | mask_t) & valid_pair_pad
            cand_pad = natural_pad.clone()
            if forced_pairs is not None and forced_pairs.numel():
                fp = forced_pairs.to(device=device, dtype=torch.long)
                fs = det_stream_ids[fp[:, 0]]
                cand_pad[fs, det_slot_ids[fp[:, 0]], track_slot_ids[fp[:, 1]]] = True
            edge_s, edge_dl, edge_tl = cand_pad.nonzero(as_tuple=True)
            di = det_offsets[edge_s] + edge_dl
            ti = track_offsets[edge_s] + edge_tl
            pairs = torch.stack((di, ti), dim=-1)
            pair_geom = geometry_pad[edge_s, edge_dl, edge_tl]
            iou_pad = geometry_pad[..., 4]
        else:
            coarse_pad = d.new_full((num_streams, n_max, m_max), -torch.inf)
            natural_pad = torch.zeros((num_streams, n_max, m_max), dtype=torch.bool, device=device)
            cand_pad = natural_pad.clone()
            iou_pad = d.new_zeros((num_streams, n_max, m_max), dtype=torch.float32)
            edge_s = edge_dl = edge_tl = di = ti = torch.empty((0,), dtype=torch.long, device=device)
            pairs = torch.empty((0, 2), dtype=torch.long, device=device)
            pair_geom = d.new_empty((0, 6), dtype=torch.float32)

        pair_in = self._build_pair_features(
            d, t, det_boxes, motion_boxes, last_box, track_gap, memory, di, ti, pair_geom
        )
        h = self.drop(self.pair_norm(pair_in))
        det_pack = build_group_pack(det_stream_ids, counts_list=det_counts_list) if self.decoder_node_self_attn else None
        track_pack = build_group_pack(track_stream_ids, counts_list=track_counts_list) if self.decoder_node_self_attn else None
        d, t, h = self._run_decoder_layers(
            d, t, h, pairs, det_boxes, hist_pack,
            det_stream_ids=det_stream_ids, track_stream_ids=track_stream_ids,
            det_pack=det_pack, track_pack=track_pack,
        )

        assoc_pad = coarse_pad.new_full(coarse_pad.shape, -torch.inf)
        if len(pairs):
            edge_scores = self.association_head(torch.cat((h, d[di], t[ti]), -1))[:, 0] + coarse_pad[edge_s, edge_dl, edge_tl]
            assoc_pad[edge_s, edge_dl, edge_tl] = edge_scores

        ages = memory["ages"].to(t.dtype)
        visible = memory.get("visibility", (ages <= 1)).to(t.dtype)
        birth_inputs = (d, det_scores[:, None])
        miss_inputs = (t, torch.log1p(ages)[:, None], visible[:, None])
        if self.comp_head:
            row_pad, col_pad = _competition_features_batched(assoc_pad, natural_pad, iou_pad, valid_pair_pad)
            row_comp = row_pad[det_stream_ids, det_slot_ids] if n_tot else d.new_zeros((0, 4))
            col_comp = col_pad[track_stream_ids, track_slot_ids] if m_tot else t.new_zeros((0, 4))
            birth_inputs += (row_comp.to(d.dtype),)
            miss_inputs += (col_comp.to(t.dtype),)
        birth = self.birth_head(torch.cat(birth_inputs, -1))[:, 0] if n_tot else d.new_empty((0,))
        miss = self.miss_head(torch.cat(miss_inputs, -1))[:, 0] if m_tot else t.new_empty((0,))
        return dict(
            assoc_pad=assoc_pad,
            coarse_pad=coarse_pad,
            natural_pad=natural_pad,
            candidate_pad=cand_pad,
            birth_logits=birth,
            miss_logits=miss,
            motion_boxes=motion_boxes,
            pair_indices=pairs,
            det_nodes=d,
            track_nodes=t,
            det_offsets=det_offsets,
            track_offsets=track_offsets,
            det_counts=det_counts_t,
            track_counts=track_counts_t,
        )
