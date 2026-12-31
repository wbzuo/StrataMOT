"""Relational Identity Decoding for strictly causal online tracking."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint
from .appearance import PureVisualAppearanceHead, pairwise_box_iou
from .candidate_builder import CandidateBuilder
from .detection_adapter import DetectionAdapter
from .geometry import pair_geometry
from .relational_layer import UnifiedRelationalLayer
from .temporal_encoder import TrackTemporalEncoder
from .track_memory import last_valid_indices


class _OneSidedClsGradProj(torch.autograd.Function):
    """Identity in forward (preserving full-sphere radius pressure); in backward removes only
    the classification-harming gradient component along class_embed[-1].weight."""

    @staticmethod
    def forward(ctx, features, cls_weight):
        ctx.save_for_backward(cls_weight)
        return features

    @staticmethod
    def backward(ctx, grad_output):
        (w,) = ctx.saved_tensors
        g = grad_output.float()
        if w.shape[0] == 1:
            u = F.normalize(w.squeeze(0), dim=0)
            # In gradient descent q <- q - lr * g, positive (g . u) lowers w^T q.
            harm = (g @ u).clamp_min(0.0)
            g = g - harm[:, None] * u[None, :]
        else:
            q_basis, _ = torch.linalg.qr(w.T, mode="reduced")
            g = g - (g @ q_basis) @ q_basis.T
        return g.to(grad_output.dtype), None


def mlp(inp, out, dim):
    return nn.Sequential(nn.Linear(inp, dim), nn.ReLU(), nn.Linear(dim, out))


@torch.no_grad()
def _competition_features(assoc, natural_mask, iou, det_stream_ids=None, track_stream_ids=None):
    """Read natural edges for scores and all same-stream pairs for overlap."""
    valid = natural_mask & torch.isfinite(assoc)
    if det_stream_ids is not None and track_stream_ids is not None:
        same = det_stream_ids[:, None] == track_stream_ids[None, :]
        valid = valid & same
        iou = iou.masked_fill(~same, 0.0)
    scores = assoc.float().masked_fill(~valid, -torch.inf)

    def summarize(edges, overlap):
        if edges.size(1) == 0:
            return edges.new_zeros((edges.size(0), 4))
        if edges.size(1) == 1:
            best = edges[:, 0]
            gap = torch.zeros_like(best)
        else:
            best, second = edges.topk(2, dim=1).values.unbind(1)
            # Replace missing scores before subtraction, including all-masked rows.
            two = second.isfinite()
            gap = best.masked_fill(~two, 0.0) - second.masked_fill(~two, 0.0)
        present = best.isfinite()
        best = best.masked_fill(~present, 0.0)
        return torch.stack((present.float(), (best * 0.25).tanh(),
                            (gap * 0.25).tanh(), overlap.amax(1)), dim=1)

    return summarize(scores, iou), summarize(scores.T, iou.T)


@torch.no_grad()
def _competition_features_batched(assoc_pad, natural_pad, iou_pad, valid_pair_pad):
    """Batched O(S * N_max * M_max) equivalent of _competition_features."""
    valid = natural_pad & valid_pair_pad & torch.isfinite(assoc_pad)
    scores = assoc_pad.float().masked_fill(~valid, -torch.inf)
    iou = iou_pad.float().masked_fill(~valid_pair_pad, 0.0)

    def summarize(edges, overlap):
        # edges, overlap: [S, A, B]
        s_cnt, a_cnt, b_cnt = edges.shape
        if b_cnt == 0:
            return edges.new_zeros((s_cnt, a_cnt, 4))
        if b_cnt == 1:
            best = edges[:, :, 0]
            gap = torch.zeros_like(best)
        else:
            top2 = edges.topk(2, dim=2).values
            best, second = top2[:, :, 0], top2[:, :, 1]
            two = second.isfinite()
            gap = best.masked_fill(~two, 0.0) - second.masked_fill(~two, 0.0)
        present = best.isfinite()
        best = best.masked_fill(~present, 0.0)
        return torch.stack((present.float(), (best * 0.25).tanh(),
                            (gap * 0.25).tanh(), overlap.amax(dim=2)), dim=-1)

    return summarize(scores, iou), summarize(scores.transpose(1, 2), iou.transpose(1, 2))


class OursTracker(nn.Module):
    def __init__(self, detector=None, config=None, hidden_dim=256):
        super().__init__()
        self.config = dict(config or {})
        cfg = self.config
        self.use_history = bool(cfg.get("RIDE_USE_HISTORY", True))
        self.use_decoder_history = bool(cfg.get("RIDE_DECODER_HISTORY", self.use_history))
        self.use_motion = bool(cfg.get("RIDE_USE_MOTION", True))
        self.use_motion_variance = bool(cfg.get("RIDE_USE_MOTION_VARIANCE", True))
        self.use_motion_refinement = bool(cfg.get("RIDE_USE_MOTION_REFINEMENT", True))
        self.recursive_query = bool(cfg.get("RIDE_RECURSIVE_QUERY", True))
        self.l1_type = str(cfg.get("RIDE_L1_TYPE", "gru")).strip().lower()
        if self.l1_type not in ("gru", "rmt", "gated_mlp", "ema"):
            raise ValueError(f"Unsupported RIDE_L1_TYPE: {self.l1_type!r}")
        self.l1_ema_alpha = float(cfg.get("RIDE_L1_EMA_ALPHA", 0.7))
        self.use_roi_reid = bool(cfg.get("RIDE_USE_ROI_REID", False))
        self.use_pair_reid = bool(cfg.get("RIDE_USE_PAIR_REID", self.use_roi_reid))
        self.use_reid_gate_bias = bool(cfg.get("RIDE_USE_REID_GATE_BIAS", False))
        self.use_roi_rerank = bool(cfg.get("RIDE_ROI_RERANK", False))
        self.roi_rerank_init = float(cfg.get("RIDE_ROI_RERANK_INIT", 2.0))
        self.use_memory_geom = bool(cfg.get("RIDE_MEMORY_GEOM", False))
        self.memory_geom_keys_only = bool(cfg.get("RIDE_MEMORY_GEOM_KEYS_ONLY", False))
        self.use_memory_read_quality = bool(cfg.get("RIDE_MEMORY_READ_QUALITY", False))
        self.use_memory_clean_anchor = bool(cfg.get("RIDE_MEMORY_CLEAN_ANCHOR", False))
        self.l1_decoupled_state = bool(cfg.get("RIDE_L1_DECOUPLED_STATE", False))
        self.use_memory_slot_attn = bool(cfg.get("RIDE_MEMORY_SLOT_ATTN", False))
        self.use_memory_talking_heads = bool(cfg.get("RIDE_MEMORY_TALKING_HEADS", True))
        self.use_memory_gru_gate = bool(cfg.get("RIDE_MEMORY_GRU_GATE", False))
        self.memory_gru_gate_min = float(cfg.get("RIDE_MEMORY_GRU_GATE_MIN", 0.3))
        self.dropout = float(cfg.get("RIDE_DROPOUT", 0.0))
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("RIDE_DROPOUT must be in [0, 1)")
        self.drop = nn.Dropout(self.dropout)
        self.hidden_dim = dim = int(cfg.get("RIDE_DIM", hidden_dim))
        heads = int(cfg.get("RIDE_HEADS", 8))
        if dim < 1 or heads < 1 or dim % heads:
            raise ValueError("RIDE_DIM must be positive and divisible by RIDE_HEADS")
        layers = int(cfg.get("RIDE_DECODER_LAYERS", 3))
        temporal_layers = int(cfg.get("RIDE_TEMPORAL_LAYERS", 2))
        if layers < 1 or temporal_layers < 1:
            raise ValueError("Decoder and temporal encoder require at least one layer")
        self.detector = detector
        self.detection_adapter = DetectionAdapter(config=cfg)
        self.use_det_node_score = bool(cfg.get("RIDE_DET_NODE_SCORE", True))
        self.det_feature, self.det_geometry = nn.Linear(dim, dim), mlp(4, dim, dim)
        self.det_score = mlp(1, dim, dim) if self.use_det_node_score else None
        self.det_norm = nn.LayerNorm(dim)
        self.query_geometry, self.query_time = mlp(4, dim, dim), mlp(1, dim, dim)
        self.query_norm, self.birth_norm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.write_feature, self.write_box = nn.Linear(dim, dim), mlp(4, dim, dim)
        self.write_time = mlp(1, dim, dim) if self.recursive_query else None
        self.query_gru = None
        self.rmt_norm1 = self.rmt_attn = self.rmt_norm2 = self.rmt_ffn = self.rmt_type_embed = None
        self.rmt_out_norm = self.rmt_gate = None
        self.l1_gate_proj = self.l1_cand_proj = None
        if self.recursive_query:
            if self.l1_type == "gru":
                self.query_gru = nn.GRUCell(dim, dim)
            elif self.l1_type == "rmt":
                # Bounded Gated Recurrent Transformer (GTrXL-style):
                #   cand = LN(Transformer([h_{t-1}, x_t])[:, 0])
                #   z = sigmoid(W_g([h_{t-1}, cand])),  h_t = (1 - z) * h_{t-1} + z * cand
                self.rmt_type_embed = nn.Parameter(torch.zeros(1, 2, dim))
                self.rmt_norm1 = nn.LayerNorm(dim)
                self.rmt_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
                self.rmt_norm2 = nn.LayerNorm(dim)
                self.rmt_ffn = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
                self.rmt_out_norm = nn.LayerNorm(dim)
                self.rmt_gate = nn.Linear(2 * dim, dim)
                nn.init.constant_(self.rmt_gate.bias, -1.0)
            elif self.l1_type == "gated_mlp":
                self.l1_gate_proj = nn.Linear(2 * dim, dim)
                self.l1_cand_proj = nn.Linear(2 * dim, dim)
        self.temporal_ffn_dim = int(cfg.get("RIDE_TEMPORAL_FFN_DIM", 0))
        self.temporal_encoder = (
            TrackTemporalEncoder(
                dim, heads, temporal_layers,
                use_geom=self.use_memory_geom,
                geom_keys_only=self.memory_geom_keys_only,
                use_read_quality=self.use_memory_read_quality,
                use_clean_anchor=self.use_memory_clean_anchor,
                use_slot_attn=self.use_memory_slot_attn,
                use_talking_heads=self.use_memory_talking_heads,
                dropout=self.dropout,
                ffn_dim=self.temporal_ffn_dim,
            )
            if self.use_history else None
        )
        if self.use_memory_gru_gate:
            # Matched observations have constant is_birth=0 at column 4; select the 6 active reliability columns.
            self.gru_quality_columns = (0, 1, 2, 3, 5, 6)
            self.gru_gate = nn.Sequential(
                nn.Linear(6, dim // 4),
                nn.ReLU(),
                nn.Linear(dim // 4, 1),
            )
            nn.init.normal_(self.gru_gate[-1].weight, std=0.02)
            nn.init.constant_(self.gru_gate[-1].bias, 1.0)
        self.motion_state = mlp(dim + 8, dim, dim)
        self.motion_delta = nn.Linear(dim, 4)
        nn.init.zeros_(self.motion_delta.weight)
        nn.init.zeros_(self.motion_delta.bias)
        if self.use_motion_variance:
            self.motion_variance = nn.Linear(dim, 4)
            nn.init.constant_(self.motion_variance.bias, -4)
        else:
            self.motion_variance = None
        self.track_geom_dim = 8 if self.use_motion_variance else 4
        self.pair_geom_dim = 12 if self.use_motion_variance else 11
        self.track_query, self.track_motion, self.track_geometry = (
            nn.Linear(dim, dim), nn.Linear(dim, dim), mlp(self.track_geom_dim, dim, dim)
        )
        self.track_norm = nn.LayerNorm(dim)
        self.coarse_d, self.coarse_t = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.coarse_geometry = mlp(5, 1, dim)
        self.candidate_builder = CandidateBuilder(cfg.get("RIDE_TOPK_DET", 16), cfg.get("RIDE_TOPK_TRACK", 16))
        self.pair_d, self.pair_t, self.pair_geometry = (
            nn.Linear(dim, dim), nn.Linear(dim, dim), mlp(self.pair_geom_dim, dim, dim)
        )
        self.pair_norm = nn.LayerNorm(dim)
        if self.use_roi_reid:
            self.appearance = PureVisualAppearanceHead(
                out_dim=dim,
                fpn_dim=int(cfg.get("RIDE_ROI_REID_FPN_DIM", 128)),
                res_blocks=int(cfg.get("RIDE_ROI_REID_RES_BLOCKS", 0)),
                proj_dim=int(cfg.get("RIDE_ROI_REID_PROJ_DIM", 0)),
                use_checkpoint=bool(cfg.get("RIDE_ROI_REID_CKPT", False)),
            )
        if self.use_pair_reid:
            self.pair_reid = nn.Linear(5, dim)
            nn.init.zeros_(self.pair_reid.weight)
            nn.init.zeros_(self.pair_reid.bias)
        if self.use_reid_gate_bias:
            # ~43-param zero-init gated scalar ReID bias applied at association exit only.
            self.reid_gate_bias = nn.Sequential(nn.Linear(5, 6), nn.ReLU(), nn.Linear(6, 1))
            nn.init.zeros_(self.reid_gate_bias[-1].weight)
            nn.init.zeros_(self.reid_gate_bias[-1].bias)
        else:
            self.reid_gate_bias = None
        self.urad_virtual_tokens = bool(cfg.get("RIDE_URAD_VIRTUAL_TOKENS", False))
        self.decoder_node_heads = int(cfg.get("RIDE_DECODER_NODE_HEADS", 1))
        self.decoder_node_ffn_dim = int(cfg.get("RIDE_DECODER_NODE_FFN_DIM", 0))
        self.decoder_node_self_attn = bool(cfg.get("RIDE_DECODER_NODE_SELF_ATTN", False))
        self.layers = nn.ModuleList(UnifiedRelationalLayer(
            dim, heads, int(cfg.get("RIDE_FFN_DIM", 512)), self.use_decoder_history,
            use_memory_geom=self.use_memory_geom,
            memory_geom_keys_only=self.memory_geom_keys_only,
            use_memory_read_quality=self.use_memory_read_quality,
            use_memory_clean_anchor=self.use_memory_clean_anchor,
            use_memory_talking_heads=self.use_memory_talking_heads,
            use_virtual_tokens=self.urad_virtual_tokens,
            dropout=self.dropout,
            node_heads=self.decoder_node_heads,
            node_ffn_dim=self.decoder_node_ffn_dim,
            use_node_self_attn=self.decoder_node_self_attn,
        ) for _ in range(layers))
        self.association_head, self.birth_head, self.miss_head = mlp(3 * dim, 1, dim), mlp(dim + 1, 1, dim), mlp(dim + 2, 1, dim)
        self.urad_comp_head = bool(cfg.get("RIDE_URAD_COMP_HEAD", False))
        extra_head_dim = (4 if self.urad_comp_head else 0) + (dim if self.urad_virtual_tokens else 0)
        if extra_head_dim > 0:
            # Preserve baseline weights and RNG state for all subsequent layers.
            for head in (self.birth_head, self.miss_head):
                first = head[0]
                first.weight = nn.Parameter(F.pad(first.weight.detach(), (0, extra_head_dim)))
                first.in_features += extra_head_dim
        if self.use_motion_refinement:
            self.motion_refinement = nn.Linear(dim, 4)
            nn.init.zeros_(self.motion_refinement.weight)
            nn.init.zeros_(self.motion_refinement.bias)
        else:
            self.motion_refinement = None
        if self.urad_virtual_tokens:
            self.birth_token_init = nn.Sequential(nn.Linear(dim + 2, dim), nn.LayerNorm(dim))
            self.miss_token_init = nn.Sequential(nn.Linear(dim + 3, dim), nn.LayerNorm(dim))
        else:
            self.birth_token_init = self.miss_token_init = None
        # Placed last with zero RNG draw so shared-layer initializations stay bit-identical to baselines.
        if self.use_roi_rerank:
            self.roi_rerank_scale = nn.Parameter(torch.tensor(self.roi_rerank_init, dtype=torch.float32))
        else:
            self.roi_rerank_scale = None
        # Training-only nonlinear projector decoupling QSC unit-sphere invariance from class_embed.5 (0 infer cost).
        self.use_qsc_proj = bool(cfg.get("RIDE_QUERY_SUPCON_PROJ", False))
        self.qsc_proj_mode = str(cfg.get("RIDE_QUERY_SUPCON_PROJ_MODE", "mlp")).strip().lower()
        if self.qsc_proj_mode not in ("mlp", "residual"):
            raise ValueError(f"Unsupported RIDE_QUERY_SUPCON_PROJ_MODE: {self.qsc_proj_mode!r}")
        if self.use_qsc_proj:
            self.qsc_proj = nn.Sequential(
                nn.Linear(dim, dim),
                nn.LayerNorm(dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
            )
            if self.qsc_proj_mode == "residual":
                # Zero-init output so step-0 starts as exact identity (100% QSC gradient into hs[-1]).
                nn.init.zeros_(self.qsc_proj[-1].weight)
                nn.init.zeros_(self.qsc_proj[-1].bias)
        else:
            self.qsc_proj = None
        self.use_qsc_orth = bool(cfg.get("RIDE_QUERY_SUPCON_ORTH", False))
        self.use_qsc_grad_proj = bool(cfg.get("RIDE_QUERY_SUPCON_GRAD_PROJ", False))
        self.roi_reid_detach_backbone = bool(cfg.get("RIDE_ROI_REID_DETACH_BACKBONE", False))
        # Placed last with zero RNG draw when disabled so all baseline initializations stay bit-identical.
        self.motion_damping = str(cfg.get("RIDE_MOTION_DAMPING", "none")).strip().lower()
        if self.motion_damping not in ("none", "scalar", "adaptive"):
            raise ValueError(f"Unsupported RIDE_MOTION_DAMPING: {self.motion_damping!r}")
        self.motion_damping_init_bias = float(cfg.get("RIDE_MOTION_DAMPING_INIT_BIAS", 2.2))
        self.motion_damp_logit = None
        self.motion_damp_head = None
        if self.use_motion and self.motion_damping == "scalar":
            self.motion_damp_logit = nn.Parameter(torch.tensor(self.motion_damping_init_bias, dtype=torch.float32))
        elif self.use_motion and self.motion_damping == "adaptive":
            self.motion_damp_head = nn.Linear(dim + 4, 1)
            nn.init.zeros_(self.motion_damp_head.weight)
            nn.init.constant_(self.motion_damp_head.bias, self.motion_damping_init_bias)
        self.use_clean_residual_gate = bool(cfg.get("RIDE_CLEAN_RESIDUAL_GATE", False))
        self.clean_gate_init_bias = float(cfg.get("RIDE_CLEAN_GATE_INIT_BIAS", 1.5))
        self.clean_gate_columns = (0, 1, 2, 3, 5, 6)
        if self.use_clean_residual_gate:
            self.clean_write_gate = nn.Sequential(
                nn.Linear(6, dim // 4),
                nn.ReLU(),
                nn.Linear(dim // 4, 1),
            )
            nn.init.zeros_(self.clean_write_gate[-1].weight)
            nn.init.constant_(self.clean_write_gate[-1].bias, self.clean_gate_init_bias)
        else:
            self.clean_write_gate = None
        # MOTIP-aligned sparse detection-conditioned L2 history cross-attention.
        # Placed last with zero-init output projection for exact identity at init and zero drift when off.
        self.use_pair_history_cross_attn = bool(cfg.get("RIDE_PAIR_HISTORY_CROSS_ATTN", False))
        self.pair_hist_heads = heads
        self.pair_hist_head_dim = dim // heads
        if self.use_pair_history_cross_attn:
            self.pair_hist_q = nn.Linear(2 * dim, dim)
            self.pair_hist_k = nn.Linear(dim, dim)
            self.pair_hist_v = nn.Linear(dim, dim)
            self.pair_hist_norm = nn.LayerNorm(dim)
            self.pair_hist_out = nn.Linear(dim, dim)
            nn.init.zeros_(self.pair_hist_out.weight)
            nn.init.zeros_(self.pair_hist_out.bias)
        else:
            self.pair_hist_q = self.pair_hist_k = self.pair_hist_v = None
            self.pair_hist_norm = self.pair_hist_out = None

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        """Fold legacy fixed-variance constant columns (exp(-4)) into bias when loading 8D/12D weights."""
        if not self.use_motion_variance:
            const_var = math.exp(-4.0)
            for layer_name, keep_dim, old_dim in (("track_geometry.0", 4, 8), ("pair_geometry.0", 11, 12)):
                w_key = f"{prefix}{layer_name}.weight"
                b_key = f"{prefix}{layer_name}.bias"
                if w_key in state_dict and state_dict[w_key].ndim == 2 and state_dict[w_key].shape[1] == old_dim:
                    w = state_dict[w_key]
                    state_dict[w_key] = w[:, :keep_dim].clone()
                    if b_key in state_dict:
                        b = state_dict[b_key]
                        state_dict[b_key] = b + (w[:, keep_dim:].float() * const_var).sum(dim=1).to(b.dtype)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def init_query(self, features, boxes):
        return self.birth_norm(self.write_feature(features) + self.write_box(boxes.float()))

    def compute_clean_write_gate(self, quality):
        """Return per-match reliability write gate alpha in (0, 1), shape [K, 1], FP32."""
        if not self.use_clean_residual_gate or self.clean_write_gate is None:
            return None
        w_dtype = self.clean_write_gate[0].weight.dtype
        inputs = quality[..., self.clean_gate_columns].to(dtype=w_dtype)
        return torch.sigmoid(self.clean_write_gate(inputs).float())

    def _damped_horizon(self, gap, queries, velocities):
        """Numerically stable FP32 effective horizon (1 - gamma^gap)/(1 - gamma): exact 0 at gap=0, 1 at gap=1."""
        if self.motion_damping == "scalar" and self.motion_damp_logit is not None:
            logit = self.motion_damp_logit.float().clamp(-6.0, 6.0).expand(len(gap))
        elif self.motion_damping == "adaptive" and self.motion_damp_head is not None:
            w_dtype = self.motion_damp_head.weight.dtype
            inp = torch.cat((queries.to(dtype=w_dtype), velocities.to(dtype=w_dtype)), dim=-1)
            logit = self.motion_damp_head(inp).float().squeeze(-1).clamp(-6.0, 6.0)
        else:
            return gap.float()
        log_gamma = F.logsigmoid(logit)
        one_minus_gamma = torch.sigmoid(-logit)
        return -torch.expm1(gap.float() * log_gamma) / one_minus_gamma

    def update_query(self, features, boxes, gaps, track_nodes, quality=None, prev_queries=None):
        if not self.recursive_query:
            return self.init_query(features, boxes)
        gaps = torch.as_tensor(gaps, device=features.device, dtype=torch.float32).reshape(-1, 1)
        x = self.write_feature(features) + self.write_box(boxes.float()) + self.write_time(torch.log1p(gaps.clamp_min(0)))
        if self.l1_type == "gru":
            updated = self.query_gru(x, track_nodes)
        elif self.l1_type == "rmt":
            tokens = torch.stack((track_nodes, x.to(track_nodes.dtype)), dim=1) + self.rmt_type_embed.to(track_nodes.dtype)
            qkv = self.rmt_norm1(tokens)
            attn_out = self.rmt_attn(qkv, qkv, qkv, need_weights=False)[0]
            tokens = tokens + attn_out
            tokens = tokens + self.rmt_ffn(self.rmt_norm2(tokens))
            cand = self.rmt_out_norm(tokens[:, 0])
            z = torch.sigmoid(self.rmt_gate(torch.cat((track_nodes, cand), dim=-1)))
            updated = (1.0 - z) * track_nodes + z * cand
        elif self.l1_type == "gated_mlp":
            cat = torch.cat((track_nodes, x.to(track_nodes.dtype)), dim=-1)
            z = torch.sigmoid(self.l1_gate_proj(cat))
            cand = torch.tanh(self.l1_cand_proj(cat))
            updated = (1.0 - z) * track_nodes + z * cand
        else:  # "ema"
            a = self.l1_ema_alpha
            updated = a * track_nodes + (1.0 - a) * x.to(track_nodes.dtype)
        if self.use_clean_residual_gate and quality is not None:
            alpha = self.compute_clean_write_gate(quality).to(updated.dtype)
            base_state = prev_queries.to(updated.dtype) if prev_queries is not None else track_nodes
            return base_state + alpha * (updated - base_state)
        if self.use_memory_gru_gate and quality is not None:
            g_min = self.memory_gru_gate_min
            inputs = quality[..., self.gru_quality_columns].to(updated.dtype)
            gamma = g_min + (1.0 - g_min) * torch.sigmoid(self.gru_gate(inputs))
            return track_nodes + gamma * (updated - track_nodes)
        return updated

    def _track_nodes(self, memory, *, last_idx=None, return_aux=False):
        q, hist_boxes = memory["queries"], memory["boxes"].float()
        m = len(q)
        if not m:
            empty_b = hist_boxes.new_empty((0, 4))
            if return_aux:
                return q, empty_b, empty_b, empty_b, hist_boxes.new_empty((0,))
            return q, empty_b, empty_b
        if hist_boxes.shape[1] < 1 or (not memory.get("all_valid", False) and (~memory["masks"]).any(-1).logical_not().any()):
            raise ValueError("Every active track must have at least one actual observation")
        last = last_valid_indices(memory["masks"]) if last_idx is None else last_idx
        rows = torch.arange(m, device=q.device)
        last_box = hist_boxes[rows, last]
        last_time = memory["times"][rows, last]
        gap = (torch.as_tensor(memory["current_time"], device=q.device, dtype=torch.float32) - last_time.float()).clamp_min(0)
        if self.use_motion:
            vel = memory["velocities"].float()
            eff_gap = self._damped_horizon(gap, q, vel) if self.motion_damping != "none" else gap
            base_box = last_box + vel * eff_gap[:, None]
        else:
            base_box = last_box
        base_box = torch.cat((base_box[:, :2], base_box[:, 2:].clamp_min(1e-5)), -1)
        query = self.query_norm(q + self.query_geometry(base_box) + self.query_time(torch.log1p(gap)[:, None]))
        if self.use_history:
            query = self.temporal_encoder(
                query, memory["features"], memory["masks"], memory["times"], memory["current_time"],
                boxes=memory.get("boxes"), qualities=memory.get("qualities"), anchor=memory,
                last_idx=last, last_box=last_box,
            )
        if self.use_motion:
            motion = self.motion_state(torch.cat((query, base_box, memory["velocities"].float()), -1))
            boxes = base_box + 0.1 * self.motion_delta(motion).float().tanh()
            boxes = torch.cat((boxes[:, :2], boxes[:, 2:].clamp_min(1e-5)), -1)
            logvar = (self.motion_variance(motion).float().clamp(-10, 4)
                      if self.motion_variance is not None else torch.full_like(base_box, -4.0))
            motion_embedding = self.track_motion(motion)
        else:
            boxes, logvar, motion_embedding = base_box, torch.full_like(base_box, -4), torch.zeros_like(query)
        track_geom_in = torch.cat((boxes, logvar.exp()), -1) if self.use_motion_variance else boxes
        tracks = self.track_norm(self.track_query(query) + motion_embedding + self.track_geometry(track_geom_in))
        if return_aux:
            return tracks, boxes, logvar, last_box, gap
        return tracks, boxes, logvar

    def project_qsc(self, features):
        if (self.use_qsc_grad_proj or self.use_qsc_orth) and self.detector is not None and hasattr(self.detector, "class_embed"):
            cls_head = (
                self.detector.class_embed[-1]
                if isinstance(self.detector.class_embed, (nn.ModuleList, list, tuple))
                else self.detector.class_embed
            )
            w = cls_head.weight.detach().float()
            if w.ndim == 2 and w.shape[1] == features.shape[-1] and w.shape[0] > 0:
                if self.use_qsc_grad_proj:
                    features = _OneSidedClsGradProj.apply(features, w)
                elif self.use_qsc_orth:
                    f = features.float()
                    if w.shape[0] == 1:
                        u = F.normalize(w.squeeze(0), dim=0)
                        features = (f - (f @ u)[:, None] * u[None, :]).to(features.dtype)
                    else:
                        q_basis, _ = torch.linalg.qr(w.T, mode="reduced")
                        features = (f - (f @ q_basis) @ q_basis.T).to(features.dtype)
        if self.qsc_proj is None:
            return features
        out = self.qsc_proj(features)
        return (features + out) if self.qsc_proj_mode == "residual" else out

    def extract_roi_reid(self, raw_outputs, boxes_cxcywh, valid_hw, padded_hw, batch_index=0,
                         det_features=None, det_scores=None, return_gate=False):
        if not self.use_roi_reid:
            return (None, None) if return_gate else None
        return self.appearance(
            raw_outputs, boxes_cxcywh, valid_hw, padded_hw, batch_index=batch_index,
            det_features=det_features, det_scores=det_scores, return_gate=return_gate,
            detach_backbone=self.roi_reid_detach_backbone,
        )

    def extract_roi_reid_batch(self, raw_outputs, boxes_list, valid_hw_list, padded_hw, batch_indices=None):
        if not self.use_roi_reid:
            return [None] * len(boxes_list)
        return self.appearance.forward_batch(
            raw_outputs, boxes_list, valid_hw_list, padded_hw, batch_indices=batch_indices,
            detach_backbone=self.roi_reid_detach_backbone,
        )

    def _should_checkpoint_decoder(self, num_edges: int, default_thresh: int) -> bool:
        if not (self.training and torch.is_grad_enabled()):
            return False
        thresh = int(self.config.get("RIDE_DECODER_CKPT_EDGE_THRESH", default_thresh))
        if thresh <= 0:
            return False
        return num_edges >= 1 if thresh == 1 else num_edges > thresh

    def _pair_history_cross_attn_tensors(
        self, d, h, di, ti, features, masks, times, ct, q_seq,
        anc_feat, anc_time, anc_valid, anc_qual, all_valid: bool,
    ):
        m, _, dim = features.shape
        if all_valid:
            valid_row = None
            safe_masks = masks
        else:
            valid_row = (~masks).any(-1)
            safe_masks = masks.clone()
            safe_masks[~valid_row, 0] = False

        history = features.masked_fill(masks[..., None], 0)
        ct_2d = ct[:, None] if ct.ndim == 1 else ct
        delta = (ct_2d - times).clamp_min(0.0)
        if self.temporal_encoder is not None:
            k_raw = history + self.temporal_encoder.time(torch.log1p(delta)[..., None].to(history.dtype))
        else:
            k_raw = history
        v_raw = history
        k_raw = k_raw.masked_fill(masks[..., None], 0)

        if self.use_memory_clean_anchor and anc_feat is not None:
            anc_feat_t = anc_feat.to(dtype=history.dtype)
            anc_time_t = anc_time.to(device=times.device, dtype=torch.float32)
            anc_valid_t = anc_valid.to(device=times.device, dtype=torch.bool)
            anc_delta = (ct - anc_time_t).clamp_min(0.0)
            anc_k = (anc_feat_t + self.temporal_encoder.time(torch.log1p(anc_delta)[:, None].to(history.dtype))
                     if self.temporal_encoder is not None else anc_feat_t)
            anc_mask = (~anc_valid_t) if all_valid else ~(anc_valid_t & valid_row)
            anc_k = anc_k.masked_fill(anc_mask[:, None], 0)
            anc_v = anc_feat_t.masked_fill(anc_mask[:, None], 0)
            k_raw = torch.cat((k_raw, anc_k[:, None, :]), dim=1)
            v_raw = torch.cat((v_raw, anc_v[:, None, :]), dim=1)
            safe_masks = torch.cat((safe_masks, anc_mask[:, None]), dim=1)
            if q_seq is not None and anc_qual is not None:
                aq = anc_qual.to(device=q_seq.device, dtype=q_seq.dtype)
                if aq.shape[-1] < q_seq.shape[-1]:
                    aq = F.pad(aq, (0, q_seq.shape[-1] - aq.shape[-1]))
                q_seq = torch.cat((q_seq, aq[:, None, :q_seq.shape[-1]]), dim=1)

        k_eff = k_raw.shape[1]
        nh, hd = self.pair_hist_heads, self.pair_hist_head_dim
        k_proj = self.pair_hist_k(k_raw).reshape(m, k_eff, nh, hd)
        v_proj = self.pair_hist_v(v_raw).reshape(m, k_eff, nh, hd)
        q_bias = None
        if (self.use_memory_read_quality and self.temporal_encoder is not None
                and hasattr(self.temporal_encoder, "quality_bias") and q_seq is not None):
            q_in = q_seq.to(dtype=h.dtype)
            if q_in.shape[-1] < 7:
                q_in = F.pad(q_in, (0, 7 - q_in.shape[-1]))
            q_bias = self.temporal_encoder.quality_bias(q_in[..., :7]).float().clamp(-6.0, 2.0).permute(0, 2, 1)

        scale = hd ** -0.5
        num_edges = len(di)
        # Pre-project the detection-node half of pair_hist_q once per node instead of once per edge.
        w_q = self.pair_hist_q.weight
        q_d = F.linear(d, w_q[:, :dim])
        q_all = (q_d[di] + F.linear(h, w_q[:, dim:], self.pair_hist_q.bias)).reshape(num_edges, nh, hd)

        # Track-grouped batched cross-attention with degree bucketing: avoids materializing [E, K, H, D].
        counts = torch.bincount(ti, minlength=m)
        max_c = int(counts.max().item())
        perm = torch.argsort(ti, stable=True)
        ti_sorted = ti[perm]
        offsets = counts.cumsum(0) - counts
        slots = torch.empty_like(perm)
        slots[perm] = torch.arange(num_edges, device=ti.device, dtype=torch.long) - offsets[ti_sorted]

        if max_c <= 8 or m <= 16:
            flat = ti * max_c + slots
            q_buf = q_all.new_zeros((m * max_c, nh, hd))
            q_buf[flat] = q_all
            q_g = q_buf.view(m, max_c, nh, hd).transpose(1, 2)
            logits = (q_g.float() @ k_proj.permute(0, 2, 3, 1).float()) * scale
            if q_bias is not None:
                logits = logits + q_bias[:, :, None, :]
            attn = logits.masked_fill(safe_masks[:, None, None, :], -torch.inf).softmax(dim=-1)
            if valid_row is not None:
                attn = attn * valid_row.float()[:, None, None, None]
            ctx_all = (attn @ v_proj.transpose(1, 2).float()).transpose(1, 2).reshape(m * max_c, dim)[flat].to(h.dtype)
        else:
            bounds = []
            lo, hi = 0, 4
            while lo < max_c:
                bounds.append((lo, min(hi, max_c)))
                lo = hi
                hi *= 2
            out_parts, idx_parts = [], []
            trk_to_local = torch.empty((m,), dtype=torch.long, device=ti.device)
            for lo_b, hi_b in bounds:
                trk_b = ((counts > lo_b) & (counts <= hi_b)).nonzero(as_tuple=True)[0]
                if len(trk_b) == 0:
                    continue
                mb = int(len(trk_b))
                cap_b = int(counts[trk_b].max().item())
                trk_to_local.fill_(-1)
                trk_to_local[trk_b] = torch.arange(mb, device=ti.device, dtype=torch.long)
                edge_local_t = trk_to_local[ti]
                edge_idx = (edge_local_t >= 0).nonzero(as_tuple=True)[0]
                flat_b = edge_local_t[edge_idx] * cap_b + slots[edge_idx]
                q_buf = q_all.new_zeros((mb * cap_b, nh, hd))
                q_buf[flat_b] = q_all[edge_idx]
                q_b = q_buf.view(mb, cap_b, nh, hd).transpose(1, 2)
                k_b = k_proj[trk_b].permute(0, 2, 3, 1)
                v_b = v_proj[trk_b].transpose(1, 2)
                logits_b = (q_b.float() @ k_b.float()) * scale
                if q_bias is not None:
                    logits_b = logits_b + q_bias[trk_b][:, :, None, :]
                attn_b = logits_b.masked_fill(safe_masks[trk_b][:, None, None, :], -torch.inf).softmax(dim=-1)
                if valid_row is not None:
                    attn_b = attn_b * valid_row[trk_b].float()[:, None, None, None]
                ctx_b = (attn_b @ v_b.float()).transpose(1, 2).reshape(mb * cap_b, dim)[flat_b].to(h.dtype)
                out_parts.append(ctx_b)
                idx_parts.append(edge_idx)
            if len(out_parts) == 1:
                ctx_all = out_parts[0]
            else:
                all_idx = torch.cat(idx_parts, dim=0)
                inv = torch.argsort(all_idx)
                ctx_all = torch.cat(out_parts, dim=0)[inv]
        return h + self.drop(self.pair_hist_out(self.pair_hist_norm(ctx_all)))

    def _apply_pair_history_cross_attn(self, d, h, di, ti, memory):
        """Sparse detection-conditioned cross-attention from candidate edges (j, i) into track i's L2 history."""
        if not self.use_pair_history_cross_attn or len(di) == 0 or not len(memory["queries"]):
            return h
        features = memory["features"]
        if features.shape[1] == 0:
            return h
        masks = memory["masks"]
        times = memory["times"]
        ct = torch.as_tensor(memory["current_time"], device=times.device, dtype=torch.float32)
        q_seq = memory.get("qualities")
        anc_feat = memory.get("anchor_features") if self.use_memory_clean_anchor else None
        anc_time = memory.get("anchor_times") if anc_feat is not None else None
        anc_valid = memory.get("anchor_valid") if anc_feat is not None else None
        anc_qual = memory.get("anchor_qualities") if anc_feat is not None else None
        all_valid = bool(memory.get("all_valid", False))
        if self.training and torch.is_grad_enabled() and bool(self.config.get("RIDE_PAIR_HIST_CKPT", False)):
            return _grad_checkpoint(
                lambda d_, h_, di_, ti_, f_, m_, tm_, ct_, qs_, af_, at_, av_, aq_: self._pair_history_cross_attn_tensors(
                    d_, h_, di_, ti_, f_, m_, tm_, ct_, qs_, af_, at_, av_, aq_, all_valid,
                ),
                d, h, di, ti, features, masks, times, ct, q_seq, anc_feat, anc_time, anc_valid, anc_qual,
                use_reentrant=False,
            )
        return self._pair_history_cross_attn_tensors(
            d, h, di, ti, features, masks, times, ct, q_seq, anc_feat, anc_time, anc_valid, anc_qual, all_valid,
        )

    def forward(self, det_features, det_boxes, det_scores, memory, forced_pairs=None, det_reid=None,
                *, det_stream_ids=None, track_stream_ids=None):
        if det_features.ndim != 2 or det_features.shape[-1] != self.hidden_dim:
            raise ValueError("det_features must have shape [N,RIDE_DIM]")
        if det_boxes.shape != (len(det_features), 4) or det_scores.shape != (len(det_features),):
            raise ValueError("Detection boxes/scores must align with features")
        det_boxes = det_boxes.float()
        d_in = self.det_feature(det_features) + self.det_geometry(det_boxes)
        if self.det_score is not None:
            d_in = d_in + self.det_score(det_scores[:, None])
        d = self.drop(self.det_norm(d_in))
        last_idx = last_valid_indices(memory["masks"]) if len(memory["queries"]) else None
        t, motion_boxes, logvar, last_box, track_gap = self._track_nodes(memory, last_idx=last_idx, return_aux=True)
        t = self.drop(t)
        geometry = pair_geometry(det_boxes[:, None], motion_boxes[None])
        coarse = (F.normalize(self.coarse_d(d), dim=-1) @ F.normalize(self.coarse_t(t), dim=-1).T
                  + self.coarse_geometry(geometry)[..., 0])
        pairs, candidate_mask, natural_mask = self.candidate_builder(
            coarse, forced_pairs, det_stream_ids=det_stream_ids, track_stream_ids=track_stream_ids
        )
        di, ti = pairs.unbind(-1)
        pair_geom = geometry[di, ti]
        delta = det_boxes[di] - motion_boxes[ti].float()
        if self.use_motion_variance:
            mahalanobis = (delta.square() * (-logvar[ti].float()).exp()).sum(-1).clamp_max(1e4)
        else:
            mahalanobis = (delta.square().sum(-1) * math.exp(4.0)).clamp_max(1e4)
        age = memory["ages"][ti].float()
        if len(t):
            gap = track_gap.clamp_min(1)
            observed_velocity = (det_boxes[di, :2] - last_box[ti, :2]) / gap[ti, None]
            velocity_delta = (observed_velocity - memory["velocities"][ti, :2].float()
                              if self.use_motion else torch.zeros_like(observed_velocity))
            pair_gap = gap[ti]
        else:
            velocity_delta, pair_gap = d.new_empty((0, 2)), d.new_empty((0,))
        raw_parts = [
            pair_geom, torch.log1p(mahalanobis)[:, None], velocity_delta,
            torch.log1p(pair_gap)[:, None], torch.log1p(age)[:, None], det_scores[di, None],
        ]
        if self.use_motion_variance:
            raw_parts.append(logvar[ti].exp().mean(-1, keepdim=True))
        raw = torch.cat(raw_parts, -1)
        pair_in = (self.pair_d(d)[di] + self.pair_t(t)[ti] + self.pair_geometry(raw)
                   if len(pairs) else d.new_empty((0, self.hidden_dim)))

        max_other_iou = trk_proto = trk_reid_valid = reid_pair = None
        if (self.use_pair_reid or self.use_reid_gate_bias) and det_reid is not None:
            n_det, n_trk = len(det_features), len(t)
            trk_proto = memory.get("reid_protos")
            trk_counts = memory.get("reid_counts")
            if trk_proto is None or len(trk_proto) != n_trk:
                trk_proto = det_reid.new_zeros((n_trk, det_reid.shape[-1]), dtype=torch.float32)
                trk_counts = det_reid.new_zeros((n_trk,), dtype=torch.float32)
            trk_reid_valid = trk_counts > 0
            if n_det > 0 and n_trk > 0:
                batched = det_stream_ids is not None and track_stream_ids is not None
                if batched:
                    same_dt = det_stream_ids[:, None] == track_stream_ids[None, :]
                    same_dd = det_stream_ids[:, None] == det_stream_ids[None, :]
                    pair_valid = trk_reid_valid[None, :] & same_dt
                else:
                    same_dt = same_dd = None
                    pair_valid = trk_reid_valid[None, :].expand(n_det, n_trk)
                reid_sim = (det_reid.float() @ trk_proto.float().T) * pair_valid.float()
                if n_trk >= 2:
                    masked_row_sim = reid_sim.masked_fill(~pair_valid, -1e4)
                    top2_row = masked_row_sim.topk(2, dim=1).values
                    row_has2 = pair_valid.sum(dim=1) >= 2
                    row_margin = torch.where(row_has2, (top2_row[:, 0] - top2_row[:, 1]).clamp_min(0.0),
                                             reid_sim.new_zeros((n_det,)))
                else:
                    row_margin = reid_sim.new_zeros((n_det,))
                if n_det >= 2:
                    masked_col_sim = reid_sim.masked_fill(~same_dt, -1e4) if batched else reid_sim
                    top2_col = masked_col_sim.topk(2, dim=0).values
                    col_has2 = (same_dt.sum(dim=0) >= 2) if batched else torch.ones(n_trk, dtype=torch.bool, device=reid_sim.device)
                    col_margin = torch.where(col_has2 & trk_reid_valid, (top2_col[0] - top2_col[1]).clamp_min(0.0),
                                             reid_sim.new_zeros((n_trk,)))
                    iou_mat = pairwise_box_iou(det_boxes)
                    if batched:
                        iou_mat = iou_mat.masked_fill(~same_dd, 0.0)
                    iou_mat.fill_diagonal_(0.0)
                    max_other_iou = iou_mat.amax(dim=1)
                else:
                    col_margin = reid_sim.new_zeros((n_trk,))
                    max_other_iou = reid_sim.new_zeros((n_det,))
                proto_conf = torch.log1p(trk_counts.float()) / math.log(31.0)
                reid_pair = torch.stack((
                    reid_sim[di, ti], row_margin[di], col_margin[ti],
                    max_other_iou[di], proto_conf[ti],
                ), dim=-1).to(pair_in.dtype)
                if self.use_pair_reid:
                    pair_in = pair_in + self.pair_reid(reid_pair)

        h = self.drop(self.pair_norm(pair_in))
        h = self._apply_pair_history_cross_attn(d, h, di, ti, memory)
        use_ckpt = self._should_checkpoint_decoder(len(pairs), 1536)
        ages = memory["ages"].to(t.dtype)
        visible = memory.get("visibility", (ages <= 1)).to(t.dtype)
        birth_tokens = miss_tokens = None
        natural_edge_mask = None
        if self.urad_virtual_tokens:
            iou_dt = geometry[..., 4].detach()
            if det_stream_ids is not None and track_stream_ids is not None:
                same_s = det_stream_ids[:, None] == track_stream_ids[None, :]
                iou_dt = iou_dt.masked_fill(~same_s, 0.0)
            max_trk_iou = iou_dt.amax(1) if iou_dt.size(1) > 0 else d.new_zeros((len(d),))
            max_det_iou = iou_dt.amax(0) if iou_dt.size(0) > 0 else t.new_zeros((len(t),))
            birth_tokens = self.birth_token_init(
                torch.cat((d, det_scores[:, None], max_trk_iou.to(d.dtype)[:, None]), -1)
            )
            miss_tokens = self.miss_token_init(
                torch.cat((t, torch.log1p(ages)[:, None], visible[:, None], max_det_iou.to(t.dtype)[:, None]), -1)
            )
            natural_edge_mask = natural_mask[di, ti] if len(pairs) else None
        for layer in self.layers:
            if self.urad_virtual_tokens:
                if use_ckpt:
                    d, t, h, birth_tokens, miss_tokens = _grad_checkpoint(
                        lambda d_, t_, h_, bt_, mt_, _l=layer: _l(
                            d_, t_, h_, pairs, memory=memory,
                            birth_tokens=bt_, miss_tokens=mt_, natural_edge_mask=natural_edge_mask,
                            det_stream_ids=det_stream_ids, track_stream_ids=track_stream_ids,
                        ),
                        d, t, h, birth_tokens, miss_tokens, use_reentrant=False,
                    )
                else:
                    d, t, h, birth_tokens, miss_tokens = layer(
                        d, t, h, pairs, memory=memory,
                        birth_tokens=birth_tokens, miss_tokens=miss_tokens,
                        natural_edge_mask=natural_edge_mask,
                        det_stream_ids=det_stream_ids, track_stream_ids=track_stream_ids,
                    )
            elif use_ckpt:
                d, t, h = _grad_checkpoint(
                    lambda d_, t_, h_, _l=layer: _l(
                        d_, t_, h_, pairs, memory=memory,
                        det_stream_ids=det_stream_ids, track_stream_ids=track_stream_ids,
                    ),
                    d, t, h, use_reentrant=False,
                )
            else:
                d, t, h = layer(
                    d, t, h, pairs, memory=memory,
                    det_stream_ids=det_stream_ids, track_stream_ids=track_stream_ids,
                )

        assoc = coarse.new_full(coarse.shape, -torch.inf)
        edge_scores = self.association_head(torch.cat((h, d[di], t[ti]), -1))[:, 0] + coarse[di, ti]
        if self.reid_gate_bias is not None and reid_pair is not None and trk_reid_valid is not None and len(pairs):
            edge_scores = edge_scores + (
                self.reid_gate_bias(reid_pair.to(edge_scores.dtype))[:, 0] * trk_reid_valid[ti].to(edge_scores.dtype)
            )
        if self.roi_rerank_scale is not None:
            rerank_bias = edge_scores.new_zeros(edge_scores.shape)
            if det_reid is not None and len(pairs):
                n_det, n_trk = len(det_features), len(t)
                tp = memory.get("reid_protos")
                tc = memory.get("reid_counts")
                if tp is not None and tc is not None and len(tp) == n_trk and n_det > 0 and n_trk >= 2:
                    trk_valid = tc > 0
                    if int(trk_valid.sum().item()) >= 2:
                        elig = torch.zeros((n_det, n_trk), dtype=torch.bool, device=assoc.device)
                        elig[di, ti] = True
                        if det_stream_ids is not None and track_stream_ids is not None:
                            elig = elig & (det_stream_ids[:, None] == track_stream_ids[None, :])
                        elig = elig & trk_valid[None, :]
                        cnt = elig.sum(dim=1)
                        use_row = cnt >= 2
                        if use_row.any():
                            z_det = F.normalize(det_reid.detach().float(), dim=-1)
                            p_trk = F.normalize(tp.detach().float(), dim=-1)
                            cos_mat = z_det @ p_trk.T
                            masked_cos = torch.where(elig, cos_mat, torch.zeros_like(cos_mat))
                            row_mean = masked_cos.sum(dim=1, keepdim=True) / cnt.clamp_min(1).float()[:, None]
                            centered = torch.where(elig & use_row[:, None], cos_mat - row_mean, torch.zeros_like(cos_mat))
                            rerank_bias = centered[di, ti].to(edge_scores.dtype)
            edge_scores = edge_scores + self.roi_rerank_scale.to(edge_scores.dtype) * rerank_bias
        assoc[di, ti] = edge_scores
        birth_inputs = (d, det_scores[:, None])
        miss_inputs = (t, torch.log1p(ages)[:, None], visible[:, None])
        if self.urad_comp_head:
            row, col = _competition_features(
                assoc, natural_mask, geometry[..., 4], det_stream_ids, track_stream_ids
            )
            birth_inputs += (row.to(d.dtype),)
            miss_inputs += (col.to(t.dtype),)
        if self.urad_virtual_tokens:
            birth_inputs += (birth_tokens,)
            miss_inputs += (miss_tokens,)
        birth = self.birth_head(torch.cat(birth_inputs, -1))[:, 0]
        miss = self.miss_head(torch.cat(miss_inputs, -1))[:, 0]
        refined = (motion_boxes + 0.1 * self.motion_refinement(t).float().tanh()
                   if self.use_motion and self.motion_refinement is not None else motion_boxes)
        refined = torch.cat((refined[:, :2], refined[:, 2:].clamp_min(1e-5)), -1)
        out = dict(
            assoc_logits=assoc, birth_logits=birth, miss_logits=miss,
            pair_indices=pairs, pair_features=h, det_nodes=d, track_nodes=t,
            motion_boxes=refined, motion_log_variance=logvar,
            coarse_logits=coarse, candidate_mask=candidate_mask,
            natural_candidate_mask=natural_mask,
        )
        if max_other_iou is not None and det_stream_ids is None:
            out["det_max_other_iou"] = max_other_iou.detach()
        return out

    def forward_batched_frames(self, det_features, det_boxes, det_scores, memory,
                               det_counts, track_counts, forced_pairs=None):
        """O(S * N_max * M_max) multi-frame batched forward sharing exact weights/math with forward().

        Packs S independent frames (e.g. B * G * T in MOTIP-aligned parallel mode) into one GPU
        forward pass while avoiding the O((S * N)^2) dense cross-frame blowup of flat concatenation.
        """
        if self.use_pair_reid or self.use_reid_gate_bias or self.roi_rerank_scale is not None:
            raise ValueError("forward_batched_frames supports the sparse bipartite StrataMOT architecture only")
        device = det_features.device
        det_counts_t = torch.as_tensor(det_counts, dtype=torch.long, device=device)
        track_counts_t = torch.as_tensor(track_counts, dtype=torch.long, device=device)
        num_streams = int(len(det_counts_t))
        n_tot = int(len(det_features))
        m_tot = int(len(memory["queries"]))
        if int(det_counts_t.sum().item()) != n_tot or int(track_counts_t.sum().item()) != m_tot:
            raise ValueError("det_counts / track_counts must sum to flat tensor lengths")

        det_offsets = torch.cumsum(det_counts_t, dim=0) - det_counts_t
        track_offsets = torch.cumsum(track_counts_t, dim=0) - track_counts_t
        stream_arange = torch.arange(num_streams, device=device, dtype=torch.long)
        det_stream_ids = torch.repeat_interleave(stream_arange, det_counts_t)
        track_stream_ids = torch.repeat_interleave(stream_arange, track_counts_t)
        det_slot_ids = torch.arange(n_tot, device=device, dtype=torch.long) - det_offsets[det_stream_ids]
        track_slot_ids = torch.arange(m_tot, device=device, dtype=torch.long) - track_offsets[track_stream_ids]

        det_boxes = det_boxes.float()
        d_in = self.det_feature(det_features) + self.det_geometry(det_boxes)
        if self.det_score is not None:
            d_in = d_in + self.det_score(det_scores[:, None])
        d = self.drop(self.det_norm(d_in))
        last_idx = last_valid_indices(memory["masks"]) if m_tot else None
        t, motion_boxes, logvar, last_box, track_gap = self._track_nodes(memory, last_idx=last_idx, return_aux=True)
        t = self.drop(t)

        n_max = int(det_counts_t.amax().item()) if num_streams else 0
        m_max = int(track_counts_t.amax().item()) if num_streams else 0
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
            # Keep padded box sizes positive so pair_geometry never sees zero-size boxes before masking.
            d_box_pad = torch.where(valid_d_pad[..., None], d_box_pad, d_box_pad.new_tensor([0.5, 0.5, 0.1, 0.1]))
            t_box_pad = torch.where(valid_t_pad[..., None], t_box_pad, t_box_pad.new_tensor([0.5, 0.5, 0.1, 0.1]))

            geometry_pad = pair_geometry(d_box_pad[:, :, None, :], t_box_pad[:, None, :, :])
            if self.training and torch.is_grad_enabled() and bool(self.config.get("RIDE_COARSE_GEOM_CKPT", False)):
                coarse_geom = _grad_checkpoint(
                    lambda g_: self.coarse_geometry(g_)[..., 0], geometry_pad, use_reentrant=False
                )
            else:
                coarse_geom = self.coarse_geometry(geometry_pad)[..., 0]
            coarse_pad = torch.bmm(d_c_pad, t_c_pad.transpose(1, 2)) + coarse_geom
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
            pair_geom = d.new_empty((0, 5), dtype=torch.float32)

        if len(pairs):
            delta = det_boxes[di] - motion_boxes[ti].float()
            if self.use_motion_variance:
                mahalanobis = (delta.square() * (-logvar[ti].float()).exp()).sum(-1).clamp_max(1e4)
            else:
                mahalanobis = (delta.square().sum(-1) * math.exp(4.0)).clamp_max(1e4)
            age = memory["ages"][ti].float()
            gap = track_gap.clamp_min(1)
            observed_velocity = (det_boxes[di, :2] - last_box[ti, :2]) / gap[ti, None]
            velocity_delta = (observed_velocity - memory["velocities"][ti, :2].float()
                              if self.use_motion else torch.zeros_like(observed_velocity))
            pair_gap = gap[ti]
            raw_parts = [
                pair_geom, torch.log1p(mahalanobis)[:, None], velocity_delta,
                torch.log1p(pair_gap)[:, None], torch.log1p(age)[:, None], det_scores[di, None],
            ]
            if self.use_motion_variance:
                raw_parts.append(logvar[ti].exp().mean(-1, keepdim=True))
            raw = torch.cat(raw_parts, -1)
            pair_in = self.pair_d(d)[di] + self.pair_t(t)[ti] + self.pair_geometry(raw)
        else:
            pair_in = d.new_empty((0, self.hidden_dim))

        h = self.drop(self.pair_norm(pair_in))
        h = self._apply_pair_history_cross_attn(d, h, di, ti, memory)
        use_ckpt = self._should_checkpoint_decoder(len(pairs), 32768)
        ages = memory["ages"].to(t.dtype)
        visible = memory.get("visibility", (ages <= 1)).to(t.dtype)
        birth_tokens = miss_tokens = natural_edge_mask = None
        if self.urad_virtual_tokens:
            iou_masked = iou_pad.detach().masked_fill(~valid_pair_pad, 0.0)
            max_trk_iou = (iou_masked.amax(2)[det_stream_ids, det_slot_ids]
                           if (n_tot and m_max > 0) else d.new_zeros((n_tot,)))
            max_det_iou = (iou_masked.amax(1)[track_stream_ids, track_slot_ids]
                           if (m_tot and n_max > 0) else t.new_zeros((m_tot,)))
            birth_tokens = self.birth_token_init(
                torch.cat((d, det_scores[:, None], max_trk_iou.to(d.dtype)[:, None]), -1)
            )
            miss_tokens = self.miss_token_init(
                torch.cat((t, torch.log1p(ages)[:, None], visible[:, None], max_det_iou.to(t.dtype)[:, None]), -1)
            )
            natural_edge_mask = natural_pad[edge_s, edge_dl, edge_tl] if len(pairs) else None

        for layer in self.layers:
            if self.urad_virtual_tokens:
                if use_ckpt:
                    d, t, h, birth_tokens, miss_tokens = _grad_checkpoint(
                        lambda d_, t_, h_, bt_, mt_, _l=layer: _l(
                            d_, t_, h_, pairs, memory=memory,
                            birth_tokens=bt_, miss_tokens=mt_, natural_edge_mask=natural_edge_mask,
                            det_stream_ids=det_stream_ids, track_stream_ids=track_stream_ids,
                        ),
                        d, t, h, birth_tokens, miss_tokens, use_reentrant=False,
                    )
                else:
                    d, t, h, birth_tokens, miss_tokens = layer(
                        d, t, h, pairs, memory=memory,
                        birth_tokens=birth_tokens, miss_tokens=miss_tokens,
                        natural_edge_mask=natural_edge_mask,
                        det_stream_ids=det_stream_ids, track_stream_ids=track_stream_ids,
                    )
            elif use_ckpt:
                d, t, h = _grad_checkpoint(
                    lambda d_, t_, h_, _l=layer: _l(
                        d_, t_, h_, pairs, memory=memory,
                        det_stream_ids=det_stream_ids, track_stream_ids=track_stream_ids,
                    ),
                    d, t, h, use_reentrant=False,
                )
            else:
                d, t, h = layer(
                    d, t, h, pairs, memory=memory,
                    det_stream_ids=det_stream_ids, track_stream_ids=track_stream_ids,
                )

        assoc_pad = coarse_pad.new_full(coarse_pad.shape, -torch.inf)
        if len(pairs):
            edge_scores = self.association_head(torch.cat((h, d[di], t[ti]), -1))[:, 0] + coarse_pad[edge_s, edge_dl, edge_tl]
            assoc_pad[edge_s, edge_dl, edge_tl] = edge_scores

        birth_inputs = (d, det_scores[:, None])
        miss_inputs = (t, torch.log1p(ages)[:, None], visible[:, None])
        if self.urad_comp_head:
            row_pad, col_pad = _competition_features_batched(assoc_pad, natural_pad, iou_pad, valid_pair_pad)
            row_comp = row_pad[det_stream_ids, det_slot_ids] if n_tot else d.new_zeros((0, 4))
            col_comp = col_pad[track_stream_ids, track_slot_ids] if m_tot else t.new_zeros((0, 4))
            birth_inputs += (row_comp.to(d.dtype),)
            miss_inputs += (col_comp.to(t.dtype),)
        if self.urad_virtual_tokens:
            birth_inputs += (birth_tokens,)
            miss_inputs += (miss_tokens,)
        birth = self.birth_head(torch.cat(birth_inputs, -1))[:, 0] if n_tot else d.new_empty((0,))
        miss = self.miss_head(torch.cat(miss_inputs, -1))[:, 0] if m_tot else t.new_empty((0,))
        refined = (motion_boxes + 0.1 * self.motion_refinement(t).float().tanh()
                   if self.use_motion and self.motion_refinement is not None else motion_boxes)
        refined = torch.cat((refined[:, :2], refined[:, 2:].clamp_min(1e-5)), -1) if m_tot else refined
        return dict(
            assoc_pad=assoc_pad,
            coarse_pad=coarse_pad,
            natural_pad=natural_pad,
            candidate_pad=cand_pad,
            birth_logits=birth,
            miss_logits=miss,
            motion_boxes=refined,
            motion_log_variance=logvar,
            pair_indices=pairs,
            det_nodes=d,
            track_nodes=t,
            det_offsets=det_offsets,
            track_offsets=track_offsets,
            det_counts=det_counts_t,
            track_counts=track_counts_t,
        )


StrataMOT = OursTracker
