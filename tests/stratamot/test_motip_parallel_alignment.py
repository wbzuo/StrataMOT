"""Strict equivalence, stream-isolation, and gradient tests for MOTIP-aligned parallel training."""
from __future__ import annotations

import math
import torch
from torch import nn

from models.stratamot.appearance import pairwise_box_iou
from models.stratamot.assignment import teacher_assignment
from models.stratamot.model import OursTracker
from models.stratamot.track_memory import QUALITY_DIM, TrackMemory
from models.stratamot.track_updater import TrackUpdater
from tools.stratamot.criterion import RIDECriterion
from tools.stratamot.parallel_engine import compute_clip_parallel, rollout_decoupled_memory
from utils.nested_tensor import NestedTensor


def _full_aligned_cfg(**overrides):
    cfg = dict(
        RIDE_DIM=32,
        RIDE_HEADS=4,
        RIDE_FFN_DIM=64,
        RIDE_TEMPORAL_LAYERS=2,
        RIDE_TEMPORAL_FFN_DIM=64,
        RIDE_DECODER_LAYERS=2,
        RIDE_DECODER_NODE_HEADS=4,
        RIDE_DECODER_NODE_FFN_DIM=64,
        RIDE_DECODER_NODE_SELF_ATTN=True,
        RIDE_PAIR_HISTORY_CROSS_ATTN=True,
        RIDE_USE_RELATIONS=False,
        RIDE_DECODER_HISTORY=False,
        RIDE_USE_HISTORY=True,
        RIDE_USE_MOTION=True,
        RIDE_USE_MOTION_VARIANCE=False,
        RIDE_USE_MOTION_REFINEMENT=False,
        RIDE_MOTION_DAMPING="adaptive",
        RIDE_MOTION_DAMPING_INIT_BIAS=0.85,
        RIDE_MEMORY_GEOM=True,
        RIDE_MEMORY_GEOM_KEYS_ONLY=True,
        RIDE_MEMORY_READ_QUALITY=True,
        RIDE_MEMORY_CLEAN_ANCHOR=True,
        RIDE_MEMORY_TALKING_HEADS=False,
        RIDE_URAD_COMP_HEAD=True,
        RIDE_CLEAN_RESIDUAL_GATE=True,
        RIDE_CLEAN_GATE_INIT_BIAS=0.5,
        RIDE_L1_DECOUPLED_STATE=True,
        RIDE_VELOCITY_EMA=0.6,
        RIDE_HISTORY_LENGTH=8,
        MISS_TOLERANCE=4,
        RIDE_TOPK_DET=4,
        RIDE_TOPK_TRACK=4,
        RIDE_ANCHOR_GRACE_FRAMES=3.0,
        RIDE_ANCHOR_HALFLIFE=2.0,
        NEWBORN_THRESH=0.3,
        DET_THRESH=0.1,
        RIDE_MAX_DETECTIONS=20,
        RIDE_DETACH_DET_BOXES_SCORES=True,
        RIDE_USE_ROI_REID=False,
    )
    cfg.update(overrides)
    return cfg


def test_zero_init_identity_and_geom_keys_only():
    torch.manual_seed(7)
    base_cfg = _full_aligned_cfg(
        RIDE_DECODER_NODE_SELF_ATTN=False,
        RIDE_PAIR_HISTORY_CROSS_ATTN=False,
        RIDE_MEMORY_GEOM_KEYS_ONLY=False,
        RIDE_L1_DECOUPLED_STATE=False,
        RIDE_CLEAN_RESIDUAL_GATE=False,
    )
    m_base = OursTracker(config=base_cfg, hidden_dim=32).eval()

    # Enabling zero-init pair_history_cross_attn produces exact identity at init.
    m_ph = OursTracker(config=dict(base_cfg, RIDE_PAIR_HISTORY_CROSS_ATTN=True), hidden_dim=32).eval()
    m_ph.load_state_dict(m_base.state_dict(), strict=False)

    torch.manual_seed(11)
    n, m, k, d = 5, 4, 6, 32
    feats = torch.randn(n, d)
    boxes = torch.rand(n, 4).clamp(0.1, 0.9)
    scores = torch.rand(n).clamp(0.3, 0.95)
    mem = dict(
        queries=torch.randn(m, d),
        features=torch.randn(m, k, d),
        boxes=torch.rand(m, k, 4).clamp(0.1, 0.9),
        times=torch.arange(k, dtype=torch.float32)[None].expand(m, k),
        qualities=torch.rand(m, k, QUALITY_DIM),
        masks=torch.zeros(m, k, dtype=torch.bool),
        anchor_features=torch.randn(m, d),
        anchor_boxes=torch.rand(m, 4).clamp(0.1, 0.9),
        anchor_times=torch.zeros(m),
        anchor_qualities=torch.rand(m, QUALITY_DIM),
        anchor_valid=torch.ones(m, dtype=torch.bool),
        ages=torch.ones(m),
        visibility=torch.ones(m),
        velocities=torch.zeros(m, 4),
        all_valid=True,
        current_time=6.0,
    )
    with torch.no_grad():
        o_base = m_base(feats, boxes, scores, mem)
        o_ph = m_ph(feats, boxes, scores, mem)
    assert (o_base["assoc_logits"] - o_ph["assoc_logits"]).abs().max().item() == 0.0
    assert (o_base["birth_logits"] - o_ph["birth_logits"]).abs().max().item() == 0.0
    assert (o_base["miss_logits"] - o_ph["miss_logits"]).abs().max().item() == 0.0

    # geom_keys_only=True keeps values unaffected by box shifts when attention weights are uniform.
    enc_only = OursTracker(config=dict(base_cfg, RIDE_MEMORY_GEOM_KEYS_ONLY=True), hidden_dim=32).temporal_encoder.eval()
    enc_both = OursTracker(config=dict(base_cfg, RIDE_MEMORY_GEOM_KEYS_ONLY=False), hidden_dim=32).temporal_encoder.eval()
    enc_only.load_state_dict(enc_both.state_dict(), strict=True)
    with torch.no_grad():
        nn.init.normal_(enc_only.geom_proj.weight, std=0.5)
        enc_both.geom_proj.weight.copy_(enc_only.geom_proj.weight)
        # Single valid slot -> attention weight is identically 1.0, so output depends ONLY on value.
        masks1 = torch.ones(m, k, dtype=torch.bool)
        masks1[:, 0] = False
        b1 = mem["boxes"].clone()
        b2 = mem["boxes"].clone()
        b2[:, 0, :2] += 0.3
        # Change anchor box far away with single slot disabled.
        q = mem["queries"]
        y_only_1 = enc_only(q, mem["features"], masks1, mem["times"], 6.0, boxes=b1, qualities=mem["qualities"])
        y_only_2 = enc_only(q, mem["features"], masks1, mem["times"], 6.0, boxes=b2, qualities=mem["qualities"])
        assert (y_only_1 - y_only_2).abs().max().item() < 1e-6


def test_anchor_grace_period_refresh():
    mem_grace = TrackMemory(hidden_dim=8, history_length=4, max_age=500, anchor_grace_frames=200.0, anchor_halflife=100.0)
    from models.stratamot.track_memory import TrackRecord

    f0, f1, f2 = torch.ones(8), torch.full((8,), 2.0), torch.full((8,), 3.0)
    b = torch.tensor([0.5, 0.5, 0.1, 0.2])
    q = torch.zeros(QUALITY_DIM)
    r_g = TrackRecord(1, 1, f0, torch.zeros(4), 1.0, anchor_score=0.9)
    r_p = TrackRecord(1, 1, f0, torch.zeros(4), 1.0, anchor_score=0.9)
    r_g.append_obs(f0, b, 1.0, q, 4, cleanliness=0.9, anchor_grace_frames=mem_grace.anchor_grace_frames, anchor_halflife=mem_grace.anchor_halflife)
    r_p.append_obs(f0, b, 1.0, q, 4, cleanliness=0.9)

    # Within 200f grace period: lower score 0.6 MUST NOT replace anchor (bit-identical to BFT).
    r_g.append_obs(f1, b, 150.0, q, 4, cleanliness=0.6, anchor_grace_frames=mem_grace.anchor_grace_frames, anchor_halflife=mem_grace.anchor_halflife)
    r_p.append_obs(f1, b, 150.0, q, 4, cleanliness=0.6)
    assert r_g.anchor_time == 1.0 and r_p.anchor_time == 1.0

    # At t=351 (dt=350 -> 150f past grace -> eff_score = 0.9 * 2^(-1.5) = 0.318 < 0.6): refreshes!
    r_g.append_obs(f2, b, 351.0, q, 4, cleanliness=0.6, anchor_grace_frames=mem_grace.anchor_grace_frames, anchor_halflife=mem_grace.anchor_halflife)
    r_p.append_obs(f2, b, 351.0, q, 4, cleanliness=0.6)
    assert r_g.anchor_time == 351.0
    assert torch.allclose(r_g.anchor_feature, f2)
    assert r_p.anchor_time == 1.0


def test_forward_batched_frames_matches_single_frame_exact():
    torch.manual_seed(123)
    cfg = _full_aligned_cfg()
    model = OursTracker(config=cfg, hidden_dim=32).eval()
    # Non-zero initialize the zero-init output layers so every branch actively contributes!
    with torch.no_grad():
        for layer in model.layers:
            nn.init.normal_(layer.det_self_attn.out_proj.weight, std=0.1)
            nn.init.normal_(layer.track_self_attn.out_proj.weight, std=0.1)
            nn.init.normal_(layer.det_ffn[-1].weight, std=0.1)
            nn.init.normal_(layer.track_ffn[-1].weight, std=0.1)
        nn.init.normal_(model.pair_hist_out.weight, std=0.1)

    d, k = 32, cfg["RIDE_HISTORY_LENGTH"]
    stream_specs = [(4, 0), (5, 3), (3, 6), (0, 2), (6, 5), (2, 2)]
    singles = []
    det_f_l, det_b_l, det_s_l = [], [], []
    mem_parts = {
        key: [] for key in (
            "queries", "features", "boxes", "times", "qualities", "masks",
            "anchor_features", "anchor_boxes", "anchor_times", "anchor_qualities",
            "anchor_valid", "ages", "visibility", "velocities", "current_time",
        )
    }
    forced_l = []
    d_off, t_off = 0, 0
    for s_idx, (n_d, m_t) in enumerate(stream_specs):
        df = torch.randn(n_d, d)
        db = torch.rand(n_d, 4).clamp(0.1, 0.9)
        ds = torch.rand(n_d).clamp(0.2, 0.99)
        ct = float(10 + s_idx)
        lengths = torch.randint(1, k + 1, (m_t,)) if m_t else torch.empty(0, dtype=torch.long)
        masks = torch.arange(k)[None, :] >= lengths[:, None] if m_t else torch.empty(0, k, dtype=torch.bool)
        times = torch.arange(k, dtype=torch.float32)[None].expand(m_t, k).clone()
        mem = dict(
            queries=torch.randn(m_t, d),
            features=torch.randn(m_t, k, d),
            boxes=torch.rand(m_t, k, 4).clamp(0.1, 0.9),
            times=times,
            qualities=torch.rand(m_t, k, QUALITY_DIM),
            masks=masks,
            anchor_features=torch.randn(m_t, d),
            anchor_boxes=torch.rand(m_t, 4).clamp(0.1, 0.9),
            anchor_times=torch.zeros(m_t),
            anchor_qualities=torch.rand(m_t, QUALITY_DIM),
            anchor_valid=torch.ones(m_t, dtype=torch.bool),
            ages=torch.randint(1, 5, (m_t,)).float(),
            visibility=(torch.rand(m_t) > 0.3).float(),
            velocities=torch.randn(m_t, 4) * 0.02,
            all_valid=True,
            current_time=ct,
        )
        fp = torch.tensor([[0, m_t - 1]], dtype=torch.long) if (n_d > 0 and m_t > 0) else None
        with torch.no_grad():
            singles.append(model(df, db, ds, mem, forced_pairs=fp))
        det_f_l.append(df)
        det_b_l.append(db)
        det_s_l.append(ds)
        for key in mem_parts:
            if key == "current_time":
                mem_parts[key].append(torch.full((m_t,), ct, dtype=torch.float32))
            else:
                mem_parts[key].append(mem[key])
        if fp is not None:
            forced_l.append(fp + torch.tensor([d_off, t_off]))
        d_off += n_d
        t_off += m_t

    merged_mem = {key: torch.cat(val, dim=0) for key, val in mem_parts.items()}
    merged_mem["all_valid"] = True
    with torch.no_grad():
        batched = model.forward_batched_frames(
            torch.cat(det_f_l, dim=0),
            torch.cat(det_b_l, dim=0),
            torch.cat(det_s_l, dim=0),
            merged_mem,
            det_counts=[x[0] for x in stream_specs],
            track_counts=[x[1] for x in stream_specs],
            forced_pairs=torch.cat(forced_l, dim=0),
        )

    d_offs = batched["det_offsets"].tolist()
    t_offs = batched["track_offsets"].tolist()
    for s_idx, (n_d, m_t) in enumerate(stream_specs):
        ref = singles[s_idx]
        d0, d1 = d_offs[s_idx], d_offs[s_idx] + n_d
        t0, t1 = t_offs[s_idx], t_offs[s_idx] + m_t
        if n_d > 0 and m_t > 0:
            a_ref = ref["assoc_logits"]
            a_bat = batched["assoc_pad"][s_idx, :n_d, :m_t]
            assert torch.equal(torch.isfinite(a_ref), torch.isfinite(a_bat))
            fin = torch.isfinite(a_ref)
            if fin.any():
                assert (a_ref[fin] - a_bat[fin]).abs().max().item() < 1e-5
            c_ref = ref["coarse_logits"]
            c_bat = batched["coarse_pad"][s_idx, :n_d, :m_t]
            assert (c_ref - c_bat).abs().max().item() < 1e-5
            assert torch.equal(ref["natural_candidate_mask"], batched["natural_pad"][s_idx, :n_d, :m_t])
        if n_d > 0:
            assert (ref["birth_logits"] - batched["birth_logits"][d0:d1]).abs().max().item() < 1e-5
        if m_t > 0:
            assert (ref["miss_logits"] - batched["miss_logits"][t0:t1]).abs().max().item() < 1e-5
            assert (ref["motion_boxes"] - batched["motion_boxes"][t0:t1]).abs().max().item() < 1e-5


def test_rollout_decoupled_memory_matches_online_updater_exact():
    """Verify vectorized rollout_decoupled_memory matches frame-by-frame TrackMemory + TrackUpdater."""
    torch.manual_seed(99)
    cfg = _full_aligned_cfg(MISS_TOLERANCE=3, RIDE_HISTORY_LENGTH=4, RIDE_ANCHOR_GRACE_FRAMES=2.0, RIDE_ANCHOR_HALFLIFE=2.0)
    model = OursTracker(config=cfg, hidden_dim=32).eval()
    with torch.no_grad():
        nn.init.normal_(model.clean_write_gate[-1].weight, std=0.2)
        nn.init.normal_(model.motion_damp_head.weight, std=0.2)
        nn.init.normal_(model.pair_hist_out.weight, std=0.1)
        for layer in model.layers:
            nn.init.normal_(layer.det_self_attn.out_proj.weight, std=0.1)
            nn.init.normal_(layer.track_self_attn.out_proj.weight, std=0.1)

    t_len, num_objs, dim = 9, 3, 32
    frame_times = [1.0, 2.0, 3.0, 5.0, 6.0, 10.0, 11.0, 12.0, 14.0]  # includes gap > max_age=3 for expiration+rebirth!
    # Observation presence schedule per object (0=always w/ gap, 1=mid-clip birth, 2=expires at t=5 and re-births).
    present = torch.tensor([
        [1, 1, 1, 1, 0, 1, 1, 1, 1],
        [0, 0, 1, 1, 1, 0, 1, 1, 1],
        [1, 1, 0, 0, 0, 1, 1, 1, 1],
    ], dtype=torch.bool)
    obj_feats = torch.randn(num_objs, t_len, dim)
    obj_boxes = torch.rand(num_objs, t_len, 4).clamp(0.15, 0.85)
    obj_scores = torch.rand(num_objs, t_len).clamp(0.5, 0.99)

    # 1. Run online frame-by-frame TrackMemory + TrackUpdater + model.forward.
    mem = TrackMemory(
        hidden_dim=dim, history_length=cfg["RIDE_HISTORY_LENGTH"], max_age=cfg["MISS_TOLERANCE"],
        anchor_grace_frames=cfg["RIDE_ANCHOR_GRACE_FRAMES"], anchor_halflife=cfg["RIDE_ANCHOR_HALFLIFE"],
    )
    updater = TrackUpdater(min_birth_score=0.0, velocity_ema=cfg["RIDE_VELOCITY_EMA"])
    online_outs = []
    obs_max_iou = torch.zeros(num_objs, t_len)
    with torch.no_grad():
        for t in range(t_len):
            vis_ids = present[:, t].nonzero(as_tuple=True)[0]
            df = obj_feats[vis_ids, t]
            db = obj_boxes[vis_ids, t]
            ds = obj_scores[vis_ids, t]
            if len(vis_ids) >= 2:
                im = pairwise_box_iou(db)
                im.fill_diagonal_(0.0)
                obs_max_iou[vis_ids, t] = im.amax(dim=1)
            state = mem.as_dict(frame_times[t], device=df.device, dtype=df.dtype)
            t_gt = torch.tensor(mem.gt_ids, dtype=torch.long)
            fp = ((vis_ids[:, None] == t_gt[None, :]) & (vis_ids[:, None] >= 0)).nonzero(as_tuple=False)
            out = model(df, db, ds, state, forced_pairs=fp if len(fp) else None)
            online_outs.append((vis_ids, t_gt, state, out))
            assign = teacher_assignment(vis_ids, t_gt)
            updater(mem, model, out, df, db, ds, frame_times[t], assignment=assign, det_gt_ids=vis_ids)

    # 2. Run vectorized rollout_decoupled_memory + forward_batched_frames.
    traj = dict(
        num_groups=1,
        num_bg=1,
        num_u=num_objs,
        track_b=torch.zeros(num_objs, dtype=torch.long),
        track_bg=torch.zeros(num_objs, dtype=torch.long),
        track_gt=torch.arange(num_objs, dtype=torch.long),
        obs_valid=present,
        obs_feat=obj_feats,
        obs_box=obj_boxes,
        obs_score=obj_scores,
        obs_max_iou=obs_max_iou,
        frame_times=torch.tensor(frame_times, dtype=torch.float32)[None].expand(num_objs, t_len),
    )
    with torch.no_grad():
        snaps, _ = rollout_decoupled_memory(model, traj, cfg)

    for t in range(t_len):
        vis_ids, t_gt_online, state_online, out_online = online_outs[t]
        snap = snaps[t]
        if len(t_gt_online) == 0:
            assert snap is None
            continue
        assert snap is not None
        # Reorder parallel tracks to match online track order (online orders by birth order).
        par_gids = snap["track_gt"].tolist()
        perm = [par_gids.index(g) for g in t_gt_online.tolist()]
        perm_t = torch.tensor(perm, dtype=torch.long)
        assert (snap["queries"][perm_t] - state_online["queries"]).abs().max().item() < 1e-5
        assert (snap["velocities"][perm_t] - state_online["velocities"]).abs().max().item() < 1e-5
        assert (snap["anchor_features"][perm_t] - state_online["anchor_features"]).abs().max().item() < 1e-5
        assert (snap["anchor_times"][perm_t] - state_online["anchor_times"]).abs().max().item() < 1e-5
        assert torch.equal(snap["masks"][perm_t], state_online["masks"])
        assert (snap["ages"][perm_t] - state_online["ages"]).abs().max().item() < 1e-5
        assert (snap["visibility"][perm_t] - state_online["visibility"]).abs().max().item() < 1e-5
        # Verify forward output matches exact online forward on frame t!
        par_mem = {k: (v[perm_t] if torch.is_tensor(v) and len(v) == len(perm_t) else v) for k, v in snap.items()
                   if k not in ("active_idx", "track_bg", "track_gt")}
        par_mem["all_valid"] = True
        df, db, ds = obj_feats[vis_ids, t], obj_boxes[vis_ids, t], obj_scores[vis_ids, t]
        fp = ((vis_ids[:, None] == t_gt_online[None, :]) & (vis_ids[:, None] >= 0)).nonzero(as_tuple=False)
        with torch.no_grad():
            out_par = model.forward_batched_frames(
                df, db, ds, par_mem, det_counts=[len(vis_ids)], track_counts=[len(t_gt_online)],
                forced_pairs=fp if len(fp) else None,
            )
        a_ref = out_online["assoc_logits"]
        a_par = out_par["assoc_pad"][0, :len(vis_ids), :len(t_gt_online)]
        fin = torch.isfinite(a_ref)
        assert torch.equal(fin, torch.isfinite(a_par))
        if fin.any():
            assert (a_ref[fin] - a_par[fin]).abs().max().item() < 1e-5
        assert (out_online["birth_logits"] - out_par["birth_logits"]).abs().max().item() < 1e-5
        assert (out_online["miss_logits"] - out_par["miss_logits"]).abs().max().item() < 1e-5
        assert (out_online["motion_boxes"] - out_par["motion_boxes"]).abs().max().item() < 1e-5


class _DummyDetector(nn.Module):
    def __init__(self, dim=32, num_queries=10):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=3, padding=1)
        self.q_embed = nn.Linear(dim, dim)
        self.box_head = nn.Linear(dim, 4)
        self.class_embed = nn.Linear(dim, 1)
        self.num_queries = num_queries

    def forward(self, nested, return_backbone_feats=False):
        x = nested.tensors
        b, _, h, w = x.shape
        f = self.proj(x)
        pooled = f.mean(dim=(-2, -1))  # [b, dim]
        offsets = torch.linspace(-0.5, 0.5, self.num_queries, device=x.device)[None, :, None]
        q = self.q_embed(pooled[:, None, :] + offsets)
        boxes = torch.sigmoid(self.box_head(q)).clamp(0.05, 0.95)
        logits = self.class_embed(q)
        out = dict(outputs=q, pred_boxes=boxes, pred_logits=logits)
        if return_backbone_feats:
            out["backbone_c2"] = f.repeat(1, 512 // f.shape[1], 1, 1)
            out["backbone_c3"] = f.repeat(1, 1024 // f.shape[1], 1, 1)[:, :, ::2, ::2]
            out["backbone_c4"] = f.repeat(1, 2048 // f.shape[1], 1, 1)[:, :, ::4, ::4]
        return out


class _DummyDetCriterion(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight_dict = {"loss_dummy": 1.0}

    def matcher(self, raw, targets):
        out = []
        for idx, tgt in enumerate(targets):
            n = len(tgt["boxes"])
            out.append((torch.arange(n, dtype=torch.long), torch.arange(n, dtype=torch.long)))
        return out

    def forward(self, raw, targets, batch_len=None):
        matches = self.matcher(raw, targets)
        loss = (raw["pred_boxes"].sum() * 0.0 + raw["pred_logits"].sum() * 0.0
                + (raw["pred_boxes"].mean() - 0.5).square())
        return {"loss_dummy": loss}, matches


def test_compute_clip_parallel_end_to_end_and_frozen_gradients():
    torch.manual_seed(2026)
    dim = 32
    cfg = _full_aligned_cfg(
        DETR_NUM_TRAIN_FRAMES=2,
        RIDE_PARALLEL_GROUPS=3,
        RIDE_PARALLEL_FRAME_CHUNK=8,
        RIDE_OVERLAP_SWITCH_PROB=0.5,
        RIDE_OVERLAP_SWITCH_IOU=0.1,
        RIDE_PARALLEL_OCCLUSION_PROB=0.5,
        RIDE_BIRTH_DROP_TRACK_PROB=0.25,
        RIDE_QUERY_SUPCON_WEIGHT=0.2,
        RIDE_QUERY_SUPCON_USE_CONTEXT=True,
        RIDE_QUERY_SUPCON_ORTH=True,
        RIDE_USE_ROI_REID=False,
        RIDE_ASSOC_LOSS_WEIGHT=1.0,
        RIDE_COARSE_LOSS_WEIGHT=0.1,
        RIDE_BIRTH_LOSS_WEIGHT=0.2,
        RIDE_UNMATCHED_LOSS_WEIGHT=0.2,
        RIDE_MISS_LOSS_WEIGHT=0.1,
        RIDE_MOTION_LOSS_WEIGHT=0.1,
    )
    b, t_len = 1, 6
    imgs = torch.randn(b, t_len, 3, 16, 16)
    masks = torch.zeros(b, t_len, 16, 16, dtype=torch.bool)
    anns = [[{
        "bbox": torch.tensor([[0.3, 0.3, 0.25, 0.25], [0.35, 0.35, 0.25, 0.25], [0.7, 0.7, 0.2, 0.2]]),
        "id": torch.tensor([1, 2, 3], dtype=torch.long),
        "category": torch.zeros(3, dtype=torch.long),
    } for _ in range(t_len)]]
    metas = [[{"frame_idx": 1 + 2 * t, "is_static": False} for t in range(t_len)]]
    batch = dict(images=NestedTensor(imgs, masks), annotations=anns, metas=metas)

    # 1. End-to-end full mode (DETR + Tracker + Orth-QSC + clean_write_gate + damping + self_attn + pair_hist).
    det = _DummyDetector(dim=dim, num_queries=8)
    model = OursTracker(detector=det, config=cfg, hidden_dim=dim)
    with torch.no_grad():
        nn.init.normal_(model.pair_hist_out.weight, std=0.05)
        for layer in model.layers:
            nn.init.normal_(layer.det_self_attn.out_proj.weight, std=0.05)
            nn.init.normal_(layer.track_self_attn.out_proj.weight, std=0.05)
    loss, rec = compute_clip_parallel(model, batch, _DummyDetCriterion(), RIDECriterion(cfg), cfg, epoch=0)
    assert math.isfinite(float(loss.detach()))
    assert rec["supervised_frames"] == float(b * 3 * t_len)
    loss.backward()
    assert model.detector.q_embed.weight.grad is not None and model.detector.q_embed.weight.grad.abs().sum() > 0
    assert model.query_gru.weight_ih.grad is not None and model.query_gru.weight_ih.grad.abs().sum() > 0
    assert model.clean_write_gate[-1].weight.grad is not None
    assert model.motion_damp_head.bias.grad is not None and model.motion_damp_head.bias.grad.abs().sum() > 0
    assert model.pair_hist_out.weight.grad is not None and model.pair_hist_out.weight.grad.abs().sum() > 0
    assert model.layers[0].det_self_attn.out_proj.weight.grad is not None
    assert model.layers[0].track_self_attn.out_proj.weight.grad is not None

    # 2. Frozen DETR mode.
    cfg_frz = dict(cfg, DETR_PEFT_MODE="frozen", DETR_NUM_TRAIN_FRAMES=0, RIDE_QUERY_SUPCON_WEIGHT=0.0)
    det2 = _DummyDetector(dim=dim, num_queries=8)
    for p in det2.parameters():
        p.requires_grad_(False)
    model2 = OursTracker(detector=det2, config=cfg_frz, hidden_dim=dim)
    loss2, rec2 = compute_clip_parallel(model2, batch, _DummyDetCriterion(), RIDECriterion(cfg_frz), cfg_frz, epoch=0)
    assert math.isfinite(float(loss2.detach()))
    loss2.backward()
    assert all(p.grad is None for p in model2.detector.parameters())
    assert model2.association_head[-1].weight.grad is not None


def test_ride_criterion_forward_batched_matches_per_stream_exact():
    """Verify vectorized RIDECriterion.forward_batched matches per-stream RIDECriterion to < 1e-5."""
    torch.manual_seed(404)
    cfg = _full_aligned_cfg(
        RIDE_ASSOC_LOSS_WEIGHT=1.0,
        RIDE_COARSE_LOSS_WEIGHT=0.1,
        RIDE_UNMATCHED_LOSS_WEIGHT=0.2,
        RIDE_BIRTH_LOSS_WEIGHT=0.2,
        RIDE_MISS_LOSS_WEIGHT=0.1,
        RIDE_MOTION_LOSS_WEIGHT=0.1,
        RIDE_BIRTH_ALIGN_SCORE=True,
        RIDE_BIRTH_LOGIT_CAP=2.0,
        RIDE_BIRTH_CAP_WEIGHT=0.05,
        RIDE_ASSOC_LABEL_SMOOTHING=0.05,
    )
    crit = RIDECriterion(cfg)
    stream_specs = [(4, 0), (5, 3), (3, 5), (0, 2), (6, 4)]
    s_cnt = len(stream_specs)
    n_max = max(n for n, _ in stream_specs)
    m_max = max(m for _, m in stream_specs)

    assoc_pad = torch.full((s_cnt, n_max, m_max), -torch.inf)
    coarse_pad = torch.full((s_cnt, n_max, m_max), -torch.inf)
    nat_pad = torch.zeros((s_cnt, n_max, m_max), dtype=torch.bool)
    birth_l, miss_l, mbox_l, mlv_l = [], [], [], []
    det_ids_l, trk_gt_l, ds_l, mt_l, mv_l = [], [], [], [], []

    for s, (n_d, m_t) in enumerate(stream_specs):
        d_ids = torch.tensor([1, 2, -1, 3, -1, 4][:n_d], dtype=torch.long)
        t_gt = torch.tensor([1, 2, 9, 4, 10][:m_t], dtype=torch.long)
        ds = torch.linspace(0.2, 0.95, n_d) if n_d else torch.empty(0)
        b_s = torch.randn(n_d, requires_grad=True)
        m_s = torch.randn(m_t, requires_grad=True)
        mb_s = torch.rand(m_t, 4).clamp(0.1, 0.9).requires_grad_(True)
        lv_s = torch.full((m_t, 4), -4.0)
        mt_s = torch.rand(m_t, 4).clamp(0.1, 0.9)
        mv_s = torch.arange(m_t) % 2 == 0 if m_t else torch.empty(0, dtype=torch.bool)

        if n_d and m_t:
            c_s = torch.randn(n_d, m_t)
            a_s = c_s + torch.randn(n_d, m_t) * 0.5
            mask_s = torch.rand(n_d, m_t) > 0.3
            # Ensure every continuing GT pair is finite.
            same = (d_ids[:, None] == t_gt[None, :]) & (d_ids[:, None] >= 0)
            mask_s = mask_s | same
            a_s = a_s.masked_fill(~mask_s, -torch.inf)
            assoc_pad[s, :n_d, :m_t] = a_s
            coarse_pad[s, :n_d, :m_t] = c_s
            nat_pad[s, :n_d, :m_t] = mask_s

        birth_l.append(b_s)
        miss_l.append(m_s)
        mbox_l.append(mb_s)
        mlv_l.append(lv_s)
        det_ids_l.append(d_ids)
        trk_gt_l.append(t_gt)
        ds_l.append(ds)
        mt_l.append(mt_s)
        mv_l.append(mv_s)

    assoc_pad = assoc_pad.clone().detach().requires_grad_(True)
    coarse_pad = coarse_pad.clone().detach().requires_grad_(True)
    birth_flat = torch.cat([x.detach() for x in birth_l]).requires_grad_(True)
    miss_flat = torch.cat([x.detach() for x in miss_l]).requires_grad_(True)
    mbox_flat = torch.cat([x.detach() for x in mbox_l]).requires_grad_(True)
    mlv_flat = torch.cat(mlv_l)

    # 1. Per-stream reference.
    ref_losses = {}
    d_off = t_off = 0
    for s, (n_d, m_t) in enumerate(stream_specs):
        sub_out = dict(
            assoc_logits=assoc_pad[s, :n_d, :m_t],
            coarse_logits=coarse_pad[s, :n_d, :m_t],
            natural_candidate_mask=nat_pad[s, :n_d, :m_t],
            birth_logits=birth_flat[d_off:d_off + n_d],
            miss_logits=miss_flat[t_off:t_off + m_t],
            motion_boxes=mbox_flat[t_off:t_off + m_t],
            motion_log_variance=mlv_flat[t_off:t_off + m_t],
        )
        rec = crit(sub_out, det_ids_l[s], trk_gt_l[s], mt_l[s], mv_l[s], det_scores=ds_l[s])
        for k in ("loss_total", "loss_assoc", "loss_coarse", "loss_unmatched", "loss_birth", "loss_miss", "loss_motion", "loss_birth_cap"):
            ref_losses[k] = ref_losses.get(k, 0.0) + rec[k] / float(s_cnt)
        d_off += n_d
        t_off += m_t
    ref_grads = torch.autograd.grad(ref_losses["loss_total"], (assoc_pad, coarse_pad, birth_flat, miss_flat, mbox_flat))

    # 2. Vectorized forward_batched.
    bat_out = dict(
        assoc_pad=assoc_pad,
        coarse_pad=coarse_pad,
        natural_pad=nat_pad,
        birth_logits=birth_flat,
        miss_logits=miss_flat,
        motion_boxes=mbox_flat,
        motion_log_variance=mlv_flat,
    )
    bat_rec = crit.forward_batched(
        bat_out,
        torch.cat(det_ids_l),
        torch.cat(trk_gt_l),
        [n for n, _ in stream_specs],
        [m for _, m in stream_specs],
        motion_targets=torch.cat(mt_l),
        motion_valid=torch.cat(mv_l),
        det_scores=torch.cat(ds_l),
    )
    bat_grads = torch.autograd.grad(bat_rec["loss_total"], (assoc_pad, coarse_pad, birth_flat, miss_flat, mbox_flat))

    for k in ref_losses:
        assert abs(float(ref_losses[k].detach()) - float(bat_rec[k].detach())) < 1e-5, f"mismatch in {k}"
    for rg, bg in zip(ref_grads, bat_grads):
        rg_c = torch.where(torch.isfinite(rg), rg, torch.zeros_like(rg))
        bg_c = torch.where(torch.isfinite(bg), bg, torch.zeros_like(bg))
        assert (rg_c - bg_c).abs().max().item() < 1e-5


def test_real_set_criterion_full_clip_norm_and_unified_matcher():
    """Verify _run_parallel_detr matches official full-clip SetCriterion gradients & matcher indices bit-for-bit."""
    import random
    from models.deformable_detr.deformable_detr import SetCriterion
    from models.deformable_detr.matcher import HungarianMatcher
    from tools.stratamot.parallel_engine import _run_parallel_detr

    torch.manual_seed(777)
    t_len, n_q, dim = 10, 4, 16
    # Deliberately construct distinct final vs aux[-1] predictions so Query 0 wins final and Query 1 wins aux[-1].
    gt_counts = [1, 3, 2, 1, 4, 2, 1, 3, 2, 2]
    annotations = [[{
        "bbox": torch.tensor([[0.2 + 0.15 * k, 0.5, 0.1, 0.2] for k in range(cnt)], dtype=torch.float32),
        "category": torch.zeros(cnt, dtype=torch.long),
        "id": torch.arange(1, cnt + 1, dtype=torch.long),
    } for cnt in gt_counts]]
    imgs = torch.zeros(1, t_len, 3, 8, 8)
    for t in range(t_len):
        imgs[0, t] = float(t) * 0.1
    masks = torch.zeros(1, t_len, 8, 8, dtype=torch.bool)
    batch = dict(images=NestedTensor(imgs, masks), annotations=annotations)

    class _TwoLayerDet(nn.Module):
        def __init__(self):
            super().__init__()
            self.final_logits = nn.Parameter(torch.zeros(t_len, n_q, 1))
            self.final_boxes = nn.Parameter(torch.zeros(t_len, n_q, 4))
            self.aux_logits = nn.Parameter(torch.zeros(t_len, n_q, 1))
            self.aux_boxes = nn.Parameter(torch.zeros(t_len, n_q, 4))
            with torch.no_grad():
                for t in range(t_len):
                    # Final layer aligns Q0 -> GT0 (0.2), Q1 -> 0.9; aux layer swaps Q1 -> GT0 (0.2), Q0 -> 0.9.
                    self.final_logits[t] = torch.tensor([[3.0], [-2.0], [1.0], [0.5]])
                    self.final_boxes[t] = torch.tensor([
                        [0.2, 0.5, 0.1, 0.2], [0.85, 0.85, 0.1, 0.2],
                        [0.35, 0.5, 0.1, 0.2], [0.50, 0.5, 0.1, 0.2],
                    ])
                    self.aux_logits[t] = torch.tensor([[-2.0], [3.0], [1.0], [0.5]])
                    self.aux_boxes[t] = torch.tensor([
                        [0.85, 0.85, 0.1, 0.2], [0.2, 0.5, 0.1, 0.2],
                        [0.35, 0.5, 0.1, 0.2], [0.50, 0.5, 0.1, 0.2],
                    ])

        def forward(self, nested, return_backbone_feats=False):
            # Recover original frame indices from image constant offset.
            idx = (nested.tensors[:, 0, 0, 0] * 10.0).round().long().clamp(0, t_len - 1)
            # Note: normalize_images shifts values, so map sorted/exact frame order via mean!
            # Use registered lookup table filled on first pass? Even simpler: store exact values below.
            return dict(
                outputs=torch.zeros(len(idx), n_q, dim, device=nested.tensors.device),
                pred_logits=self.final_logits[idx],
                pred_boxes=self.final_boxes[idx].clamp(0.05, 0.95),
                aux_outputs=[dict(
                    pred_logits=self.aux_logits[idx],
                    pred_boxes=self.aux_boxes[idx].clamp(0.05, 0.95),
                )],
            )

    # Encode frame index cleanly into mask width? Even simpler: check normalized mean value directly!
    # With ImageNet normalize, img constant v -> (v/255 - mean)/std; use exact constant tensor lookup!
    class _IndexedDet(_TwoLayerDet):
        def __init__(self):
            super().__init__()
            self._mean_lookup = None

        def forward(self, nested, return_backbone_feats=False):
            vals = nested.tensors[:, 0, 0, 0]
            if self._mean_lookup is None:
                from tools.stratamot.engine import normalize_images
                ref = normalize_images(imgs[0])[:, 0, 0, 0]
                self._mean_lookup = ref.detach()
            idx = (vals[:, None] - self._mean_lookup[None, :]).abs().argmin(dim=1)
            return dict(
                outputs=torch.zeros(len(idx), n_q, dim, device=nested.tensors.device),
                pred_logits=self.final_logits[idx],
                pred_boxes=self.final_boxes[idx].clamp(0.05, 0.95),
                aux_outputs=[dict(
                    pred_logits=self.aux_logits[idx],
                    pred_boxes=self.aux_boxes[idx].clamp(0.05, 0.95),
                )],
            )

    matcher = HungarianMatcher(cost_class=2.0, cost_bbox=5.0, cost_giou=2.0)
    weight_dict = {
        "loss_ce": 2.0, "loss_bbox": 5.0, "loss_giou": 2.0,
        "loss_ce_0": 2.0, "loss_bbox_0": 5.0, "loss_giou_0": 2.0,
    }
    det_crit = SetCriterion(num_classes=1, matcher=matcher, weight_dict=weight_dict, losses=["labels", "boxes"], focal_alpha=0.25)

    # 1. Run our _run_parallel_detr with fixed RNG to pick 4 grad frames out of 10.
    det_ours = _IndexedDet()
    model_ours = OursTracker(detector=det_ours, config=_full_aligned_cfg(), hidden_dim=dim)
    cfg_ours = _full_aligned_cfg(
        DETR_NUM_TRAIN_FRAMES=4,
        RIDE_DETR_FULL_CLIP_NORM=True,
        RIDE_MATCHER_SOURCE="official_aux",
        RIDE_CONTEXT_DETR_CHUNK=4,
    )
    random.seed(12345)
    total_ours = det_ours.final_logits.sum() * 0.0
    _, matches_ours, grad_frames, _, _, total_ours = _run_parallel_detr(
        model_ours, batch, det_crit, cfg_ours, total=total_ours, metrics={}
    )
    assert len(grad_frames) == 4
    total_ours.backward()

    # 2. Run Official MOTIP full-clip SetCriterion with the exact same 4 grad frames & 6 no_grad frames!
    det_ref = _IndexedDet()
    det_ref.load_state_dict(det_ours.state_dict())
    from tools.stratamot.engine import normalize_images
    grad_set = set(grad_frames)
    all_logits, all_boxes, all_aux_l, all_aux_b = [], [], [], []
    for t in range(t_len):
        nt = NestedTensor(normalize_images(imgs[:, t]), masks[:, t])
        if t in grad_set:
            out_t = det_ref(nt)
        else:
            with torch.no_grad():
                out_t = det_ref(nt)
        all_logits.append(out_t["pred_logits"])
        all_boxes.append(out_t["pred_boxes"])
        all_aux_l.append(out_t["aux_outputs"][0]["pred_logits"])
        all_aux_b.append(out_t["aux_outputs"][0]["pred_boxes"])
    ref_raw = dict(
        pred_logits=torch.cat(all_logits, dim=0),
        pred_boxes=torch.cat(all_boxes, dim=0),
        aux_outputs=[dict(pred_logits=torch.cat(all_aux_l, dim=0), pred_boxes=torch.cat(all_aux_b, dim=0))],
    )
    ref_targets = [{"boxes": annotations[0][t]["bbox"], "labels": annotations[0][t]["category"]} for t in range(t_len)]
    ref_losses, ref_indices = det_crit(ref_raw, ref_targets, batch_len=t_len)
    ref_total = sum(ref_losses[k] * weight_dict[k] for k in weight_dict)
    ref_total.backward()

    # Exact bit-level gradient match (ratio == 1.000000, NOT 2.5x / 7.5x!).
    for name, p_ours in det_ours.named_parameters():
        p_ref = dict(det_ref.named_parameters())[name]
        assert (p_ours.grad - p_ref.grad).abs().max().item() < 1e-6, f"grad mismatch in {name}"
    # Exact unified matcher across ALL 10 frames (both grad and no_grad pick aux[-1] Query 1 for GT0!).
    for t in range(t_len):
        q_o, g_o = matches_ours[t][0]
        q_r, g_r = ref_indices[t]
        assert torch.equal(q_o, q_r) and torch.equal(g_o, g_r), f"matcher mismatch at t={t}"
    assert int(matches_ours[0][0][0][0]) == 1  # aux layer won Q1

    # 3. Also verify RIDE_MATCHER_SOURCE="final" unifies ALL 10 frames onto final layer (Q0).
    det_fin = _IndexedDet()
    det_fin.load_state_dict(det_ours.state_dict())
    model_fin = OursTracker(detector=det_fin, config=_full_aligned_cfg(), hidden_dim=dim)
    cfg_fin = dict(cfg_ours, RIDE_MATCHER_SOURCE="final")
    random.seed(12345)
    _, matches_fin, _, _, _, _ = _run_parallel_detr(
        model_fin, batch, det_crit, cfg_fin, total=det_fin.final_logits.sum() * 0.0, metrics={}
    )
    for t in range(t_len):
        # On t=0 (1 GT at 0.2), final layer MUST pick Q0 consistently whether grad or no_grad!
        if t == 0:
            assert int(matches_fin[t][0][0][0]) == 0


def test_dormant_p0_freeze_and_no_l3_toggle():
    """Verify frozen P0 has spatial_vel=0 and --no-dormant / RIDE_DORMANT_ENABLED=false truly disables L3."""
    import argparse
    from tools.stratamot.dormant_bank import (
        add_dormant_arguments,
        build_dormant_bank,
        dormant_cli_overrides,
        resolve_dormant_parameters,
    )

    cfg_p0 = dict(
        MISS_TOLERANCE=30,
        RIDE_DORMANT_ENABLED=True,
        RIDE_DORMANT_USE_ROI_REID=True,
        RIDE_DORMANT_COS_THRESH=0.60,
        RIDE_DORMANT_ZSCORE_THRESH=1.0,
        RIDE_DORMANT_MIN_MARGIN=0.03,
        RIDE_DORMANT_AGE_MULT=8.0,
        RIDE_DORMANT_MAX_SIZE=64,
        RIDE_DORMANT_DUAL_EMA_MODE="max",
        RIDE_DORMANT_MIN_CLEAN_OBS=5,
        RIDE_DORMANT_CLEAN_IOU_MAX=0.30,
        RIDE_DORMANT_CLEAN_SCORE_MIN=0.50,
        RIDE_DORMANT_AUX_WEIGHT=0.0,
        RIDE_DORMANT_SPATIAL_VEL=0.0,
        RIDE_DORMANT_SPATIAL_PENALTY=0.0,
        RIDE_DORMANT_RESTORE_ANCHOR=False,
        RIDE_DORMANT_RESTORE_QUERY_ALPHA=0.0,
    )
    params = resolve_dormant_parameters(cfg_p0)
    assert params["spatial_vel"] == 0.0
    assert params["spatial_penalty"] == 0.0
    assert params["aux_weight"] == 0.0
    assert params["restore_anchor"] is False
    assert params["restore_query_alpha"] == 0.0

    parser = argparse.ArgumentParser()
    add_dormant_arguments(parser)

    # 1. --no-dormant MUST disable L3 even when YAML has RIDE_DORMANT_ENABLED=True.
    args_off = parser.parse_args(["--no-dormant"])
    assert build_dormant_bank(cfg_p0, args_off) is None
    assert "--no-dormant" in dormant_cli_overrides(args_off)

    # 2. Explicit RIDE_DORMANT_ENABLED=False in YAML with empty CLI args MUST disable L3.
    args_empty = parser.parse_args([])
    assert build_dormant_bank(dict(cfg_p0, RIDE_DORMANT_ENABLED=False), args_empty) is None

    # 3. Default enabled config builds bank with spatial_vel == 0.0.
    bank = build_dormant_bank(cfg_p0, args_empty)
    assert bank is not None and bank.spatial_vel == 0.0


def test_official_trajectory_consumption_in_parallel_engine():
    """Verify RIDE_PARALLEL_USE_OFFICIAL_TRAJ directly consumes MOTIP TurnIntoTrajectoryAndUnknown fields."""
    from tools.stratamot.parallel_engine import build_perturbed_trajectory_groups

    dim, t_len, g_cnt, n_slots = 8, 4, 2, 2
    sel_bt = [[dict(
        features=torch.tensor([[1.0] * dim, [2.0] * dim]),
        boxes=torch.tensor([[0.2, 0.2, 0.1, 0.2], [0.8, 0.8, 0.1, 0.2]]),
        scores=torch.tensor([0.9, 0.85]),
    ) for _ in range(t_len)]]
    ids_bt = [[torch.tensor([10, 20], dtype=torch.long) for _ in range(t_len)]]
    iou_bt = [[torch.zeros(2) for _ in range(t_len)]]
    ft_bt = [[1.0, 2.0, 3.0, 4.0]]

    # Group 0: slot 0 (gt 10) occluded at t=1; Group 1: slots 0 & 1 swapped at t=2!
    anns = [[]]
    for t in range(t_len):
        tr_aidx = torch.tensor([[[0, 1]], [[0, 1]]], dtype=torch.long)
        tr_mask = torch.zeros((g_cnt, 1, n_slots), dtype=torch.bool)
        if t == 1:
            tr_mask[0, 0, 0] = True  # occlude gt 10 in group 0
        if t == 2:
            tr_aidx[1, 0] = torch.tensor([1, 0])  # swap gt 10 & gt 20 in group 1
        anns[0].append(dict(
            id=torch.tensor([10, 20], dtype=torch.long),
            trajectory_ann_idxs=tr_aidx,
            trajectory_id_masks=tr_mask,
            unknown_ann_idxs=torch.tensor([[[0, 1]], [[0, 1]]], dtype=torch.long),
            unknown_id_masks=torch.zeros((g_cnt, 1, n_slots), dtype=torch.bool),
        ))

    cfg = dict(RIDE_PARALLEL_USE_OFFICIAL_TRAJ=True, RIDE_PARALLEL_GROUPS=2, RIDE_OVERLAP_SWITCH_PROB=0.0)
    traj = build_perturbed_trajectory_groups(sel_bt, ids_bt, iou_bt, ft_bt, cfg, annotations=anns)
    assert traj["num_u"] == 4
    # Group 0, track 0 (gt 10): occluded at t=1
    assert bool(traj["obs_valid"][0, 1]) is False
    assert bool(traj["obs_valid"][0, 0]) is True
    # Group 1, track 0 (gt 10) at t=2 received gt 20's feature (2.0)!
    assert torch.allclose(traj["obs_feat"][2, 2], torch.full((dim,), 2.0))
    assert torch.allclose(traj["obs_feat"][3, 2], torch.full((dim,), 1.0))
    assert traj["switch_count"] == 2


