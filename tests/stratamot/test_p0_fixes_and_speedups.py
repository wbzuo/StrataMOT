"""Contract and numerical-equivalence tests for StrataMOT P0 fixes and V1-V5 optimizations."""
import math
import random
import pytest
import torch
from torch import nn
import torch.nn.functional as F

from models.stratamot import StrataMOT, TrackMemory, TrackRecord, TrackUpdater
from models.stratamot.appearance import (
    PureVisualAppearanceHead,
    SemanticGatedMultiScaleFusion,
    gate_foreground_bce_loss,
)
from models.stratamot.temporal_encoder import TrackTemporalEncoder, _relative_trajectory_features
from tools.stratamot.criterion import StrataMOTCriterion
from tools.stratamot.parallel_engine import (
    build_perturbed_trajectory_groups,
    compute_clip_parallel,
    rollout_decoupled_memory,
)
from utils.nested_tensor import NestedTensor


def _small_cfg(**overrides):
    cfg = dict(
        DETR_HIDDEN_DIM=32,
        DETR_NUM_HEADS=4,
        DETR_DIM_FEEDFORWARD=64,
        NUM_ID_DECODER_LAYERS=2,
        TEMPORAL_LAYERS=2,
        TOPK_DET=8,
        TOPK_TRACK=8,
        USE_COARSE_LOGIT_SCALE=True,
        CLEAN_RESIDUAL_GATE=True,
        CLEAN_GATE_BOX=True,
        USE_ROI_REID=False,
        BIDIR_ASSIGN_LOSS=True,
        COL_ASSOC_LOSS_WEIGHT=0.5,
        BIRTH_ALIGN_SCORE=True,
        BIRTH_BALANCED_TERMS=True,
        NEWBORN_THRESH=0.6,
        DET_THRESH=0.3,
        MISS_TOLERANCE=10,
        HISTORY_LENGTH=6,
        VELOCITY_EMA=0.6,
        MOTION_DAMPING="adaptive",
        COMP_HEAD=True,
        PAIR_HISTORY_CROSS_ATTN=True,
        DECODER_NODE_SELF_ATTN=True,
        USE_DECODER_CHECKPOINT=False,
    )
    cfg.update(overrides)
    return cfg


def test_p0_aux_loss_scales_by_det_norm_scale_and_filters_low_score_qsc():
    """Root Cause #1: QSC/RoI-ReID/FG-BCE scale by det_norm_scale (~4/T) and filter score < 0.50."""
    class _Det(nn.Module):
        def __init__(self, dim=16):
            super().__init__()
            self.layer1 = nn.Conv2d(3, 8, 3, stride=2, padding=1)
            self.layer2 = nn.Conv2d(8, 16, 3, stride=2, padding=1)
            self.layer3 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
            self.backbone = nn.ModuleList([nn.Module()])
            self.backbone[0].body = nn.Module()
            self.backbone[0].body.layer1 = self.layer1
            self.backbone[0].body.layer2 = self.layer2
            self.backbone[0].body.layer3 = self.layer3
            self.proj = nn.Linear(32, dim)
            self.class_embed = nn.ModuleList([nn.Linear(dim, 1)])

        def forward(self, samples: NestedTensor):
            c2 = self.layer1(samples.tensors)
            c3 = self.layer2(c2)
            c4 = self.layer3(c3)
            pooled = self.proj(c4.mean(dim=(-2, -1)))
            bsz = pooled.shape[0]
            q = torch.stack((pooled, -pooled, pooled * 0.5), dim=1)
            # Object 0 & 1 have high confidence (>0.88), object 2 has low confidence (<0.12)
            logits = torch.tensor([[[2.5], [2.5], [-2.5]]], device=pooled.device).expand(bsz, -1, -1)
            boxes = torch.tensor([[[0.2, 0.25, 0.15, 0.2], [0.75, 0.75, 0.15, 0.2], [0.5, 0.5, 0.15, 0.2]]],
                                 device=pooled.device).expand(bsz, -1, -1)
            return {"outputs": q, "pred_logits": logits, "pred_boxes": boxes}

    class _Crit(nn.Module):
        weight_dict = {"loss_ce": 1.0}

        def matcher(self, raw, targets):
            return [(torch.arange(len(t["boxes"])), torch.arange(len(t["boxes"]))) for t in targets]

        def forward(self, raw, targets, batch_len=1):
            return {"loss_ce": raw["outputs"].square().mean()}, self.matcher(raw, targets)

    cfg = _small_cfg(
        DETR_HIDDEN_DIM=16, DETR_NUM_HEADS=4, DETR_DIM_FEEDFORWARD=32,
        NUM_ID_DECODER_LAYERS=1, TEMPORAL_LAYERS=1,
        DETR_NUM_TRAIN_FRAMES=2, DETR_FULL_CLIP_NORM=True,
        AUG_NUM_GROUPS=2, AUG_TRAJECTORY_OCCLUSION_PROB=0.0, OBSERVATION_DROPOUT=0.0,
        OVERLAP_SWITCH_PROB=0.0, BIRTH_DROP_TRACK_PROB=0.0,
        QUERY_SUPCON_WEIGHT=0.2, QUERY_SUPCON_CLEAN_SCORE_MIN=0.50,
        USE_ROI_REID=False,
    )
    torch.manual_seed(7)
    model = StrataMOT(detector=_Det(16), config=cfg, hidden_dim=16)
    t_len = 8
    imgs = torch.randn(1, t_len, 3, 16, 16)
    masks = torch.zeros(1, t_len, 16, 16, dtype=torch.bool)
    anns = [[{
        "bbox": torch.tensor([[0.2, 0.25, 0.15, 0.2], [0.75, 0.75, 0.15, 0.2], [0.5, 0.5, 0.15, 0.2]]),
        "category": torch.tensor([0, 0, 0], dtype=torch.long),
        "id": torch.tensor([1, 2, 3], dtype=torch.long),
    } for _ in range(t_len)]]
    metas = [[{"frame_idx": 1 + 4 * t, "is_static": False} for t in range(t_len)]]
    batch = {"images": NestedTensor(imgs, masks), "annotations": anns, "metas": metas}

    random.seed(101)
    torch.manual_seed(101)
    _, m_scaled = compute_clip_parallel(model, batch, _Crit(), StrataMOTCriterion(cfg),
                                        dict(cfg, SCALE_AUX_BY_DET_NORM=True), run_diagnostics=False)
    random.seed(101)
    torch.manual_seed(101)
    _, m_unscaled = compute_clip_parallel(model, batch, _Crit(), StrataMOTCriterion(cfg),
                                          dict(cfg, SCALE_AUX_BY_DET_NORM=False), run_diagnostics=False)
    # 2 grad frames out of 8 -> det_norm_scale == 0.25 exactly!
    assert math.isclose(m_scaled["loss_query_supcon"] / m_unscaled["loss_query_supcon"], 2.0 / 8.0, rel_tol=1e-4)
    # Object 2 (score < 0.12) must be excluded from QSC anchors: 2 grad frames x 2 clean objects = 4 anchors.
    assert m_scaled["query_supcon_anchors"] == 4.0


def test_p0_acc_divides_by_dt_and_time_encoding_is_bounded():
    """Slimmed 6D relative trajectory geometry + bounded anchor time encoding."""
    times = torch.tensor([[0.0, 4.0, 8.0, 0.0]])
    boxes = torch.tensor([[[0.20, 0.5, 0.1, 0.2], [0.28, 0.5, 0.1, 0.2], [0.52, 0.5, 0.1, 0.2], [0.0, 0.0, 0.0, 0.0]]])
    masks = torch.tensor([[False, False, False, True]])
    rel = _relative_trajectory_features(boxes, times, masks)
    assert rel.shape == (1, 4, 6)
    # vel_cx at slot 1 = (0.28 - 0.20) / (4 * 0.2) = 0.10; slot 2 = (0.52 - 0.28) / (4 * 0.2) = 0.30
    assert math.isclose(float(rel[0, 1, 4].item()), 0.10, abs_tol=1e-5)
    assert math.isclose(float(rel[0, 2, 4].item()), 0.30, abs_tol=1e-5)
    assert float(rel[0, 3].abs().max().item()) == 0.0

    torch.manual_seed(11)
    enc = TrackTemporalEncoder(hidden_dim=16, num_heads=4, num_layers=1, ffn_dim=32).eval()
    q = torch.randn(2, 16)
    f = torch.randn(2, 4, 16)
    b = torch.rand(2, 4, 4).clamp(0.1, 0.8)
    m = torch.zeros(2, 4, dtype=torch.bool)
    tm = torch.tensor([[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]])
    anc_near = dict(anchor_features=torch.randn(2, 16), anchor_boxes=b[:, 0],
                    anchor_times=torch.tensor([-200.0, -200.0]), anchor_valid=torch.ones(2, dtype=torch.bool))
    anc_far = dict(anc_near, anchor_times=torch.tensor([-2000.0, -2000.0]))
    with torch.no_grad():
        o1 = enc(q, f, m, tm, 4.0, boxes=b, anchor=anc_near)
        o2 = enc(q, f, m, tm, 4.0, boxes=b, anchor=anc_far)
    torch.testing.assert_close(o1, o2, atol=1e-6, rtol=1e-6)


def test_p0_stage_a_occ_masking_birth_score_gate_and_coarse_detach():
    """Root Cause #3: occlusion drops active current dets, low-score never births, coarse detaches b_eff."""
    # 1. Coarse loss must have ZERO gradient into birth_logits; BIRTH_BALANCED_TERMS weights pos/neg 0.5/0.5.
    a = torch.randn(3, 2, requires_grad=True)
    c = torch.randn(3, 2, requires_grad=True)
    b = torch.randn(3, requires_grad=True)
    m = torch.randn(2, requires_grad=True)
    crit = StrataMOTCriterion(dict(BIRTH_ALIGN_SCORE=True, BIRTH_BALANCED_TERMS=True, NEWBORN_THRESH=0.6))
    rec = crit(
        dict(assoc_logits=a, coarse_logits=c, birth_logits=b, miss_logits=m),
        det_ids=torch.tensor([1, 99, -1]),
        track_gt_ids=torch.tensor([1, 2]),
        det_scores=torch.tensor([0.9, 0.9, 0.9]),
    )
    g_b_coarse = torch.autograd.grad(rec["loss_coarse"], b, allow_unused=True)[0]
    assert g_b_coarse is None or float(g_b_coarse.abs().max()) == 0.0
    # When there are only negatives (no birth_pos), balanced birth_loss == 0.5 * birth_neg_loss (not 1.0x!).
    rec_neg_only = crit(
        dict(assoc_logits=a, coarse_logits=c, birth_logits=b, miss_logits=m),
        det_ids=torch.tensor([1, 2, -1]),
        track_gt_ids=torch.tensor([1, 2]),
        det_scores=torch.tensor([0.9, 0.9, 0.9]),
    )
    torch.testing.assert_close(rec_neg_only["loss_birth"], 0.5 * rec_neg_only["loss_birth_neg"], atol=1e-6, rtol=1e-6)

    # 2. Low-score detections cannot birth a new track in rollout_decoupled_memory, but CAN match an active track!
    cfg = _small_cfg(NEWBORN_THRESH=0.6, BIRTH_ALIGN_SCORE=True, PARALLEL_BIRTH_ALIGN_SCORE=True)
    model = StrataMOT(config=cfg, hidden_dim=32).eval()
    traj = dict(
        num_groups=1, num_bg=1, num_u=2,
        track_b=torch.zeros(2, dtype=torch.long),
        track_bg=torch.zeros(2, dtype=torch.long),
        track_gt=torch.tensor([10, 20], dtype=torch.long),
        obs_valid=torch.ones(2, 4, dtype=torch.bool),
        obs_feat=torch.randn(2, 4, 32),
        obs_box=torch.rand(2, 4, 4).clamp(0.1, 0.8),
        # Track 0: high score at t=0 (births!), low score 0.4 at t=1 (continues matching!)
        # Track 1: low score 0.4 at t=0..1 (never births until t=2 where score=0.9!)
        obs_score=torch.tensor([[0.9, 0.4, 0.8, 0.9], [0.4, 0.4, 0.9, 0.9]]),
        obs_max_iou=torch.zeros(2, 4),
        frame_times=torch.arange(4, dtype=torch.float32)[None].expand(2, 4),
    )
    with torch.no_grad():
        snaps, _ = rollout_decoupled_memory(model, traj, cfg, return_packed=False)
    assert snaps[1]["track_gt"].tolist() == [10]  # Track 1 was NOT born at t=0!
    assert snaps[2]["track_gt"].tolist() == [10]  # Track 0 matched at t=1 despite score=0.4!
    assert snaps[3]["track_gt"].tolist() == [10, 20]  # Track 1 finally born at t=2 (score=0.9)!

    # 3. Simulated occlusion on already-born track populates dropped_dets_bgt for current-frame miss supervision.
    sel_bt = [[dict(features=torch.randn(2, 8), boxes=torch.tensor([[0.2, 0.2, 0.1, 0.1], [0.8, 0.8, 0.1, 0.1]]),
                    scores=torch.tensor([0.9, 0.9])) for _ in range(4)]]
    ids_bt = [[torch.tensor([1, 2], dtype=torch.long) for _ in range(4)]]
    iou_bt = [[torch.zeros(2) for _ in range(4)]]
    ft_bt = [[0.0, 1.0, 2.0, 3.0]]
    traj_occ = build_perturbed_trajectory_groups(
        sel_bt, ids_bt, iou_bt, ft_bt,
        dict(AUG_NUM_GROUPS=2, AUG_TRAJECTORY_OCCLUSION_PROB=1.0, OBSERVATION_DROPOUT=0.0,
             BIRTH_DROP_TRACK_PROB=0.0, OVERLAP_SWITCH_PROB=0.0),
    )
    assert len(traj_occ["dropped_dets_bgt"]) > 0


@pytest.mark.parametrize("batch_history", [False, True])
def test_stage_b_clean_gate_box_preserves_motion_grad_and_detaches_at_tbptt(batch_history):
    """Root Cause #6: Stage B TrackMemory._buf_boxes must preserve CLEAN_GATE_BOX gradients until detach_()."""
    torch.manual_seed(17)
    cfg = _small_cfg(CLEAN_RESIDUAL_GATE=True, CLEAN_GATE_BOX=True)
    model = StrataMOT(config=cfg, hidden_dim=32).train()
    with torch.no_grad():
        model.clean_write_gate[-1].bias.fill_(0.0)
    mem = TrackMemory(32, history_length=6, max_age=10)
    updater = TrackUpdater(min_birth_score=0.5, velocity_ema=0.6)

    f0 = torch.randn(2, 32)
    b0 = torch.tensor([[0.2, 0.2, 0.1, 0.2], [0.7, 0.7, 0.1, 0.2]])
    s0 = torch.tensor([0.9, 0.9])
    o0 = model(f0, b0, s0, mem.as_dict(0.0))
    updater(mem, model, o0, f0, b0, s0, 0.0,
            assignment={"matches": torch.empty(0, 2, dtype=torch.long), "births": torch.tensor([0, 1])},
            batch_history=batch_history)

    # Match at t=1 with a displaced box so eff_box = pred + alpha * (b - pred) depends strongly on alpha.
    b1 = torch.tensor([[0.35, 0.30, 0.11, 0.21], [0.55, 0.60, 0.11, 0.21]])
    o1 = model(f0, b1, s0, mem.as_dict(1.0))
    updater(mem, model, o1, f0, b1, s0, 1.0,
            assignment={"matches": torch.tensor([[0, 0], [1, 1]]), "births": torch.empty(0, dtype=torch.long)},
            batch_history=batch_history)

    hist2 = mem.as_dict(2.0)
    assert hist2["boxes"].requires_grad
    o2 = model(f0, b1, s0, hist2)
    # Backprop ONLY through motion_boxes (pure box path -> clean_write_gate)!
    o2["motion_boxes"].square().mean().backward()
    g_bias = model.clean_write_gate[-1].bias.grad
    assert g_bias is not None and torch.isfinite(g_bias).all() and float(g_bias.abs()) > 0.0

    # detach_() truncates BPTT cleanly.
    mem.detach_()
    assert not mem.as_dict(3.0)["boxes"].requires_grad


def test_v1_v2_v4_optimizations_numerical_equivalence():
    """Verify V1 (TrackTemporalEncoder ckpt), V2 (group pack w/ empty streams), V4 (pre-interp 1x1 + GPU BCE)."""
    # V1: TrackTemporalEncoder checkpointing parity
    torch.manual_seed(23)
    enc_ref = TrackTemporalEncoder(hidden_dim=32, num_heads=4, num_layers=2, ffn_dim=64, use_checkpoint=False).train()
    enc_ck = TrackTemporalEncoder(hidden_dim=32, num_heads=4, num_layers=2, ffn_dim=64, use_checkpoint=True).train()
    enc_ck.load_state_dict(enc_ref.state_dict())
    q1 = torch.randn(4, 32, requires_grad=True)
    q2 = q1.detach().clone().requires_grad_(True)
    f = torch.randn(4, 5, 32)
    m = torch.tensor([[False, False, False, True, True], [False, True, True, True, True],
                      [False, False, True, True, True], [False, False, False, False, False]])
    tm = torch.arange(5, dtype=torch.float32)[None].expand(4, 5)
    b = torch.rand(4, 5, 4).clamp(0.1, 0.8)
    qual = torch.rand(4, 5, 5).clamp(0.1, 1.0)
    y1 = enc_ref(q1, f, m, tm, 5.0, boxes=b, qualities=qual)
    y2 = enc_ck(q2, f, m, tm, 5.0, boxes=b, qualities=qual)
    torch.testing.assert_close(y1, y2, atol=1e-6, rtol=1e-6)
    y1.square().mean().backward()
    y2.square().mean().backward()
    torch.testing.assert_close(q1.grad, q2.grad, atol=1e-5, rtol=1e-5)
    for (n1, p1), (_, p2) in zip(enc_ref.named_parameters(), enc_ck.named_parameters()):
        if p1.grad is not None:
            torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-5, msg=f"grad mismatch on {n1}")

    # V2: forward_batched_frames with empty streams (count == 0) must be NaN-free and match forward()!
    torch.manual_seed(31)
    model = StrataMOT(config=_small_cfg(), hidden_dim=32).eval()
    mem = TrackMemory(32, history_length=6, max_age=10)
    for tid in range(1, 3):
        r = TrackRecord(tid, tid, torch.randn(32), torch.zeros(2), 1.0,
                        [torch.randn(32)], [torch.tensor([0.2 * tid, 0.5, 0.1, 0.2])], [1.0], [torch.rand(5).clamp(0.1, 1.0)])
        r.init_buffers(6)
        mem.records.append(r)
    h = mem.as_dict(2.0)
    f_d = torch.randn(3, 32)
    b_d = torch.rand(3, 4).clamp(0.1, 0.8)
    s_d = torch.full((3,), 0.9)
    with torch.no_grad():
        o_single = model(f_d, b_d, s_d, h)
        h_bat = dict(h, current_time=torch.full((2,), 2.0))
        o_bat = model.forward_batched_frames(f_d, b_d, s_d, h_bat, det_counts=[0, 3, 0], track_counts=[0, 2, 0])
    assert torch.isfinite(o_bat["birth_logits"]).all() and torch.isfinite(o_bat["miss_logits"]).all()
    torch.testing.assert_close(o_bat["assoc_pad"][1, :3, :2], o_single["assoc_logits"], atol=1e-5, rtol=1e-5)

    # V4a: SemanticGatedMultiScaleFusion pre-interpolate 1x1 conv matches post-interpolate true-suppression ref!
    torch.manual_seed(37)
    fpn = SemanticGatedMultiScaleFusion((16, 32, 64), out_dim=16).eval()
    c3, c4, c5 = torch.randn(2, 16, 16, 20), torch.randn(2, 32, 8, 10), torch.randn(2, 64, 4, 5)
    with torch.no_grad():
        out_fast, gate_fast = fpn([c3, c4, c5], return_gate=True)
        proj = [p(x) for p, x in zip(fpn.projs, [c3, c4, c5])]
        hw = proj[0].shape[-2:]
        p4 = F.interpolate(proj[1], size=hw, mode="bilinear", align_corners=False)
        p5 = F.interpolate(proj[2], size=hw, mode="bilinear", align_corners=False)
        g_ref = fpn.gates[0](p4) * fpn.gates[1](p5)
        out_ref = fpn.smooth((proj[0] + p4 + p5) * g_ref)
    torch.testing.assert_close(out_fast, out_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(gate_fast, g_ref.float().mean(dim=1), atol=1e-5, rtol=1e-5)

    # V4b: GPU-vectorized stride-8 gate_foreground_bce_loss matches explicit pixel loop reference!
    gate = torch.rand(2, 16, 20).clamp(0.1, 0.9)
    boxes_l = [torch.tensor([[0.5, 0.5, 0.25, 0.3], [0.2, 0.3, 0.1, 0.15]]),
               torch.tensor([[0.75, 0.6, 0.2, 0.25]])]
    vhw_l = [(120, 152), (128, 160)]
    loss_vec = gate_foreground_bce_loss(gate, boxes_l, vhw_l, (128, 160), stride=8.0)
    ref_losses = []
    for b_i in range(2):
        vh, vw = vhw_l[b_i]
        sx, sy = min(20.0, vw / 8.0), min(16.0, vh / 8.0)
        vfh, vfw = max(1, min(16, math.ceil(sy))), max(1, min(20, math.ceil(sx)))
        mask = torch.zeros((vfh, vfw), dtype=torch.bool)
        for cx, cy, bw, bh in boxes_l[b_i].tolist():
            x1, y1 = max(0, int(math.floor((cx - 0.5 * bw) * sx))), max(0, int(math.floor((cy - 0.5 * bh) * sy)))
            x2, y2 = min(vfw, int(math.floor((cx + 0.5 * bw) * sx)) + 1), min(vfh, int(math.floor((cy + 0.5 * bh) * sy)) + 1)
            mask[y1:y2, x1:x2] = True
        g_b = gate[b_i, :vfh, :vfw]
        ref_losses.append(0.5 * (-torch.log(g_b[mask]).mean() - torch.log(1.0 - g_b[~mask]).mean()))
    torch.testing.assert_close(loss_vec, torch.stack(ref_losses).mean(), atol=1e-6, rtol=1e-6)


def test_p0_1_dropped_dets_skips_unborn_and_expired_tracks():
    """P0-1: dropped_dets_bgt must NEVER mask detections of unborn low-score or expired tracks."""
    # Track 1 has low score (0.3 <= 0.6) at t=0,1,2 -> never births -> occluded dets must NOT be masked!
    # Track 2 births at t=0 (score 0.9), is occluded at t=1..4 with max_age=2 -> t=1,2 active (masked), t=3,4 expired (NOT masked)!
    sel_bt = [[
        dict(features=torch.randn(2, 8), boxes=torch.tensor([[0.2, 0.2, 0.1, 0.1], [0.8, 0.8, 0.1, 0.1]]),
             scores=torch.tensor([0.3, 0.9]))
        for _ in range(6)
    ]]
    ids_bt = [[torch.tensor([1, 2], dtype=torch.long) for _ in range(6)]]
    iou_bt = [[torch.zeros(2) for _ in range(6)]]
    ft_bt = [[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]]

    # Force occlusion span starting at t=1 with high prob; check invariants across 30 groups.
    traj = build_perturbed_trajectory_groups(
        sel_bt, ids_bt, iou_bt, ft_bt,
        dict(
            AUG_NUM_GROUPS=30, AUG_TRAJECTORY_OCCLUSION_PROB=1.0, PARALLEL_OCCLUSION_MAX_SPAN=4,
            OBSERVATION_DROPOUT=0.0, BIRTH_DROP_TRACK_PROB=0.0, OVERLAP_SWITCH_PROB=0.0,
            BIRTH_ALIGN_SCORE=True, PARALLEL_BIRTH_ALIGN_SCORE=True, NEWBORN_THRESH=0.6,
            MISS_TOLERANCE=3,  # active_max_age = 2
        ),
        rng=random.Random(42),
    )
    for (bg, t), drop_set in traj["dropped_dets_bgt"].items():
        # Detection index 0 (unborn Track 1 with score 0.3) must NEVER appear in dropped_dets_bgt!
        assert 0 not in drop_set, f"Unborn low-score track detection masked at {(bg, t)}"
    # Verify exact active-window consistency against rollout_decoupled_memory for every (bg, t).
    model = StrataMOT(config=_small_cfg(MISS_TOLERANCE=3, NEWBORN_THRESH=0.6), hidden_dim=32).eval()
    traj_32 = dict(traj, obs_feat=torch.randn(*traj["obs_feat"].shape[:2], 32))
    with torch.no_grad():
        snaps, _ = rollout_decoupled_memory(model, traj_32, dict(MISS_TOLERANCE=3, NEWBORN_THRESH=0.6, BIRTH_ALIGN_SCORE=True, PARALLEL_BIRTH_ALIGN_SCORE=True))
    for (bg, t), drop_set in traj["dropped_dets_bgt"].items():
        assert 1 in drop_set
        snap = snaps[t]
        assert snap is not None
        active_in_bg = snap["track_gt"][snap["track_bg"] == bg].tolist()
        assert 2 in active_in_bg, f"Expired track 2 was masked at (bg={bg}, t={t}) despite not being active!"


def test_p0_2_p0_3_2d_velocity_no_wh_collapse_and_gate_protected_second_obs():
    """P0-2 & P0-3: 2D center velocity prevents (w,h) collapse over long gaps and gate protects obs #2."""
    torch.manual_seed(55)
    cfg = _small_cfg(CLEAN_RESIDUAL_GATE=True, CLEAN_GATE_BOX=True, MOTION_DAMPING="none")
    model = StrataMOT(config=cfg, hidden_dim=32).eval()
    with torch.no_grad():
        model.clean_write_gate[-1].weight.zero_()
        model.clean_write_gate[-1].bias.fill_(-10.0)  # alpha ~ 4.5e-5 (strongly closed)

    mem = TrackMemory(32, history_length=6, max_age=50)
    updater = TrackUpdater(min_birth_score=0.5, velocity_ema=0.6)
    f0 = torch.randn(1, 32)
    b0 = torch.tensor([[0.20, 0.20, 0.10, 0.20]])
    s0 = torch.tensor([0.9])
    # Birth at t=0
    updater(mem, model, model(f0, b0, s0, mem.as_dict(0.0)), f0, b0, s0, 0.0,
            assignment={"matches": torch.empty(0, 2, dtype=torch.long), "births": torch.tensor([0])})
    # Observation #2 (obs_count == 1 -> previously unprotected!) has a huge jump + shrinking box!
    b1 = torch.tensor([[0.90, 0.90, 0.02, 0.04]])
    updater(mem, model, model(f0, b1, s0, mem.as_dict(1.0)), f0, b1, s0, 1.0,
            assignment={"matches": torch.tensor([[0, 0]]), "births": torch.empty(0, dtype=torch.long)})
    # Velocity must be 2D AND suppressed by write_alpha (~4.5e-5 * 0.7 << 0.01)!
    assert mem.records[0].velocity.shape == (2,)
    assert float(mem.records[0].velocity.abs().max().item()) < 1e-3

    # Over a huge gap dt=30, box width/height MUST stay positive and close to last (w, h) — zero linear collapse!
    with torch.no_grad():
        out_far = model(f0, b0, s0, mem.as_dict(31.0))
    pred_wh = out_far["motion_boxes"][0, 2:]
    assert (pred_wh > 0.05).all(), f"Box (w,h) collapsed over gap=30: {pred_wh}"


def test_p0_4_crisp_l2_features_and_log_alpha_attention_suppression_grad():
    """P0-4: L2 stores crisp raw features, suppresses low-alpha slots via log(alpha), and backprops into clean_write_gate."""
    torch.manual_seed(61)
    cfg = _small_cfg(CLEAN_RESIDUAL_GATE=True, CLEAN_GATE_BOX=False)
    model = StrataMOT(config=cfg, hidden_dim=32).train()
    with torch.no_grad():
        model.clean_write_gate[-1].bias.fill_(0.0)

    mem = TrackMemory(32, history_length=6, max_age=20)
    updater = TrackUpdater(min_birth_score=0.5, velocity_ema=0.6)
    f0, f1 = torch.randn(1, 32), torch.randn(1, 32)
    b0 = torch.tensor([[0.3, 0.3, 0.1, 0.2]])
    s0 = torch.tensor([0.9])
    updater(mem, model, model(f0, b0, s0, mem.as_dict(0.0)), f0, b0, s0, 0.0,
            assignment={"matches": torch.empty(0, 2, dtype=torch.long), "births": torch.tensor([0])})
    updater(mem, model, model(f1, b0, s0, mem.as_dict(1.0)), f1, b0, s0, 1.0,
            assignment={"matches": torch.tensor([[0, 0]]), "births": torch.empty(0, dtype=torch.long)})
    # Crisp raw f1 stored without EMA smearing; col 4 carries live write_alpha grad!
    torch.testing.assert_close(mem.records[0].features[-1], f1[0], atol=1e-6, rtol=1e-6)
    hist2 = mem.as_dict(2.0)
    assert hist2["qualities"].requires_grad
    # Detach query & boxes so gradient into clean_write_gate can ONLY come through L2 log(alpha) + quality_bias!
    hist2_only_q = dict(hist2, queries=hist2["queries"].detach(), boxes=hist2["boxes"].detach())
    out2 = model(f0, b0, s0, hist2_only_q)
    a = out2["assoc_logits"]
    a[torch.isfinite(a)].square().mean().backward()
    assert model.clean_write_gate[-1].bias.grad is not None
    assert float(model.clean_write_gate[-1].bias.grad.abs()) > 0.0


def test_gate2_segment_attention_null_sink_and_pair_hist_match_energy():
    """Gate-2: segment_attention null sink avoids zero-sum pollution and receives finite gradients."""
    from models.stratamot.relational_layer import segment_attention

    torch.manual_seed(71)
    vals = torch.randn(4, 2, 8, requires_grad=True)
    # Very negative edge logits -> null_logit absorbs almost all softmax mass, shrinking output near 0!
    logits_bad = torch.full((4, 2), -10.0, requires_grad=True)
    indices = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    null_logit = torch.zeros(2, requires_grad=True)

    out_with_null = segment_attention(vals, logits_bad, indices, count=3, null_logit=null_logit)
    out_no_null = segment_attention(vals, logits_bad, indices, count=3, null_logit=None)
    assert float(out_with_null[:2].abs().max().item()) < 1e-3
    assert float(out_no_null[:2].abs().max().item()) > 0.1
    assert torch.equal(out_with_null[2], torch.zeros(2, 8))

    out_with_null.square().sum().backward()
    assert null_logit.grad is not None and torch.isfinite(null_logit.grad).all()
    assert float(null_logit.grad.abs().max()) > 0.0


def test_gate2_l3_horizontal_flip_invariance_and_true_bg_suppression():
    """Gate-2 L3: Horizontal-Strip pooling is exact flip-invariant and gate=0 zeroes background features."""
    torch.manual_seed(81)
    head = PureVisualAppearanceHead(out_dim=64, fpn_dim=32, c3_dim=16, c4_dim=32, c5_dim=64).eval()
    fpn_map = torch.randn(1, 32, 16, 24)
    fpn_flip = torch.flip(fpn_map, dims=[-1])
    box = torch.tensor([[0.35, 0.50, 0.20, 0.40]])
    box_flip = torch.tensor([[1.0 - 0.35, 0.50, 0.20, 0.40]])
    with torch.no_grad():
        emb = head.forward_from_fpn(fpn_map, box, valid_hw=(128, 192), padded_hw=(128, 192))
        emb_flip = head.forward_from_fpn(fpn_flip, box_flip, valid_hw=(128, 192), padded_hw=(128, 192))
    assert float((emb * emb_flip).sum().item()) > 0.9999

    # True background suppression: when gate -> 0, fused map before smooth is ~0 (not leaking C3/C4/C5)!
    fusion = SemanticGatedMultiScaleFusion((16, 32, 64), out_dim=16).eval()
    with torch.no_grad():
        for g in fusion.gates:
            g[0].weight.zero_()
            g[0].bias.fill_(-30.0)
        out_bg, g_map = fusion([torch.randn(1, 16, 8, 8) * 10, torch.randn(1, 32, 4, 4) * 10,
                                torch.randn(1, 64, 2, 2) * 10], return_gate=True)
    assert float(g_map.max().item()) < 1e-6
    assert float(out_bg.abs().max().item()) < 1e-5


def test_gate2_dormant_bank_hungarian_diverse_prototypes_and_sparse_guard():
    """Gate-2 L3 Bank: diverse prototypes (<=3), Hungarian conflict resolution, twin guard, and sparse-frame guard."""
    from models.stratamot.dual_memory import DualTimescaleIdentityBank, IdentityEntry

    # 1. Diverse prototype accumulation capped at max_prototypes=3 via bank.step().
    bank = DualTimescaleIdentityBank(
        cos_thresh=0.60, zscore_thresh=1.0, min_margin=0.03,
        min_clean_obs=1, max_dormant_age=100, max_prototypes=3, use_roi_reid=False,
    )
    mem_div = TrackMemory(4, history_length=4, max_age=10)
    r1 = TrackRecord(1, -1, torch.zeros(4), torch.zeros(2), 1.0)
    r1.init_buffers(4)
    mem_div.records.append(r1)
    vecs = [
        F.normalize(torch.tensor([1.0, 0.0, 0.0, 0.0]), dim=0),
        F.normalize(torch.tensor([0.0, 1.0, 0.0, 0.0]), dim=0),
        F.normalize(torch.tensor([0.0, 0.0, 1.0, 0.0]), dim=0),
        F.normalize(torch.tensor([0.0, 0.0, 0.0, 1.0]), dim=0),
    ]
    for step_t, vec in enumerate(vecs, 1):
        prev = bank.snapshot_before_step(mem_div)
        bank.step(
            memory=mem_div, prev_records=prev, ids=torch.tensor([1]),
            id_feats=vec[None], det_scores=torch.tensor([0.95]),
            max_other_iou=[0.0], birth_indices=[], frame_idx=float(step_t),
        )
    assert len(bank.active_entries[1].diverse_protos) == 3

    # 2a. Global Hungarian beats greedy trap (max-edge greedy takes b0->d0=0.996 & drops b1; Hungarian recovers both=1.812).
    bank2 = DualTimescaleIdentityBank(
        cos_thresh=0.70, zscore_thresh=-10.0, min_margin=0.0, min_clean_obs=1,
        max_dormant_age=100, use_roi_reid=False,
    )
    d0 = torch.tensor([math.cos(math.radians(30)), math.sin(math.radians(30)), 0.0, 0.0])
    d1 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    bank2.dormant_pool[10] = IdentityEntry(track_id=10, ema_proto=d0, recent_proto=d0, clean_count=5, last_time=1.0)
    bank2.dormant_pool[20] = IdentityEntry(track_id=20, ema_proto=d1, recent_proto=d1, clean_count=5, last_time=1.0)
    mem = TrackMemory(4, history_length=4, max_age=10)
    for tid in (100, 101):
        r = TrackRecord(tid, -1, torch.zeros(4), torch.zeros(2), 5.0)
        r.init_buffers(4)
        mem.records.append(r)
    b0_vec = torch.tensor([math.cos(math.radians(25)), math.sin(math.radians(25)), 0.0, 0.0])
    b1_vec = torch.tensor([math.cos(math.radians(55)), math.sin(math.radians(55)), 0.0, 0.0])
    ids_out = bank2.step(
        memory=mem, prev_records={}, ids=torch.tensor([100, 101]),
        id_feats=torch.stack((b0_vec, b1_vec)), det_scores=torch.tensor([0.9, 0.9]),
        max_other_iou=[0.0, 0.0], birth_indices=[0, 1], frame_idx=5.0,
    )
    assert ids_out.tolist() == [20, 10]

    # 2b. Margin guard rejects genuinely ambiguous single birth, while allowing decisively resolved multi-birth.
    bank2b = DualTimescaleIdentityBank(
        cos_thresh=0.70, zscore_thresh=-10.0, min_margin=0.03, min_clean_obs=1,
        max_dormant_age=100, use_roi_reid=False,
    )
    d0_60 = torch.tensor([math.cos(math.radians(60)), math.sin(math.radians(60)), 0.0, 0.0])
    bank2b.dormant_pool[10] = IdentityEntry(track_id=10, ema_proto=d0_60, recent_proto=d0_60, clean_count=5, last_time=1.0)
    bank2b.dormant_pool[20] = IdentityEntry(track_id=20, ema_proto=d1, recent_proto=d1, clean_count=5, last_time=1.0)
    mem2b = TrackMemory(4, history_length=4, max_age=10)
    for tid in (100, 101):
        r = TrackRecord(tid, -1, torch.zeros(4), torch.zeros(2), 5.0)
        r.init_buffers(4)
        mem2b.records.append(r)
    b0_32 = torch.tensor([math.cos(math.radians(32)), math.sin(math.radians(32)), 0.0, 0.0])
    b1_65 = torch.tensor([math.cos(math.radians(65)), math.sin(math.radians(65)), 0.0, 0.0])
    ids_2b = bank2b.step(
        memory=mem2b, prev_records={}, ids=torch.tensor([100, 101]),
        id_feats=torch.stack((b0_32, b1_65)), det_scores=torch.tensor([0.9, 0.9]),
        max_other_iou=[0.0, 0.0], birth_indices=[0, 1], frame_idx=5.0,
    )
    assert ids_2b.tolist() == [20, 10]

    # 3. Sparse-frame guard: when <2 active entries exist & zscore enabled, eff_cos_thresh tightens by +0.05!
    bank3 = DualTimescaleIdentityBank(
        cos_thresh=0.60, zscore_thresh=1.0, min_margin=0.0, min_clean_obs=1,
        max_dormant_age=100, use_roi_reid=False,
    )
    bank3.dormant_pool[10] = IdentityEntry(track_id=10, ema_proto=d1, recent_proto=d1, clean_count=5, last_time=1.0)
    mem3 = TrackMemory(4, history_length=4, max_age=10)
    r3 = TrackRecord(100, -1, torch.zeros(4), torch.zeros(2), 5.0)
    r3.init_buffers(4)
    mem3.records.append(r3)
    # Cosine similarity = 0.62 -> passes 0.60, but fails tightened sparse threshold 0.65!
    weak_vec = F.normalize(torch.tensor([0.62, math.sqrt(1.0 - 0.62 ** 2), 0.0, 0.0]), dim=0)
    ids_sparse = bank3.step(
        memory=mem3, prev_records={}, ids=torch.tensor([100]),
        id_feats=weak_vec[None], det_scores=torch.tensor([0.9]),
        max_other_iou=[0.0], birth_indices=[0], frame_idx=5.0,
    )
    assert ids_sparse.tolist() == [100]


def test_unified_criterion_ssot_and_clean_only_reid_no_dirty_fallback():
    """Unified StrataMOTCriterion: unmatched_coarse lives in loss_coarse (not loss_unmatched) and ReID never uses dirty boxes."""
    a = torch.randn(3, 2, requires_grad=True)
    c = torch.randn(3, 2, requires_grad=True)
    b = torch.randn(3, requires_grad=True)
    m = torch.randn(2, requires_grad=True)
    crit = StrataMOTCriterion(dict(COARSE_LOSS_WEIGHT=0.1, UNMATCHED_LOSS_WEIGHT=0.2))
    rec = crit(
        dict(assoc_logits=a, coarse_logits=c, birth_logits=b, miss_logits=m),
        det_ids=torch.tensor([1, 2, -1]),
        track_gt_ids=torch.tensor([1, 2]),
        det_scores=torch.tensor([0.9, 0.9, 0.9]),
    )
    # loss_unmatched depends ONLY on final assoc_logits, NOT coarse_logits!
    g_c_from_unm = torch.autograd.grad(rec["loss_unmatched"], c, allow_unused=True)[0]
    assert g_c_from_unm is None or float(g_c_from_unm.abs().max()) == 0.0
    # loss_coarse includes unmatched_coarse!
    g_c_from_coarse = torch.autograd.grad(rec["loss_coarse"], c, allow_unused=True)[0]
    assert g_c_from_coarse is not None and float(g_c_from_coarse[2].abs().max()) > 0.0

    # compute_reid_loss returns None (no dirty fallback) when clean_by_b is empty!
    reid_loss, reid_stats = crit.compute_reid_loss([([], [])], galleries_by_b=None, fg_bce_losses=[])
    assert reid_loss is None and reid_stats == {}


def test_stage_a_and_stage_b_end_to_end_with_roi_reid_c345_and_context_gallery():
    """Exercise full USE_ROI_REID=True + ROI_REID_USE_CONTEXT=True in BOTH Stage A and Stage B."""
    from tools.stratamot.engine import compute_clip

    class _DetC345(nn.Module):
        def __init__(self, dim=16):
            super().__init__()
            self.layer2 = nn.Conv2d(3, 512, 3, stride=2, padding=1)
            self.layer3 = nn.Conv2d(512, 1024, 3, stride=2, padding=1)
            self.layer4 = nn.Conv2d(1024, 2048, 3, stride=2, padding=1)
            self.backbone = nn.ModuleList([nn.Module()])
            self.backbone[0].body = nn.Module()
            self.backbone[0].body.layer2 = self.layer2
            self.backbone[0].body.layer3 = self.layer3
            self.backbone[0].body.layer4 = self.layer4
            self.proj = nn.Linear(2048, dim)
            self.class_embed = nn.ModuleList([nn.Linear(dim, 1)])

        def forward(self, samples: NestedTensor):
            c3 = self.layer2(samples.tensors)
            c4 = self.layer3(c3)
            c5 = self.layer4(c4)
            pooled = self.proj(c5.mean(dim=(-2, -1)))
            bsz = pooled.shape[0]
            q = torch.stack((pooled, -pooled), dim=1)
            logits = torch.tensor([[[2.5], [2.5]]], device=pooled.device).expand(bsz, -1, -1)
            boxes = torch.tensor([[[0.25, 0.30, 0.20, 0.30], [0.75, 0.70, 0.20, 0.30]]],
                                 device=pooled.device).expand(bsz, -1, -1)
            return {"outputs": q, "pred_logits": logits, "pred_boxes": boxes}

    class _Crit(nn.Module):
        weight_dict = {"loss_ce": 1.0}

        def matcher(self, raw, targets):
            return [(torch.arange(len(t["boxes"])), torch.arange(len(t["boxes"]))) for t in targets]

        def forward(self, raw, targets, batch_len=1):
            return {"loss_ce": raw["outputs"].square().mean()}, self.matcher(raw, targets)

    cfg = _small_cfg(
        DETR_HIDDEN_DIM=16, DETR_NUM_HEADS=4, DETR_DIM_FEEDFORWARD=32,
        NUM_ID_DECODER_LAYERS=1, TEMPORAL_LAYERS=1,
        USE_ROI_REID=True, ROI_REID_FPN_DIM=16, ROI_REID_CKPT=True,
        ROI_REID_LOSS_WEIGHT=0.2, ROI_REID_FG_BCE_WEIGHT=0.1, ROI_REID_USE_CONTEXT=True,
        QUERY_SUPCON_WEIGHT=0.2, QUERY_SUPCON_USE_CONTEXT=True,
        DETR_NUM_TRAIN_FRAMES=2, AUG_NUM_GROUPS=2, CONTEXT_FRAMES=2, TBPTT_STEPS=4,
    )
    torch.manual_seed(91)
    model = StrataMOT(detector=_DetC345(16), config=cfg, hidden_dim=16).train()
    imgs = torch.randn(1, 6, 3, 16, 16)
    masks = torch.zeros(1, 6, 16, 16, dtype=torch.bool)
    anns = [[{
        "bbox": torch.tensor([[0.25, 0.30, 0.20, 0.30], [0.75, 0.70, 0.20, 0.30]]),
        "category": torch.tensor([0, 0], dtype=torch.long),
        "id": torch.tensor([1, 2], dtype=torch.long),
    } for _ in range(6)]]
    metas = [[{"frame_idx": t + 1, "is_static": False} for t in range(6)]]
    batch = {"images": NestedTensor(imgs, masks), "annotations": anns, "metas": metas}

    # Stage A parallel with batched C3/C4/C5 RoI-ReID + context gallery + FG-BCE + QSC
    loss_a, m_a = compute_clip_parallel(model, batch, _Crit(), StrataMOTCriterion(cfg), cfg, epoch=0, run_diagnostics=False)
    assert torch.isfinite(loss_a) and m_a.get("loss_reid", 0.0) > 0.0 and m_a.get("loss_fg_bce", 0.0) > 0.0
    model.zero_grad(set_to_none=True)
    loss_a.backward()
    assert model.appearance.gated_c345.projs[2][0].weight.grad is not None  # C5 grad alive!
    assert float(model.appearance.gated_c345.projs[2][0].weight.grad.abs().max()) > 0.0

    # Stage B closed-loop with C3/C4/C5 RoI-ReID + context gallery + FG-BCE + QSC
    loss_b, m_b = compute_clip(model, batch, _Crit(), StrataMOTCriterion(cfg), cfg, epoch=0, start=0, stop=6, run_diagnostics=False)
    assert torch.isfinite(loss_b) and m_b.get("loss_reid", 0.0) > 0.0 and m_b.get("loss_fg_bce", 0.0) > 0.0
    model.zero_grad(set_to_none=True)
    loss_b.backward()
    assert model.appearance.gated_c345.projs[2][0].weight.grad is not None
    assert float(model.appearance.gated_c345.projs[2][0].weight.grad.abs().max()) > 0.0
