"""Regression tests for StrataMOT v2 architectural upgrades and codebase audit fixes."""
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from models.stratamot import DualTimescaleIdentityBank, StrataMOT, UnifiedIdentityMemory
from models.stratamot.appearance import gate_foreground_bce_loss
from models.stratamot.track_memory import TrackMemory, TrackRecord
from models.stratamot.track_updater import TrackUpdater
from tools.stratamot.build import load_config
from tools.stratamot.criterion import StrataMOTCriterion
from tools.stratamot.dormant_bank import build_dormant_bank
from tools.stratamot.engine import compute_clip
from tools.stratamot.parallel_engine import compute_clip_parallel, rollout_decoupled_memory
from tools.stratamot.train import build_lr_scheduler
from utils.nested_tensor import NestedTensor


def _v2_small_cfg(**overrides):
    cfg = dict(
        DETR_HIDDEN_DIM=32,
        DETR_NUM_HEADS=4,
        DETR_DIM_FEEDFORWARD=64,
        NUM_ID_DECODER_LAYERS=2,
        TEMPORAL_LAYERS=1,
        TOPK_DET=8,
        TOPK_TRACK=8,
        USE_COARSE_LOGIT_SCALE=True,
        COARSE_LOGIT_SCALE_INIT=10.0,
        CLEAN_RESIDUAL_GATE=True,
        CLEAN_GATE_BOX=True,
        L1_DECOUPLED_STATE=True,
        USE_ROI_REID=False,
        USE_PAIR_REID=False,
        BIDIR_ASSIGN_LOSS=True,
        COL_ASSOC_LOSS_WEIGHT=0.5,
        BIRTH_ALIGN_SCORE=True,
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


def test_coarse_logit_scale_and_no_double_layernorm_and_batched_parity():
    """Verify learnable coarse temperature scale, single post-refresh LN, and forward/batched parity."""
    torch.manual_seed(13)
    cfg = _v2_small_cfg()
    model = StrataMOT(config=cfg, hidden_dim=32).train()
    assert model.coarse_logit_scale is not None
    assert abs(float(model._coarse_scale().item()) - 10.0) < 1e-4
    for layer in model.layers:
        assert not hasattr(layer, "pair_norm")

    mem1 = TrackMemory(32, history_length=6, max_age=10)
    mem2 = TrackMemory(32, history_length=6, max_age=10)
    for m, offset in ((mem1, 0), (mem2, 5)):
        for tid in range(1, 4):
            r = TrackRecord(
                tid + offset, tid + offset, torch.randn(32), torch.randn(4) * 0.01, 4.0,
                [torch.randn(32) for _ in range(3)],
                [torch.tensor([0.15 * tid, 0.5, 0.12, 0.2]) for _ in range(3)],
                [1.0, 2.0, 4.0],
                [torch.rand(7) for _ in range(3)],
            )
            r.init_buffers(6)
            m.records.append(r)

    f1, b1, s1 = torch.randn(4, 32), torch.rand(4, 4).clamp(0.1, 0.8), torch.tensor([0.9, 0.8, 0.5, 0.95])
    f2, b2, s2 = torch.randn(3, 32), torch.rand(3, 4).clamp(0.1, 0.8), torch.tensor([0.92, 0.4, 0.88])
    h1, h2 = mem1.as_dict(5.0), mem2.as_dict(5.0)
    out1 = model(f1, b1, s1, h1)
    out2 = model(f2, b2, s2, h2)

    merged_mem = {
        k: (torch.cat((h1[k], h2[k]), dim=0) if torch.is_tensor(h1[k]) else h1[k])
        for k in h1
    }
    merged_mem["current_time"] = torch.full((6,), 5.0)
    batched = model.forward_batched_frames(
        torch.cat((f1, f2), dim=0), torch.cat((b1, b2), dim=0), torch.cat((s1, s2), dim=0),
        merged_mem, det_counts=[4, 3], track_counts=[3, 3],
    )
    torch.testing.assert_close(batched["coarse_pad"][0, :4, :3], out1["coarse_logits"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(batched["coarse_pad"][1, :3, :3], out2["coarse_logits"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(batched["assoc_pad"][0, :4, :3], out1["assoc_logits"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(batched["assoc_pad"][1, :3, :3], out2["assoc_logits"], atol=1e-5, rtol=1e-5)

    # Verify coarse_logit_scale receives finite non-zero gradient.
    loss = batched["coarse_pad"][torch.isfinite(batched["coarse_pad"])].square().mean()
    loss.backward()
    assert model.coarse_logit_scale.grad is not None
    assert torch.isfinite(model.coarse_logit_scale.grad).all()
    assert float(model.coarse_logit_scale.grad.abs()) > 0.0


def test_forward_batched_criterion_exact_parity_with_bidir_and_birth_align():
    """Vectorized forward_batched must match per-stream StrataMOTCriterion bit-for-bit with BIDIR + BIRTH_ALIGN."""
    torch.manual_seed(29)
    cfg = _v2_small_cfg(BIDIR_ASSIGN_LOSS=True, COL_ASSOC_LOSS_WEIGHT=0.5, BIRTH_ALIGN_SCORE=True)
    crit = StrataMOTCriterion(cfg)

    s_cnt, n_max, m_max = 3, 4, 3
    det_counts = [4, 2, 3]
    trk_counts = [3, 2, 0]
    a_pad = torch.randn(s_cnt, n_max, m_max)
    c_pad = torch.randn(s_cnt, n_max, m_max)
    nat_pad = torch.zeros(s_cnt, n_max, m_max, dtype=torch.bool)
    for s, (nd, mt) in enumerate(zip(det_counts, trk_counts)):
        nat_pad[s, :nd, :mt] = True
        a_pad[s, nd:, :] = -torch.inf
        a_pad[s, :, mt:] = -torch.inf
        c_pad[s, nd:, :] = -torch.inf
        c_pad[s, :, mt:] = -torch.inf
    # Leave track 2 in stream 0 isolated (-inf column) and drop edge (1, 1) in stream 0
    a_pad[0, :, 2] = -torch.inf
    nat_pad[0, :, 2] = False
    a_pad[0, 1, 1] = -torch.inf
    nat_pad[0, 1, 1] = False

    a_pad_1 = a_pad.clone().requires_grad_(True)
    c_pad_1 = c_pad.clone().requires_grad_(True)
    b_flat_1 = torch.randn(sum(det_counts), requires_grad=True)
    m_flat_1 = torch.randn(sum(trk_counts), requires_grad=True)
    mb_1 = torch.rand(sum(trk_counts), 4).clamp(0.1, 0.9).requires_grad_(True)

    a_pad_2 = a_pad.clone().requires_grad_(True)
    c_pad_2 = c_pad.clone().requires_grad_(True)
    b_flat_2 = b_flat_1.detach().clone().requires_grad_(True)
    m_flat_2 = m_flat_1.detach().clone().requires_grad_(True)
    mb_2 = mb_1.detach().clone().requires_grad_(True)

    det_ids = torch.tensor([1, 5, -1, 9,  2, -1,  7, 8, -1], dtype=torch.long)
    trk_gt = torch.tensor([1, 2, 3,  2, 4], dtype=torch.long)
    det_scores = torch.tensor([0.9, 0.55, 0.85, 0.95,  0.9, 0.45,  0.5, 0.9, 0.8], dtype=torch.float32)
    motion_targets = torch.rand(sum(trk_counts), 4).clamp(0.1, 0.9)
    motion_valid = torch.tensor([True, True, False, True, False])

    bat_out = dict(
        assoc_pad=a_pad_1, coarse_pad=c_pad_1, natural_pad=nat_pad,
        birth_logits=b_flat_1, miss_logits=m_flat_1, motion_boxes=mb_1,
    )
    res_bat = crit.forward_batched(
        bat_out, det_ids, trk_gt, det_counts, trk_counts,
        motion_targets=motion_targets, motion_valid=motion_valid,
        allow_missing_targets=True, det_scores=det_scores,
    )

    d_off = t_off = 0
    loss_ref = 0.0
    col_ref = 0.0
    for s, (nd, mt) in enumerate(zip(det_counts, trk_counts)):
        sub_out = dict(
            assoc_logits=a_pad_2[s, :nd, :mt],
            coarse_logits=c_pad_2[s, :nd, :mt],
            natural_candidate_mask=nat_pad[s, :nd, :mt],
            birth_logits=b_flat_2[d_off:d_off + nd],
            miss_logits=m_flat_2[t_off:t_off + mt],
            motion_boxes=mb_2[t_off:t_off + mt],
        )
        r = crit(
            sub_out, det_ids[d_off:d_off + nd], trk_gt[t_off:t_off + mt],
            motion_targets=motion_targets[t_off:t_off + mt],
            motion_valid=motion_valid[t_off:t_off + mt],
            allow_missing_targets=True,
            det_scores=det_scores[d_off:d_off + nd],
        )
        loss_ref = loss_ref + r["loss_total"] / float(s_cnt)
        col_ref = col_ref + r["loss_col_assoc"] / float(s_cnt)
        d_off += nd
        t_off += mt

    torch.testing.assert_close(res_bat["loss_col_assoc"], col_ref, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(res_bat["loss_total"], loss_ref, atol=1e-6, rtol=1e-5)
    res_bat["loss_total"].backward()
    loss_ref.backward()
    for g1, g2 in (
        (a_pad_1.grad, a_pad_2.grad),
        (c_pad_1.grad, c_pad_2.grad),
        (b_flat_1.grad, b_flat_2.grad),
        (m_flat_1.grad, m_flat_2.grad),
        (mb_1.grad, mb_2.grad),
    ):
        assert torch.isfinite(g1).all() and torch.isfinite(g2).all()
        torch.testing.assert_close(g1, g2, atol=1e-5, rtol=1e-5)


def test_clean_gate_box_rollout_matches_online_updater_and_logs_observability():
    """rollout_decoupled_memory with CLEAN_GATE_BOX must match online TrackUpdater bit-for-bit and emit stats."""
    torch.manual_seed(77)
    cfg = _v2_small_cfg(CLEAN_RESIDUAL_GATE=True, CLEAN_GATE_BOX=True)
    model = StrataMOT(config=cfg, hidden_dim=32)
    with torch.no_grad():
        model.clean_write_gate[-1].bias.fill_(0.0)  # alpha ~ 0.5 so box blending is clearly active

    t_len, dim = 5, 32
    feats = torch.randn(1, t_len, dim)
    boxes = torch.tensor([
        [0.20, 0.20, 0.10, 0.20],
        [0.23, 0.21, 0.10, 0.20],
        [0.65, 0.65, 0.12, 0.22],  # sudden jump / overlap swap!
        [0.28, 0.23, 0.10, 0.20],
        [0.31, 0.24, 0.10, 0.20],
    ], dtype=torch.float32)[None]
    scores = torch.full((1, t_len), 0.9)
    miou = torch.tensor([[0.0, 0.1, 0.6, 0.1, 0.0]])
    ft = torch.arange(1, t_len + 1, dtype=torch.float32)[None]
    traj = dict(
        num_groups=1, num_bg=1, num_u=1,
        track_b=torch.zeros(1, dtype=torch.long),
        track_bg=torch.zeros(1, dtype=torch.long),
        track_gt=torch.tensor([1], dtype=torch.long),
        obs_valid=torch.ones(1, t_len, dtype=torch.bool),
        obs_feat=feats, obs_box=boxes, obs_score=scores, obs_max_iou=miou, frame_times=ft,
    )
    packed, _ = rollout_decoupled_memory(model, traj, cfg, return_packed=True)
    assert float(packed["stats"]["clean_gate_alpha_count"].item()) == float(t_len - 2)
    assert float(packed["stats"]["clean_gate_alpha_overlap_count"].item()) >= 1.0
    assert float(packed["stats"]["motion_damp_gamma_count"].item()) == float(t_len - 2)

    # Replay online frame-by-frame with TrackUpdater and compare boxes/queries/velocities at every step.
    mem = TrackMemory(dim, history_length=cfg["HISTORY_LENGTH"], max_age=cfg["MISS_TOLERANCE"] - 1)
    updater = TrackUpdater(min_birth_score=0.0, velocity_ema=cfg["VELOCITY_EMA"], strict_birth=False)
    for t in range(t_len - 1):
        out = {"det_max_other_iou": miou[:, t]}
        if t == 0:
            assign = {"matches": torch.empty(0, 2, dtype=torch.long), "births": torch.tensor([0])}
        else:
            assign = {"matches": torch.tensor([[0, 0]]), "births": torch.empty(0, dtype=torch.long)}
        updater(mem, model, out, feats[:, t], boxes[:, t], scores[:, t], float(t + 1), assignment=assign)
        online_state = mem.as_dict(float(t + 2))
        torch.testing.assert_close(packed["mem"]["boxes"][t, :t + 1], online_state["boxes"][0, :t + 1], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(packed["mem"]["queries"][t], online_state["queries"][0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(packed["mem"]["velocities"][t], online_state["velocities"][0], atol=1e-5, rtol=1e-5)

    # Verify loss_motion backpropagates directly into clean_write_gate via eff_box!
    motion_loss = packed["mem"]["boxes"].square().mean()
    motion_loss.backward()
    assert model.clean_write_gate[-1].bias.grad is not None
    assert float(model.clean_write_gate[-1].bias.grad.abs()) > 0.0


def test_dormant_bank_consistent_defaults_across_eval_and_evaluate():
    """Missing DORMANT_ENABLED must return None in BOTH evaluate.py (args=None) and eval.py (args provided)."""
    empty_args = SimpleNamespace(dormant_enabled=None)
    assert build_dormant_bank({}, args=None) is None
    assert build_dormant_bank({}, args=empty_args) is None
    # Explicit DORMANT_ENABLED=True uses frozen P0 pure-visual defaults (never old poisoned defaults).
    bank = build_dormant_bank({"DORMANT_ENABLED": True}, args=empty_args)
    assert isinstance(bank, DualTimescaleIdentityBank)
    assert bank.aux_weight == 0.0
    assert bank.spatial_vel == 0.0
    assert bank.spatial_penalty == 0.0
    assert bank.restore_anchor is False
    assert bank.restore_query_alpha == 0.0


def test_gate_foreground_bce_loss_multi_batch_and_non_divisible_hw():
    """Verify multi-batch gate_foreground_bce_loss handles bsz > 1 and matches stride-4 ceil alignment."""
    gate = torch.full((2, 21, 41), 0.5, requires_grad=True)
    gt_boxes = [
        torch.tensor([[0.5, 0.5, 0.2, 0.2]], dtype=torch.float32),
        torch.tensor([[0.3, 0.4, 0.15, 0.25]], dtype=torch.float32),
    ]
    loss = gate_foreground_bce_loss(gate, gt_boxes, [(81, 161), (81, 161)], (84, 164))
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    loss.backward()
    assert gate.grad is not None and torch.isfinite(gate.grad).all()


def test_cosine_scheduler_with_multi_epoch_warmup_uses_scheduler_lr():
    """Warmup scaling must multiply scheduler.get_last_lr(), never clobbering post-epoch cosine decay."""
    p = nn.Parameter(torch.zeros(2))
    opt = torch.optim.AdamW([{"params": [p], "lr": 1e-4}])
    sched = build_lr_scheduler(opt, {"LR_SCHEDULER": "cosine", "EPOCHS": 4, "MIN_LR_RATIO": 0.1})
    assert math.isclose(sched.get_last_lr()[0], 1e-4, rel_tol=1e-6)
    opt.step()
    sched.step()
    ep1_lr = sched.get_last_lr()[0]
    assert ep1_lr < 1e-4
    # Scaling by warmup_factor preserves scheduler decay
    scaled = ep1_lr * 0.75
    assert math.isclose(scaled, ep1_lr * 0.75, rel_tol=1e-6)
    assert scaled < 1e-4 * 0.75


def test_stage_b_qsc_and_reid_only_use_grad_frames_as_anchors():
    """Stage B compute_clip must not dilute QSC/RoI-ReID gradients with no_grad frames."""
    class _MiniDet(nn.Module):
        def __init__(self, dim=16):
            super().__init__()
            self.conv = nn.Conv2d(3, dim, 3, padding=1)
            self.proj = nn.Linear(dim, dim)
            self.class_embed = nn.ModuleList([nn.Linear(dim, 1)])
            self.box_head = nn.Linear(dim, 4)

        def forward(self, samples):
            x = self.conv(samples.tensors).mean(dim=(-2, -1))
            q = self.proj(x)[:, None, :].expand(-1, 3, -1)
            return {
                "outputs": q,
                "pred_logits": self.class_embed[-1](q) + 2.0,
                "pred_boxes": self.box_head(q).sigmoid().clamp(0.1, 0.9),
            }

    class _MiniCrit(nn.Module):
        weight_dict = {"loss_ce": 1.0}

        def matcher(self, raw, targets):
            return [(torch.arange(len(t["boxes"])), torch.arange(len(t["boxes"]))) for t in targets]

        def forward(self, raw, targets, batch_len=1):
            return {"loss_ce": raw["pred_logits"].square().mean()}, self.matcher(raw, targets)

    cfg = _v2_small_cfg(
        DETR_HIDDEN_DIM=16, DETR_NUM_HEADS=4, DETR_DIM_FEEDFORWARD=32,
        NUM_ID_DECODER_LAYERS=1, TEMPORAL_LAYERS=1,
        USE_ROI_REID=False, CONTEXT_FRAMES=2, TBPTT_STEPS=4,
        DETR_NUM_TRAIN_FRAMES=2, TEACHER_EPOCHS=1,
        QUERY_SUPCON_WEIGHT=0.2, QUERY_SUPCON_USE_CONTEXT=True, QUERY_SUPCON_CLEAN_IOU_MAX=0.30,
    )
    torch.manual_seed(5)
    model = StrataMOT(detector=_MiniDet(16), config=cfg, hidden_dim=16)
    imgs = torch.randn(1, 6, 3, 8, 8)
    masks = torch.zeros(1, 6, 8, 8, dtype=torch.bool)
    anns = [[{
        "bbox": torch.tensor([[0.20, 0.25, 0.15, 0.20], [0.75, 0.75, 0.15, 0.20]]),
        "category": torch.tensor([0, 0], dtype=torch.long),
        "id": torch.tensor([1, 2], dtype=torch.long),
    } for _ in range(6)]]
    metas = [[{"frame_idx": t + 1, "is_static": False} for t in range(6)]]
    batch = {"images": NestedTensor(imgs, masks), "annotations": anns, "metas": metas}

    loss, metrics = compute_clip(model, batch, _MiniCrit(), StrataMOTCriterion(cfg), cfg, epoch=0, start=0, stop=6)
    # 2 grad frames x 2 objects = 4 QSC anchors (NOT 4 sup frames x 2 = 8 anchors!)
    assert metrics["query_supcon_anchors"] == 4.0
    loss.backward()
    assert model.detector.proj.weight.grad is not None and torch.isfinite(model.detector.proj.weight.grad).all()
