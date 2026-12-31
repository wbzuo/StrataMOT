"""Unit tests for causal motion damping, clean writeback gate (with box gating), and crowd weighting."""
import pytest
import torch

from models.stratamot.model import StrataMOT
from models.stratamot.track_memory import TrackMemory
from models.stratamot.track_updater import TrackUpdater
from tools.stratamot.build import validate_model_config
from tools.stratamot.criterion import StrataMOTCriterion


def _base_cfg(**overrides):
    cfg = dict(
        DETR_HIDDEN_DIM=32,
        DETR_NUM_HEADS=4,
        DETR_DIM_FEEDFORWARD=64,
        NUM_ID_DECODER_LAYERS=2,
        TEMPORAL_LAYERS=1,
        USE_MOTION=True,
        MOTION_DAMPING="none",
        CLEAN_RESIDUAL_GATE=False,
        USE_ROI_REID=False,
        MEMORY_GEOM=True,
        MEMORY_CLEAN_ANCHOR=True,
        COMP_HEAD=True,
    )
    cfg.update(overrides)
    return cfg


def _make_memory(model, dim=32, n_trk=2):
    mem = TrackMemory(hidden_dim=dim, history_length=8, max_age=20)
    updater = TrackUpdater(min_birth_score=0.5, velocity_ema=0.6)
    feats = torch.randn(n_trk, dim)
    boxes = torch.tensor([[0.25, 0.25, 0.10, 0.10], [0.75, 0.75, 0.10, 0.10]], dtype=torch.float32)[:n_trk]
    scores = torch.full((n_trk,), 0.9)
    hist = mem.as_dict(1.0)
    out = model(feats, boxes, scores, hist)
    assign = {
        "matches": torch.empty((0, 2), dtype=torch.long),
        "births": torch.arange(n_trk, dtype=torch.long),
        "rejects": torch.empty((0,), dtype=torch.long),
        "misses": torch.empty((0,), dtype=torch.long),
    }
    updater(mem, model, out, feats, boxes, scores, 1.0, assignment=assign)
    boxes2 = boxes + torch.tensor([[0.02, 0.01, 0.0, 0.0], [-0.02, -0.01, 0.0, 0.0]])[:n_trk]
    hist2 = mem.as_dict(2.0)
    out2 = model(feats, boxes2, scores, hist2)
    assign2 = {
        "matches": torch.stack((torch.arange(n_trk), torch.arange(n_trk)), dim=1),
        "births": torch.empty((0,), dtype=torch.long),
        "rejects": torch.empty((0,), dtype=torch.long),
        "misses": torch.empty((0,), dtype=torch.long),
    }
    updater(mem, model, out2, feats, boxes2, scores, 2.0, assignment=assign2)
    mem.detach_()
    return mem


def test_causal_motion_has_zero_detection_leakage_and_zero_decoder_grad():
    torch.manual_seed(7)
    cfg = _base_cfg(MOTION_DAMPING="adaptive")
    model = StrataMOT(config=cfg)
    assert model.motion_damp_head is not None
    assert sum(p.numel() for p in model.motion_damp_head.parameters()) == (32 + 4) + 1

    mem = _make_memory(model, dim=32, n_trk=2)
    hist = mem.as_dict(8.0)
    feats = torch.randn(2, 32)
    boxes_a = torch.tensor([[0.30, 0.30, 0.10, 0.10], [0.70, 0.70, 0.10, 0.10]])
    boxes_b = (boxes_a + torch.tensor([0.20, -0.15, 0.0, 0.0])).clamp(0.05, 0.95)
    scores = torch.tensor([0.9, 0.9])

    out_a = model(feats, boxes_a, scores, hist)
    out_b = model(feats, boxes_b, scores, hist)
    assert torch.allclose(out_a["motion_boxes"], out_b["motion_boxes"], atol=1e-6)

    tgt = torch.tensor([[0.32, 0.28, 0.10, 0.10], [0.68, 0.72, 0.10, 0.10]])
    loss_mot = (out_a["motion_boxes"] - tgt).square().mean()
    loss_mot.backward()
    for name, p in model.named_parameters():
        if name.startswith(("layers.", "det_feature.", "det_geometry.", "pair_")):
            assert p.grad is None or float(p.grad.abs().max()) == 0.0, f"Unexpected motion grad on {name}"
    assert model.motion_damp_head.weight.grad is not None and torch.isfinite(model.motion_damp_head.weight.grad).all()
    assert float(model.motion_damp_head.bias.grad.abs()) > 0.0
    assert model.motion_delta.weight.grad is not None and float(model.motion_delta.weight.grad.abs().max()) > 0.0


def test_damped_horizon_exact_boundary_and_stability():
    model = StrataMOT(config=_base_cfg(MOTION_DAMPING="adaptive", MOTION_DAMPING_INIT_BIAS=2.2))
    q = torch.randn(3, 32)
    v = torch.randn(3, 4) * 0.01
    g0 = model._damped_horizon(torch.zeros(3), q, v)
    g1 = model._damped_horizon(torch.ones(3), q, v)
    assert torch.allclose(g0, torch.zeros(3), atol=1e-6)
    assert torch.allclose(g1, torch.ones(3), atol=1e-6)

    for bval in (-10.0, 0.0, 2.2, 10.0):
        with torch.no_grad():
            model.motion_damp_head.bias.fill_(bval)
        g20 = model._damped_horizon(torch.full((3,), 20.0), q, v)
        assert torch.isfinite(g20).all()
        assert (g20 >= 1.0).all() and (g20 <= 20.001).all()
    with torch.no_grad():
        model.motion_damp_head.bias.fill_(0.0)
    g4 = model._damped_horizon(torch.full((3,), 4.0), q, v)
    assert torch.allclose(g4, torch.full((3,), 1.875), atol=1e-5)


def test_clean_residual_gate_blocks_query_feature_velocity_and_box_contamination():
    torch.manual_seed(42)
    cfg = _base_cfg(CLEAN_RESIDUAL_GATE=True, CLEAN_GATE_BOX=True, L1_DECOUPLED_STATE=True)
    model = StrataMOT(config=cfg)
    assert model.clean_write_gate is not None
    assert model.clean_gate_columns == (0, 1, 5, 6)
    assert sum(p.numel() for p in model.clean_write_gate.parameters()) == 4 * (32 // 4) + (32 // 4) + (32 // 4) + 1

    mem = _make_memory(model, dim=32, n_trk=2)
    updater = TrackUpdater(min_birth_score=0.5, velocity_ema=0.6)
    prev_q0 = mem.records[0].query.clone()
    prev_f0 = mem.records[0].features[-1].clone()
    prev_v0 = mem.records[0].velocity.clone()
    prev_b0 = mem.records[0].boxes[-1].clone()
    expected_pred_b0 = prev_b0 + prev_v0 * 1.0

    # Force gate CLOSED (alpha -> 0): L1 query, L2 feature, velocity, AND last_box must resist swap teleportation!
    with torch.no_grad():
        model.clean_write_gate[-1].weight.zero_()
        model.clean_write_gate[-1].bias.fill_(-20.0)
    hist = mem.as_dict(3.0)
    bad_feats = torch.randn(2, 32) * 5.0
    bad_boxes = torch.tensor([[0.80, 0.80, 0.12, 0.12], [0.20, 0.20, 0.12, 0.12]])
    scores = torch.tensor([0.9, 0.9])
    out = model(bad_feats, bad_boxes, scores, hist)
    assign = {
        "matches": torch.tensor([[0, 0], [1, 1]], dtype=torch.long),
        "births": torch.empty((0,), dtype=torch.long),
        "rejects": torch.empty((0,), dtype=torch.long),
        "misses": torch.empty((0,), dtype=torch.long),
    }
    updater(mem, model, out, bad_feats, bad_boxes, scores, 3.0, assignment=assign)
    assert torch.allclose(mem.records[0].query, prev_q0, atol=1e-5)
    assert torch.allclose(mem.records[0].features[-1], prev_f0, atol=1e-5)
    assert torch.allclose(mem.records[0].velocity, prev_v0, atol=1e-5)
    assert torch.allclose(mem.records[0].boxes[-1], expected_pred_b0, atol=1e-5)

    # Restore normal gate bias and verify differentiability across TBPTT step t -> t+1
    with torch.no_grad():
        model.clean_write_gate[-1].bias.fill_(1.5)
    mem2 = _make_memory(model, dim=32, n_trk=2)
    hist_t = mem2.as_dict(3.0)
    out_t = model(bad_feats, bad_boxes, scores, hist_t)
    updater(mem2, model, out_t, bad_feats, bad_boxes, scores, 3.0, assignment=assign)
    hist_t1 = mem2.as_dict(4.0)
    out_t1 = model(torch.randn(2, 32), bad_boxes, scores, hist_t1)
    crit = StrataMOTCriterion(cfg)
    rec = crit(out_t1, torch.tensor([1, 2]), torch.tensor([1, 2]), allow_missing_targets=True)
    rec["loss_assoc"].backward()
    assert model.clean_write_gate[-1].bias.grad is not None
    assert torch.isfinite(model.clean_write_gate[-1].bias.grad).all()
    assert float(model.clean_write_gate[-1].bias.grad.abs()) > 0.0


def test_crowd_assoc_weight_upweights_overlapping_continuations_only():
    assoc = torch.tensor([[2.0, 0.5], [0.5, 1.0], [-1.0, -1.0]], dtype=torch.float32)
    birth = torch.tensor([-1.0, -1.0, 1.5], dtype=torch.float32)
    miss = torch.tensor([-1.0, -1.0], dtype=torch.float32)
    outs = {"assoc_logits": assoc, "birth_logits": birth, "miss_logits": miss}
    det_ids = torch.tensor([10, 20, 30])
    trk_ids = torch.tensor([10, 20])
    det_boxes = torch.tensor([
        [0.50, 0.50, 0.20, 0.20],
        [0.52, 0.50, 0.20, 0.20],
        [0.10, 0.10, 0.10, 0.10],
    ])
    r_base = StrataMOTCriterion({"CROWD_ASSOC_WEIGHT": 1.0, "BIRTH_ALIGN_SCORE": False})(outs, det_ids, trk_ids, det_boxes=det_boxes)
    r_base_nobox = StrataMOTCriterion({"CROWD_ASSOC_WEIGHT": 1.0, "BIRTH_ALIGN_SCORE": False})(outs, det_ids, trk_ids)
    assert torch.allclose(r_base["loss_assoc"], r_base_nobox["loss_assoc"], atol=1e-7)

    r_crowd = StrataMOTCriterion({"CROWD_ASSOC_WEIGHT": 2.0, "CROWD_ASSOC_IOU": 0.30, "BIRTH_ALIGN_SCORE": False})(
        outs, det_ids, trk_ids, det_boxes=det_boxes
    )
    logits = torch.cat((assoc, birth[:, None], torch.zeros(3, 1)), dim=1)
    ce = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2]), reduction="none")
    expected = (2.0 * ce[0] + 2.0 * ce[1] + 1.0 * ce[2]) / 5.0
    assert torch.allclose(r_crowd["loss_assoc"], expected, atol=1e-6)
    assert torch.allclose(r_crowd["loss_birth"], r_base["loss_birth"], atol=1e-7)
    assert torch.allclose(r_crowd["loss_miss"], r_base["loss_miss"], atol=1e-7)


def test_validate_model_config_catches_new_flags():
    base = _base_cfg()
    with pytest.raises(ValueError, match="MOTION_DAMPING"):
        validate_model_config(base, dict(base, MOTION_DAMPING="adaptive"))
    with pytest.raises(ValueError, match="CLEAN_RESIDUAL_GATE"):
        validate_model_config(base, dict(base, CLEAN_RESIDUAL_GATE=True))
