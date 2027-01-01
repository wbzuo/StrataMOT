"""Unit tests for StrataMOT v2 architecture invariants, UnifiedIdentityMemory, and RoI-Align bounds."""
import pytest
import torch
import torch.nn.functional as F

from models.stratamot import (
    DualTimescaleIdentityBank,
    StrataMOT,
    UnifiedIdentityMemory,
    last_valid_indices,
)
from tools.stratamot.build import load_config


def _make_dummy_frame(n_det=4, dim=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(n_det, dim, generator=g)
    boxes = torch.tensor(
        [[0.2 + 0.15 * i, 0.3 + 0.1 * i, 0.08, 0.2] for i in range(n_det)],
        dtype=torch.float32,
    )
    scores = torch.full((n_det,), 0.9, dtype=torch.float32)
    reid = F.normalize(torch.randn(n_det, dim, generator=g), dim=-1)
    return feats, boxes, scores, reid


def test_unified_memory_lifecycle_and_skip_dead_reid_proto():
    """UnifiedIdentityMemory handles read -> write -> retirement -> dormant reactivation cleanly."""
    cfg = dict(
        DETR_HIDDEN_DIM=32,
        DETR_NUM_HEADS=4,
        NUM_ID_DECODER_LAYERS=1,
        TEMPORAL_LAYERS=1,
        DETR_DIM_FEEDFORWARD=64,
        USE_ROI_REID=False,
        USE_PAIR_REID=False,
    )
    model = StrataMOT(config=cfg, hidden_dim=32).eval()
    bank = DualTimescaleIdentityBank(
        cos_thresh=0.5, zscore_thresh=-10.0, min_margin=0.0, min_clean_obs=1,
        max_dormant_age=50, use_roi_reid=False,
    )
    mem = UnifiedIdentityMemory(
        hidden_dim=32, history_length=5, max_age=2, min_birth_score=0.5,
        bootstrap_empty=True, dormant_bank=bank,
    )

    f1 = F.normalize(torch.randn(1, 32), dim=-1)
    b1 = torch.tensor([[0.5, 0.5, 0.1, 0.2]])
    s1 = torch.tensor([0.95])
    r1 = F.normalize(torch.randn(1, 32), dim=-1)

    with torch.no_grad():
        out1 = model(f1, b1, s1, mem.read(1.0))
    ids1 = mem.write(model, out1, f1, b1, s1, 1.0, det_reid=r1)
    assert ids1.tolist() == [1]
    assert not hasattr(mem.records[0], "reid_proto")

    empty_f = torch.empty(0, 32)
    empty_b = torch.empty(0, 4)
    empty_s = torch.empty(0)
    with torch.no_grad():
        out_empty = model(empty_f, empty_b, empty_s, mem.read(5.0))
    mem.write(model, out_empty, empty_f, empty_b, empty_s, 5.0)
    assert len(mem) == 0
    assert 1 in mem.dormant.dormant_pool

    with torch.no_grad():
        out2 = model(f1, b1, s1, mem.read(6.0))
    ids2 = mem.write(model, out2, f1, b1, s1, 6.0)
    assert ids2.tolist() == [1]
    assert mem.dormant.total_reactivations == 1


def test_finalized_formal_configs_instantiate_cleanly_and_share_architecture():
    """All 3 formal dataset configs share identical v2 architecture and use Hungarian decoding."""
    formal_params = {}
    for name in ("bft", "dancetrack", "sportsmot"):
        cfg = load_config(f"configs/stratamot/{name}.yaml")
        assert cfg["ASSIGNMENT_PROTOCOL"] == "hungarian"
        assert cfg["USE_COARSE_LOGIT_SCALE"] is True
        assert cfg["CLEAN_GATE_BOX"] is True
        assert cfg["BIDIR_ASSIGN_LOSS"] is True
        assert cfg["BIRTH_ALIGN_SCORE"] is True
        assert cfg["BIRTH_BALANCED_TERMS"] is True
        assert cfg["SCALE_AUX_BY_DET_NORM"] is True
        assert cfg["NORMALIZE_CLIP_TIMESTAMPS"] is True
        assert cfg["PAIR_HIST_CKPT"] is True
        assert cfg["QUERY_SUPCON_CLEAN_IOU_MAX"] == 0.30
        assert cfg["QUERY_SUPCON_CLEAN_SCORE_MIN"] == 0.50
        tracker = StrataMOT(config=cfg)
        assert not hasattr(tracker.layers[0], "pair_norm")
        assert tracker.coarse_logit_scale is not None
        assert len(tracker.clean_gate_columns) == 4
        formal_params[name] = sum(p.numel() for p in tracker.parameters())
    assert len(set(formal_params.values())) == 1, f"Architecture params differ across datasets: {formal_params}"


def test_last_valid_indices_helper():
    masks = torch.tensor([[False, False, True, True], [False, True, True, True], [True, True, True, True]])
    assert last_valid_indices(masks).tolist() == [1, 0, 0]


def test_formal_perturbation_matrix_single_variable_isolation():
    """4-arm perturbation YAMLs must differ ONLY in occlusion / random-switch / overlap-switch & outputs."""
    arms = {
        "A_none": load_config("configs/stratamot/experiments/p1_dt_pert_A_none.yaml"),
        "B_occ": load_config("configs/stratamot/experiments/p1_dt_pert_B_occ.yaml"),
        "C_occ_randsw": load_config("configs/stratamot/experiments/p1_dt_pert_C_occ_randsw.yaml"),
        "D_occ_ovsw": load_config("configs/stratamot/experiments/p0_dt_e1_3ep.yaml"),
    }
    base = arms["A_none"]
    allowed = {"OUTPUTS_DIR", "SUPER_CONFIG_PATH", "AUG_TRAJECTORY_OCCLUSION_PROB", "AUG_TRAJECTORY_SWITCH_PROB", "OVERLAP_SWITCH_PROB"}
    for tag, cfg in arms.items():
        diff = {k for k in (set(base) | set(cfg)) if base.get(k) != cfg.get(k)}
        assert diff <= allowed, f"Unexpected confounded keys in {tag}: {sorted(diff - allowed)}"
    assert (arms["A_none"]["AUG_TRAJECTORY_OCCLUSION_PROB"], arms["A_none"]["AUG_TRAJECTORY_SWITCH_PROB"], arms["A_none"]["OVERLAP_SWITCH_PROB"]) == (0.0, 0.0, 0.0)
    assert (arms["B_occ"]["AUG_TRAJECTORY_OCCLUSION_PROB"], arms["B_occ"]["AUG_TRAJECTORY_SWITCH_PROB"], arms["B_occ"]["OVERLAP_SWITCH_PROB"]) == (0.5, 0.0, 0.0)
    assert (arms["C_occ_randsw"]["AUG_TRAJECTORY_OCCLUSION_PROB"], arms["C_occ_randsw"]["AUG_TRAJECTORY_SWITCH_PROB"], arms["C_occ_randsw"]["OVERLAP_SWITCH_PROB"]) == (0.5, 0.5, 0.0)
    assert (arms["D_occ_ovsw"]["AUG_TRAJECTORY_OCCLUSION_PROB"], arms["D_occ_ovsw"]["AUG_TRAJECTORY_SWITCH_PROB"], arms["D_occ_ovsw"]["OVERLAP_SWITCH_PROB"]) == (0.5, 0.0, 0.25)

    # Verify p1_dt_no_clean_gate is strictly 1-variable isolated against p0_dt_e8_hybrid_2plus1.
    dt_hyb = load_config("configs/stratamot/experiments/p0_dt_e8_hybrid_2plus1.yaml")
    dt_nogate = load_config("configs/stratamot/experiments/p1_dt_no_clean_gate.yaml")
    diff_ng = {k for k in (set(dt_hyb) | set(dt_nogate)) if dt_hyb.get(k) != dt_nogate.get(k)}
    assert diff_ng == {"OUTPUTS_DIR", "SUPER_CONFIG_PATH", "CLEAN_RESIDUAL_GATE"}


def test_roi_align_clamps_to_valid_region_not_padding():
    """Out-of-bounds right/bottom boxes must clamp to valid feature bounds, invariant to right/bottom padding."""
    from models.stratamot.appearance import PureVisualAppearanceHead

    torch.manual_seed(0)
    head = PureVisualAppearanceHead(out_dim=64, fpn_dim=32, c3_dim=32, c4_dim=32, c5_dim=32).eval()
    valid_fpn = torch.randn(1, 32, 20, 40)
    padded_fpn = torch.full((1, 32, 30, 60), 99.0)
    padded_fpn[:, :, :20, :40] = valid_fpn
    boxes = torch.tensor([[0.98, 0.96, 0.20, 0.20]], dtype=torch.float32)
    with torch.no_grad():
        emb_clean = head.forward_from_fpn(valid_fpn, boxes, valid_hw=(160, 320), padded_hw=(160, 320))
        emb_padded = head.forward_from_fpn(padded_fpn, boxes, valid_hw=(160, 320), padded_hw=(240, 480))
    cos = float((emb_clean * emb_padded).sum().item())
    assert cos > 0.9999, f"RoIAlign leaked into padding region: cos={cos}"


def test_dormant_bank_pure_visual_read_only_reactivation():
    from models.stratamot.dual_memory import IdentityEntry
    from models.stratamot.track_memory import QUALITY_DIM, TrackRecord

    bank = DualTimescaleIdentityBank()
    assert not hasattr(bank, "spatial_vel") and not hasattr(bank, "restore_anchor") and not hasattr(bank, "aux_weight")
    entry = IdentityEntry(track_id=1, ema_proto=torch.ones(16) / 4.0, clean_count=5, last_time=1.0)
    bank.dormant_pool[1] = entry
    rec2 = TrackRecord(
        track_id=2, gt_id=-1, query=torch.zeros(16), velocity=torch.zeros(2), last_time=10.0,
        features=[torch.full((16,), 3.0)], boxes=[torch.tensor([0.5, 0.5, 0.1, 0.2])],
        times=[10.0], qualities=[torch.zeros(QUALITY_DIM)], anchor_score=0.99,
    )
    rec2.init_buffers(5)
    orig_anchor = rec2.anchor_feature.clone()
    assert bank._commit_reactivation(0, 0, [0], [entry], {2: rec2},
                                     torch.tensor([2]), [2], 10.0, set(), set())
    assert rec2.track_id == 1
    assert torch.equal(rec2.anchor_feature, orig_anchor)


@pytest.mark.parametrize("clean_hw", [(161, 321), (168, 328)])
def test_roi_align_non_divisible_valid_size_preserves_edge_features(clean_hw):
    from models.stratamot.appearance import PureVisualAppearanceHead

    torch.manual_seed(1)
    head = PureVisualAppearanceHead(out_dim=64, fpn_dim=32, c3_dim=32, c4_dim=32, c5_dim=32).eval()
    valid_fpn = torch.randn(1, 32, 21, 41)
    padded_fpn = torch.full((1, 32, 30, 60), 99.0)
    padded_fpn[:, :, :21, :41] = valid_fpn
    boxes = torch.tensor([[0.99, 0.99, 0.04, 0.04]], dtype=torch.float32)
    with torch.no_grad():
        emb_clean = head.forward_from_fpn(valid_fpn, boxes, valid_hw=(161, 321), padded_hw=clean_hw)
        emb_padded = head.forward_from_fpn(padded_fpn, boxes, valid_hw=(161, 321), padded_hw=(240, 480))
    cos = float((emb_clean * emb_padded).sum().item())
    assert cos > 0.9999, f"Non-divisible RoIAlign mismatch: cos={cos}"
