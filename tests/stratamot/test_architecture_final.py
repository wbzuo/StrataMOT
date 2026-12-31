"""Unit tests for finalized minimal architecture: geometry folding, UnifiedIdentityMemory, gated ReID bias."""
import pytest
import torch
import torch.nn.functional as F

from models.stratamot import (
    DualTimescaleIdentityBank,
    OursTracker,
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


def test_geometry_bias_folding_matches_legacy_fixed_variance():
    """Loading legacy 8D/12D weights into pruned 4D/11D model must match fixed-logvar(-4) outputs."""
    base_cfg = dict(
        RIDE_DIM=64,
        RIDE_HEADS=4,
        RIDE_DECODER_LAYERS=2,
        RIDE_TEMPORAL_LAYERS=1,
        RIDE_FFN_DIM=128,
        RIDE_USE_ROI_REID=False,
        RIDE_USE_PAIR_REID=False,
        RIDE_DECODER_HISTORY=False,
        RIDE_MEMORY_GEOM=True,
        RIDE_MEMORY_READ_QUALITY=True,
        RIDE_MEMORY_CLEAN_ANCHOR=True,
        RIDE_MEMORY_SLOT_ATTN=False,
        RIDE_MEMORY_TALKING_HEADS=False,
        RIDE_MEMORY_GRU_GATE=False,
        RIDE_USE_MOTION_REFINEMENT=True,
    )
    torch.manual_seed(7)
    legacy = OursTracker(config={**base_cfg, "RIDE_USE_MOTION_VARIANCE": True}, hidden_dim=64).eval()
    # Force legacy motion_variance to emit constant -4.0 (matching fixed-variance mode)
    with torch.no_grad():
        legacy.motion_variance.weight.zero_()
        legacy.motion_variance.bias.fill_(-4.0)

    pruned = OursTracker(config={**base_cfg, "RIDE_USE_MOTION_VARIANCE": False}, hidden_dim=64).eval()
    assert pruned.track_geometry[0].in_features == 4
    assert pruned.pair_geometry[0].in_features == 11

    legacy_sd = {k: v.clone() for k, v in legacy.state_dict().items() if not k.startswith("motion_variance.")}
    missing, unexpected = pruned.load_state_dict(legacy_sd, strict=True)
    assert not missing and not unexpected

    mem_leg = UnifiedIdentityMemory(hidden_dim=64, history_length=5, max_age=10, bootstrap_empty=True)
    mem_pru = UnifiedIdentityMemory(hidden_dim=64, history_length=5, max_age=10, bootstrap_empty=True)

    for t in (1.0, 2.0, 3.0):
        feats, boxes, scores, _ = _make_dummy_frame(n_det=4, dim=64, seed=int(t))
        boxes = boxes + 0.01 * t
        with torch.no_grad():
            out_l = legacy(feats, boxes, scores, mem_leg.read(t))
            out_p = pruned(feats, boxes, scores, mem_pru.read(t))
        for key in ("assoc_logits", "birth_logits", "miss_logits", "motion_boxes"):
            finite = torch.isfinite(out_l[key])
            assert torch.equal(finite, torch.isfinite(out_p[key]))
            if finite.any():
                diff = (out_l[key][finite] - out_p[key][finite]).abs().max().item()
                assert diff < 1e-5, f"Mismatch on {key} at t={t}: max_diff={diff}"
        ids_l = mem_leg.write(legacy, out_l, feats, boxes, scores, t)
        ids_p = mem_pru.write(pruned, out_p, feats, boxes, scores, t)
        assert torch.equal(ids_l, ids_p)


def test_unified_memory_lifecycle_and_skip_dead_reid_proto():
    """UnifiedIdentityMemory handles read -> write -> retirement -> dormant reactivation cleanly."""
    cfg = dict(
        RIDE_DIM=32,
        RIDE_HEADS=4,
        RIDE_DECODER_LAYERS=1,
        RIDE_TEMPORAL_LAYERS=1,
        RIDE_FFN_DIM=64,
        RIDE_USE_ROI_REID=False,
        RIDE_USE_PAIR_REID=False,
        RIDE_DECODER_HISTORY=False,
        RIDE_USE_MOTION_VARIANCE=False,
        RIDE_USE_MOTION_REFINEMENT=True,
    )
    model = OursTracker(config=cfg, hidden_dim=32).eval()
    bank = DualTimescaleIdentityBank(
        cos_thresh=0.5, zscore_thresh=-10.0, min_margin=0.0, min_clean_obs=1,
        max_dormant_age=50.0, use_roi_reid=False, aux_weight=0.0,
        spatial_vel=0.0, spatial_penalty=0.0,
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
    # Dead online reid_proto must be skipped when use_pair_reid=False and use_reid_gate_bias=False
    assert mem.records[0].reid_proto is None

    # Advance past max_age=2 with empty detections so track 1 retires to dormant pool
    empty_f = torch.empty(0, 32)
    empty_b = torch.empty(0, 4)
    empty_s = torch.empty(0)
    with torch.no_grad():
        out_empty = model(empty_f, empty_b, empty_s, mem.read(5.0))
    mem.write(model, out_empty, empty_f, empty_b, empty_s, 5.0)
    assert len(mem) == 0
    assert 1 in mem.dormant.dormant_pool

    # Re-appear with same appearance: birth must reactivate track 1 via _commit_reactivation
    with torch.no_grad():
        out2 = model(f1, b1, s1, mem.read(6.0))
    ids2 = mem.write(model, out2, f1, b1, s1, 6.0)
    assert ids2.tolist() == [1]
    assert mem.dormant.total_reactivations == 1


def test_optional_reid_gate_bias_zero_init_and_grad():
    """Optional New Point 3 (~43-param gated scalar ReID bias) is exact identity at init and differentiable."""
    base_cfg = dict(
        RIDE_DIM=32, RIDE_HEADS=4, RIDE_DECODER_LAYERS=1, RIDE_TEMPORAL_LAYERS=1,
        RIDE_FFN_DIM=64, RIDE_USE_ROI_REID=False, RIDE_USE_PAIR_REID=False,
        RIDE_DECODER_HISTORY=False, RIDE_USE_MOTION_VARIANCE=False, RIDE_USE_MOTION_REFINEMENT=True,
    )
    torch.manual_seed(11)
    m0 = OursTracker(config={**base_cfg, "RIDE_USE_REID_GATE_BIAS": False}, hidden_dim=32)
    m1 = OursTracker(config={**base_cfg, "RIDE_USE_REID_GATE_BIAS": True}, hidden_dim=32)
    m1.load_state_dict(m0.state_dict(), strict=False)
    assert sum(p.numel() for p in m1.reid_gate_bias.parameters()) == 43

    mem0 = UnifiedIdentityMemory(hidden_dim=32, history_length=4, max_age=10, bootstrap_empty=True)
    mem1 = UnifiedIdentityMemory(hidden_dim=32, history_length=4, max_age=10, bootstrap_empty=True)
    f1, b1, s1, r1 = _make_dummy_frame(n_det=3, dim=32, seed=1)
    f2, b2, s2, r2 = _make_dummy_frame(n_det=3, dim=32, seed=2)

    o0_1 = m0(f1, b1, s1, mem0.read(1.0), det_reid=r1)
    o1_1 = m1(f1, b1, s1, mem1.read(1.0), det_reid=r1)
    mem0.write(m0, o0_1, f1, b1, s1, 1.0, det_reid=r1)
    mem1.write(m1, o1_1, f1, b1, s1, 1.0, det_reid=r1)
    assert mem1.records[0].reid_proto is not None

    o0_2 = m0(f2, b2, s2, mem0.read(2.0), det_reid=r2)
    o1_2 = m1(f2, b2, s2, mem1.read(2.0), det_reid=r2)
    assert torch.allclose(o0_2["assoc_logits"], o1_2["assoc_logits"], atol=1e-6)

    loss = o1_2["assoc_logits"][torch.isfinite(o1_2["assoc_logits"])].sum()
    loss.backward()
    assert m1.reid_gate_bias[-1].weight.grad is not None


def test_finalized_formal_configs_instantiate_cleanly():
    """All 3 formal dataset configs share the exact unified StrataMOT tracker architecture."""
    for name in ("bft.yaml", "dancetrack.yaml", "sportsmot.yaml"):
        cfg = load_config(f"configs/stratamot/{name}")
        assert cfg["RIDE_USE_MOTION_VARIANCE"] is False
        assert cfg["RIDE_USE_MOTION_REFINEMENT"] is False
        assert cfg["RIDE_DECODER_HISTORY"] is False
        assert cfg["RIDE_DORMANT_SPATIAL_VEL"] == 0.0
        tracker = OursTracker(config=cfg)
        n_params = sum(p.numel() for p in tracker.parameters())
        assert n_params == 12_234_878, f"{name} param count mismatch: {n_params}"


def test_last_valid_indices_helper():
    masks = torch.tensor([[False, False, True, True], [False, True, True, True], [True, True, True, True]])
    assert last_valid_indices(masks).tolist() == [1, 0, 0]


def test_l1_updater_variants_rmt_gated_mlp_ema():
    """All L1 state updaters (rmt, gated_mlp, ema) run forward/backward cleanly with O(1) state."""
    base_cfg = dict(
        RIDE_DIM=64, RIDE_HEADS=4, RIDE_DECODER_LAYERS=1, RIDE_TEMPORAL_LAYERS=1,
        RIDE_FFN_DIM=128, RIDE_USE_ROI_REID=False, RIDE_USE_PAIR_REID=False,
        RIDE_DECODER_HISTORY=False, RIDE_USE_MOTION_VARIANCE=False, RIDE_USE_MOTION_REFINEMENT=True,
    )
    for l1_type in ("rmt", "gated_mlp", "ema"):
        model = OursTracker(config={**base_cfg, "RIDE_L1_TYPE": l1_type}, hidden_dim=64)
        assert model.query_gru is None
        mem = UnifiedIdentityMemory(hidden_dim=64, history_length=4, max_age=10, bootstrap_empty=True)
        f1, b1, s1, _ = _make_dummy_frame(n_det=3, dim=64, seed=1)
        f2, b2, s2, _ = _make_dummy_frame(n_det=3, dim=64, seed=2)
        o1 = model(f1, b1, s1, mem.read(1.0))
        mem.write(model, o1, f1, b1, s1, 1.0)
        o2 = model(f2, b2, s2, mem.read(2.0))
        k = len(mem)
        assert k >= 1
        forced_match = {
            "matches": torch.tensor([[i, i] for i in range(k)], dtype=torch.long),
            "births": torch.empty(0, dtype=torch.long),
        }
        mem.write(model, o2, f2, b2, s2, 2.0, assignment=forced_match)
        loss = mem.records[0].query.sum()
        loss.backward()
        if l1_type == "rmt":
            assert model.rmt_attn.in_proj_weight.grad is not None
        elif l1_type == "gated_mlp":
            assert model.l1_gate_proj.weight.grad is not None

    # Verify Bounded Gated RMT stays norm-bounded over 200-step long rollout (no norm drift!)
    rmt_small = OursTracker(config={**base_cfg, "RIDE_L1_TYPE": "rmt"}, hidden_dim=64).eval()
    with torch.no_grad():
        h = rmt_small.init_query(torch.randn(2, 64), torch.tensor([[0.5, 0.5, 0.1, 0.2]] * 2))
        for _ in range(200):
            h = rmt_small.update_query(torch.randn(2, 64), torch.tensor([[0.5, 0.5, 0.1, 0.2]] * 2), torch.ones(2), h)
        assert h.norm(dim=-1).max().item() < 15.0

    # Verify formal 256D configs across all 3 datasets instantiate cleanly with identical architecture params.
    formal_params = {}
    for ds_name in ("bft", "dancetrack", "sportsmot"):
        cfg = load_config(f"configs/stratamot/{ds_name}.yaml")
        tracker = OursTracker(config=cfg)
        formal_params[ds_name] = sum(p.numel() for p in tracker.parameters())
    assert len(set(formal_params.values())) == 1, f"Architecture params differ across datasets: {formal_params}"


def test_formal_perturbation_matrix_single_variable_isolation():
    """4-arm perturbation YAMLs must differ ONLY in occlusion / random-switch / overlap-switch & outputs."""
    arms = {
        tag: load_config(f"configs/stratamot/experiments/p1_dt_pert_{tag}.yaml")
        for tag in ("A_none", "B_occ", "C_occ_randsw", "D_occ_ovsw")
    }
    base = arms["A_none"]
    allowed = {"OUTPUTS_DIR", "RIDE_PARALLEL_OCCLUSION_PROB", "RIDE_PARALLEL_SWITCH_PROB", "RIDE_OVERLAP_SWITCH_PROB"}
    for tag, cfg in arms.items():
        diff = {k for k in (set(base) | set(cfg)) if base.get(k) != cfg.get(k)}
        assert diff <= allowed, f"Unexpected confounded keys in {tag}: {sorted(diff - allowed)}"
    assert (arms["A_none"]["RIDE_PARALLEL_OCCLUSION_PROB"], arms["A_none"]["RIDE_PARALLEL_SWITCH_PROB"], arms["A_none"]["RIDE_OVERLAP_SWITCH_PROB"]) == (0.0, 0.0, 0.0)
    assert (arms["B_occ"]["RIDE_PARALLEL_OCCLUSION_PROB"], arms["B_occ"]["RIDE_PARALLEL_SWITCH_PROB"], arms["B_occ"]["RIDE_OVERLAP_SWITCH_PROB"]) == (0.5, 0.0, 0.0)
    assert (arms["C_occ_randsw"]["RIDE_PARALLEL_OCCLUSION_PROB"], arms["C_occ_randsw"]["RIDE_PARALLEL_SWITCH_PROB"], arms["C_occ_randsw"]["RIDE_OVERLAP_SWITCH_PROB"]) == (0.5, 0.5, 0.0)
    assert (arms["D_occ_ovsw"]["RIDE_PARALLEL_OCCLUSION_PROB"], arms["D_occ_ovsw"]["RIDE_PARALLEL_SWITCH_PROB"], arms["D_occ_ovsw"]["RIDE_OVERLAP_SWITCH_PROB"]) == (0.5, 0.0, 0.25)


def test_margin_masks_infeasible_low_score_birth():
    """Low-score detections below min_birth_score must not use birth_logits as margin competitors."""
    from models.stratamot.track_updater import _batch_edge_margins

    assoc = torch.tensor([[2.0], [2.0]], dtype=torch.float32)
    birth = torch.tensor([4.0, 4.0], dtype=torch.float32)
    det_scores = torch.tensor([0.45, 0.80], dtype=torch.float32)
    mj = torch.tensor([0, 1], dtype=torch.long)
    mi = torch.tensor([0, 0], dtype=torch.long)
    row_m, _ = _batch_edge_margins(assoc, birth, mj, mi, det_scores=det_scores, min_birth_score=0.60)
    expected_low = torch.tanh(torch.tensor(1.0))   # 2.0 - 0.0 (birth masked, reject=0)
    expected_high = torch.tanh(torch.tensor(-1.0))  # 2.0 - 4.0 (birth active)
    assert torch.isclose(row_m[0], expected_low, atol=1e-5)
    assert torch.isclose(row_m[1], expected_high, atol=1e-5)


def test_roi_align_clamps_to_valid_region_not_padding():
    """Out-of-bounds right/bottom boxes must clamp to valid feature bounds, invariant to right/bottom padding."""
    from models.stratamot.appearance import PureVisualAppearanceHead

    torch.manual_seed(0)
    head = PureVisualAppearanceHead(out_dim=64, fpn_dim=32, c2_dim=32, c3_dim=32, c4_dim=32).eval()
    valid_fpn = torch.randn(1, 32, 20, 40)
    padded_fpn = torch.full((1, 32, 30, 60), 99.0)
    padded_fpn[:, :, :20, :40] = valid_fpn
    # Box extending beyond right & bottom valid edges (cx=0.98, w=0.20 -> x2=1.08)
    boxes = torch.tensor([[0.98, 0.96, 0.20, 0.20]], dtype=torch.float32)
    with torch.no_grad():
        emb_clean = head.forward_from_fpn(valid_fpn, boxes, valid_hw=(80, 160), padded_hw=(80, 160))
        emb_padded = head.forward_from_fpn(padded_fpn, boxes, valid_hw=(80, 160), padded_hw=(120, 240))
    cos = float((emb_clean * emb_padded).sum().item())
    assert cos > 0.9999, f"RoIAlign leaked into padding region: cos={cos}"


def test_dormant_anchor_version_skips_redundant_clones():
    """_save_record_anchor skips redundant clones when anchor_version is unchanged, updates on newer anchor."""
    from models.stratamot.dual_memory import IdentityEntry
    from models.stratamot.track_memory import TrackRecord

    rec = TrackRecord(
        track_id=1, gt_id=-1, query=torch.zeros(16), velocity=torch.zeros(4), last_time=1.0,
        features=[torch.ones(16)], boxes=[torch.tensor([0.5, 0.5, 0.1, 0.2])],
        times=[1.0], qualities=[torch.zeros(7)],
    )
    rec.init_buffers(5)
    entry = IdentityEntry(track_id=1)
    DualTimescaleIdentityBank._save_record_anchor(entry, rec)
    first_ref = entry.saved_anchor_feature
    assert first_ref is not None and entry.saved_anchor_version == rec.anchor_version

    # Same anchor_version -> no redundant clone
    DualTimescaleIdentityBank._save_record_anchor(entry, rec)
    assert entry.saved_anchor_feature is first_ref

    # Strictly cleaner observation -> anchor_version increments -> saved anchor updates
    rec.append_obs(torch.full((16,), 2.0), torch.tensor([0.5, 0.5, 0.1, 0.2]), 2.0, torch.zeros(7), 5, cleanliness=0.95)
    DualTimescaleIdentityBank._save_record_anchor(entry, rec)
    assert entry.saved_anchor_feature is not first_ref
    assert torch.allclose(entry.saved_anchor_feature, torch.full((16,), 2.0))


def test_reactivation_invalidates_anchor_cache_without_restore():
    from models.stratamot.dual_memory import IdentityEntry
    from models.stratamot.track_memory import TrackRecord

    bank = DualTimescaleIdentityBank(restore_anchor=False, restore_query_alpha=0.0)
    entry = IdentityEntry(track_id=1, saved_anchor_feature=torch.ones(16),
                          saved_anchor_score=0.5, saved_anchor_version=1)
    bank.dormant_pool[1] = entry
    rec2 = TrackRecord(
        track_id=2, gt_id=-1, query=torch.zeros(16), velocity=torch.zeros(4), last_time=10.0,
        features=[torch.full((16,), 3.0)], boxes=[torch.tensor([0.5, 0.5, 0.1, 0.2])],
        times=[10.0], qualities=[torch.zeros(7)], anchor_score=0.99,
    )
    rec2.init_buffers(5)
    assert rec2.anchor_version == entry.saved_anchor_version
    # Simulate reuse of the old record's Python object ID.
    entry.saved_anchor_source_id = id(rec2)
    assert bank._commit_reactivation(0, 0, [0], [entry], {2: rec2},
                                     torch.tensor([2]), [2], 10.0, set(), set())
    DualTimescaleIdentityBank._save_record_anchor(entry, rec2)
    assert torch.allclose(entry.saved_anchor_feature, torch.full((16,), 3.0))


@pytest.mark.parametrize("clean_hw", [(81, 161), (84, 164)])
def test_roi_align_non_divisible_valid_size_preserves_edge_features(clean_hw):
    """Non-stride-4-divisible valid sizes (e.g. 81x161 -> 21x41 FPN) must not drop the last valid row/col."""
    from models.stratamot.appearance import PureVisualAppearanceHead

    torch.manual_seed(1)
    head = PureVisualAppearanceHead(out_dim=64, fpn_dim=32, c2_dim=32, c3_dim=32, c4_dim=32).eval()
    valid_fpn = torch.randn(1, 32, 21, 41)
    padded_fpn = torch.full((1, 32, 30, 60), 99.0)
    padded_fpn[:, :, :21, :41] = valid_fpn
    # Small box near bottom-right corner
    boxes = torch.tensor([[0.99, 0.99, 0.04, 0.04]], dtype=torch.float32)
    with torch.no_grad():
        emb_clean = head.forward_from_fpn(valid_fpn, boxes, valid_hw=(81, 161), padded_hw=clean_hw)
        emb_padded = head.forward_from_fpn(padded_fpn, boxes, valid_hw=(81, 161), padded_hw=(120, 240))
    cos = float((emb_clean * emb_padded).sum().item())
    assert cos > 0.9999, f"Non-divisible RoIAlign mismatch: cos={cos}"
