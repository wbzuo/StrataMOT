"""Unit tests for Balanced structural completion upgrades (E1 L2 FFN, E2 Multi-Head + Node FFN, E3 RoI ResBlock + Wide Proj)."""
import pytest
import torch
from torch import nn

from models.stratamot.appearance import PureVisualAppearanceHead
from models.stratamot.model import OursTracker
from models.stratamot.relational_layer import UnifiedRelationalLayer, segment_attention
from models.stratamot.temporal_encoder import TrackTemporalEncoder
from models.stratamot.track_memory import TrackMemory
from models.stratamot.track_updater import TrackUpdater
from tools.stratamot.build import load_shared_state_dict, validate_model_config


def _base_cfg(**overrides):
    cfg = dict(
        RIDE_DIM=32,
        RIDE_HEADS=4,
        RIDE_FFN_DIM=64,
        RIDE_DECODER_LAYERS=2,
        RIDE_TEMPORAL_LAYERS=2,
        RIDE_USE_RELATIONS=False,
        RIDE_DECODER_HISTORY=False,
        RIDE_USE_MOTION=True,
        RIDE_USE_MOTION_VARIANCE=False,
        RIDE_USE_MOTION_REFINEMENT=False,
        RIDE_MOTION_DAMPING="adaptive",
        RIDE_MEMORY_GEOM=True,
        RIDE_MEMORY_READ_QUALITY=True,
        RIDE_MEMORY_CLEAN_ANCHOR=True,
        RIDE_URAD_COMP_HEAD=True,
        RIDE_USE_ROI_REID=True,
        RIDE_USE_PAIR_REID=False,
        RIDE_ROI_REID_FPN_DIM=16,
    )
    cfg.update(overrides)
    return cfg


def _make_memory(model, dim=32, n_trk=3):
    mem = TrackMemory(hidden_dim=dim, history_length=6, max_age=20)
    updater = TrackUpdater(min_birth_score=0.5, velocity_ema=0.6)
    feats = torch.randn(n_trk, dim)
    boxes = torch.tensor(
        [[0.2, 0.2, 0.1, 0.1], [0.5, 0.5, 0.1, 0.1], [0.8, 0.8, 0.1, 0.1]],
        dtype=torch.float32,
    )[:n_trk]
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
    mem.detach_()
    return mem


def test_default_off_zero_rng_and_exact_output_parity():
    torch.manual_seed(2026)
    m_legacy = OursTracker(config=_base_cfg())
    torch.manual_seed(2026)
    m_explicit = OursTracker(
        config=_base_cfg(
            RIDE_TEMPORAL_FFN_DIM=0,
            RIDE_DECODER_NODE_HEADS=1,
            RIDE_DECODER_NODE_FFN_DIM=0,
            RIDE_ROI_REID_RES_BLOCKS=0,
            RIDE_ROI_REID_PROJ_DIM=0,
        )
    )
    for (k1, v1), (k2, v2) in zip(m_legacy.state_dict().items(), m_explicit.state_dict().items()):
        assert k1 == k2
        assert torch.equal(v1, v2)


def test_e1_temporal_ffn_identity_init_masking_and_grad():
    torch.manual_seed(7)
    enc_base = TrackTemporalEncoder(hidden_dim=32, num_heads=4, num_layers=2, use_geom=True, use_read_quality=True)
    torch.manual_seed(7)
    enc_ffn = TrackTemporalEncoder(
        hidden_dim=32, num_heads=4, num_layers=2, use_geom=True, use_read_quality=True, ffn_dim=128
    )
    assert enc_ffn.ffns is not None and len(enc_ffn.ffns) == 2

    q = torch.randn(3, 32, requires_grad=True)
    feats = torch.randn(3, 5, 32)
    masks = torch.tensor(
        [
            [False, False, False, True, True],
            [False, True, True, True, True],
            [True, True, True, True, True],  # completely invalid track
        ]
    )
    times = torch.arange(5, dtype=torch.float32)[None, :].expand(3, 5)
    boxes = torch.rand(3, 5, 4).clamp(0.1, 0.9)
    qualities = torch.rand(3, 5, 7)

    # At init, zero-init final FFN linear layer makes output match baseline (LN(LN(x)) == LN(x)).
    out_base = enc_base(q, feats, masks, times, 6.0, boxes=boxes, qualities=qualities)
    out_ffn = enc_ffn(q, feats, masks, times, 6.0, boxes=boxes, qualities=qualities)
    assert torch.allclose(out_base, out_ffn, atol=1e-5)

    # Verify gradients reach FFN output weights at step 0, and inner weights after 1 step.
    loss = out_ffn.square().mean()
    loss.backward()
    for blk in enc_ffn.ffns:
        assert blk[-1].weight.grad is not None and float(blk[-1].weight.grad.abs().max()) > 0.0
    with torch.no_grad():
        for blk in enc_ffn.ffns:
            blk[-1].weight.sub_(0.1 * blk[-1].weight.grad)
    enc_ffn.zero_grad()
    out2 = enc_ffn(q.detach(), feats, masks, times, 6.0, boxes=boxes, qualities=qualities)
    out2.square().mean().backward()
    for blk in enc_ffn.ffns:
        assert blk[0].weight.grad is not None and float(blk[0].weight.grad.abs().max()) > 0.0
        assert torch.isfinite(blk[0].weight.grad).all()


def test_e2_multihead_segment_attention_matches_per_head_reference():
    torch.manual_seed(11)
    e, h, dh, count = 19, 4, 8, 6
    values = torch.randn(e, h, dh, requires_grad=True)
    logits = torch.randn(e, h, requires_grad=True)
    # Leave node 4 isolated (zero incoming edges) to verify empty-segment safety.
    indices = torch.tensor([0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 5, 5, 0, 1, 2, 3, 5, 0, 2], dtype=torch.long)

    out_mh = segment_attention(values, logits, indices, count)
    ref_heads = [segment_attention(values[:, hi, :], logits[:, hi], indices, count) for hi in range(h)]
    out_ref = torch.stack(ref_heads, dim=1)
    assert torch.allclose(out_mh, out_ref, atol=1e-6)
    assert torch.equal(out_mh[4], torch.zeros(h, dh))

    # Empty edge list returns exact zeros.
    empty_out = segment_attention(values[:0], logits[:0], indices[:0], count)
    assert empty_out.shape == (count, h, dh)
    assert torch.equal(empty_out, torch.zeros(count, h, dh))

    # Gradients match single-head reference and stay finite.
    loss_mh = (out_mh * torch.linspace(-1.0, 1.0, out_mh.numel()).reshape_as(out_mh)).sum()
    g_v_mh, g_l_mh = torch.autograd.grad(loss_mh, (values, logits))
    loss_ref = (out_ref * torch.linspace(-1.0, 1.0, out_ref.numel()).reshape_as(out_ref)).sum()
    g_v_ref, g_l_ref = torch.autograd.grad(loss_ref, (values, logits))
    assert torch.allclose(g_v_mh, g_v_ref, atol=1e-5)
    assert torch.allclose(g_l_mh, g_l_ref, atol=1e-5)


def test_e2_decoder_multihead_node_ffn_end_to_end_and_virtual_tokens():
    torch.manual_seed(19)
    cfg = _base_cfg(RIDE_DECODER_NODE_HEADS=4, RIDE_DECODER_NODE_FFN_DIM=128)
    model = OursTracker(config=cfg)
    assert model.layers[0].det_out is not None and model.layers[0].det_ffn is not None
    assert model.layers[0].track_out is not None and model.layers[0].track_ffn is not None

    mem = _make_memory(model, dim=32, n_trk=3)
    hist = mem.as_dict(2.0)
    feats = torch.randn(4, 32)
    boxes = torch.tensor(
        [[0.21, 0.21, 0.1, 0.1], [0.51, 0.49, 0.1, 0.1], [0.79, 0.81, 0.1, 0.1], [0.1, 0.9, 0.1, 0.1]],
        dtype=torch.float32,
    )
    scores = torch.full((4,), 0.88)

    out = model(feats, boxes, scores, hist)
    loss = out["assoc_logits"].square().mean() + out["birth_logits"].square().mean() + out["miss_logits"].square().mean()
    loss.backward()
    for layer in model.layers:
        for param in (
            layer.det_weight.weight,
            layer.det_value.weight,
            layer.det_out.weight,
            layer.track_weight.weight,
            layer.track_value.weight,
            layer.track_out.weight,
            layer.det_ffn[-1].weight,
            layer.track_ffn[-1].weight,
        ):
            assert param.grad is not None and torch.isfinite(param.grad).all()
            assert float(param.grad.abs().max()) > 0.0

    # Also verify empty detection / empty track / BF16 paths.
    with torch.no_grad():
        out_empty = model(feats[:0], boxes[:0], scores[:0], hist)
        assert out_empty["assoc_logits"].shape == (0, 3)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            out_bf16 = model(feats, boxes, scores, hist)
            assert torch.isfinite(out_bf16["assoc_logits"]).all()

    # Verify virtual-token path supports multi-head node aggregation + node FFN cleanly.
    layer_vt = UnifiedRelationalLayer(
        dim=32, heads=4, ffn_dim=64, use_history=False,
        use_virtual_tokens=True, node_heads=4, node_ffn_dim=128,
    )
    d_n, t_n = torch.randn(3, 32), torch.randn(2, 32)
    pairs = torch.tensor([[0, 0], [1, 0], [2, 1]], dtype=torch.long)
    p_n = torch.randn(3, 32)
    b_tok, m_tok = torch.randn(3, 32), torch.randn(2, 32)
    d_o, t_o, p_o, b_o, m_o = layer_vt(
        d_n, t_n, p_n, pairs, None, None, None,
        birth_tokens=b_tok, miss_tokens=m_tok, natural_edge_mask=torch.ones(3, dtype=torch.bool),
    )
    assert d_o.shape == d_n.shape and t_o.shape == t_n.shape and b_o.shape == b_tok.shape and m_o.shape == m_tok.shape


def test_e3_roi_residual_blocks_and_wide_projection():
    torch.manual_seed(29)
    head_base = PureVisualAppearanceHead(out_dim=32, fpn_dim=16, c2_dim=16, c3_dim=32, c4_dim=64)
    torch.manual_seed(29)
    head_res = PureVisualAppearanceHead(
        out_dim=32, fpn_dim=16, c2_dim=16, c3_dim=32, c4_dim=64, res_blocks=2, proj_dim=0
    )
    head_wide = PureVisualAppearanceHead(
        out_dim=32, fpn_dim=16, c2_dim=16, c3_dim=32, c4_dim=64, res_blocks=2, proj_dim=64
    )
    # Strictly zero BatchNorm anywhere.
    for mod in (head_res, head_wide):
        for sub in mod.modules():
            assert not isinstance(sub, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm))
    assert head_wide.proj[1].out_features == 64
    assert head_wide.proj[4].out_features == 32

    raw = {
        "backbone_c2": torch.randn(1, 16, 16, 20, requires_grad=True),
        "backbone_c3": torch.randn(1, 32, 8, 10, requires_grad=True),
        "backbone_c4": torch.randn(1, 64, 4, 5, requires_grad=True),
    }
    boxes = torch.tensor([[0.3, 0.3, 0.2, 0.2], [0.7, 0.6, 0.25, 0.3]], dtype=torch.float32)

    # Zero-init GN2 makes res_blocks start as exact identity on non-negative fused FPN features!
    emb_base = head_base(raw, boxes, valid_hw=(64, 80), padded_hw=(64, 80))
    emb_res = head_res(raw, boxes, valid_hw=(64, 80), padded_hw=(64, 80))
    assert torch.allclose(emb_base, emb_res, atol=1e-5)

    # Wide projection + ResBlocks forward/backward + empty boxes + BF16.
    emb_wide, gate = head_wide(raw, boxes, valid_hw=(64, 80), padded_hw=(64, 80), return_gate=True)
    assert emb_wide.shape == (2, 32)
    assert torch.allclose(emb_wide.norm(dim=-1), torch.ones(2), atol=1e-5)
    assert gate.shape == (1, 16, 20)
    (emb_wide.sum() + gate.mean()).backward()
    for blk in head_wide.roi_res_blocks:
        assert blk.gn2.weight.grad is not None and float(blk.gn2.weight.grad.abs().max()) > 0.0
    assert raw["backbone_c2"].grad is not None and float(raw["backbone_c2"].grad.abs().max()) > 0.0

    with torch.no_grad():
        emb_empty = head_wide(raw, boxes[:0], valid_hw=(64, 80), padded_hw=(64, 80))
        assert emb_empty.shape == (0, 32)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            emb_bf16 = head_wide(raw, boxes, valid_hw=(64, 80), padded_hw=(64, 80))
            assert torch.isfinite(emb_bf16).all()


def test_validate_model_config_catches_balanced_flags():
    base = _base_cfg()
    # Legacy saved checkpoint without new keys matches explicit default-OFF current config.
    validate_model_config(
        base,
        dict(
            base,
            RIDE_TEMPORAL_FFN_DIM=0,
            RIDE_DECODER_NODE_HEADS=1,
            RIDE_DECODER_NODE_FFN_DIM=0,
            RIDE_ROI_REID_RES_BLOCKS=0,
            RIDE_ROI_REID_PROJ_DIM=0,
        ),
    )
    for key, val in (
        ("RIDE_TEMPORAL_FFN_DIM", 128),
        ("RIDE_DECODER_NODE_HEADS", 4),
        ("RIDE_DECODER_NODE_FFN_DIM", 128),
        ("RIDE_ROI_REID_RES_BLOCKS", 2),
        ("RIDE_ROI_REID_PROJ_DIM", 64),
    ):
        with pytest.raises(ValueError, match=key):
            validate_model_config(base, dict(base, **{key: val}))


def test_load_shared_state_dict_eliminates_shared_init_drift():
    """Shared same-name same-shape tensors match FP-G2 bit-for-bit across E1/E2/E3/Prune-3."""
    torch.manual_seed(3407)
    base_model = OursTracker(config=_base_cfg(RIDE_USE_ROI_REID=True, RIDE_ROI_REID_FPN_DIM=16))
    ref_sd = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    variants = [
        ("E1", dict(RIDE_TEMPORAL_FFN_DIM=128), 0, 0),
        ("E2", dict(RIDE_DECODER_NODE_HEADS=4, RIDE_DECODER_NODE_FFN_DIM=128), 8, 0),
        ("E3", dict(RIDE_ROI_REID_RES_BLOCKS=2, RIDE_ROI_REID_PROJ_DIM=64), 5, 0),
        ("Prune-3", dict(RIDE_MEMORY_GEOM=False, RIDE_MEMORY_READ_QUALITY=False), 0, 4),
    ]
    for name, overrides, expected_shape_skips, expected_extra_skips in variants:
        torch.manual_seed(3407)
        arm = OursTracker(config=_base_cfg(RIDE_USE_ROI_REID=True, RIDE_ROI_REID_FPN_DIM=16, **overrides))
        before_diff = sum(
            1 for k, v in arm.state_dict().items()
            if k in ref_sd and tuple(v.shape) == tuple(ref_sd[k].shape) and not torch.equal(v, ref_sd[k])
        )
        assert before_diff > 0, f"{name} expected pre-alignment RNG drift on shared tensors"
        stats = load_shared_state_dict(arm, ref_sd)
        after_diff = sum(
            1 for k, v in arm.state_dict().items()
            if k in ref_sd and tuple(v.shape) == tuple(ref_sd[k].shape) and not torch.equal(v, ref_sd[k])
        )
        assert after_diff == 0, f"{name} still has {after_diff} differing shared tensors"
        assert len(stats["skipped_shape"]) == expected_shape_skips
        assert len(stats["skipped_extra"]) == expected_extra_skips
