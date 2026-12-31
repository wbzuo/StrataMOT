"""BFT URAD A ablation contracts."""
import pytest
import torch

from models.stratamot import OursTracker, UnifiedIdentityMemory
from models.stratamot.model import _competition_features
from tools.stratamot.build import load_config, validate_model_config


@pytest.mark.parametrize("n,m", [(0, 0), (0, 2), (2, 0)])
def test_empty_competition(n, m):
    x = torch.empty(n, m)
    row, col = _competition_features(x, x.bool(), x)
    assert row.shape == (n, 4) and col.shape == (m, 4)
    assert not row.any() and not col.any()


def test_natural_candidates_and_independent_geometry():
    # A forced high logit is excluded but its same-stream overlap still counts.
    a = torch.tensor([[4., 0., 99.], [-torch.inf, 2., -torch.inf],
                      [-torch.inf, -torch.inf, -torch.inf]], requires_grad=True)
    valid = a.isfinite()
    valid[0, 2] = False
    iou = torch.tensor([[.2, .1, .9], [.2, .3, .4], [.5, .6, .7]], requires_grad=True)
    row, col = _competition_features(a, valid, iou)
    assert not row.requires_grad and not col.requires_grad
    t = torch.tanh(torch.tensor(1.)).item()
    u = torch.tanh(torch.tensor(.5)).item()
    torch.testing.assert_close(row, torch.tensor([[1., t, t, .9], [1., u, 0., .4], [0., 0., 0., .7]]))
    torch.testing.assert_close(col, torch.tensor([[1., t, 0., .5], [1., u, u, .6], [0., 0., 0., .9]]))


def test_bft_initialization_and_training():
    cfg = load_config("configs/stratamot/bft.yaml")
    assert cfg["RIDE_URAD_COMP_HEAD"] is True
    base = cfg.copy()
    del base["RIDE_URAD_COMP_HEAD"]
    validate_model_config(base, dict(base, RIDE_URAD_COMP_HEAD=False))
    with pytest.raises(ValueError, match="RIDE_URAD_COMP_HEAD"):
        validate_model_config(base, cfg)
    torch.manual_seed(3407)
    ref = OursTracker(config=base).eval()
    torch.manual_seed(3407)
    model = OursTracker(config=cfg).eval()
    assert sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in ref.parameters()) == 2048
    for name, w in model.state_dict().items():
        old = ref.state_dict()[name]
        if name in ("birth_head.0.weight", "miss_head.0.weight"):
            old = torch.nn.functional.pad(old, (0, 4))
        assert torch.equal(w, old), name

    mem = UnifiedIdentityMemory(hidden_dim=256, history_length=5, max_age=10, bootstrap_empty=True)
    x, boxes, scores = torch.randn(3, 256), torch.rand(3, 4), torch.full((3,), .9)
    with torch.no_grad():
        for time in (1., 2.):
            history = mem.read(time)
            expected = ref(x, boxes, scores, history)
            out = model(x, boxes, scores, history)
            for key in ("birth_logits", "miss_logits", "assoc_logits"):
                torch.testing.assert_close(out[key], expected[key])
            if time == 1.:
                mem.write(ref, expected, x, boxes, scores, time)
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=.01)
    out = model(x, boxes, scores, history)
    (out["birth_logits"].sum() + out["miss_logits"].sum()).backward()
    assert all(p.grad is None for p in model.association_head.parameters())
    opt.step()
    for head in (model.birth_head, model.miss_head):
        new = head[0].weight[:, -4:]
        assert new.isfinite().all() and new.count_nonzero() > 0


def test_urad_b_virtual_tokens_forward_backward_empty_and_batched():
    """URAD-B virtual hypothesis tokens handle empty/non-empty frames, gradients, and batched parity."""
    from tools.stratamot.engine import _batched_model_forward

    cfg = dict(load_config("configs/stratamot/bft.yaml"), RIDE_URAD_VIRTUAL_TOKENS=True)
    assert cfg["RIDE_URAD_VIRTUAL_TOKENS"] is True
    base = cfg.copy()
    del base["RIDE_URAD_VIRTUAL_TOKENS"]
    validate_model_config(base, dict(base, RIDE_URAD_VIRTUAL_TOKENS=False))
    with pytest.raises(ValueError, match="RIDE_URAD_VIRTUAL_TOKENS"):
        validate_model_config(base, cfg)

    small_cfg = dict(
        RIDE_DIM=32, RIDE_HEADS=4, RIDE_DECODER_LAYERS=2, RIDE_TEMPORAL_LAYERS=1, RIDE_FFN_DIM=64,
        RIDE_USE_ROI_REID=False, RIDE_USE_PAIR_REID=False, RIDE_DECODER_HISTORY=False,
        RIDE_USE_MOTION_VARIANCE=False, RIDE_USE_MOTION_REFINEMENT=True,
        RIDE_URAD_VIRTUAL_TOKENS=True,
    )
    torch.manual_seed(7)
    model = OursTracker(config=small_cfg, hidden_dim=32)
    # Non-zero virtual-token head weights so virtual token path actively affects outputs
    with torch.no_grad():
        for head in (model.birth_head, model.miss_head):
            head[0].weight[:, -32:].normal_(0.0, 0.1)

    mem = UnifiedIdentityMemory(hidden_dim=32, history_length=5, max_age=10, bootstrap_empty=True)
    # Empty tracks (first frame, M=0)
    x1, b1, s1 = torch.randn(3, 32), torch.rand(3, 4), torch.full((3,), 0.9)
    o1 = model(x1, b1, s1, mem.read(1.0))
    assert o1["birth_logits"].shape == (3,) and torch.isfinite(o1["birth_logits"]).all()
    mem.write(model, o1, x1, b1, s1, 1.0)

    # Non-empty frame + backward verifies gradients reach virtual token layers
    x2, b2, s2 = torch.randn(3, 32), torch.rand(3, 4), torch.full((3,), 0.9)
    o2 = model(x2, b2, s2, mem.read(2.0))
    loss = o2["birth_logits"].sum() + o2["miss_logits"].sum() + o2["assoc_logits"][torch.isfinite(o2["assoc_logits"])].sum()
    loss.backward()
    assert model.birth_token_init[0].weight.grad is not None and model.miss_token_init[0].weight.grad is not None
    assert model.layers[0].birth_proj.weight.grad is not None and model.layers[0].miss_proj.weight.grad is not None

    # Empty detections (N=0)
    model.eval()
    with torch.no_grad():
        o3 = model(torch.empty(0, 32), torch.empty(0, 4), torch.empty(0), mem.read(3.0))
        assert o3["birth_logits"].shape == (0,) and o3["miss_logits"].shape == (len(mem),)

    # Batched multi-stream forward matches sequential bit-for-bit (no cross-stream IoU/token leakage)
    mem_a = UnifiedIdentityMemory(hidden_dim=32, history_length=5, max_age=10, bootstrap_empty=True)
    mem_b = UnifiedIdentityMemory(hidden_dim=32, history_length=5, max_age=10, bootstrap_empty=True)
    with torch.no_grad():
        fa, ba, sa = torch.randn(2, 32), torch.rand(2, 4), torch.full((2,), 0.9)
        fb, bb, sb = torch.randn(3, 32), torch.rand(3, 4), torch.full((3,), 0.85)
        mem_a.write(model, model(fa, ba, sa, mem_a.read(1.0)), fa, ba, sa, 1.0)
        mem_b.write(model, model(fb, bb, sb, mem_b.read(1.0)), fb, bb, sb, 1.0)
        fa2, ba2, sa2 = torch.randn(3, 32), torch.rand(3, 4), torch.full((3,), 0.9)
        fb2, bb2, sb2 = torch.randn(2, 32), torch.rand(2, 4), torch.full((2,), 0.85)
        st_a, st_b = mem_a.read(2.0), mem_b.read(2.0)
        seq_a = model(fa2, ba2, sa2, st_a)
        seq_b = model(fb2, bb2, sb2, st_b)
        batched = _batched_model_forward(model, [
            {"features": fa2, "boxes": ba2, "scores": sa2, "history": st_a, "forced": None},
            {"features": fb2, "boxes": bb2, "scores": sb2, "history": st_b, "forced": None},
        ])
        for seq_out, bat_out in zip((seq_a, seq_b), batched):
            for key in ("assoc_logits", "birth_logits", "miss_logits"):
                torch.testing.assert_close(seq_out[key], bat_out[key], atol=1e-5, rtol=1e-5)


def test_bidirectional_assignment_loss_edge_cases_and_gradients():
    """E5 column-wise assignment CE calibrates T->D competition safely across all edge cases."""
    from tools.stratamot.criterion import RIDECriterion

    cfg = dict(load_config("configs/stratamot/bft.yaml"), RIDE_BIDIR_ASSIGN_LOSS=True, RIDE_COL_ASSOC_LOSS_WEIGHT=0.5)
    assert cfg["RIDE_URAD_COMP_HEAD"] is True
    assert cfg["RIDE_BIDIR_ASSIGN_LOSS"] is True and cfg["RIDE_COL_ASSOC_LOSS_WEIGHT"] == 0.5

    # Track 0 matched to det 0 (competes with FP det 1 and miss 0);
    # Track 1 missed with finite competing edge from det 1;
    # Track 2 isolated missed (all -inf edges).
    a = torch.tensor([[2.0, -float("inf"), -float("inf")],
                      [1.5, 0.8, -float("inf")]], requires_grad=True)
    b = torch.tensor([-1.0, -0.5], requires_grad=True)
    m = torch.tensor([0.5, 0.2, 1.0], requires_grad=True)
    outputs = {"assoc_logits": a, "birth_logits": b, "miss_logits": m}
    det_ids = torch.tensor([10, -1])
    track_gt = torch.tensor([10, 20, 30])

    off = RIDECriterion({"RIDE_BIDIR_ASSIGN_LOSS": False})(outputs, det_ids, track_gt)
    on = RIDECriterion({"RIDE_BIDIR_ASSIGN_LOSS": True, "RIDE_COL_ASSOC_LOSS_WEIGHT": 0.5})(outputs, det_ids, track_gt)
    assert off["loss_col_assoc"].item() == 0.0
    assert torch.isfinite(on["loss_col_assoc"]) and on["loss_col_assoc"].item() > 0.0
    torch.testing.assert_close(on["loss_total"], off["loss_total"] + 0.5 * on["loss_col_assoc"])

    # Gradient check on column CE: boosts true edge (0, 0), suppresses competing FP edge (1, 0) & miss (0);
    # for missed track 1, boosts miss (1) & suppresses false edge (1, 1); isolated track 2 stays finite (0 grad).
    on["loss_col_assoc"].backward()
    assert torch.isfinite(a.grad).all() and torch.isfinite(m.grad).all()
    assert a.grad[0, 0] < 0 and a.grad[1, 0] > 0 and m.grad[0] > 0
    assert m.grad[1] < 0 and a.grad[1, 1] > 0 and m.grad[2] == 0.0

    # allow_missing_targets=True: continuing track with dropped (-inf) GT edge must be excluded cleanly
    a_drop = torch.tensor([[-float("inf"), 0.5]], requires_grad=True)
    b_drop = torch.tensor([0.0], requires_grad=True)
    m_drop = torch.tensor([0.3, 0.4], requires_grad=True)
    res_drop = RIDECriterion({"RIDE_BIDIR_ASSIGN_LOSS": True})(
        {"assoc_logits": a_drop, "birth_logits": b_drop, "miss_logits": m_drop},
        torch.tensor([10]), torch.tensor([10, 20]), allow_missing_targets=True,
    )
    assert torch.isfinite(res_drop["loss_col_assoc"]) and torch.isfinite(res_drop["loss_total"])
    res_drop["loss_col_assoc"].backward()
    assert torch.isfinite(m_drop.grad).all() and m_drop.grad[0] == 0.0

    # Empty frames (N=0 or M=0) stay finite and zero
    crit = RIDECriterion({"RIDE_BIDIR_ASSIGN_LOSS": True})
    for n, k in ((0, 2), (2, 0), (0, 0)):
        out_e = {"assoc_logits": torch.empty(n, k), "birth_logits": torch.zeros(n), "miss_logits": torch.zeros(k)}
        res_e = crit(out_e, torch.full((n,), -1, dtype=torch.long), torch.arange(k))
        assert res_e["loss_col_assoc"].item() == 0.0 and torch.isfinite(res_e["loss_total"])




@pytest.mark.parametrize("isolated", [0, 9])
def test_column_loss_averages_only_competing_tracks(isolated):
    from tools.stratamot.criterion import RIDECriterion

    # One match, one contested miss, then tracks with no detection candidates.
    a = torch.tensor([[0., 0.] + [-torch.inf] * isolated], requires_grad=True)
    m = torch.zeros(2 + isolated, requires_grad=True)
    out = dict(assoc_logits=a, birth_logits=torch.zeros(1), miss_logits=m)
    result = RIDECriterion({"RIDE_BIDIR_ASSIGN_LOSS": True})(out, [0], torch.arange(len(m)))
    loss = result["loss_col_assoc"]
    torch.testing.assert_close(loss, torch.tensor(2.).log())
    loss.backward()
    expected = torch.tensor([-.25, .25] + [0.] * isolated)
    torch.testing.assert_close(a.grad[0], expected)
    torch.testing.assert_close(m.grad, -expected)


def test_all_isolated_tracks_keep_miss_bce_only():
    from tools.stratamot.criterion import RIDECriterion

    a = torch.full((1, 2), -torch.inf, requires_grad=True)
    m = torch.zeros(2, requires_grad=True)
    out = dict(assoc_logits=a, birth_logits=torch.zeros(1), miss_logits=m)
    result = RIDECriterion({"RIDE_BIDIR_ASSIGN_LOSS": True})(out, [-1], [1, 2])
    assert result["loss_col_assoc"].item() == 0
    result["loss_total"].backward()
    torch.testing.assert_close(m.grad, torch.full_like(m, -0.025))
    assert not a.grad.any()


def test_e7_no_l2_drops_temporal_encoder_and_p0_guards():
    """E7 disables L2 temporal_encoder cleanly (zero dead params) and P0 guards catch config/aux edge cases."""
    cfg_e3 = load_config("configs/stratamot/bft.yaml")
    cfg_e7 = dict(cfg_e3, RIDE_USE_HISTORY=False, RIDE_DECODER_HISTORY=False)
    assert cfg_e7["RIDE_URAD_COMP_HEAD"] is True
    assert cfg_e7["RIDE_USE_HISTORY"] is False and cfg_e7["RIDE_DECODER_HISTORY"] is False

    m_e3 = OursTracker(config=cfg_e3, hidden_dim=256)
    m_e7 = OursTracker(config=cfg_e7, hidden_dim=256)
    assert m_e3.temporal_encoder is not None and m_e7.temporal_encoder is None
    n_e3 = sum(p.numel() for p in m_e3.parameters())
    n_e7 = sum(p.numel() for p in m_e7.parameters())
    assert n_e3 - n_e7 == sum(p.numel() for p in m_e3.temporal_encoder.parameters())

    # End-to-end forward/backward with L1 GRU only (no L2 temporal encoder)
    small_cfg = dict(
        RIDE_DIM=32, RIDE_HEADS=4, RIDE_DECODER_LAYERS=2, RIDE_TEMPORAL_LAYERS=2, RIDE_FFN_DIM=64,
        RIDE_USE_HISTORY=False, RIDE_DECODER_HISTORY=False, RIDE_URAD_COMP_HEAD=True,
        RIDE_USE_ROI_REID=False, RIDE_USE_PAIR_REID=False, RIDE_USE_MOTION_VARIANCE=False,
    )
    m = OursTracker(config=small_cfg, hidden_dim=32)
    assert m.temporal_encoder is None
    mem = UnifiedIdentityMemory(hidden_dim=32, history_length=5, max_age=10, bootstrap_empty=True)
    x1, b1, s1 = torch.randn(3, 32), torch.rand(3, 4), torch.full((3,), 0.9)
    mem.write(m, m(x1, b1, s1, mem.read(1.0)), x1, b1, s1, 1.0,
              assignment={"matches": torch.empty(0, 2, dtype=torch.long), "births": torch.tensor([0, 1, 2])})
    x2, b2, s2 = torch.randn(3, 32), b1.clone(), torch.full((3,), 0.9)
    o2 = m(x2, b2, s2, mem.read(2.0))
    mem.write(m, o2, x2, b2, s2, 2.0, assignment={"matches": torch.tensor([[0, 0], [1, 1], [2, 2]]), "births": torch.empty(0, dtype=torch.long)})
    x3, b3, s3 = torch.randn(3, 32), b1.clone(), torch.full((3,), 0.9)
    o3 = m(x3, b3, s3, mem.read(3.0))
    (o3["birth_logits"].sum() + o3["miss_logits"].sum() + o3["assoc_logits"][torch.isfinite(o3["assoc_logits"])].sum()).backward()
    assert m.query_gru.weight_ih.grad is not None and torch.isfinite(m.query_gru.weight_ih.grad).all()

    # P0 build.py validate_model_config guards
    for key, val in (
        ("RIDE_USE_HISTORY", False),
        ("RIDE_L1_TYPE", "ema"),
        ("RIDE_L1_EMA_ALPHA", 0.5),
        ("RIDE_USE_REID_GATE_BIAS", True),
        ("RIDE_DECODER_NODE_SELF_ATTN", False),
    ):
        with pytest.raises(ValueError, match=key):
            validate_model_config(cfg_e3, dict(cfg_e3, **{key: val}))
