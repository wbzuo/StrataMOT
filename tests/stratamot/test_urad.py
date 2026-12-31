"""Competition head (URAD-A), bidirectional column CE, and L2 ablation contracts."""
import math
import pytest
import torch

from models.stratamot import StrataMOT, UnifiedIdentityMemory
from models.stratamot.model import _competition_features
from tools.stratamot.build import load_config, validate_model_config
from tools.stratamot.criterion import StrataMOTCriterion


@pytest.mark.parametrize("n,m", [(0, 0), (0, 2), (2, 0)])
def test_empty_competition(n, m):
    x = torch.empty(n, m)
    row, col = _competition_features(x, x.bool(), x)
    assert row.shape == (n, 4) and col.shape == (m, 4)
    assert not row.any() and not col.any()


def test_natural_candidates_and_independent_geometry():
    a = torch.tensor([[4., 0., 99.], [-torch.inf, 2., -torch.inf],
                      [-torch.inf, -torch.inf, -torch.inf]], requires_grad=True)
    valid = a.isfinite()
    valid[0, 2] = False
    iou = torch.tensor([[.2, .1, .9], [.2, .3, .4], [.5, .6, .7]], requires_grad=True)
    row, col = _competition_features(a, valid, iou)
    assert not row.requires_grad and not col.requires_grad
    c2 = math.log(3.0) / math.log(17.0)
    c1 = math.log(2.0) / math.log(17.0)
    torch.testing.assert_close(
        row,
        torch.tensor([
            [math.tanh(4.0 / 5.0), math.tanh(4.0 / 5.0), c2, 0.9],
            [math.tanh(2.0 / 5.0), 0.0, c1, 0.4],
            [0.0, 0.0, 0.0, 0.7],
        ]),
    )
    torch.testing.assert_close(
        col,
        torch.tensor([
            [math.tanh(4.0 / 5.0), 0.0, c1, 0.5],
            [math.tanh(2.0 / 5.0), math.tanh(2.0 / 5.0), c2, 0.6],
            [0.0, 0.0, 0.0, 0.9],
        ]),
    )


def test_bft_comp_head_config_and_gradients():
    cfg = load_config("configs/stratamot/bft.yaml")
    assert cfg["COMP_HEAD"] is True
    base = dict(cfg, COMP_HEAD=False)
    validate_model_config(base, dict(base))
    with pytest.raises(ValueError, match="COMP_HEAD"):
        validate_model_config(base, cfg)
    model = StrataMOT(config=cfg)
    ref = StrataMOT(config=base)
    assert sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in ref.parameters()) == 2048

    mem = UnifiedIdentityMemory(hidden_dim=256, history_length=5, max_age=10, bootstrap_empty=True)
    x, boxes, scores = torch.randn(3, 256), torch.rand(3, 4).clamp(0.1, 0.9), torch.full((3,), .9)
    out1 = model(x, boxes, scores, mem.read(1.0))
    mem.write(model, out1, x, boxes, scores, 1.0)
    out2 = model(x, boxes, scores, mem.read(2.0))
    (out2["birth_logits"].sum() + out2["miss_logits"].sum()).backward()
    assert all(p.grad is None for p in model.association_head.parameters())
    for head in (model.birth_head, model.miss_head):
        assert head[0].weight.grad[:, -4:].isfinite().all()
        assert head[0].weight.grad[:, -4:].abs().max() > 0


def test_bidirectional_assignment_loss_edge_cases_and_gradients():
    cfg = load_config("configs/stratamot/bft.yaml")
    assert cfg["COMP_HEAD"] is True
    assert cfg["BIDIR_ASSIGN_LOSS"] is True and cfg["COL_ASSOC_LOSS_WEIGHT"] == 0.5

    a = torch.tensor([[2.0, -float("inf"), -float("inf")],
                      [1.5, 0.8, -float("inf")]], requires_grad=True)
    b = torch.tensor([-1.0, -0.5], requires_grad=True)
    m = torch.tensor([0.5, 0.2, 1.0], requires_grad=True)
    outputs = {"assoc_logits": a, "birth_logits": b, "miss_logits": m}
    det_ids = torch.tensor([10, -1])
    track_gt = torch.tensor([10, 20, 30])

    off = StrataMOTCriterion({"BIDIR_ASSIGN_LOSS": False})(outputs, det_ids, track_gt)
    on = StrataMOTCriterion({"BIDIR_ASSIGN_LOSS": True, "COL_ASSOC_LOSS_WEIGHT": 0.5})(outputs, det_ids, track_gt)
    assert off["loss_col_assoc"].item() == 0.0
    assert torch.isfinite(on["loss_col_assoc"]) and on["loss_col_assoc"].item() > 0.0
    torch.testing.assert_close(on["loss_total"], off["loss_total"] + 0.5 * on["loss_col_assoc"])

    on["loss_col_assoc"].backward()
    assert torch.isfinite(a.grad).all() and torch.isfinite(m.grad).all()
    assert a.grad[0, 0] < 0 and a.grad[1, 0] > 0 and m.grad[0] > 0
    assert m.grad[1] < 0 and a.grad[1, 1] > 0 and m.grad[2] == 0.0

    a_drop = torch.tensor([[-float("inf"), 0.5]], requires_grad=True)
    b_drop = torch.tensor([0.0], requires_grad=True)
    m_drop = torch.tensor([0.3, 0.4], requires_grad=True)
    res_drop = StrataMOTCriterion({"BIDIR_ASSIGN_LOSS": True})(
        {"assoc_logits": a_drop, "birth_logits": b_drop, "miss_logits": m_drop},
        torch.tensor([10]), torch.tensor([10, 20]), allow_missing_targets=True,
    )
    assert torch.isfinite(res_drop["loss_col_assoc"]) and torch.isfinite(res_drop["loss_total"])
    res_drop["loss_col_assoc"].backward()
    assert torch.isfinite(m_drop.grad).all() and m_drop.grad[0] == 0.0

    crit = StrataMOTCriterion({"BIDIR_ASSIGN_LOSS": True})
    for n, k in ((0, 2), (2, 0), (0, 0)):
        out_e = {"assoc_logits": torch.empty(n, k), "birth_logits": torch.zeros(n), "miss_logits": torch.zeros(k)}
        res_e = crit(out_e, torch.full((n,), -1, dtype=torch.long), torch.arange(k))
        assert res_e["loss_col_assoc"].item() == 0.0 and torch.isfinite(res_e["loss_total"])


@pytest.mark.parametrize("isolated", [0, 9])
def test_column_loss_averages_only_competing_tracks(isolated):
    a = torch.tensor([[0., 0.] + [-torch.inf] * isolated], requires_grad=True)
    m = torch.zeros(2 + isolated, requires_grad=True)
    out = dict(assoc_logits=a, birth_logits=torch.zeros(1), miss_logits=m)
    result = StrataMOTCriterion({"BIDIR_ASSIGN_LOSS": True})(out, [0], torch.arange(len(m)))
    loss = result["loss_col_assoc"]
    torch.testing.assert_close(loss, torch.tensor(2.).log())
    loss.backward()
    expected = torch.tensor([-.25, .25] + [0.] * isolated)
    torch.testing.assert_close(a.grad[0], expected)
    torch.testing.assert_close(m.grad, -expected)


def test_all_isolated_tracks_keep_miss_bce_only():
    a = torch.full((1, 2), -torch.inf, requires_grad=True)
    m = torch.zeros(2, requires_grad=True)
    out = dict(assoc_logits=a, birth_logits=torch.zeros(1), miss_logits=m)
    result = StrataMOTCriterion({"BIDIR_ASSIGN_LOSS": True})(out, [-1], [1, 2])
    assert result["loss_col_assoc"].item() == 0
    result["loss_total"].backward()
    torch.testing.assert_close(m.grad, torch.full_like(m, -0.025))
    assert not a.grad.any()


def test_no_l2_drops_temporal_encoder_and_validate_guards():
    cfg_e3 = load_config("configs/stratamot/bft.yaml")
    cfg_e7 = dict(cfg_e3, USE_HISTORY=False)
    m_e3 = StrataMOT(config=cfg_e3, hidden_dim=256)
    m_e7 = StrataMOT(config=cfg_e7, hidden_dim=256)
    assert m_e3.temporal_encoder is not None and m_e7.temporal_encoder is None
    assert sum(p.numel() for p in m_e3.parameters()) - sum(p.numel() for p in m_e7.parameters()) == sum(
        p.numel() for p in m_e3.temporal_encoder.parameters()
    )

    small_cfg = dict(
        DETR_HIDDEN_DIM=32, DETR_NUM_HEADS=4, NUM_ID_DECODER_LAYERS=2, TEMPORAL_LAYERS=2,
        DETR_DIM_FEEDFORWARD=64, USE_HISTORY=False, COMP_HEAD=True,
        USE_ROI_REID=False, USE_PAIR_REID=False,
    )
    m = StrataMOT(config=small_cfg, hidden_dim=32)
    mem = UnifiedIdentityMemory(hidden_dim=32, history_length=5, max_age=10, bootstrap_empty=True)
    x1, b1, s1 = torch.randn(3, 32), torch.rand(3, 4).clamp(0.1, 0.9), torch.full((3,), 0.9)
    mem.write(m, m(x1, b1, s1, mem.read(1.0)), x1, b1, s1, 1.0,
              assignment={"matches": torch.empty(0, 2, dtype=torch.long), "births": torch.tensor([0, 1, 2])})
    x2, b2, s2 = torch.randn(3, 32), b1.clone(), torch.full((3,), 0.9)
    o2 = m(x2, b2, s2, mem.read(2.0))
    mem.write(m, o2, x2, b2, s2, 2.0,
              assignment={"matches": torch.tensor([[0, 0], [1, 1], [2, 2]]), "births": torch.empty(0, dtype=torch.long)})
    x3, b3, s3 = torch.randn(3, 32), b1.clone(), torch.full((3,), 0.9)
    o3 = m(x3, b3, s3, mem.read(3.0))
    (o3["birth_logits"].sum() + o3["miss_logits"].sum() + o3["assoc_logits"][torch.isfinite(o3["assoc_logits"])].sum()).backward()
    assert m.query_gru.weight_ih.grad is not None and torch.isfinite(m.query_gru.weight_ih.grad).all()

    for key, val in (
        ("USE_HISTORY", False),
        ("USE_COARSE_LOGIT_SCALE", False),
        ("CLEAN_GATE_BOX", False),
        ("DECODER_NODE_SELF_ATTN", False),
    ):
        with pytest.raises(ValueError, match=key):
            validate_model_config(cfg_e3, dict(cfg_e3, **{key: val}))
