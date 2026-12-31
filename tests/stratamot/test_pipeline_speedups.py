"""Parity and safety tests for forward/backward pipeline optimizations."""
import torch
from torch import nn

from models.stratamot import OursTracker, TrackMemory, TrackRecord
from models.stratamot.relational_layer import segment_attention
from tools.stratamot.criterion import RIDECriterion
from tools.stratamot.engine import _batched_model_forward, _no_grad_autocast_safe, compute_clip
from utils.nested_tensor import NestedTensor


def test_segment_attention_detached_amax_matches_exact_softmax_grad():
    torch.manual_seed(7)
    e, count, dim = 40, 8, 16
    values = torch.randn(e, dim, requires_grad=True)
    logits = torch.randn(e, requires_grad=True)
    indices = torch.randint(0, count, (e,))

    out = segment_attention(values, logits, indices, count)
    loss = (out * torch.randn_like(out)).sum()
    g_val, g_log = torch.autograd.grad(loss, (values, logits))

    # Compare against exact per-segment F.softmax reference.
    v_ref = values.detach().clone().requires_grad_(True)
    l_ref = logits.detach().clone().requires_grad_(True)
    ref_rows = []
    for seg in range(count):
        mask = indices == seg
        if mask.any():
            w = torch.softmax(l_ref[mask], dim=0)
            ref_rows.append((w[:, None] * v_ref[mask]).sum(dim=0))
        else:
            ref_rows.append(torch.zeros(dim))
    ref_out = torch.stack(ref_rows, dim=0)
    torch.testing.assert_close(out, ref_out, atol=1e-6, rtol=1e-5)

    # Use same upstream gradient to check exact backward match.
    upstream = torch.randn_like(out)
    gv1, gl1 = torch.autograd.grad((segment_attention(values, logits, indices, count) * upstream).sum(), (values, logits))
    gv2, gl2 = torch.autograd.grad((ref_out * upstream).sum(), (v_ref, l_ref))
    torch.testing.assert_close(gv1, gv2, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(gl1, gl2, atol=1e-6, rtol=1e-5)


def test_all_valid_fast_path_and_last_box_reuse_match_raw_dict():
    torch.manual_seed(19)
    cfg = dict(
        RIDE_DIM=32, RIDE_HEADS=4, RIDE_FFN_DIM=64, RIDE_DECODER_LAYERS=3,
        RIDE_TEMPORAL_LAYERS=2, RIDE_USE_RELATIONS=False, RIDE_DECODER_HISTORY=False,
        RIDE_USE_MOTION_VARIANCE=False, RIDE_USE_MOTION_REFINEMENT=True,
        RIDE_URAD_COMP_HEAD=True, RIDE_MEMORY_GEOM=True,
        RIDE_MEMORY_READ_QUALITY=True, RIDE_MEMORY_CLEAN_ANCHOR=True,
    )
    model = OursTracker(config=cfg, hidden_dim=32)
    mem = TrackMemory(32, history_length=6, max_age=10)
    for tid in range(1, 7):
        r = TrackRecord(
            tid, tid, torch.randn(32), torch.randn(4) * 0.01, 4.0,
            [torch.randn(32) for _ in range(3)],
            [torch.tensor([0.1 * tid, 0.5, 0.12, 0.2]) for _ in range(3)],
            [1.0, 2.0, 4.0],
            [torch.rand(7) for _ in range(3)],
        )
        r.init_buffers(6)
        mem.records.append(r)

    # Compare all_valid=True fast path vs raw dict (all_valid absent) in both forward and backward.
    f1 = torch.randn(8, 32, requires_grad=True)
    f2 = f1.detach().clone().requires_grad_(True)
    boxes = torch.rand(8, 4).clamp(0.1, 0.8)
    scores = torch.full((8,), 0.85)
    h_fast = mem.as_dict(5.0, device=f1.device, dtype=f1.dtype, include_reid=False)
    h_raw = {k: v for k, v in h_fast.items() if k != "all_valid"}

    o_fast = model(f1, boxes, scores, h_fast)
    o_raw = model(f2, boxes, scores, h_raw)
    for key in ("assoc_logits", "birth_logits", "miss_logits", "motion_boxes", "track_nodes", "det_nodes"):
        torch.testing.assert_close(o_fast[key], o_raw[key], atol=0.0, rtol=0.0)
    g1, = torch.autograd.grad(o_fast["birth_logits"].sum() + o_fast["miss_logits"].sum(), f1)
    g2, = torch.autograd.grad(o_raw["birth_logits"].sum() + o_raw["miss_logits"].sum(), f2)
    torch.testing.assert_close(g1, g2, atol=0.0, rtol=0.0)


def test_batched_context_fast_mode_matches_full_mode():
    torch.manual_seed(23)
    cfg = dict(
        RIDE_DIM=24, RIDE_HEADS=4, RIDE_FFN_DIM=48, RIDE_DECODER_LAYERS=2,
        RIDE_TEMPORAL_LAYERS=1, RIDE_USE_RELATIONS=False, RIDE_DECODER_HISTORY=False,
        RIDE_USE_MOTION_VARIANCE=False, RIDE_URAD_COMP_HEAD=True,
        RIDE_MEMORY_GEOM=True, RIDE_MEMORY_READ_QUALITY=True, RIDE_MEMORY_CLEAN_ANCHOR=True,
    )
    model = OursTracker(config=cfg, hidden_dim=24).eval()
    streams = []
    for n_det, n_trk, t_now in ((5, 4, 6.0), (3, 0, 8.0)):
        mem = TrackMemory(24, history_length=5, max_age=10)
        for tid in range(1, n_trk + 1):
            r = TrackRecord(
                tid, tid, torch.randn(24), torch.zeros(4), t_now - 1.0,
                [torch.randn(24)], [torch.tensor([0.15 * tid, 0.5, 0.1, 0.2])],
                [t_now - 1.0], [torch.rand(7)],
            )
            r.init_buffers(5)
            mem.records.append(r)
        streams.append({
            "features": torch.randn(n_det, 24),
            "boxes": torch.rand(n_det, 4).clamp(0.1, 0.8),
            "scores": torch.full((n_det,), 0.8),
            "history": mem.as_dict(t_now, torch.device("cpu"), torch.float32, include_reid=False),
            "forced": None,
            "det_reid": None,
        })

    full_outs = _batched_model_forward(model, streams, return_full=True)
    ctx_outs, ctx_edge_max = _batched_model_forward(model, streams, return_full=False)
    for fo, co in zip(full_outs, ctx_outs):
        for key in ("assoc_logits", "birth_logits", "miss_logits", "track_nodes", "motion_boxes"):
            torch.testing.assert_close(co[key], fo[key], atol=0.0, rtol=0.0)
    expected_max = max(len(fo["pair_indices"]) for fo in full_outs)
    assert int(ctx_edge_max.item()) == expected_max


def test_no_grad_autocast_safe_caches_within_scope_and_preserves_subsequent_grads():
    """Repeated BF16 calls inside _no_grad_autocast_safe must not poison later grad-enabled Tracker/Detector grads."""
    class _TinyDet(nn.Module):
        def __init__(self, dim=16):
            super().__init__()
            self.conv = nn.Conv2d(3, dim, 3, padding=1)
            self.proj = nn.Linear(dim, dim)
            self.cls_head = nn.Linear(dim, 1)
            self.box_head = nn.Linear(dim, 4)

        def forward(self, samples, return_backbone_feats=False):
            x = self.conv(samples.tensors).mean(dim=(-2, -1))
            q = self.proj(x)[:, None, :].expand(-1, 3, -1)
            return {"outputs": q, "pred_logits": self.cls_head(q) + 2.0,
                    "pred_boxes": self.box_head(q).sigmoid().clamp(0.1, 0.9)}

    class _TinyCrit(nn.Module):
        weight_dict = {"loss_ce": 1.0}

        def matcher(self, raw, targets):
            return [(torch.arange(len(t["boxes"])), torch.arange(len(t["boxes"]))) for t in targets]

        def forward(self, raw, targets, batch_len=1):
            return {"loss_ce": raw["pred_logits"].square().mean()}, self.matcher(raw, targets)

    cfg = dict(
        RIDE_DIM=16, RIDE_HEADS=4, RIDE_FFN_DIM=32, RIDE_DECODER_LAYERS=1,
        RIDE_TEMPORAL_LAYERS=1, RIDE_USE_RELATIONS=False, RIDE_DECODER_HISTORY=False,
        RIDE_USE_ROI_REID=False, RIDE_CONTEXT_FRAMES=3, RIDE_HISTORY_LENGTH=5,
        MISS_TOLERANCE=10, RIDE_TBPTT_STEPS=3, DETR_NUM_TRAIN_FRAMES=2,
        RIDE_CONTEXT_DETR_CHUNK=1, DET_THRESH=0.3, NEWBORN_THRESH=0.6,
        RIDE_TEACHER_EPOCHS=1, RIDE_SCHEDULED_EPOCHS=0,
    )
    torch.manual_seed(31)
    model = OursTracker(detector=_TinyDet(16), config=cfg, hidden_dim=16)
    imgs = torch.randn(2, 6, 3, 8, 8)
    masks = torch.zeros(2, 6, 8, 8, dtype=torch.bool)
    anns = [[{
        "bbox": torch.tensor([[0.25, 0.3, 0.2, 0.2], [0.75, 0.7, 0.2, 0.2]]),
        "category": torch.tensor([0, 0], dtype=torch.long),
        "id": torch.tensor([1 + 10 * b, 2 + 10 * b], dtype=torch.long),
    } for _ in range(6)] for b in range(2)]
    metas = [[{"frame_idx": t + 1, "is_static": False} for t in range(6)] for _ in range(2)]
    batch = {"images": NestedTensor(imgs, masks), "annotations": anns, "metas": metas}

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, cache_enabled=True):
        # Multi-chunk DETR + multi-frame Tracker context followed by supervised window in ONE outer autocast scope.
        loss, _ = compute_clip(model, batch, _TinyCrit(), RIDECriterion(cfg), cfg, epoch=0, start=0, stop=6)
    loss.backward()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("detector.") or name.startswith(("det_feature.", "query_gru.", "association_head.")):
            assert param.grad is not None, f"Missing grad on {name}"
            assert param.grad.isfinite().all(), f"Non-finite grad on {name}"
            assert float(param.grad.abs().max()) > 0.0, f"Zero grad on {name}"

    # Direct nested _no_grad_autocast_safe sanity check for Linear, Conv2d, and GRUCell
    lin = nn.Linear(16, 16)
    conv = nn.Conv2d(3, 8, 3, padding=1)
    gru = nn.GRUCell(16, 16)
    x = torch.randn(4, 16)
    h = torch.randn(4, 16)
    img = torch.randn(2, 3, 6, 6)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, cache_enabled=True):
        with _no_grad_autocast_safe("cpu"):
            for _ in range(3):
                _ = lin(x)
                _ = conv(img)
                _ = gru(x, h)
        y = lin(x).sum() + conv(img).sum() + gru(x, h).sum()
    y.backward()
    for mod in (lin, conv, gru):
        for p in mod.parameters():
            assert p.grad is not None and float(p.grad.abs().max()) > 0.0
