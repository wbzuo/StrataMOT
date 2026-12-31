"""Unit tests for Official MOTIP + L3 wrapper (T0/T1/T2) and Stage-2 MOTIP RoI-ReID."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn
import torchvision

from models.deformable_detr.backbone import BackboneBase, FrozenBatchNorm2d, Joiner
from models.deformable_detr.deformable_detr import DeformableDETR
from models.deformable_detr.position_encoding import PositionEmbeddingSine
from models.motip.motip import MOTIP
from models.stratamot.appearance import PureVisualAppearanceHead
from models.stratamot.detection_adapter import run_detector_with_backbone_feats
from models.stratamot.dual_memory import DualTimescaleIdentityBank
from models.runtime_tracker import RuntimeTracker
from tools.stratamot.eval_motip_l3 import (
    MotipL3Tracker,
    resolve_motip_dormant_parameters,
    resolve_motip_l3_mode,
)
from utils.nested_tensor import NestedTensor


class _DummyMotipModel(nn.Module):
    """Minimal mock of official MOTIP model for deterministic CPU testing."""

    def __init__(self, num_id_vocabulary: int = 8):
        super().__init__()
        self.num_id_vocabulary = num_id_vocabulary
        self._dummy_param = nn.Parameter(torch.zeros(1))
        self.last_return_backbone_feats = None
        self.detr = self._detr_proxy

    def _detr_proxy(self, frames):
        self.last_return_backbone_feats = True
        return frames

    def forward(self, frames=None, seq_info=None, part: str = "detr", return_backbone_feats: bool = False):
        if part == "detr":
            self.last_return_backbone_feats = bool(return_backbone_feats)
            return frames  # Pass pre-built dict directly as frames.
        if part == "trajectory_modeling":
            return seq_info
        if part == "id_decoder":
            # Predict high score for any active trajectory slot with cosine > 0.85 to current embed.
            traj_f = seq_info["trajectory_features"][0, 0]   # (T, M, C)
            traj_m = seq_info["trajectory_masks"][0, 0]      # (T, M)
            traj_lbl = seq_info["trajectory_id_labels"][0, 0, 0]  # (M,)
            unk_f = seq_info["unknown_features"][0, 0, 0]    # (N, C)
            n = unk_f.shape[0]
            logits = torch.full((n, self.num_id_vocabulary + 1), -5.0, device=unk_f.device, dtype=unk_f.dtype)
            logits[:, self.num_id_vocabulary] = 1.0  # newborn baseline
            if traj_f.shape[0] > 0 and traj_f.shape[1] > 0:
                valid = ~traj_m
                for m_idx in range(traj_f.shape[1]):
                    valid_t = valid[:, m_idx].nonzero(as_tuple=False)
                    if len(valid_t) == 0:
                        continue
                    last_f = traj_f[valid_t[-1, 0], m_idx]
                    lbl = int(traj_lbl[m_idx].item())
                    sims = torch.nn.functional.cosine_similarity(unk_f, last_f[None], dim=-1)
                    for i in range(n):
                        if float(sims[i].item()) > 0.85:
                            logits[i, lbl] = 6.0
            return logits[None, None, None], None, None
        raise ValueError(f"Unknown part: {part}")


class _CpuStubTransformer(nn.Module):
    """CPU-only stub replacing CUDA MSDeformAttn while running real ResNet-50 + DeformableDETR.forward."""

    def __init__(self, d_model: int = 256):
        super().__init__()
        self.d_model = d_model
        self.decoder = SimpleNamespace(num_layers=1, bbox_embed=None)

    def forward(self, srcs, masks, pos, query_embed):
        bsz = srcs[0].shape[0]
        n_q = query_embed.shape[0]
        pooled = srcs[0].mean(dim=(-2, -1))  # (B, C)
        hs = pooled[:, None, :].expand(bsz, n_q, self.d_model)[None].clone()  # (1, B, Q, C)
        init_ref = torch.full((bsz, n_q, 2), 0.5, device=srcs[0].device, dtype=srcs[0].dtype)
        inter_ref = torch.full((1, bsz, n_q, 4), 0.5, device=srcs[0].device, dtype=srcs[0].dtype)
        return hs, init_ref, inter_ref, None, None


def _build_offline_real_motip(num_queries: int = 8) -> MOTIP:
    bb = BackboneBase(
        torchvision.models.resnet50(weights=None, norm_layer=FrozenBatchNorm2d),
        train_backbone=False,
        return_interm_layers=True,
    )
    joiner = Joiner(bb, PositionEmbeddingSine(128, normalize=True))
    joiner.strides = bb.strides
    joiner.num_channels = bb.num_channels
    detr = DeformableDETR(
        backbone=joiner,
        transformer=_CpuStubTransformer(d_model=256),
        num_classes=1,
        num_queries=num_queries,
        num_feature_levels=4,
        aux_loss=False,
        with_box_refine=False,
        two_stage=False,
    )
    return MOTIP(
        detr=detr,
        detr_framework="deformable_detr",
        only_detr=True,
        trajectory_modeling=None,
        id_decoder=None,
    )


def _make_frame(embeds_and_boxes, device, *, dtype=torch.float32, with_backbone: bool = False,
                patterns: list[tuple[list[float], torch.Tensor]] | None = None):
    if not embeds_and_boxes:
        out = {
            "pred_logits": torch.zeros((1, 0, 1), device=device, dtype=dtype),
            "pred_boxes": torch.zeros((1, 0, 4), device=device, dtype=dtype),
            "outputs": torch.zeros((1, 0, 256), device=device, dtype=dtype),
        }
    else:
        n = len(embeds_and_boxes)
        logits = torch.full((1, n, 1), 4.0, device=device, dtype=dtype)  # sigmoid ~ 0.98
        boxes = torch.tensor([[b for _, b in embeds_and_boxes]], dtype=dtype, device=device)
        embeds = torch.stack([e for e, _ in embeds_and_boxes], dim=0)[None].to(device=device, dtype=dtype)
        out = {"pred_logits": logits, "pred_boxes": boxes, "outputs": embeds}
    if with_backbone:
        # 128x128 padded, 128x128 valid -> C2=32x32 (stride 4), C3=16x16 (stride 8), C4=8x8 (stride 16)
        c2 = torch.zeros((1, 256, 32, 32), device=device, dtype=dtype)
        c3 = torch.zeros((1, 512, 16, 16), device=device, dtype=dtype)
        c4 = torch.zeros((1, 1024, 8, 8), device=device, dtype=dtype)
        for box, vec in (patterns or []):
            cx, cy, bw, bh = box
            for feat, size in ((c2, 32), (c3, 16), (c4, 8)):
                x1 = max(0, int((cx - 0.5 * bw) * size))
                x2 = min(size, max(x1 + 1, int((cx + 0.5 * bw) * size) + 1))
                y1 = max(0, int((cy - 0.5 * bh) * size))
                y2 = min(size, max(y1 + 1, int((cy + 0.5 * bh) * size) + 1))
                ch = feat.shape[1]
                v = vec.to(device=device, dtype=dtype)
                rep = (ch + len(v) - 1) // len(v)
                feat[0, :, y1:y2, x1:x2] = v.repeat(rep)[:ch, None, None]
        out["backbone_c2"] = c2
        out["backbone_c3"] = c3
        out["backbone_c4"] = c4
        out["valid_hw"] = torch.tensor([[128, 128]], dtype=torch.int64, device=device)
        out["padded_hw"] = torch.tensor([[128, 128]], dtype=torch.int64, device=device)
    return out


def test_motip_l3_tracker_no_l3_matches_official_runtime_tracker():
    from utils.misc import distributed_device
    device = distributed_device()
    model = _DummyMotipModel(num_id_vocabulary=8).to(device)
    e1 = torch.zeros(256, device=device)
    e1[0] = 1.0
    e2 = torch.zeros(256, device=device)
    e2[1] = 1.0
    frames = [
        _make_frame([(e1, [0.2, 0.2, 0.1, 0.2])], device),
        _make_frame([(e1, [0.21, 0.2, 0.1, 0.2]), (e2, [0.7, 0.7, 0.1, 0.2])], device),
        _make_frame([(e2, [0.71, 0.7, 0.1, 0.2])], device),
        _make_frame([(e2, [0.72, 0.7, 0.1, 0.2])], device),
        _make_frame([(e1, [0.22, 0.2, 0.1, 0.2]), (e2, [0.73, 0.7, 0.1, 0.2])], device),
    ]
    kwargs = dict(
        model=model, sequence_hw=(100, 100), miss_tolerance=3,
        det_thresh=0.3, newborn_thresh=0.5, id_thresh=0.2, assignment_protocol="hungarian",
    )
    ref = RuntimeTracker(**kwargs)
    wrapped = MotipL3Tracker(**kwargs, dormant_bank=None)

    for f_idx, frame in enumerate(frames):
        ref.update(frame)
        wrapped.update(frame, frame_idx=f_idx)
        assert model.last_return_backbone_feats is False
        assert torch.equal(ref.get_track_results()["id"], wrapped.get_track_results()["id"])
        assert torch.allclose(ref.get_track_results()["bbox"], wrapped.get_track_results()["bbox"])


def test_motip_l3_tracker_reactivates_retired_track_and_persists_id():
    from utils.misc import distributed_device
    device = distributed_device()
    model = _DummyMotipModel(num_id_vocabulary=8).to(device)

    e1 = torch.zeros(256, device=device)
    e1[0] = 1.0
    e2 = torch.zeros(256, device=device)
    e2[1] = 1.0

    bank = DualTimescaleIdentityBank(
        cos_thresh=0.60, zscore_thresh=-10.0, min_margin=0.03,
        max_dormant_age=50, min_clean_obs=3, restore_anchor=False,
        restore_query_alpha=0.0, use_roi_reid=False, aux_weight=0.0,
        spatial_vel=0.0, spatial_penalty=0.0,
    )
    tracker = MotipL3Tracker(
        model=model, sequence_hw=(100, 100), miss_tolerance=3,
        det_thresh=0.3, newborn_thresh=0.5, id_thresh=0.2,
        assignment_protocol="hungarian", dormant_bank=bank,
    )

    # Frames 0..3: track 0 (e1) accumulates 4 clean observations (>= min_clean_obs=3).
    for f in range(4):
        tracker.update(_make_frame([(e1, [0.2, 0.2, 0.1, 0.2]), (e2, [0.8, 0.8, 0.1, 0.2])], device), frame_idx=f)
    tid_e1_init = int(tracker.get_track_results()["id"][0].item())

    # Frames 4..8: e1 disappears for 5 frames (> miss_tolerance=3) -> retires into dormant_pool.
    for f in range(4, 9):
        tracker.update(_make_frame([(e2, [0.8, 0.8, 0.1, 0.2])], device), frame_idx=f)
    assert tid_e1_init in bank.dormant_pool

    # Frame 9: e1 reappears -> L3 reactivates original tid_e1_init!
    tracker.update(_make_frame([(e1, [0.22, 0.2, 0.1, 0.2]), (e2, [0.8, 0.8, 0.1, 0.2])], device), frame_idx=9)
    assert int(tracker.get_track_results()["id"][0].item()) == tid_e1_init
    assert bank.total_reactivations == 1

    # Frame 10: IDDecoder continues tracking the reactivated slot with the SAME original tid_e1_init!
    tracker.update(_make_frame([(e1, [0.23, 0.2, 0.1, 0.2]), (e2, [0.8, 0.8, 0.1, 0.2])], device), frame_idx=10)
    assert int(tracker.get_track_results()["id"][0].item()) == tid_e1_init


def test_motip_forward_detr_backbone_feats_parity_and_padding():
    torch.manual_seed(0)
    motip = _build_offline_real_motip(num_queries=6).eval()

    imgs = torch.randn(1, 3, 128, 128)
    mask = torch.ones((1, 128, 128), dtype=torch.bool)
    mask[:, :96, :112] = False  # Real right/bottom padding as produced by size_divisibility=32.
    nested = NestedTensor(imgs, mask)

    with torch.no_grad():
        out_plain = motip(frames=nested, part="detr")
        out_feats = run_detector_with_backbone_feats(motip.detr, nested, return_backbone_feats=True)

    assert "backbone_c2" not in out_plain
    for key in ("pred_logits", "pred_boxes", "outputs"):
        assert torch.equal(out_plain[key], out_feats[key])

    assert out_feats["backbone_c2"].shape == (1, 256, 32, 32)
    assert out_feats["backbone_c3"].shape == (1, 512, 16, 16)
    assert out_feats["backbone_c4"].shape == (1, 1024, 8, 8)
    assert out_feats["valid_hw"].tolist() == [[96, 112]]
    assert out_feats["padded_hw"].tolist() == [[128, 128]]

    head = PureVisualAppearanceHead(out_dim=256, fpn_dim=128).eval()
    boxes = torch.tensor([[0.25, 0.25, 0.2, 0.3], [0.75, 0.70, 0.2, 0.3]], dtype=torch.float32)
    with torch.no_grad():
        emb = head(out_feats, boxes, out_feats["valid_hw"], out_feats["padded_hw"], batch_index=0)
    assert emb.shape == (2, 256)
    assert torch.isfinite(emb).all()
    assert torch.allclose(emb.norm(dim=-1), torch.ones(2), atol=1e-5)


def test_motip_l3_tracker_t2_roi_reactivates_and_guards_default_bank():
    from utils.misc import distributed_device
    torch.manual_seed(7)
    device = distributed_device()
    model = _DummyMotipModel(num_id_vocabulary=8).to(device)
    head = PureVisualAppearanceHead(out_dim=256, fpn_dim=64).to(device).eval()

    # Deliberately pass a bank with default restore_anchor=True, restore_query_alpha=0.5 to verify safe guard.
    bank = DualTimescaleIdentityBank(
        cos_thresh=0.60, zscore_thresh=-10.0, min_margin=0.03,
        max_dormant_age=50, min_clean_obs=3,
        restore_anchor=True, restore_query_alpha=0.5,
        aux_weight=0.0, spatial_vel=0.0, spatial_penalty=0.0,
    )
    tracker = MotipL3Tracker(
        model=model, sequence_hw=(128, 128), miss_tolerance=3,
        det_thresh=0.3, newborn_thresh=0.5, id_thresh=0.2,
        assignment_protocol="hungarian", dormant_bank=bank,
        appearance_head=head, dormant_feature_source="roi",
    )
    assert bank.restore_anchor is False and bank.restore_query_alpha == 0.0

    # Three orthogonal visual crop patterns (e1 vs e2 vs e3); DETR embeds on reappearance are deliberately ambiguous!
    vis1 = torch.zeros(32); vis1[:8] = 3.0
    vis2 = torch.zeros(32); vis2[8:16] = 3.0
    vis3 = torch.zeros(32); vis3[16:24] = 3.0

    e1 = torch.zeros(256, device=device); e1[0] = 1.0
    e2 = torch.zeros(256, device=device); e2[1] = 1.0
    e3 = torch.zeros(256, device=device); e3[2] = 1.0
    e_ambig = torch.zeros(256, device=device); e_ambig[10] = 1.0  # Unseen DETR query -> forces newborn Birth!

    b1 = [0.20, 0.25, 0.15, 0.20]
    b2 = [0.75, 0.25, 0.15, 0.20]
    b3 = [0.75, 0.75, 0.15, 0.20]

    # Frames 0..3: track e1 and e2 accumulate 4 clean RoI observations; e3 stays active throughout.
    for f in range(4):
        frame = _make_frame(
            [(e1, b1), (e2, b2), (e3, b3)], device, with_backbone=True,
            patterns=[(b1, vis1), (b2, vis2), (b3, vis3)],
        )
        tracker.update(frame, frame_idx=f)
        assert model.last_return_backbone_feats is True
    init_ids = tracker.get_track_results()["id"].tolist()
    tid_1, tid_2 = init_ids[0], init_ids[1]

    # Frame 4: empty detection frame must not crash RoI extraction.
    tracker.update(_make_frame([], device, with_backbone=True), frame_idx=4)
    assert len(tracker.get_track_results()["id"]) == 0

    # Frames 5..9: only e3 visible -> both tid_1 and tid_2 retire into dormant_pool (2 dormant candidates!).
    for f in range(5, 10):
        frame = _make_frame([(e3, b3)], device, with_backbone=True, patterns=[(b3, vis3)])
        tracker.update(frame, frame_idx=f)
    assert tid_1 in bank.dormant_pool and tid_2 in bank.dormant_pool

    # Frame 10: tid_1 reappears with ambiguous DETR embed but vis1 visual crop -> P0 RoI-L3 picks tid_1 over tid_2!
    b1_new = [0.25, 0.75, 0.15, 0.20]
    frame = _make_frame(
        [(e_ambig, b1_new), (e3, b3)], device, with_backbone=True,
        patterns=[(b1_new, vis1), (b3, vis3)],
    )
    tracker.update(frame, frame_idx=10)
    assert int(tracker.get_track_results()["id"][0].item()) == tid_1
    assert bank.total_reactivations == 1

    # Frame 11: continues tracking reactivated slot with tid_1.
    frame = _make_frame(
        [(e_ambig, b1_new), (e3, b3)], device, with_backbone=True,
        patterns=[(b1_new, vis1), (b3, vis3)],
    )
    tracker.update(frame, frame_idx=11)
    assert int(tracker.get_track_results()["id"][0].item()) == tid_1


def test_motip_l3_tracker_fp16_model_keeps_appearance_head_fp32():
    from utils.misc import distributed_device
    torch.manual_seed(3)
    device = distributed_device()
    model = _DummyMotipModel(num_id_vocabulary=8).to(device)
    head = PureVisualAppearanceHead(out_dim=256, fpn_dim=64).to(device).eval()
    bank = DualTimescaleIdentityBank(
        cos_thresh=0.60, zscore_thresh=-10.0, min_margin=0.03,
        max_dormant_age=50, min_clean_obs=1,
        aux_weight=0.0, spatial_vel=0.0, spatial_penalty=0.0,
    )
    tracker = MotipL3Tracker(
        model=model, sequence_hw=(128, 128), miss_tolerance=3,
        det_thresh=0.3, newborn_thresh=0.5, id_thresh=0.2,
        assignment_protocol="hungarian", dtype=torch.float16,
        dormant_bank=bank, appearance_head=head, dormant_feature_source="roi",
    )
    assert next(tracker.model.parameters()).dtype == torch.float16
    assert next(tracker.appearance_head.parameters()).dtype == torch.float32

    e1 = torch.zeros(256, device=device, dtype=torch.float16); e1[0] = 1.0
    b1 = [0.3, 0.3, 0.2, 0.2]
    vis1 = torch.ones(32)
    frame = _make_frame([(e1, b1)], device, dtype=torch.float16, with_backbone=True, patterns=[(b1, vis1)])
    tracker.update(frame, frame_idx=0)
    tid = int(tracker.get_track_results()["id"][0].item())
    assert tid in bank.active_entries
    assert bank.active_entries[tid].ema_proto.dtype == torch.float32
    assert torch.isfinite(bank.active_entries[tid].ema_proto).all()


def test_motip_l3_cli_resolvers_and_guards():
    assert resolve_motip_l3_mode(True, "head.pth", "roi") is None
    assert resolve_motip_l3_mode(False, None, "auto") == "detr"
    assert resolve_motip_l3_mode(False, "head.pth", "auto") == "roi"
    assert resolve_motip_l3_mode(False, "head.pth", "detr") == "detr"
    with pytest.raises(ValueError, match="requires --roi-reid-ckpt"):
        resolve_motip_l3_mode(False, None, "roi")

    for miss_tol, expected_age in ((20, 160), (30, 240), (60, 480)):
        cfg = {"MISS_TOLERANCE": miss_tol}
        args = SimpleNamespace(
            dormant_age_mult=8.0, cos_thresh=0.60, zscore_thresh=1.0, min_margin=0.03,
            max_dormant_size=64, dual_ema_mode="max", spatial_vel=0.0, spatial_penalty=0.0,
            aux_weight=0.0, restore_anchor=None, restore_query_alpha=None,
        )
        p = resolve_motip_dormant_parameters(cfg, args, feature_source="roi")
        assert p["max_dormant_age"] == expected_age
        assert p["restore_anchor"] is False
        assert p["restore_query_alpha"] == 0.0
        assert p["use_roi_reid"] is True

    with pytest.raises(ValueError, match="--restore-anchor"):
        resolve_motip_dormant_parameters({"MISS_TOLERANCE": 20}, SimpleNamespace(restore_anchor=True))
    with pytest.raises(ValueError, match="--restore-query-alpha"):
        resolve_motip_dormant_parameters(
            {"MISS_TOLERANCE": 20}, SimpleNamespace(restore_anchor=False, restore_query_alpha=0.5)
        )


