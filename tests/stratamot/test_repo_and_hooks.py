"""Tests for StrataMOT repository invariants, external DETR hook parity, and stage-switch resume."""
from pathlib import Path
import sys

import torch
from torch import nn

from models.stratamot.detection_adapter import run_detector_with_backbone_feats
from tools.lint_repo_invariants import run_all_checks
from tools.stratamot.engine import _detr_call
from utils.nested_tensor import NestedTensor


class _ToyBackboneBody(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1)
        self.layer2 = nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1)
        self.layer3 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)
        self.layer4 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return {"0": c3, "1": c4, "2": c5}


class _ToyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = _ToyBackboneBody()
        for p in self.body.layer1.parameters():
            p.requires_grad_(False)


class _ToyDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.ModuleList([_ToyBackbone()])
        self.proj = nn.Linear(64, 4)

    def forward(self, samples: NestedTensor):
        feats = self.backbone[0].body(samples.tensors)
        pooled = feats["2"].mean(dim=(-2, -1))
        boxes = self.proj(pooled).sigmoid()[:, None, :]
        logits = pooled[:, :1].unsqueeze(1)
        return {"pred_logits": logits, "pred_boxes": boxes, "outputs": pooled.unsqueeze(1)}


def test_external_hook_adapter_matches_checkpointed_gradients():
    torch.manual_seed(0)
    det_ref = _ToyDetector().train()
    det_ckpt = _ToyDetector().train()
    det_ckpt.load_state_dict(det_ref.state_dict())

    imgs = torch.randn(4, 3, 32, 32)
    masks = torch.zeros(4, 32, 32, dtype=torch.bool)
    masks[0, 28:, :] = True
    masks[1, :, 24:] = True
    nt = NestedTensor(imgs, masks)

    out_ref = run_detector_with_backbone_feats(det_ref, nt, return_backbone_feats=True)
    out_ckpt = _detr_call(det_ckpt, nt, return_backbone_feats=True, grad_chunk=2)

    assert "backbone_c2" not in out_ref
    assert out_ref["backbone_c3"].requires_grad is True
    assert out_ref["backbone_c4"].requires_grad is True
    assert out_ref["backbone_c5"].requires_grad is True
    assert torch.equal(out_ref["valid_hw"], torch.tensor([[28, 32], [32, 24], [32, 32], [32, 32]]))
    assert torch.equal(out_ref["padded_hw"], torch.tensor([[32, 32]] * 4))

    for k in ("pred_logits", "pred_boxes", "backbone_c3", "backbone_c4", "backbone_c5", "valid_hw", "padded_hw"):
        assert torch.allclose(out_ref[k], out_ckpt[k], atol=1e-6), f"mismatch on {k}"

    loss_ref = (out_ref["pred_boxes"].sum() + out_ref["backbone_c3"].square().mean()
                + out_ref["backbone_c4"].square().mean() + out_ref["backbone_c5"].square().mean())
    loss_ckpt = (out_ckpt["pred_boxes"].sum() + out_ckpt["backbone_c3"].square().mean()
                 + out_ckpt["backbone_c4"].square().mean() + out_ckpt["backbone_c5"].square().mean())
    loss_ref.backward()
    loss_ckpt.backward()

    for (n1, p1), (n2, p2) in zip(det_ref.named_parameters(), det_ckpt.named_parameters()):
        assert n1 == n2
        if p1.requires_grad:
            assert p1.grad is not None and p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"grad mismatch on {n1}"
        else:
            assert p1.grad is None and p2.grad is None


def test_allow_stage_switch_cli_flag(monkeypatch):
    from tools.stratamot.train import arguments

    monkeypatch.setattr(
        sys, "argv",
        ["train.py", "--config-path", "configs/stratamot/bft.yaml", "--resume", "ep1.pth", "--allow-stage-switch"],
    )
    args = arguments()
    assert args.allow_stage_switch is True
    assert args.resume == "ep1.pth"


def test_repo_invariants_pass():
    root = Path(__file__).resolve().parents[2]
    errors = run_all_checks(root)
    assert not errors, "Repository invariant violations:\n" + "\n".join(errors)
