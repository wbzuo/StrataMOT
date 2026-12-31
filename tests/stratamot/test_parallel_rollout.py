"""Per-frame decisions, memory and gradient parity for batched rollout."""
import random
from unittest.mock import patch

import pytest
import torch

from models.stratamot import StrataMOT
from models.stratamot.detection_adapter import DetectionAdapter
from tools.stratamot.criterion import StrataMOTCriterion
from tools.stratamot.engine import compute_clip
from utils.nested_tensor import NestedTensor


def test_context_selection_keeps_order_ties_and_empty_rows():
    adapter = DetectionAdapter(max_detections=2, score_threshold=0.5, config=dict(MOTIP_PROTOCOL=False))
    logits = torch.tensor([[[0., 1., 1., 1.], [-1., -1., -1., -1.]],
                           [[-2., 0., 4., -1.], [3., 2., 1., 0.]]])
    frames = {t: dict(pred_logits=row[..., None], pred_boxes=torch.rand(2, 4, 4),
                      outputs=torch.randn(2, 4, 16)) for t, row in enumerate(logits, 3)}
    preselected = adapter.select_context(frames)
    for t, raw in frames.items():
        for b in range(2):
            expected = adapter.select(raw, batch_index=b)
            torch.testing.assert_close(preselected[t][b], expected, rtol=0, atol=0)


class _Criterion:
    weight_dict = {}

    def matcher(self, raw, targets):
        return [(torch.arange(3), torch.arange(3)) for _ in targets]


@pytest.mark.parametrize("teacher", [0, 1])
def test_closed_loop_grouping_preserves_state_and_gradients(teacher, monkeypatch):
    cfg = dict(
        DETR_HIDDEN_DIM=16, DETR_NUM_HEADS=4, DETR_DIM_FEEDFORWARD=32,
        NUM_ID_DECODER_LAYERS=1, TEMPORAL_LAYERS=1, HISTORY_LENGTH=3,
        CONTEXT_FRAMES=4, TBPTT_STEPS=3, MISS_TOLERANCE=8,
        TEACHER_EPOCHS=teacher, USE_ROI_REID=False, CLEAN_RESIDUAL_GATE=False,
        MEMORY_CLEAN_ANCHOR=True, MEMORY_READ_QUALITY=True,
        MEMORY_GEOM=True, VELOCITY_EMA=0.6, OBSERVATION_DROPOUT=0.1,
        OVERLAP_SWITCH_PROB=0.5, NEWBORN_THRESH=0.6, DET_THRESH=0.3,
        QUERY_SUPCON_WEIGHT=0.0,
    )
    torch.manual_seed(41)
    model = StrataMOT(config=cfg, hidden_dim=16)
    boxes = torch.tensor([[.2, .2, .1, .1], [.21, .21, .1, .1], [.8, .8, .1, .1]])
    images = NestedTensor(torch.zeros(2, 7, 3, 4, 4), torch.zeros(2, 7, 4, 4, dtype=torch.bool))
    annotations = [[dict(bbox=boxes, category=torch.zeros(3, dtype=torch.long),
                         id=torch.arange(3) + b * 10) for _ in range(7)] for b in range(2)]
    metas = [[dict(frame_idx=t * (1 + b)) for t in range(7)] for b in range(2)]
    data = torch.randn(7, 2, 3, 16)

    def rollout(grouped):
        rng = random.Random(12)
        monkeypatch.setattr("tools.stratamot.engine.random", rng)
        torch.manual_seed(55)
        model.zero_grad(set_to_none=True)
        features = data.clone().requires_grad_()
        raw = {t: dict(pred_logits=torch.full((2, 3, 1), 2.), pred_boxes=boxes.expand(2, -1, -1),
                       outputs=features[t]) for t in range(7)}
        matches = {t: _Criterion().matcher(None, annotations) for t in raw}
        batch = dict(images=images, annotations=annotations, metas=metas, _cached_detr=(raw, matches))
        config = dict(cfg, BATCH_GRU=grouped, BATCH_CONTEXT=grouped, BATCH_HISTORY=grouped)
        memories = []
        with patch.object(model, "update_query", wraps=model.update_query) as update:
            with torch.no_grad():
                compute_clip(model, batch, _Criterion(), StrataMOTCriterion(cfg), config, memories=memories, stop=4)
            loss, metrics = compute_clip(model, batch, _Criterion(), StrataMOTCriterion(cfg), config,
                                         memories=memories, start=4, stop=7)
            loss.backward()
        state = [(m.track_ids, m.gt_ids, m.as_dict(20)) for m in memories]
        return (loss, metrics, state, features.grad, [p.grad for p in model.parameters()],
                rng.getstate(), torch.get_rng_state()), update.call_count

    reference, serial_calls = rollout(False)
    actual, batch_calls = rollout(True)
    torch.testing.assert_close(actual, reference, atol=2e-6, rtol=1e-5)
    if teacher:
        assert 0 < batch_calls < serial_calls
