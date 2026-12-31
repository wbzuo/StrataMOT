"""MOTIP-compatible cutoffs are opt-in, including for old saved runs."""
import pytest
import torch

from models.runtime_tracker import RuntimeTracker
from models.stratamot import UnifiedIdentityMemory
from models.stratamot.detection_adapter import DetectionAdapter
from models.stratamot.track_memory import TrackRecord
from tools.stratamot.dormant_bank import resolve_dormant_parameters


def test_score_area_and_context_boundaries():
    logits = torch.tensor([0., 1., 2., 3.])
    raw = dict(pred_logits=logits.view(1, 4, 1), outputs=torch.ones(1, 4, 2),
               pred_boxes=torch.tensor([[[.5, .5, .5, .5], [.5, .5, 0., .5],
                                         [.5, .5, .25, .5], [.5, .5, .5, .5]]]))
    adapter = DetectionAdapter(config=dict(RIDE_MOTIP_PROTOCOL=True, DET_THRESH=.5))
    assert adapter.select(raw)["indices"].tolist() == [2, 3]
    assert adapter.select_context({0: raw})[0][0]["indices"].tolist() == [2, 3]
    assert adapter.select(raw, image_hw=(8, 8), area_threshold=8)["indices"].tolist() == [3]
    assert DetectionAdapter(score_threshold=.5).select(raw)["indices"].tolist() == [3, 2, 1, 0]


@pytest.mark.parametrize("t", [20, 30, 60])
def test_active_boundary_keeps_dormant_horizon(t):
    cfg = dict(RIDE_MOTIP_PROTOCOL=True, MISS_TOLERANCE=t, RIDE_DORMANT_AGE_MULT=8.)
    mem = UnifiedIdentityMemory.from_config(cfg)
    mem.active.records.append(TrackRecord(1, -1, torch.zeros(256), torch.zeros(4), 10.))
    model = torch.nn.Identity()
    model.num_id_vocabulary = 50
    ref = RuntimeTracker(model, (100, 100), miss_tolerance=t)
    ref._update_trajectory_infos(torch.ones(1, 4), torch.ones(1, 256), torch.tensor([1]))
    for age in range(1, t + 1):
        mem.active.expire_(10 + age)
        assert len(mem.records) == ref.trajectory_masks.shape[1] == int(age < t)
        ref._update_trajectory_infos(torch.empty(0, 4), torch.empty(0, 256), torch.empty(0, dtype=torch.long))
        ref._filter_out_inactive_tracks()
    assert resolve_dormant_parameters(cfg)["max_dormant_age"] == 8 * t
    assert UnifiedIdentityMemory.from_config(dict(MISS_TOLERANCE=t)).active.max_age == t


def test_strict_birth_through_config():
    scores = torch.tensor([.6, .60001])
    out = dict(assoc_logits=torch.empty(2, 0), birth_logits=torch.ones(2), miss_logits=torch.empty(0))
    for name in ("object-max", "hungarian"):
        cfg = dict(RIDE_MOTIP_PROTOCOL=True, RIDE_ASSIGNMENT_PROTOCOL=name, NEWBORN_THRESH=.6)
        assignment = UnifiedIdentityMemory.from_config(cfg).updater.assignment
        assert assignment.protocol == name
        assert assignment(out, scores)["births"].tolist() == [1]
