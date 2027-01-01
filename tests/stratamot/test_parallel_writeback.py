"""Regression checks for per-frame batching in closed-loop training."""
import random
from types import SimpleNamespace

import pytest
import torch

from models.stratamot import TrackMemory, TrackRecord, TrackUpdater
from models.stratamot.assignment import StructuredAssignment
from tools.stratamot.engine import _drop_observations


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_batched_assignment_isolated_streams(device):
    torch.manual_seed(17)
    streams = []
    for n, m in [(4, 2), (0, 3), (0, 0), (3, 0), (2, 5)]:
        assoc = torch.randn(m, n, device=device).t()
        assoc[assoc < 0] = -torch.inf
        streams.append((dict(assoc_logits=assoc, birth_logits=torch.randn(n, device=device),
                             miss_logits=torch.randn(m, device=device)), torch.rand(n, device=device)))
    for dual in (False, True):
        solver = StructuredAssignment(0.5, dual_softmax=dual, bootstrap_empty=True, protocol="hungarian")
        expected = [solver(out, scores) for out, scores in streams]
        torch.testing.assert_close(solver.batch(streams), expected, rtol=0, atol=0)


@pytest.mark.parametrize("prob", [0.0, 0.35, 1.0])
def test_burst_dropout_preserves_rng_and_selection(prob, monkeypatch):
    mem = SimpleNamespace()
    rng = random.Random(7)
    local_rng = random.Random(7)
    monkeypatch.setattr("tools.stratamot.engine.random", local_rng)
    deadlines = {}
    ids = torch.tensor([8, 2, 5, 0])
    features = torch.randn(4, 3, requires_grad=True)
    selected = dict(indices=ids, features=features, boxes=torch.rand(4, 4), scores=torch.rand(4))
    for frame in range(8):
        keep = []
        for q in ids.tolist():
            if prob and deadlines.get(q, -1) < frame and rng.random() < prob:
                deadlines[q] = frame + rng.randint(1, 3) - 1
            keep.append(deadlines.get(q, -1) < frame)
        result, dropped = _drop_observations(selected, mem, frame, prob, 3)
        assert dropped == keep.count(False)
        assert local_rng.getstate() == rng.getstate()
        for key, tensor in selected.items():
            assert torch.equal(result[key], tensor[keep])
        grad, = torch.autograd.grad(result["features"].sum(), features)
        assert torch.equal(grad, torch.ones_like(features) * torch.tensor(keep)[:, None])


@pytest.mark.parametrize("same_gap", [False, True])
def test_writeback_mixed_ages_and_unmatched_tracks(same_gap):
    memory = TrackMemory(4, 3, 20)
    for i in range(4):
        times = [0, 1 if same_gap else i + 1] if i else [1]
        memory.records.append(TrackRecord(i + 11, i, torch.zeros(4), torch.ones(2), times[-1],
                                          [torch.zeros(4)] * len(times), [torch.zeros(4)] * len(times), times))
    model = SimpleNamespace(update_query=lambda f, b, g, h: f, init_query=lambda f, b: f)
    memory.next_id = 15
    boxes = torch.rand(5, 4)
    scores = torch.tensor([1., 1., 1., 0.1, 1.])
    assignment = dict(matches=torch.tensor([[2, 0], [0, 3], [1, 2]]), births=torch.tensor([3, 4]))
    ids = TrackUpdater(velocity_ema=0.6)(
        memory, model, dict(track_nodes=torch.zeros(4, 4)), torch.rand(5, 4), boxes,
        scores, 7, assignment=assignment)
    assert ids.tolist() == [14, 13, 11, -1, 15]
    for j, i in assignment["matches"].tolist():
        v = boxes[j, :2] / (6 if same_gap else 6 - i)
        expected = v if not i else 0.6 * v + 0.4 * torch.ones_like(v)
        assert torch.equal(memory.records[i].velocity, expected)
    assert memory.records[1].last_time == (1 if same_gap else 2)
