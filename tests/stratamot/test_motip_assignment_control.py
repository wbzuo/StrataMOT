"""Object-Max adaptation compared with MOTIP on the same active identity scores."""
from types import SimpleNamespace

import pytest
import torch

from models.stratamot.assignment import StructuredAssignment
from models.runtime_tracker import RuntimeTracker


def test_object_max_matches_official_conflicts_threshold_and_sparse_edges():
    # Last column is the unmatched logit. All unmatched rows pass the Birth Head.
    logits = torch.tensor([
        [3., 2., 0., 0., 0., 1.],
        [5., 1., 0., 0., 0., 1.],
        [5., 1., 0., 0., 0., 1.],
        [0., 4., 1., 0., 0., 1.],
        [1., 1., 1.01, 1., 1., 1.],
        [-torch.inf] * 5 + [1.],
    ])
    ref = SimpleNamespace(num_id_vocabulary=5, trajectory_id_labels=torch.arange(5)[None], id_thresh=0.2)
    labels = RuntimeTracker._object_max_assignment(ref, logits.softmax(-1))
    assert labels == [5, 0, 5, 1, 5, 5]
    out = dict(assoc_logits=logits[:, :-1], birth_logits=logits[:, -1], miss_logits=torch.zeros(5))
    result = StructuredAssignment(protocol="object-max", id_thresh=0.2)(out, torch.ones(len(logits)))
    assert result["matches"].tolist() == [[i, lab] for i, lab in enumerate(labels) if lab != 5]
    assert result["births"].tolist() == [i for i, lab in enumerate(labels) if lab == 5]
    assert result["misses"].tolist() == [2, 3, 4]
    assert not len(result["rejects"])


@pytest.mark.parametrize("protocol", ["hungarian", "object-max"])
def test_strict_birth_float32_boundary_and_ragged_batch(protocol):
    decoder = StructuredAssignment(0.6, protocol=protocol, strict_birth=True)
    scores = torch.tensor([0.6, 0.600001, 0.9])
    out = dict(assoc_logits=torch.empty(3, 0), birth_logits=torch.tensor([1., 1., -1.]),
               miss_logits=torch.empty(0))
    empty = dict(assoc_logits=torch.empty(0, 2), birth_logits=torch.empty(0), miss_logits=torch.zeros(2))
    first, second = decoder.batch([(out, scores), (empty, torch.empty(0))])
    assert first["_births_list"] == [1]
    assert first["rejects"].tolist() == [0, 2]
    assert second["matches"].shape == (0, 2)
    assert second["misses"].tolist() == [0, 1]
    assert StructuredAssignment(0.6)(out, scores)["_births_list"] == [0, 1]


def test_object_max_threshold_is_inclusive_and_uses_birth_gate():
    out = dict(assoc_logits=torch.zeros(2, 4), birth_logits=torch.zeros(2), miss_logits=torch.zeros(4))
    scores = torch.ones(2)
    accepted = StructuredAssignment(protocol="object-max", id_thresh=0.2)(out, scores)
    assert accepted["_matches_list"] == [[0, 0]]
    assert accepted["rejects"].tolist() == [1]
    rejected = StructuredAssignment(protocol="object-max", id_thresh=0.21)(out, scores)
    assert rejected["rejects"].tolist() == [0, 1]
