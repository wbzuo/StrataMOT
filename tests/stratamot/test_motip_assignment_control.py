"""Object-Max decoding aligned with (M + 2) training CE [assoc, birth, reject]."""
from types import SimpleNamespace

import pytest
import torch

from models.stratamot.assignment import StructuredAssignment
from models.runtime_tracker import RuntimeTracker


def test_object_max_matches_official_conflicts_threshold_and_sparse_edges():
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
    assert StructuredAssignment(0.6, strict_birth=False)(out, scores)["_births_list"] == [0, 1]


def test_object_max_m_plus_2_softmax_matches_criterion_and_birth_ineligibility():
    """Eligible detections normalize over M+2 slots [assoc, birth, reject]; ineligible mask birth to -inf."""
    out = dict(assoc_logits=torch.zeros(2, 4), birth_logits=torch.zeros(2), miss_logits=torch.zeros(4))
    # Eligible rows (score=1.0 > 0.6): 6 equal slots -> p = 1/6 = 0.1667
    accepted_6 = StructuredAssignment(min_birth_score=0.6, protocol="object-max", id_thresh=1.0 / 6.0 - 1e-6)(
        out, torch.ones(2)
    )
    assert accepted_6["_matches_list"] == [[0, 0]]
    rejected_6 = StructuredAssignment(min_birth_score=0.6, protocol="object-max", id_thresh=0.17)(
        out, torch.ones(2)
    )
    assert rejected_6["rejects"].tolist() == [0, 1]
    # Ineligible rows (score=0.5 <= 0.6): birth masked to -inf -> 5 equal slots -> p = 1/5 = 0.20
    accepted_5 = StructuredAssignment(min_birth_score=0.6, protocol="object-max", id_thresh=0.2)(
        out, torch.full((2,), 0.5)
    )
    assert accepted_5["_matches_list"] == [[0, 0]]
    rejected_5 = StructuredAssignment(min_birth_score=0.6, protocol="object-max", id_thresh=0.21)(
        out, torch.full((2,), 0.5)
    )
    assert rejected_5["rejects"].tolist() == [0, 1]
