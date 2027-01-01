"""Ring-buffer, anchor, and gradient equivalence for batched trajectory writes."""
import pytest
import torch

from models.stratamot import track_memory as tm


@pytest.mark.parametrize("k", [1, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_batched_history_matches_individual_writes(k, dtype):
    torch.manual_seed(13)
    n, dim = 5, 8
    sources = torch.randn(9, n, dim, dtype=dtype, requires_grad=True)
    boxes = torch.rand(9, n, 4)
    quality = torch.rand(9, n, tm.QUALITY_DIM)

    def replay(batched):
        records = []
        for i in range(n):
            record = tm.TrackRecord(i, i, torch.zeros(dim), torch.zeros(2), 0.,
                                    [sources[0, i]], [boxes[0, i]], [0.], [quality[0, i]])
            record.init_buffers(k)
            records.append(record)
        traces = []
        # Mixed history lengths, missed frames, reordering, ties and multiple evictions.
        for t in range(1, 9):
            order = [4, 2, 0, 3, 1] if t not in (2, 4) else [0, 4, 2]
            scores = [float((i + t) % 3) for i in order]
            subset = [records[i] for i in order]
            f, b, q = sources[t, order], boxes[t, order], quality[t, order]
            if batched:
                tm.append_observations(subset, f, b, t, q, k, scores)
            else:
                for r, feature, box, qual, score in zip(subset, f, b, q, scores):
                    r.append_obs(feature, box, t, qual, k, score)
            for r in records:
                traces.append((r._buf_features.clone(), r._buf_boxes.clone(), r._buf_times.clone(),
                               r._buf_qualities.clone(), r._buf_count, r.anchor_feature, r.anchor_box,
                               r.anchor_time, r.anchor_quality, r.anchor_version, r.anchor_score,
                               tuple(r.features), tuple(r.boxes), tuple(r.times), tuple(r.qualities)))
        grad, = torch.autograd.grad(sum(x[0].float().sum() + x[5].float().sum() for x in traces), sources)
        return traces, grad

    expected = replay(False)
    torch.testing.assert_close(replay(True), expected, atol=0, rtol=0)


def test_batched_history_lazy_and_partial_buffers():
    records = [tm.TrackRecord(i, i, torch.zeros(4), torch.zeros(2), 0) for i in range(3)]
    for t in range(3):
        n = t + 1
        tm.append_observations(records[:n], torch.ones(n, 4), torch.zeros(n, 4),
                               t, torch.ones(n, 3), 4, [1.] * n)
    for i, r in enumerate(records):
        assert r._buf_count == 3 - i
        assert r._buf_qualities[:, 3:].count_nonzero() == 0
        assert r.anchor_time == i
        assert r.anchor_version == 1
