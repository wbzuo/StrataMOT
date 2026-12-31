"""CPU regression tests for online association with synthetic detector outputs."""
import pytest
import torch

from models.stratamot import OursTracker, TrackUpdater
from tools.stratamot.evaluate import run_sequence


class Frames(list):
    def seq_hw(self):
        return (480, 640)


class Detector(torch.nn.Module):
    def forward(self, image):
        shift = float(image.item())
        return {
            "pred_logits": torch.tensor([[[5.0], [4.0]]]),
            "pred_boxes": torch.tensor([[[0.25 + shift, 0.4, 0.1, 0.2],
                                         [0.75 - shift, 0.6, 0.1, 0.2]]]),
            "outputs": torch.eye(2, 32).unsqueeze(0),
        }


@pytest.fixture
def tracker():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        config = dict(RIDE_DIM=32, RIDE_HEADS=4, RIDE_FFN_DIM=64,
                      RIDE_DECODER_HISTORY=False, RIDE_USE_MOTION_VARIANCE=False,
                      RIDE_HISTORY_LENGTH=29, RIDE_DORMANT_ENABLED=True,
                      RIDE_DORMANT_USE_ROI_REID=False)
        model = OursTracker(detector=Detector(), config=config).eval()
        # Ensure two births followed by matches even with untrained weights.
        with torch.no_grad():
            model.birth_head[-1].bias.fill_(2)
            model.association_head[-1].bias.fill_(10)
        return model


def replay(model, path, shifts, labels=None):
    frames = Frames((torch.tensor(shift), f"{i:08d}.jpg")
                    for i, shift in enumerate(shifts, 1))
    updater = TrackUpdater()
    scores = []

    def observe(memory, tracker, predictions, *args, **kwargs):
        scores.append(predictions["assoc_logits"].clone())
        if labels is not None:
            kwargs["det_gt_ids"] = torch.tensor(labels)
        ids = updater(memory, tracker, predictions, *args, **kwargs)
        if len(scores) == 1:
            assert memory.gt_ids == (labels if labels is not None else [-1, -1])
        return ids

    stats = run_sequence(model, model.detection_adapter, observe, frames,
                         model.config, torch.device("cpu"), path)
    assert stats["frames"] == len(frames)
    rows = path.read_text().splitlines()
    assert len(rows) == 2 * len(frames)
    assert all(torch.isfinite(score).all() and score.shape == (2, 2)
               for score in scores[1:])
    return rows, scores


def test_gt_permutation_preserves_closed_loop_predictions(tracker, tmp_path):
    shifts = [0., .01, .02, .03]
    rows, scores = replay(tracker, tmp_path / "original.txt", shifts, [17, 83])
    for name, labels in [("permuted", [83, 17]), ("unlabeled", None)]:
        other, logits = replay(tracker, tmp_path / name, shifts, labels)
        assert rows == other
        for before, after in zip(scores, logits):
            torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_inference_without_annotations(tracker, tmp_path):
    rows, _ = replay(tracker, tmp_path / "mot.txt", [0., .01, .02])
    for i in range(3):
        frame_rows = rows[2*i:2*i+2]
        assert {int(row.split(",")[0]) for row in frame_rows} == {i + 1}
        assert {int(row.split(",")[1]) for row in frame_rows} == {1, 2}


def test_future_changes_preserve_prefix(tracker, tmp_path):
    prefix = [0., .01, .02]
    rows, scores = replay(tracker, tmp_path / "original.txt", prefix + [.03, .04])
    changed, logits = replay(tracker, tmp_path / "changed.txt", prefix + [.19, .18])
    cutoff = 2 * len(prefix)
    assert rows[:cutoff] == changed[:cutoff]
    assert rows[cutoff:] != changed[cutoff:]
    for i in range(len(prefix)):
        torch.testing.assert_close(scores[i], logits[i], rtol=0, atol=0)
