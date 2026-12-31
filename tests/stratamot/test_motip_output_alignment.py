import torch

from tools.stratamot.evaluate import inference_settings, mot_rows
from utils.box_ops import box_cxcywh_to_xywh


def test_motip_output_preserves_tensor_precision_and_strict_area():
    boxes = torch.tensor([[0.456789, 0.54321, 0.25, 0.25], [0.5, 0.5, 0.125, 0.25], [0.5, 0.5, 1., 1.]])
    ids = torch.tensor([7, 8, -1])
    scores = torch.tensor([0.87, 0.95, 0.99])
    args = (1, ids, boxes, scores, (80, 160))
    x, y, w, h = (box_cxcywh_to_xywh(boxes)[0] * torch.tensor([160, 80, 160, 80])).tolist()
    assert mot_rows(*args, area_threshold=400, motip_protocol=True) == [
        f"1,7,{x},{y},{w},{h},1,-1,-1,-1\n"
    ]
    legacy = mot_rows(*args, area_threshold=400, motip_protocol=False)
    assert len(legacy) == 2 and legacy[0].endswith(",0.870000,-1,-1,-1\n")


def test_motip_output_empty_and_zero_area():
    boxes = torch.tensor([[0.5, 0.5, 0., 0.25]])
    for count in (0, 1):
        assert not mot_rows(1, torch.ones(count), boxes[:count], torch.ones(count), (80, 160), motip_protocol=True)


def test_inference_settings_report_effective_threshold_and_bank():
    cfg = dict(MOTIP_PROTOCOL=True, DORMANT_ENABLED=True, ID_THRESH=0.3)
    assert inference_settings(cfg, True) == dict(
        motip_protocol=True, assignment_protocol="object-max", id_thresh=0.3, dormant_enabled=True
    )
    cfg["ASSIGNMENT_PROTOCOL"] = "hungarian"
    assert inference_settings(cfg, False) == dict(
        motip_protocol=True, assignment_protocol="hungarian", id_thresh=None, dormant_enabled=False
    )
