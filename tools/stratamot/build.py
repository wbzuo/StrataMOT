"""Reuse official Deformable DETR detector without constructing an identity vocabulary."""
from pathlib import Path


def validate_model_config(saved, current):
    """Tensor shapes alone cannot detect an ablation or pruning-policy change."""
    keys = (
        "DETR_HIDDEN_DIM", "DETR_NUM_HEADS", "DETR_DIM_FEEDFORWARD", "DETR_DROPOUT",
        "NUM_ID_DECODER_LAYERS", "TEMPORAL_LAYERS", "TEMPORAL_FFN_DIM",
        "DECODER_NODE_HEADS", "DECODER_NODE_FFN_DIM", "DECODER_NODE_SELF_ATTN",
        "PAIR_HISTORY_CROSS_ATTN", "USE_COARSE_LOGIT_SCALE",
        "TOPK_DET", "TOPK_TRACK", "HISTORY_LENGTH", "DETR_NUM_QUERIES",
        "USE_HISTORY", "USE_MOTION", "MOTION_DAMPING",
        "RECURSIVE_QUERY", "L1_DECOUPLED_STATE", "CLEAN_RESIDUAL_GATE", "CLEAN_GATE_BOX",
        "VELOCITY_EMA", "USE_ROI_REID", "USE_PAIR_REID",
        "ROI_REID_FPN_DIM", "ROI_REID_RES_BLOCKS", "ROI_REID_PROJ_DIM",
        "DET_NODE_SCORE", "MEMORY_GEOM", "MEMORY_GEOM_KEYS_ONLY",
        "MEMORY_READ_QUALITY", "MEMORY_CLEAN_ANCHOR",
        "ANCHOR_GRACE_FRAMES", "ANCHOR_HALFLIFE", "COMP_HEAD",
        "BACKBONE", "DILATION", "NUM_CLASSES", "DETR_NUM_FEATURE_LEVELS",
        "DETR_WITH_BOX_REFINE", "DETR_TWO_STAGE", "DETR_MASKS",
        "DETR_POSITION_EMBEDDING", "DETR_ENC_LAYERS", "DETR_DEC_LAYERS",
        "DETR_DEC_N_POINTS", "DETR_ENC_N_POINTS",
    )
    defaults = dict(
        DETR_HIDDEN_DIM=256, DETR_NUM_HEADS=8, DETR_DIM_FEEDFORWARD=1024, DETR_DROPOUT=0.0,
        NUM_ID_DECODER_LAYERS=3, TEMPORAL_LAYERS=2,
        DECODER_NODE_SELF_ATTN=True, PAIR_HISTORY_CROSS_ATTN=True, USE_COARSE_LOGIT_SCALE=True,
        TOPK_DET=16, TOPK_TRACK=16,
        USE_HISTORY=True, USE_MOTION=True, MOTION_DAMPING="adaptive",
        RECURSIVE_QUERY=True, L1_DECOUPLED_STATE=True, CLEAN_RESIDUAL_GATE=True, CLEAN_GATE_BOX=True,
        VELOCITY_EMA=0.6, USE_ROI_REID=True, USE_PAIR_REID=False,
        ROI_REID_FPN_DIM=128, ROI_REID_RES_BLOCKS=0, ROI_REID_PROJ_DIM=0,
        DET_NODE_SCORE=True, MEMORY_GEOM=True, MEMORY_GEOM_KEYS_ONLY=True,
        MEMORY_READ_QUALITY=True, MEMORY_CLEAN_ANCHOR=True,
        ANCHOR_GRACE_FRAMES=0.0, ANCHOR_HALFLIFE=0.0, COMP_HEAD=True,
    )
    from models.stratamot.detection_adapter import resolve_max_detections
    from models.stratamot.track_memory import resolve_history_length

    for key in keys:
        if key == "HISTORY_LENGTH":
            s_val = resolve_history_length(saved, default=None)
            c_val = resolve_history_length(current, default=None)
        elif key == "DETR_NUM_QUERIES":
            s_val = resolve_max_detections(saved, default=None)
            c_val = resolve_max_detections(current, default=None)
        elif key in ("TEMPORAL_FFN_DIM", "DECODER_NODE_FFN_DIM"):
            s_val = saved.get(key, saved.get("DETR_DIM_FEEDFORWARD", 1024))
            c_val = current.get(key, current.get("DETR_DIM_FEEDFORWARD", 1024))
        elif key == "DECODER_NODE_HEADS":
            s_val = saved.get(key, saved.get("DETR_NUM_HEADS", 8))
            c_val = current.get(key, current.get("DETR_NUM_HEADS", 8))
        elif key == "CLEAN_GATE_BOX":
            s_val = bool(saved.get(key, True)) and bool(saved.get("CLEAN_RESIDUAL_GATE", True))
            c_val = bool(current.get(key, True)) and bool(current.get("CLEAN_RESIDUAL_GATE", True))
        else:
            s_val = saved.get(key, defaults.get(key))
            c_val = current.get(key, defaults.get(key))
        if s_val != c_val:
            raise ValueError(f"Checkpoint model configuration differs: {key} ({s_val!r} vs {c_val!r})")


def load_stratamot_state_dict(model, state_dict, strict=True):
    """Load a StrataMOT state_dict cleanly."""
    clean = {k.replace("._orig_mod.", "."): v for k, v in state_dict.items()}
    return model.load_state_dict(clean, strict=strict)


def load_shared_state_dict(model, state_dict):
    """Copy every tensor present in state_dict whose name and shape match model.state_dict()."""
    target = model.state_dict()
    matched = {}
    skipped_shape = []
    skipped_extra = []
    for key, value in state_dict.items():
        if key not in target:
            skipped_extra.append(key)
        elif tuple(value.shape) != tuple(target[key].shape):
            skipped_shape.append((key, tuple(value.shape), tuple(target[key].shape)))
        else:
            matched[key] = value
    model.load_state_dict(matched, strict=False)
    fresh_new = [key for key in target if key not in matched]
    return {
        "loaded": len(matched),
        "skipped_shape": skipped_shape,
        "skipped_extra": skipped_extra,
        "fresh_new": fresh_new,
    }


def load_config(path):
    import yaml
    with Path(path).open() as handle:
        config = yaml.safe_load(handle) or {}
    sup = config.get("SUPER_CONFIG_PATH")
    if sup:
        base = load_config(sup)
        base.update(config)
        return base
    return config


def build_model(config, load_pretrain=False):
    from models.motip import build
    from models.stratamot import StrataMOT

    detector_config = dict(config, ONLY_DETR=True)
    base, criterion = build(detector_config)
    if load_pretrain:
        import torch
        path = config.get("DETR_PRETRAIN")
        if not path or not Path(path).is_file():
            raise FileNotFoundError(f"DETR_PRETRAIN is required: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        weights = checkpoint.get("model", checkpoint)
        if any(key.startswith("detr.") for key in weights):
            weights = {key.removeprefix("detr."): value for key, value in weights.items()
                       if key.startswith("detr.")}
        else:
            weights = dict(weights)
        for key, value in weights.items():
            if "class_embed" in key and len(value) == 91 and config["NUM_CLASSES"] == 1:
                index = config.get("DETR_DEFAULT_CLASS_IDX", 1)
                index = 1 if index is None else int(index)
                weights[key] = value[index:index + 1]
        base.detr.load_state_dict(weights, strict=True)
    dim = int(config.get("DETR_HIDDEN_DIM", config.get("FEATURE_DIM", 256)))
    model = StrataMOT(detector=base.detr, config=config, hidden_dim=dim)
    return model, criterion
