"""Reuse the original detector without constructing an identity vocabulary."""
from pathlib import Path


def validate_model_config(saved, current):
    """Tensor shapes alone cannot detect an ablation or pruning-policy change."""
    keys = (
        "RIDE_DIM", "RIDE_HEADS", "RIDE_TEMPORAL_LAYERS", "RIDE_TEMPORAL_FFN_DIM", "RIDE_DECODER_LAYERS",
        "RIDE_FFN_DIM", "RIDE_DECODER_NODE_HEADS", "RIDE_DECODER_NODE_FFN_DIM", "RIDE_DECODER_NODE_SELF_ATTN",
        "RIDE_PAIR_HISTORY_CROSS_ATTN",
        "RIDE_TOPK_DET", "RIDE_TOPK_TRACK", "RIDE_HISTORY_LENGTH", "RIDE_MAX_DETECTIONS",
        "RIDE_USE_HISTORY", "RIDE_DECODER_HISTORY", "RIDE_USE_MOTION",
        "RIDE_USE_MOTION_VARIANCE", "RIDE_USE_MOTION_REFINEMENT", "RIDE_MOTION_DAMPING",
        "RIDE_RECURSIVE_QUERY", "RIDE_CLEAN_RESIDUAL_GATE", "RIDE_L1_DECOUPLED_STATE",
        "RIDE_L1_TYPE", "RIDE_L1_EMA_ALPHA",
        "RIDE_VELOCITY_EMA", "RIDE_USE_ROI_REID", "RIDE_USE_PAIR_REID", "RIDE_USE_REID_GATE_BIAS",
        "RIDE_ROI_RERANK", "RIDE_ROI_REID_FPN_DIM", "RIDE_ROI_REID_RES_BLOCKS", "RIDE_ROI_REID_PROJ_DIM",
        "RIDE_DET_NODE_SCORE", "RIDE_QUERY_SUPCON_PROJ", "RIDE_QUERY_SUPCON_PROJ_MODE",
        "RIDE_MEMORY_GEOM", "RIDE_MEMORY_GEOM_KEYS_ONLY", "RIDE_MEMORY_READ_QUALITY", "RIDE_MEMORY_CLEAN_ANCHOR",
        "RIDE_ANCHOR_GRACE_FRAMES", "RIDE_ANCHOR_HALFLIFE",
        "RIDE_MEMORY_SLOT_ATTN", "RIDE_MEMORY_TALKING_HEADS",
        "RIDE_MEMORY_GRU_GATE", "RIDE_MEMORY_GRU_GATE_MIN", "RIDE_URAD_COMP_HEAD", "RIDE_URAD_VIRTUAL_TOKENS",
        "BACKBONE", "DILATION", "NUM_CLASSES", "DETR_NUM_QUERIES", "DETR_NUM_FEATURE_LEVELS",
        "DETR_WITH_BOX_REFINE", "DETR_TWO_STAGE", "DETR_HIDDEN_DIM", "DETR_MASKS",
        "DETR_POSITION_EMBEDDING", "DETR_NUM_HEADS", "DETR_ENC_LAYERS", "DETR_DEC_LAYERS",
        "DETR_DIM_FEEDFORWARD", "DETR_DROPOUT", "DETR_DEC_N_POINTS", "DETR_ENC_N_POINTS",
    )
    defaults = dict(
        RIDE_TEMPORAL_FFN_DIM=0, RIDE_DECODER_NODE_HEADS=1, RIDE_DECODER_NODE_FFN_DIM=0,
        RIDE_DECODER_NODE_SELF_ATTN=False, RIDE_PAIR_HISTORY_CROSS_ATTN=False,
        RIDE_USE_HISTORY=True, RIDE_USE_MOTION=True,
        RIDE_USE_MOTION_VARIANCE=True, RIDE_USE_MOTION_REFINEMENT=True, RIDE_MOTION_DAMPING="none",
        RIDE_RECURSIVE_QUERY=True, RIDE_CLEAN_RESIDUAL_GATE=False, RIDE_L1_DECOUPLED_STATE=False,
        RIDE_L1_TYPE="gru", RIDE_L1_EMA_ALPHA=0.7,
        RIDE_VELOCITY_EMA=1.0, RIDE_USE_ROI_REID=False, RIDE_USE_REID_GATE_BIAS=False,
        RIDE_ROI_RERANK=False, RIDE_ROI_REID_FPN_DIM=128, RIDE_ROI_REID_RES_BLOCKS=0, RIDE_ROI_REID_PROJ_DIM=0,
        RIDE_DET_NODE_SCORE=True, RIDE_QUERY_SUPCON_PROJ=False, RIDE_QUERY_SUPCON_PROJ_MODE="mlp",
        RIDE_MEMORY_GEOM=False, RIDE_MEMORY_GEOM_KEYS_ONLY=False, RIDE_MEMORY_READ_QUALITY=False,
        RIDE_MEMORY_CLEAN_ANCHOR=False, RIDE_ANCHOR_GRACE_FRAMES=0.0, RIDE_ANCHOR_HALFLIFE=0.0,
        RIDE_MEMORY_SLOT_ATTN=False,
        RIDE_MEMORY_TALKING_HEADS=True, RIDE_MEMORY_GRU_GATE=False,
        RIDE_MEMORY_GRU_GATE_MIN=0.3, RIDE_URAD_COMP_HEAD=False, RIDE_URAD_VIRTUAL_TOKENS=False,
    )
    from models.stratamot.detection_adapter import resolve_max_detections
    from models.stratamot.track_memory import resolve_history_length

    for key in keys:
        if key == "RIDE_DECODER_HISTORY":
            s_val = saved.get(key, saved.get("RIDE_USE_HISTORY", True))
            c_val = current.get(key, current.get("RIDE_USE_HISTORY", True))
        elif key == "RIDE_USE_PAIR_REID":
            s_val = saved.get(key, saved.get("RIDE_USE_ROI_REID", False))
            c_val = current.get(key, current.get("RIDE_USE_ROI_REID", False))
        elif key == "RIDE_HISTORY_LENGTH":
            s_val = resolve_history_length(saved, default=None)
            c_val = resolve_history_length(current, default=None)
        elif key == "RIDE_MAX_DETECTIONS":
            s_val = resolve_max_detections(saved, default=None)
            c_val = resolve_max_detections(current, default=None)
        else:
            s_val = saved.get(key, defaults.get(key))
            c_val = current.get(key, defaults.get(key))
        if s_val != c_val:
            raise ValueError(f"Checkpoint model configuration differs: {key}")


def filter_unused_state_dict(model, state_dict):
    """Drop disabled decoder-history keys if loading a checkpoint built with decoder history."""
    filtered = dict(state_dict)
    if not getattr(model, "use_decoder_history", True):
        filtered = {k: v for k, v in filtered.items() if not (k.startswith("layers.") and ".temporal." in k)}
    return filtered


def load_ours_state_dict(model, state_dict, strict=True):
    """Load a StrataMOT state_dict cleanly."""
    return model.load_state_dict(filter_unused_state_dict(model, state_dict), strict=strict)


load_stratamot_state_dict = load_ours_state_dict


def load_shared_state_dict(model, state_dict):
    """Copy every tensor present in state_dict whose name and shape match model.state_dict().

    Used by strict single-variable ablations (--init-shared-from) so all shared modules
    start from bit-identical baseline weights while added or resized modules keep their
    own fresh initialization.
    """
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
    from models.stratamot import OursTracker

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
    dim = int(config.get("RIDE_DIM", config["DETR_HIDDEN_DIM"]))
    if dim != int(config["DETR_HIDDEN_DIM"]):
        raise ValueError("RIDE_DIM must equal DETR_HIDDEN_DIM")
    model = OursTracker(detector=base.detr, config=config, hidden_dim=dim)
    return model, criterion
