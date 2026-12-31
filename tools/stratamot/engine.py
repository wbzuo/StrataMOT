"""Causal closed-loop / scheduled clip rollouts with explicit context and TBPTT windows."""
from contextlib import contextmanager, nullcontext
import random

import torch

from utils.nested_tensor import NestedTensor


@contextmanager
def _no_grad_autocast_safe(device_type):
    """Run torch.no_grad() with BF16/FP16 weight caching, wiping cache on exit."""
    ac_enabled = torch.is_autocast_enabled(device_type)
    ac_ctx = (
        torch.amp.autocast(
            device_type=device_type,
            dtype=torch.get_autocast_dtype(device_type),
            enabled=True,
            cache_enabled=True,
        )
        if ac_enabled else nullcontext()
    )
    try:
        with torch.no_grad(), ac_ctx:
            yield
    finally:
        if ac_enabled:
            torch.clear_autocast_cache()


METRIC_RATIOS = {
    "candidate_recall": ("candidate_recalled", "candidate_count"),
    "candidate_recall_8": ("candidate_recalled_8", "candidate_total"),
    "candidate_recall_16": ("candidate_recalled_16", "candidate_total"),
    "correct_id_rank_before": ("rank_before_sum", "rank_count"),
    "correct_id_rank_after": ("rank_after_sum", "rank_count"),
    "high_confidence_error_recovery": ("recovery_count", "recovery_total"),
    "conflict_resolution_accuracy": ("conflict_correct", "conflict_total"),
    "c1_conflict_resolution_accuracy": ("c1_conflict_correct", "c1_conflict_total"),
    "detection_gt_retention": ("detection_gt_retained", "detection_gt_total"),
    "birth_pos_logit_mean": ("birth_pos_logit_sum", "birth_pos_count"),
    "birth_pos_recall": ("birth_pos_correct", "birth_pos_count"),
    "birth_neg_logit_mean": ("birth_neg_logit_sum", "birth_neg_count"),
    "birth_neg_specificity": ("birth_neg_rejected", "birth_neg_count"),
    "reid_pos_sim": ("reid_pos_sim_sum", "reid_sim_count"),
    "reid_neg_sim": ("reid_neg_sim_sum", "reid_sim_count"),
    "query_supcon_pos_sim": ("query_supcon_pos_sim_sum", "query_supcon_sim_count"),
    "query_supcon_neg_sim": ("query_supcon_neg_sim_sum", "query_supcon_sim_count"),
    "clean_gate_alpha_mean": ("clean_gate_alpha_sum", "clean_gate_alpha_count"),
    "clean_gate_alpha_clean": ("clean_gate_alpha_clean_sum", "clean_gate_alpha_clean_count"),
    "clean_gate_alpha_overlap": ("clean_gate_alpha_overlap_sum", "clean_gate_alpha_overlap_count"),
    "motion_damp_gamma_mean": ("motion_damp_gamma_sum", "motion_damp_gamma_count"),
}
DERIVED_METRIC_KEYS = frozenset(METRIC_RATIOS) | {"sampling_probability"}


def finalize_metrics(metrics):
    result = dict(metrics)
    for name, (numerator, denominator) in METRIC_RATIOS.items():
        result[name] = result.get(numerator, 0.0) / max(1.0, result.get(denominator, 0.0))
    return result


def sampling_probability(config, epoch):
    teacher = int(config.get("TEACHER_EPOCHS", 0))
    scheduled = int(config.get("SCHEDULED_EPOCHS", 0))
    if teacher < 0 or scheduled < 0:
        raise ValueError("Training stage lengths must be nonnegative")
    if epoch < teacher:
        return 0.0
    if scheduled == 0 or epoch >= teacher + scheduled:
        return 1.0
    return (epoch - teacher + 1) / scheduled


def normalize_images(images):
    if images.is_floating_point():
        return images
    value = images.float() / 255
    mean = value.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    std = value.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    return (value - mean) / std


def _drop_observations(selected, memory, frame, probability, span):
    """Drop detector query observations in bursts, independently of GT identities."""
    if not probability or not len(selected["indices"]):
        return selected, 0
    deadlines = getattr(memory, "_drop_deadlines", {})
    keep = []
    for pos, query in enumerate(selected["indices"].tolist()):
        if deadlines.get(query, -1) < frame and random.random() < probability:
            deadlines[query] = frame + random.randint(1, span) - 1
        if deadlines.get(query, -1) < frame:
            keep.append(pos)
    memory._drop_deadlines = deadlines
    dropped = len(selected["indices"]) - len(keep)
    if not dropped:
        return selected, 0
    keep = torch.tensor(keep, dtype=torch.long, device=selected["indices"].device)
    result = dict(selected)
    for key in ("indices", "features", "boxes", "scores"):
        result[key] = selected[key].index_select(0, keep)
    return result, dropped


def _switch_overlap_observations(features, boxes, assignment, probability, min_iou=0.4, det_reid=None):
    """Targeted Post-Switch Recovery: swap genuinely overlapping matched pairs (IoU >= min_iou)."""
    matched = assignment["matches"][:, 0]
    if len(matched) < 2 or probability <= 0.0:
        return features, boxes, det_reid, 0
    from models.stratamot.appearance import pairwise_box_iou
    iou_m = pairwise_box_iou(boxes[matched].detach().float())
    iou_m.fill_diagonal_(0.0)
    hi_pairs = (iou_m >= float(min_iou)).nonzero(as_tuple=False)
    hi_pairs = hi_pairs[hi_pairs[:, 0] < hi_pairs[:, 1]]
    if len(hi_pairs) == 0:
        return features, boxes, det_reid, 0
    used, swaps = set(), []
    for a, b in hi_pairs[torch.randperm(len(hi_pairs), device=hi_pairs.device)].tolist():
        if a in used or b in used:
            continue
        if random.random() < probability:
            swaps.append((int(matched[a].item()), int(matched[b].item())))
            used.add(a)
            used.add(b)
    if not swaps:
        return features, boxes, det_reid, 0
    order = torch.arange(len(boxes), device=boxes.device)
    left, right = torch.tensor(swaps, device=boxes.device).unbind(dim=1)
    order[left], order[right] = right, left
    reid = det_reid[order] if det_reid is not None else None
    return features[order], boxes[order], reid, 2 * len(swaps)


def _slice_detr_outputs(chunk_raw, sl, expected_b):
    sliced = {}
    for k, v in chunk_raw.items():
        if torch.is_tensor(v) and v.shape[0] == expected_b:
            sliced[k] = v[sl]
        elif k == "padded_hw":
            sliced[k] = v
        elif k == "aux_outputs" and isinstance(v, list):
            sliced[k] = [
                {ak: (av[sl] if torch.is_tensor(av) and av.shape[0] == expected_b else av)
                 for ak, av in aux.items()}
                for aux in v
            ]
    return sliced


def _concat_detr_outputs(parts):
    if len(parts) == 1:
        return parts[0]
    merged = {}
    for k, v0 in parts[0].items():
        if v0 is None:
            merged[k] = None
        elif torch.is_tensor(v0):
            merged[k] = torch.cat([p[k] for p in parts], dim=0)
        elif k == "aux_outputs" and isinstance(v0, list):
            merged[k] = [
                {ak: (torch.cat([p[k][i][ak] for p in parts], dim=0) if torch.is_tensor(av) else av)
                 for ak, av in aux0.items()}
                for i, aux0 in enumerate(v0)
            ]
        elif isinstance(v0, dict):
            merged[k] = _concat_detr_outputs([p[k] for p in parts])
        else:
            merged[k] = v0
    return merged


def _cast_detr_outputs_fp32(raw):
    """Ensure DETR logits/boxes are FP32 before SetCriterion/HungarianMatcher without editing DETR."""
    out = {}
    for k, v in raw.items():
        if k in ("pred_logits", "pred_boxes") and torch.is_tensor(v):
            out[k] = v.float()
        elif k == "aux_outputs" and isinstance(v, list):
            out[k] = [_cast_detr_outputs_fp32(a) for a in v]
        elif k == "enc_outputs" and isinstance(v, dict):
            out[k] = _cast_detr_outputs_fp32(v)
        else:
            out[k] = v
    return out


def _run_matcher_fp32(matcher, raw, targets):
    dev_type = raw["pred_boxes"].device.type if "pred_boxes" in raw else "cpu"
    fp32_targets = [{"boxes": t["boxes"].float(), "labels": t["labels"]} for t in targets]
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        return matcher(_cast_detr_outputs_fp32(raw), fp32_targets)


def _run_detector_criterion_fp32(detector_criterion, raw, targets, batch_len):
    dev_type = raw["pred_boxes"].device.type if "pred_boxes" in raw else "cpu"
    fp32_targets = [{"boxes": t["boxes"].float(), "labels": t["labels"]} for t in targets]
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        return detector_criterion(_cast_detr_outputs_fp32(raw), fp32_targets, batch_len=batch_len)


def _detr_call(detector, nested, return_backbone_feats=False, grad_chunk=0):
    from models.stratamot.detection_adapter import run_detector_with_backbone_feats

    n = int(nested.tensors.shape[0])
    if grad_chunk <= 0 or not torch.is_grad_enabled():
        return run_detector_with_backbone_feats(detector, nested, return_backbone_feats=return_backbone_feats)
    from torch.utils.checkpoint import checkpoint

    def _run(imgs, masks):
        nt = NestedTensor(imgs, masks)
        return run_detector_with_backbone_feats(detector, nt, return_backbone_feats=return_backbone_feats)

    step = max(1, int(grad_chunk))
    parts = [
        checkpoint(_run, nested.tensors[i:i + step], nested.mask[i:i + step], use_reentrant=False)
        for i in range(0, n, step)
    ]
    return _concat_detr_outputs(parts)


def resolve_detr_context_chunk(config, num_frames=None, batch_size=1):
    """Derive no-grad DETR time-chunk matching official MOTIP (4 * DETR_NUM_CHECKPOINT_FRAMES images)."""
    explicit = config.get("DETR_CONTEXT_CHUNK")
    if explicit is not None:
        return max(1, int(explicit))
    ckpt_frames = int(config.get("DETR_NUM_CHECKPOINT_FRAMES", 5))
    if ckpt_frames > 0:
        return max(1, (ckpt_frames * 4) // max(1, int(batch_size)))
    return max(1, int(num_frames)) if num_frames is not None else 20


def resolve_detr_grad_chunk(config, total_grad_frames):
    """Derive grad DETR checkpoint chunk matching official MOTIP.

    Returns 0 (straight-through, no checkpoint) when total_grad_frames <= DETR_NUM_CHECKPOINT_FRAMES,
    else DETR_NUM_CHECKPOINT_FRAMES. Explicit DETR_GRAD_CHUNK overrides when provided.
    """
    explicit = config.get("DETR_GRAD_CHUNK")
    if explicit is not None:
        return max(0, int(explicit))
    ckpt_frames = int(config.get("DETR_NUM_CHECKPOINT_FRAMES", 5))
    if ckpt_frames > 0 and int(total_grad_frames) > ckpt_frames:
        return ckpt_frames
    return 0


def precompute_frozen_detr(model, batch, detector_criterion, config, start=0, stop=None,
                           need_backbone_feats=None, reid_gallery_out=None):
    """Run frozen DETR + matcher once across [start, stop) in chunks."""
    from models.stratamot.appearance import pairwise_box_iou

    images, annotations = batch["images"], batch["annotations"]
    batch_size, length = images.tensors.shape[:2]
    stop = length if stop is None else min(int(stop), length)
    start = max(0, int(start))
    cached_raw, cached_matches = {}, {}
    if start >= stop:
        return cached_raw, cached_matches
    det_chunk = resolve_detr_context_chunk(config, stop - start, batch_size=batch_size)
    default_matcher = "official_aux" if bool(config.get("MOTIP_PROTOCOL", True)) else "legacy"
    matcher_source = str(config.get("MATCHER_SOURCE", default_matcher)).strip().lower()
    keep_backbone_feats = (bool(getattr(model, "use_roi_reid", False))
                           if need_backbone_feats is None else bool(need_backbone_feats))
    extract_reid_gallery = (reid_gallery_out is not None and bool(getattr(model, "use_roi_reid", False)))
    need_detr_feats = keep_backbone_feats or extract_reid_gallery
    reid_clean_iou_max = float(config.get("ROI_REID_CLEAN_IOU_MAX", 0.30))
    padded_hw = tuple(images.tensors.shape[-2:])
    with _no_grad_autocast_safe(images.tensors.device.type):
        for c_start in range(start, stop, det_chunk):
            c_end = min(c_start + det_chunk, stop)
            chunk_len = c_end - c_start
            flat_imgs = normalize_images(images.tensors[:, c_start:c_end].reshape(
                batch_size * chunk_len, *images.tensors.shape[2:]))
            flat_masks = images.mask[:, c_start:c_end].reshape(
                batch_size * chunk_len, *images.mask.shape[2:])
            flat_imgs = flat_imgs.masked_fill(flat_masks[:, None], 0)
            chunk_raw = _detr_call(model.detector, NestedTensor(flat_imgs.contiguous(), flat_masks.contiguous()),
                                   return_backbone_feats=need_detr_feats)
            flat_targets = [
                {"boxes": annotations[b][t_idx]["bbox"].to(flat_imgs.device),
                 "labels": annotations[b][t_idx]["category"].to(flat_imgs.device)}
                for b in range(batch_size) for t_idx in range(c_start, c_end)
            ]
            if matcher_source == "official_aux" and chunk_raw.get("aux_outputs"):
                chunk_matches = _run_matcher_fp32(detector_criterion.matcher, chunk_raw["aux_outputs"][-1], flat_targets)
            elif matcher_source == "final":
                chunk_no_aux = {k: v for k, v in chunk_raw.items() if k not in ("aux_outputs", "enc_outputs")}
                chunk_matches = _run_matcher_fp32(detector_criterion.matcher, chunk_no_aux, flat_targets)
            else:
                chunk_matches = _run_matcher_fp32(detector_criterion.matcher, chunk_raw, flat_targets)
            for offset in range(chunk_len):
                t_idx = c_start + offset
                sl = slice(offset, batch_size * chunk_len, chunk_len)
                frame_raw = _slice_detr_outputs(chunk_raw, sl, batch_size * chunk_len)
                if extract_reid_gallery:
                    for b in range(batch_size):
                        gt_b = annotations[b][t_idx]["bbox"].to(flat_imgs.device).float()
                        gt_ids = annotations[b][t_idx]["id"].to(flat_imgs.device).long()
                        if len(gt_b) == 0:
                            continue
                        if len(gt_b) >= 2:
                            iou_m = pairwise_box_iou(gt_b)
                            iou_m.fill_diagonal_(0.0)
                            keep = (gt_ids >= 0) & (iou_m.amax(dim=1) < reid_clean_iou_max)
                        else:
                            keep = gt_ids >= 0
                        if not keep.any():
                            continue
                        vhw = (int((~images.mask[b, t_idx, :, 0]).sum().item()),
                               int((~images.mask[b, t_idx, 0, :]).sum().item()))
                        emb = model.extract_roi_reid(frame_raw, gt_b[keep], vhw, padded_hw, batch_index=b)
                        if emb is not None and len(emb) > 0:
                            reid_gallery_out[b][0].append(emb.detach())
                            reid_gallery_out[b][1].append(gt_ids[keep].detach())
                    if not keep_backbone_feats:
                        for bk in ("backbone_c2", "backbone_c3", "backbone_c4"):
                            frame_raw.pop(bk, None)
                cached_raw[t_idx] = frame_raw
                cached_matches[t_idx] = [chunk_matches[b * chunk_len + offset] for b in range(batch_size)]
            del chunk_raw, flat_imgs, flat_masks, chunk_matches
    return cached_raw, cached_matches


def _batched_model_forward(model, stream_inputs, *, return_full=True):
    """Run multiple independent streams in a single block-diagonal GPU forward pass."""
    device = stream_inputs[0]["features"].device
    d_counts = [len(s["features"]) for s in stream_inputs]
    t_counts = [len(s["history"]["queries"]) for s in stream_inputs]
    d_offsets, t_offsets = [0], [0]
    for c in d_counts:
        d_offsets.append(d_offsets[-1] + c)
    for c in t_counts:
        t_offsets.append(t_offsets[-1] + c)

    cat_feats = torch.cat([s["features"] for s in stream_inputs], dim=0)
    cat_boxes = torch.cat([s["boxes"] for s in stream_inputs], dim=0)
    cat_scores = torch.cat([s["scores"] for s in stream_inputs], dim=0)
    has_reid = all(s.get("det_reid") is not None for s in stream_inputs)
    cat_reid = torch.cat([s["det_reid"] for s in stream_inputs], dim=0) if has_reid else None
    det_stream_ids = torch.tensor(
        [idx for idx, c in enumerate(d_counts) for _ in range(c)], dtype=torch.long, device=device
    )
    track_stream_ids = torch.tensor(
        [idx for idx, c in enumerate(t_counts) for _ in range(c)], dtype=torch.long, device=device
    )

    hist0 = stream_inputs[0]["history"]
    merged_hist = {}
    for key in hist0:
        if key == "current_time":
            merged_hist[key] = torch.tensor(
                [float(s["history"]["current_time"]) for idx, s in enumerate(stream_inputs) for _ in range(t_counts[idx])],
                dtype=torch.float32, device=device,
            )
        elif key == "all_valid":
            merged_hist[key] = all(s["history"].get("all_valid", False) for s in stream_inputs)
        elif torch.is_tensor(hist0[key]):
            merged_hist[key] = torch.cat([s["history"][key] for s in stream_inputs], dim=0)
        else:
            merged_hist[key] = hist0[key]

    forced_list = []
    for idx, s in enumerate(stream_inputs):
        fp = s["forced"]
        if fp is not None and fp.numel():
            forced_list.append(fp + fp.new_tensor([d_offsets[idx], t_offsets[idx]]))
    merged_forced = torch.cat(forced_list, dim=0) if forced_list else None

    out = model(cat_feats, cat_boxes, cat_scores, merged_hist,
                forced_pairs=merged_forced, det_reid=cat_reid,
                det_stream_ids=det_stream_ids, track_stream_ids=track_stream_ids)

    pairs = out["pair_indices"]
    if not return_full:
        edge_max = (torch.bincount(det_stream_ids[pairs[:, 0]], minlength=len(stream_inputs)).amax()
                    if len(pairs) else None)
        results = []
        for idx in range(len(stream_inputs)):
            d0, d1 = d_offsets[idx], d_offsets[idx + 1]
            t0, t1 = t_offsets[idx], t_offsets[idx + 1]
            results.append({
                "assoc_logits": out["assoc_logits"][d0:d1, t0:t1],
                "birth_logits": out["birth_logits"][d0:d1],
                "miss_logits": out["miss_logits"][t0:t1],
                "track_nodes": out["track_nodes"][t0:t1],
                "motion_boxes": out["motion_boxes"][t0:t1],
            })
        return results, edge_max

    edge_counts = (torch.bincount(det_stream_ids[pairs[:, 0]], minlength=len(stream_inputs)).tolist()
                   if len(pairs) else [0] * len(stream_inputs))
    e_offsets = [0]
    for c in edge_counts:
        e_offsets.append(e_offsets[-1] + c)

    results = []
    for idx in range(len(stream_inputs)):
        d0, d1 = d_offsets[idx], d_offsets[idx + 1]
        t0, t1 = t_offsets[idx], t_offsets[idx + 1]
        e0, e1 = e_offsets[idx], e_offsets[idx + 1]
        sub_pairs = pairs[e0:e1]
        if len(sub_pairs):
            sub_pairs = sub_pairs - sub_pairs.new_tensor([d0, t0])
        results.append({
            "assoc_logits": out["assoc_logits"][d0:d1, t0:t1],
            "birth_logits": out["birth_logits"][d0:d1],
            "miss_logits": out["miss_logits"][t0:t1],
            "pair_indices": sub_pairs,
            "pair_features": out["pair_features"][e0:e1],
            "det_nodes": out["det_nodes"][d0:d1],
            "track_nodes": out["track_nodes"][t0:t1],
            "motion_boxes": out["motion_boxes"][t0:t1],
            "motion_log_variance": out["motion_log_variance"][t0:t1],
            "coarse_logits": out["coarse_logits"][d0:d1, t0:t1],
            "candidate_mask": out["candidate_mask"][d0:d1, t0:t1],
            "natural_candidate_mask": out["natural_candidate_mask"][d0:d1, t0:t1],
        })
    return results


def compute_clip(model, batch, detector_criterion, criterion, config, epoch=0,
                 memories=None, start=0, stop=None, run_diagnostics=True):
    """Compute one Stage-B closed-loop gradient window; caller backprops it before the next window."""
    from models.stratamot.appearance import gate_foreground_bce_loss, pairwise_box_iou
    from models.stratamot.assignment import teacher_assignment
    from models.stratamot.detection_adapter import DetectionAdapter
    from models.stratamot.track_memory import (
        TrackMemory,
        active_max_age,
        resolve_assignment_protocol,
        resolve_history_length,
    )
    from models.stratamot.track_updater import TrackUpdater
    from tools.stratamot.criterion import query_supcon_loss, roi_reid_contrastive_loss
    from tools.stratamot.diagnostics import identity_diagnostics

    images, annotations, metas = batch["images"], batch["annotations"], batch["metas"]
    batch_size, length = images.tensors.shape[:2]
    context = int(config.get("CONTEXT_FRAMES", 0))
    stop = length if stop is None else stop
    if not 0 <= context < length or not 0 <= start < stop <= length:
        raise ValueError("A chronological clip needs context >=0, at least one loss frame and a valid window")
    for row in metas:
        times = [meta["frame_idx"] for meta in row]
        if len(times) != length or any(meta.get("is_static", False) for meta in row) or any(
                b <= a for a, b in zip(times, times[1:])):
            raise ValueError("Training requires strictly chronological video frames")

    if memories is None:
        memories = []
    if not memories:
        if start != 0 and start != context:
            raise ValueError("A new stream must start at the first context frame or supervised boundary")
        dim = int(config.get("DETR_HIDDEN_DIM", config.get("FEATURE_DIM", 256)))
        memories.extend(TrackMemory(
            dim,
            resolve_history_length(config),
            active_max_age(config),
            anchor_grace_frames=float(config.get("ANCHOR_GRACE_FRAMES", 0.0)),
            anchor_halflife=float(config.get("ANCHOR_HALFLIFE", 0.0)),
        ) for _ in range(batch_size))
    if len(memories) != batch_size:
        raise ValueError("One independent memory is required for each batch stream")

    birth_drop_prob = float(config.get("BIRTH_DROP_TRACK_PROB", 0.0))
    if start == context and birth_drop_prob > 0.0:
        for memory in memories:
            if memory.records:
                memory.records = [r for r in memory.records if random.random() >= birth_drop_prob]

    adapter = DetectionAdapter(config=config)
    min_birth_score = float(config.get("NEWBORN_THRESH", 0.6))
    velocity_ema = float(config.get("VELOCITY_EMA", 0.6))
    velocity_jump_gate = bool(config.get("VELOCITY_JUMP_GATE", False))
    batch_history = bool(config.get("BATCH_HISTORY", False))
    updater = TrackUpdater(min_birth_score=min_birth_score, velocity_ema=velocity_ema,
                           strict_birth=bool(config.get("MOTIP_PROTOCOL", True)),
                           protocol=resolve_assignment_protocol(config),
                           id_thresh=float(config.get("ID_THRESH", 0.2)),
                           velocity_jump_gate=velocity_jump_gate)
    teacher_updater = TrackUpdater(min_birth_score=0.0, velocity_ema=velocity_ema,
                                   strict_birth=False, velocity_jump_gate=velocity_jump_gate)

    probability = sampling_probability(config, epoch)
    dropout = float(config.get("OBSERVATION_DROPOUT", 0.0))
    span = int(config.get("OCCLUSION_SPAN", 4))
    unroll = int(config.get("TBPTT_STEPS", 4))
    use_roi_reid = bool(getattr(model, "use_roi_reid", False))
    reid_use_ctx = use_roi_reid and bool(config.get("ROI_REID_USE_CONTEXT", True))
    need_context_reid = use_roi_reid and bool(getattr(model, "use_pair_reid", False))
    padded_hw = tuple(images.tensors.shape[-2:])
    if unroll < 1 or span < 1:
        raise ValueError("TBPTT and occlusion span must be positive")

    anchor_param = next((p for p in model.parameters() if p.requires_grad), next(model.parameters()))
    total = anchor_param.reshape(-1)[0] * 0
    metrics, gpu_metrics = {}, {}
    denominator = length - context
    reid_sup_embs = [[] for _ in range(batch_size)]
    reid_sup_ids = [[] for _ in range(batch_size)]
    reid_clean_embs = [[] for _ in range(batch_size)]
    reid_clean_ids = [[] for _ in range(batch_size)]
    fg_bce_losses = []
    fg_bce_w = float(config.get("ROI_REID_FG_BCE_WEIGHT", 0.1))
    reid_clean_iou_max = float(config.get("ROI_REID_CLEAN_IOU_MAX", 0.30))
    reid_clean_score_min = float(config.get("ROI_REID_CLEAN_SCORE_MIN", 0.50))

    precomputed = batch.get("_cached_detr")
    context_stop = min(stop, context)
    sup_start = max(start, context)
    cached_context_raw, cached_context_matches = {}, {}
    cached_sup_raw, cached_sup_matches = {}, {}
    sup_grad_t_set = set()

    if precomputed is not None:
        pre_raw, pre_matches = precomputed
        for t_idx in range(start, stop):
            if t_idx < context:
                cached_context_raw[t_idx] = pre_raw.pop(t_idx)
                cached_context_matches[t_idx] = pre_matches.pop(t_idx)
            else:
                cached_sup_raw[t_idx] = pre_raw.pop(t_idx)
                cached_sup_matches[t_idx] = pre_matches.pop(t_idx)
                sup_grad_t_set.add(t_idx)
    else:
        if start < context_stop:
            reid_gallery_out = None
            if reid_use_ctx:
                reid_gallery_out = []
                for b in range(batch_size):
                    pool = getattr(memories[b], "_reid_pool", None)
                    if pool is None:
                        pool = ([], [])
                        memories[b]._reid_pool = pool
                    reid_gallery_out.append(pool)
            cached_context_raw, cached_context_matches = precompute_frozen_detr(
                model, batch, detector_criterion, config, start=start, stop=context_stop,
                need_backbone_feats=need_context_reid,
                reid_gallery_out=reid_gallery_out,
            )
        if sup_start < stop:
            sup_len = stop - sup_start
            detr_train_cfg = config.get("DETR_NUM_TRAIN_FRAMES")
            if detr_train_cfg is None or int(detr_train_cfg) >= denominator:
                grad_offsets, nograd_offsets = list(range(sup_len)), []
            else:
                k = 0 if int(detr_train_cfg) == 0 else max(1, min(sup_len, int(round(int(detr_train_cfg) * sup_len / denominator))))
                grad_offsets = sorted(random.sample(range(sup_len), k)) if k < sup_len else list(range(sup_len))
                grad_set = set(grad_offsets)
                nograd_offsets = [off for off in range(sup_len) if off not in grad_set]
            sup_grad_t_set = {sup_start + off for off in grad_offsets}
            if not sup_grad_t_set:
                # Frozen DETR mode: train appearance head on all supervised window frames.
                sup_grad_t_set = set(range(sup_start, stop))

            default_matcher = "official_aux" if bool(config.get("MOTIP_PROTOCOL", True)) else "legacy"
            matcher_source = str(config.get("MATCHER_SOURCE", default_matcher)).strip().lower()
            full_clip_norm = bool(config.get("DETR_FULL_CLIP_NORM", bool(config.get("MOTIP_PROTOCOL", True))))

            # Match official MOTIP order: run no_grad frames first, then grad frames.
            if nograd_offsets:
                ng_t_all = [sup_start + off for off in nograd_offsets]
                ng_chunk = resolve_detr_context_chunk(config, len(ng_t_all), batch_size=batch_size)
                need_ng_bb = use_roi_reid and (need_context_reid or reid_use_ctx or bool(ng_t_all and ng_t_all[0] in sup_grad_t_set))
                with _no_grad_autocast_safe(images.tensors.device.type):
                    for c0 in range(0, len(ng_t_all), ng_chunk):
                        ng_t = ng_t_all[c0:c0 + ng_chunk]
                        ng_len = len(ng_t)
                        ng_imgs = normalize_images(images.tensors[:, ng_t].reshape(batch_size * ng_len, *images.tensors.shape[2:]))
                        ng_masks = images.mask[:, ng_t].reshape(batch_size * ng_len, *images.mask.shape[2:])
                        ng_imgs = ng_imgs.masked_fill(ng_masks[:, None], 0)
                        ng_raw = _detr_call(model.detector, NestedTensor(ng_imgs.contiguous(), ng_masks.contiguous()),
                                            return_backbone_feats=need_ng_bb)
                        ng_targets = [
                            {"boxes": annotations[b][t_idx]["bbox"].to(ng_imgs.device),
                             "labels": annotations[b][t_idx]["category"].to(ng_imgs.device)}
                            for b in range(batch_size) for t_idx in ng_t
                        ]
                        if matcher_source == "official_aux" and ng_raw.get("aux_outputs"):
                            ng_matches = _run_matcher_fp32(detector_criterion.matcher, ng_raw["aux_outputs"][-1], ng_targets)
                        elif matcher_source == "final":
                            ng_no_aux = {k: v for k, v in ng_raw.items() if k not in ("aux_outputs", "enc_outputs")}
                            ng_matches = _run_matcher_fp32(detector_criterion.matcher, ng_no_aux, ng_targets)
                        else:
                            ng_matches = _run_matcher_fp32(detector_criterion.matcher, ng_raw, ng_targets)
                        for idx_in_ng, t_idx in enumerate(ng_t):
                            sl = slice(idx_in_ng, batch_size * ng_len, ng_len)
                            cached_sup_raw[t_idx] = _slice_detr_outputs(ng_raw, sl, batch_size * ng_len)
                            cached_sup_matches[t_idx] = [ng_matches[b * ng_len + idx_in_ng] for b in range(batch_size)]
                        del ng_raw, ng_imgs, ng_masks, ng_matches

            if grad_offsets:
                g_t = [sup_start + off for off in grad_offsets]
                g_len = len(g_t)
                g_imgs = normalize_images(images.tensors[:, g_t].reshape(batch_size * g_len, *images.tensors.shape[2:]))
                g_masks = images.mask[:, g_t].reshape(batch_size * g_len, *images.mask.shape[2:])
                g_imgs = g_imgs.masked_fill(g_masks[:, None], 0)
                detr_grad_chunk = resolve_detr_grad_chunk(config, batch_size * g_len)
                g_raw = _detr_call(model.detector, NestedTensor(g_imgs.contiguous(), g_masks.contiguous()),
                                   return_backbone_feats=use_roi_reid, grad_chunk=detr_grad_chunk)
                g_targets = [
                    {"boxes": annotations[b][t_idx]["bbox"].to(g_imgs.device),
                     "labels": annotations[b][t_idx]["category"].to(g_imgs.device)}
                    for b in range(batch_size) for t_idx in g_t
                ]
                losses, g_matches_crit = _run_detector_criterion_fp32(
                    detector_criterion, g_raw, g_targets, batch_len=batch_size * g_len
                )
                if matcher_source == "final":
                    with torch.no_grad():
                        g_no_aux = {k: v for k, v in g_raw.items() if k not in ("aux_outputs", "enc_outputs")}
                        g_matches = _run_matcher_fp32(detector_criterion.matcher, g_no_aux, g_targets)
                else:
                    g_matches = g_matches_crit
                weighted_losses = {k: v * detector_criterion.weight_dict[k] for k, v in losses.items()
                                   if k in detector_criterion.weight_dict}
                det_loss = sum(weighted_losses.values())
                if full_clip_norm:
                    from tools.stratamot.parallel_engine import _all_reduce_box_count
                    grad_box_sum = sum(len(t["labels"]) for t in g_targets)
                    full_box_sum = sum(
                        len(annotations[b][t_idx]["category"])
                        for b in range(batch_size) for t_idx in range(length)
                    )
                    det_scale = (_all_reduce_box_count(grad_box_sum, g_imgs.device)
                                 / _all_reduce_box_count(full_box_sum, g_imgs.device))
                else:
                    det_scale = float(sup_len) / float(denominator)
                detr_loss_w = float(config.get("DETR_LOSS_WEIGHT", 1.0))
                total = total + det_loss * det_scale * detr_loss_w
                det_metrics = {"loss_det": det_loss.detach()}
                det_metrics.update({f"loss_det_{k.removeprefix('loss_')}": v.detach() for k, v in weighted_losses.items()})
                for k, v in zip(det_metrics, torch.stack(tuple(det_metrics.values())).tolist()):
                    metrics[k] = metrics.get(k, 0.0) + v * det_scale
                for idx_in_g, t_idx in enumerate(g_t):
                    sl = slice(idx_in_g, batch_size * g_len, g_len)
                    cached_sup_raw[t_idx] = _slice_detr_outputs(g_raw, sl, batch_size * g_len)
                    cached_sup_matches[t_idx] = [g_matches[b * g_len + idx_in_g] for b in range(batch_size)]
                del g_raw, g_imgs, g_masks, g_matches

    # Orth-QSC: default grad_anchors_only=True so Stage B matches Stage A (no 2x dilution from no_grad frames).
    q_supcon_w = float(config.get("QUERY_SUPCON_WEIGHT", 0.2))
    q_supcon_use_ctx = bool(config.get("QUERY_SUPCON_USE_CONTEXT", True))
    q_supcon_grad_only = bool(config.get("QUERY_SUPCON_GRAD_ANCHORS_ONLY", True))
    q_supcon_clean_iou = float(config.get("QUERY_SUPCON_CLEAN_IOU_MAX", 0.30))

    def _gather_qsc(raw_dict, matches_dict, t_range, b_idx, detach=False):
        embs_l, ids_l = [], []
        for t_idx in t_range:
            if t_idx not in raw_dict:
                continue
            q_idx, gt_idx = matches_dict[t_idx][b_idx]
            if len(q_idx) == 0:
                continue
            out_b = raw_dict[t_idx]["outputs"][b_idx]
            q_idx_t = torch.as_tensor(q_idx, dtype=torch.long, device=out_b.device)
            gt_idx_t = torch.as_tensor(gt_idx, dtype=torch.long, device=out_b.device)
            ann_ids = annotations[b_idx][t_idx]["id"].to(out_b.device)
            e_t = out_b[q_idx_t]
            id_t = ann_ids[gt_idx_t]
            if q_supcon_clean_iou > 0.0 and len(gt_idx_t) >= 2:
                gt_boxes = annotations[b_idx][t_idx]["bbox"].to(out_b.device)[gt_idx_t].float()
                iou_m = pairwise_box_iou(gt_boxes)
                iou_m.fill_diagonal_(0.0)
                keep = iou_m.amax(dim=1) < q_supcon_clean_iou
                if not keep.any():
                    continue
                e_t = e_t[keep]
                id_t = id_t[keep]
            if detach:
                e_t = e_t.detach()
                id_t = id_t.detach()
            embs_l.append(e_t)
            ids_l.append(id_t)
        return embs_l, ids_l

    if q_supcon_w > 0.0 and q_supcon_use_ctx and cached_context_raw:
        for b in range(batch_size):
            c_embs, c_ids = _gather_qsc(
                cached_context_raw, cached_context_matches, range(start, context_stop), b, detach=True
            )
            if c_embs:
                pool = getattr(memories[b], "_qsc_pool", None)
                if pool is None:
                    pool = ([], [])
                    memories[b]._qsc_pool = pool
                pool[0].extend(c_embs)
                pool[1].extend(c_ids)

    if q_supcon_w > 0.0 and cached_sup_raw:
        sup_has_grad = any(cached_sup_raw[t_idx]["outputs"].requires_grad for t_idx in cached_sup_raw)
        if sup_has_grad:
            q_temp = float(config.get("QUERY_SUPCON_TEMP", 0.07))
            q_loss_sum, q_pos_sum, q_neg_sum, q_valid_b = total * 0.0, 0.0, 0.0, 0
            q_anchor_total = 0
            q_sup_len = max(1, stop - sup_start)
            grad_t_list = [t_idx for t_idx in range(sup_start, stop)
                           if t_idx in cached_sup_raw and cached_sup_raw[t_idx]["outputs"].requires_grad]
            nograd_t_list = [t_idx for t_idx in range(sup_start, stop)
                             if t_idx in cached_sup_raw and not cached_sup_raw[t_idx]["outputs"].requires_grad]
            for b in range(batch_size):
                anchor_range = grad_t_list if q_supcon_grad_only else range(sup_start, stop)
                q_embs, q_ids = _gather_qsc(cached_sup_raw, cached_sup_matches, anchor_range, b, detach=False)
                ng_embs, ng_ids = (
                    _gather_qsc(cached_sup_raw, cached_sup_matches, nograd_t_list, b, detach=True)
                    if (q_supcon_grad_only and nograd_t_list) else ([], [])
                )
                if q_embs:
                    q_embs_cat = torch.cat(q_embs, dim=0)
                    a_id = torch.cat(q_ids, dim=0)
                    project_fn = getattr(model, "project_qsc", None)
                    a_emb = project_fn(q_embs_cat) if project_fn is not None else q_embs_cat
                    g_parts_e, g_parts_id = [], []
                    if q_supcon_use_ctx:
                        pool = getattr(memories[b], "_qsc_pool", None)
                        if pool and pool[0]:
                            g_parts_e.extend(pool[0])
                            g_parts_id.extend(pool[1])
                    if ng_embs:
                        g_parts_e.extend(ng_embs)
                        g_parts_id.extend(ng_ids)
                    g_emb = g_id = None
                    if g_parts_e:
                        g_raw = torch.cat(g_parts_e, dim=0)
                        if project_fn is not None:
                            with _no_grad_autocast_safe(g_raw.device.type):
                                g_emb = project_fn(g_raw)
                        else:
                            g_emb = g_raw
                        g_id = torch.cat(g_parts_id, dim=0)
                    lb, pos_m, neg_m, cnt = query_supcon_loss(
                        a_emb, a_id, gallery_embs=g_emb, gallery_ids=g_id, temperature=q_temp
                    )
                    if cnt > 0:
                        q_loss_sum = q_loss_sum + lb
                        q_pos_sum += float(pos_m)
                        q_neg_sum += float(neg_m)
                        q_valid_b += 1
                        q_anchor_total += int(cnt)
                    if q_supcon_use_ctx:
                        pool = getattr(memories[b], "_qsc_pool", None)
                        if pool is None:
                            pool = ([], [])
                            memories[b]._qsc_pool = pool
                        pool[0].append(q_embs_cat.detach())
                        pool[1].append(a_id.detach())
                        if ng_embs:
                            pool[0].extend(ng_embs)
                            pool[1].extend(ng_ids)
            if q_valid_b > 0:
                q_window_w = float(q_sup_len) / float(denominator)
                q_term = (q_loss_sum / float(q_valid_b)) * q_window_w
                total = total + q_supcon_w * q_term
                metrics["loss_query_supcon"] = metrics.get("loss_query_supcon", 0.0) + float(q_term.detach())
                metrics["query_supcon_pos_sim_sum"] = metrics.get("query_supcon_pos_sim_sum", 0.0) + q_pos_sum
                metrics["query_supcon_neg_sim_sum"] = metrics.get("query_supcon_neg_sim_sum", 0.0) + q_neg_sum
                metrics["query_supcon_sim_count"] = metrics.get("query_supcon_sim_count", 0.0) + float(q_valid_b)
                metrics["query_supcon_anchors"] = metrics.get("query_supcon_anchors", 0.0) + float(q_anchor_total)

    context_detections = {}
    if cached_context_raw and probability == 1.0 and config.get("BATCH_CONTEXT", False):
        context_detections = adapter.select_context(cached_context_raw)
    batch_gru = (batch_size > 1 and config.get("BATCH_GRU", False) and model.recursive_query)
    context_edge_max = []
    segments = []
    if start < context_stop:
        segments.append((False, range(start, context_stop)))
    if sup_start < stop:
        segments.append((True, range(sup_start, stop)))
    for supervised, frame_range in segments:
        with nullcontext() if supervised else _no_grad_autocast_safe(images.tensors.device.type):
            for t in frame_range:
                raw = cached_sup_raw.pop(t) if supervised else cached_context_raw.pop(t)
                matches = cached_sup_matches.pop(t) if supervised else cached_context_matches.pop(t)
                frame_device = raw["pred_boxes"].device
                targets = ([{"boxes": annotations[b][t]["bbox"].to(frame_device)} for b in range(batch_size)]
                           if supervised else None)
                prepared = context_detections.pop(t, None)
                frame_key = "supervised_frames" if supervised else "context_frames"
                metrics[frame_key] = metrics.get(frame_key, 0) + batch_size

                is_reid_anchor_t = supervised and (t in sup_grad_t_set)
                stream_ctx = []
                for b, memory in enumerate(memories):
                    predicted = random.random() < probability
                    query_indices, gt_indices = matches[b]
                    selected = (prepared[b] if prepared is not None else
                                adapter.select(raw, batch_index=b, required_indices=None if predicted else query_indices))
                    selected, dropped = _drop_observations(selected, memory, t, dropout, span)
                    metrics["augmentation_drop_count"] = metrics.get("augmentation_drop_count", 0.0) + dropped
                    sel_idx = selected["indices"]
                    ann_ids = annotations[b][t]["id"].to(frame_device)
                    identities = torch.full((len(sel_idx),), -1, dtype=torch.long, device=frame_device)
                    if len(sel_idx) and len(query_indices):
                        q_t = torch.as_tensor(query_indices, dtype=sel_idx.dtype, device=frame_device)
                        g_t = torch.as_tensor(gt_indices, dtype=torch.long, device=frame_device)
                        eq = sel_idx[:, None] == q_t[None, :]
                        matched_ids = ann_ids[g_t[eq.float().argmax(dim=1)]]
                        identities = torch.where(eq.any(dim=1), matched_ids, identities)
                    time_val = int(metas[b][t]["frame_idx"])
                    history = memory.as_dict(
                        time_val, device=frame_device, dtype=selected["features"].dtype,
                        include_reid=need_context_reid,
                    )
                    track_gt = (torch.as_tensor(memory.gt_ids, dtype=torch.long, device=frame_device)
                                if supervised or not predicted else None)
                    metrics["history_observations_max"] = max(
                        metrics.get("history_observations_max", 0),
                        max((len(r.features) for r in memory.records), default=0),
                    )
                    det_reid = None
                    need_frame_reid = use_roi_reid and (is_reid_anchor_t or need_context_reid or (supervised and reid_use_ctx))
                    if need_frame_reid and raw.get("backbone_c3") is not None:
                        vhw = raw.get("valid_hw")
                        phw = raw.get("padded_hw", padded_hw)
                        if vhw is None:
                            vhw = (int((~images.mask[b, t, :, 0]).sum().item()),
                                   int((~images.mask[b, t, 0, :]).sum().item()))
                        need_gate = is_reid_anchor_t and fg_bce_w > 0.0
                        if is_reid_anchor_t:
                            extracted = model.extract_roi_reid(
                                raw, selected["boxes"], vhw, phw, batch_index=b, return_gate=need_gate
                            )
                        else:
                            with _no_grad_autocast_safe(frame_device.type):
                                extracted = model.extract_roi_reid(
                                    raw, selected["boxes"], vhw, phw, batch_index=b, return_gate=False
                                )
                        if need_gate:
                            det_reid, gate_2d = extracted
                            if gate_2d is not None:
                                vhw_b = vhw[b:b + 1] if isinstance(vhw, torch.Tensor) and vhw.ndim == 2 else [vhw]
                                phw_b = phw[b:b + 1] if isinstance(phw, torch.Tensor) and phw.ndim == 2 else phw
                                fg_bce_losses.append(gate_foreground_bce_loss(
                                    gate_2d, [targets[b]["boxes"]], vhw_b, phw_b
                                ))
                        else:
                            det_reid = extracted
                        if supervised and det_reid is not None and len(det_reid) > 0:
                            s_boxes = selected["boxes"].detach().float()
                            if len(s_boxes) >= 2:
                                iou_m = pairwise_box_iou(s_boxes)
                                iou_m.fill_diagonal_(0.0)
                                max_iou_r = iou_m.amax(dim=1)
                            else:
                                max_iou_r = s_boxes.new_zeros((len(s_boxes),))
                            c_mask = (identities >= 0) & (max_iou_r < reid_clean_iou_max) & (selected["scores"].detach() >= reid_clean_score_min)
                            if is_reid_anchor_t:
                                reid_sup_embs[b].append(det_reid)
                                reid_sup_ids[b].append(identities)
                                if c_mask.any():
                                    reid_clean_embs[b].append(det_reid[c_mask])
                                    reid_clean_ids[b].append(identities[c_mask])
                            elif reid_use_ctx and c_mask.any():
                                # Non-grad frames go to the detached gallery (exact Stage-A parity).
                                r_pool = getattr(memories[b], "_reid_pool", None)
                                if r_pool is None:
                                    r_pool = ([], [])
                                    memories[b]._reid_pool = r_pool
                                r_pool[0].append(det_reid[c_mask].detach())
                                r_pool[1].append(identities[c_mask].detach())
                    forced = None if predicted else ((identities[:, None] == track_gt[None]) & (identities[:, None] >= 0)).nonzero()
                    stream_ctx.append({
                        "b": b, "memory": memory, "predicted": predicted, "query_indices": query_indices,
                        "selected": selected, "ann_ids": ann_ids, "identities": identities, "time": time_val,
                        "history": history, "track_gt": track_gt, "det_reid": det_reid, "forced": forced,
                        "features": selected["features"], "boxes": selected["boxes"], "scores": selected["scores"],
                    })

                if batch_size > 1 and bool(config.get("BATCH_STREAMS", True)):
                    if supervised:
                        outs = _batched_model_forward(model, stream_ctx, return_full=True)
                    else:
                        outs, ctx_edge_max = _batched_model_forward(model, stream_ctx, return_full=False)
                        if ctx_edge_max is not None:
                            context_edge_max.append(ctx_edge_max)
                        else:
                            metrics["candidate_edges_max"] = max(metrics.get("candidate_edges_max", 0.0), 0.0)
                else:
                    outs = [
                        model(sc["features"], sc["boxes"], sc["scores"], sc["history"],
                              forced_pairs=sc["forced"], det_reid=sc["det_reid"])
                        for sc in stream_ctx
                    ]

                predicted_inputs = [(out, sc["scores"]) for sc, out in zip(stream_ctx, outs) if sc["predicted"]]
                assignments = iter(updater.assignment.batch(predicted_inputs)) if len(predicted_inputs) > 1 else None
                pending_queries = [] if batch_gru else None
                for b, (sc, out) in enumerate(zip(stream_ctx, outs)):
                    memory, predicted = sc["memory"], sc["predicted"]
                    selected, identities, track_gt = sc["selected"], sc["identities"], sc["track_gt"]
                    ann_ids, query_indices, det_reid = sc["ann_ids"], sc["query_indices"], sc["det_reid"]
                    if "pair_indices" in out:
                        metrics["candidate_edges_max"] = max(metrics.get("candidate_edges_max", 0.0), float(len(out["pair_indices"])))

                    if supervised:
                        motion_targets = selected["boxes"].new_zeros(len(track_gt), 4, dtype=torch.float32)
                        motion_valid = torch.zeros(len(track_gt), dtype=torch.bool, device=frame_device)
                        if len(track_gt) and len(ann_ids):
                            eq_m = (track_gt[:, None] == ann_ids[None, :]) & (track_gt[:, None] >= 0)
                            has_m = eq_m.any(dim=1)
                            if has_m.any():
                                motion_targets[has_m] = targets[b]["boxes"][eq_m[has_m].float().argmax(dim=1)].float()
                                motion_valid[has_m] = True
                        record = criterion(out, identities, track_gt, motion_targets, motion_valid,
                                           allow_missing_targets=predicted, det_scores=selected["scores"],
                                           det_boxes=selected["boxes"])
                        total = total + record["loss_total"] / (denominator * batch_size)
                        if run_diagnostics:
                            record.update(identity_diagnostics(out, identities, track_gt, det_scores=selected["scores"],
                                                               min_birth_score=min_birth_score, config=config))
                        if len(query_indices):
                            q_nat = torch.as_tensor(query_indices, dtype=selected["natural_indices"].dtype, device=frame_device)
                            retained = torch.isin(q_nat, selected["natural_indices"]).sum().to(selected["scores"].dtype)
                        else:
                            retained = selected["scores"].new_tensor(0.0)
                        record["detection_gt_retained"] = retained
                        record["detection_gt_total"] = selected["scores"].new_tensor(len(query_indices))
                        for key, value in record.items():
                            if torch.is_tensor(value) and value.numel() == 1 and key not in METRIC_RATIOS:
                                v = value.detach().float().reshape(())
                                scale = denominator * batch_size if key.startswith("loss_") else 1.0
                                gpu_metrics[key] = gpu_metrics[key] + v / scale if key in gpu_metrics else v / scale

                    if predicted:
                        assignment = (next(assignments) if assignments is not None
                                      else updater.assignment(out, det_scores=selected["scores"]))
                    else:
                        assignment = teacher_assignment(identities, track_gt)
                    features, boxes, switched = selected["features"], selected["boxes"], 0
                    ov_prob = float(config.get("OVERLAP_SWITCH_PROB", 0.0))
                    ov_in_sup = bool(config.get("OVERLAP_SWITCH_IN_SUP", False))
                    allow_ov = ((not supervised) and (context - 2 <= t < context)) or (
                        ov_in_sup and supervised and (t == sup_start) and (stop - sup_start >= 2)
                    )
                    if ov_prob > 0.0 and allow_ov:
                        features, boxes, det_reid, switched = _switch_overlap_observations(
                            features, boxes, assignment, ov_prob,
                            min_iou=float(config.get("OVERLAP_SWITCH_IOU", 0.4)), det_reid=det_reid,
                        )
                    metrics["augmentation_switch_count"] = metrics.get("augmentation_switch_count", 0.0) + switched
                    writeback = updater if predicted else teacher_updater
                    writeback(memory, model, out, features, boxes, selected["scores"], sc["time"],
                              assignment=assignment, det_gt_ids=identities, det_reid=det_reid,
                              pending_queries=pending_queries, batch_history=batch_history)
                TrackUpdater.flush_queries(model, pending_queries)
                boundary = (t == start) if not supervised else (
                    (t - context + 1) % unroll == 0 or t == stop - 1
                )
                if boundary:
                    for memory in memories:
                        memory.detach_()

    if context_edge_max:
        metrics["candidate_edges_max"] = max(
            metrics.get("candidate_edges_max", 0.0), float(torch.stack(context_edge_max).amax().item())
        )

    if gpu_metrics:
        for key, value in zip(gpu_metrics, torch.stack(tuple(gpu_metrics.values())).tolist()):
            metrics[key] = metrics.get(key, 0.0) + value

    reid_w = float(config.get("ROI_REID_LOSS_WEIGHT", 0.2))
    sup_frac = float(max(0, stop - max(start, context))) / float(denominator)
    if use_roi_reid and reid_w > 0.0:
        temp = float(config.get("ROI_REID_TEMP", 0.07))
        reid_loss_sum, pos_sum, neg_sum, valid_b = total * 0.0, 0.0, 0.0, 0
        for b in range(batch_size):
            lb, pos_m, neg_m, cnt = None, 0.0, 0.0, 0
            g_emb = g_id = None
            if reid_use_ctx:
                r_pool = getattr(memories[b], "_reid_pool", None)
                if r_pool and r_pool[0]:
                    g_emb = torch.cat(r_pool[0], dim=0)
                    g_id = torch.cat(r_pool[1], dim=0)
            if reid_clean_embs[b]:
                a_emb = torch.cat(reid_clean_embs[b], dim=0)
                a_id = torch.cat(reid_clean_ids[b], dim=0)
                if reid_use_ctx and g_emb is not None:
                    lb, pos_m, neg_m, cnt = query_supcon_loss(
                        a_emb, a_id, gallery_embs=g_emb, gallery_ids=g_id, temperature=temp
                    )
                else:
                    lb, pos_m, neg_m, cnt = roi_reid_contrastive_loss(a_emb, a_id, temperature=temp)
                if reid_use_ctx:
                    r_pool = getattr(memories[b], "_reid_pool", None)
                    if r_pool is None:
                        r_pool = ([], [])
                        memories[b]._reid_pool = r_pool
                    r_pool[0].append(a_emb.detach())
                    r_pool[1].append(a_id.detach())
            if cnt == 0 and reid_sup_embs[b]:
                a_emb = torch.cat(reid_sup_embs[b], dim=0)
                a_id = torch.cat(reid_sup_ids[b], dim=0)
                if reid_use_ctx and g_emb is not None:
                    lb, pos_m, neg_m, cnt = query_supcon_loss(
                        a_emb, a_id, gallery_embs=g_emb, gallery_ids=g_id, temperature=temp
                    )
                else:
                    lb, pos_m, neg_m, cnt = roi_reid_contrastive_loss(a_emb, a_id, temperature=temp)
            if cnt > 0:
                reid_loss_sum = reid_loss_sum + lb
                pos_sum += float(pos_m)
                neg_sum += float(neg_m)
                valid_b += 1
        if valid_b > 0:
            reid_term = (reid_loss_sum / float(valid_b)) * sup_frac
            total = total + reid_w * reid_term
            metrics["loss_reid"] = metrics.get("loss_reid", 0.0) + float(reid_term.detach())
            metrics["reid_pos_sim_sum"] = metrics.get("reid_pos_sim_sum", 0.0) + pos_sum
            metrics["reid_neg_sim_sum"] = metrics.get("reid_neg_sim_sum", 0.0) + neg_sum
            metrics["reid_sim_count"] = metrics.get("reid_sim_count", 0.0) + float(valid_b)
    if use_roi_reid and fg_bce_w > 0.0 and fg_bce_losses:
        fg_term = torch.stack(fg_bce_losses).mean() * sup_frac
        total = total + fg_bce_w * fg_term
        metrics["loss_fg_bce"] = metrics.get("loss_fg_bce", 0.0) + float(fg_term.detach())
    metrics["sampling_probability"] = probability
    return total, finalize_metrics(metrics)
