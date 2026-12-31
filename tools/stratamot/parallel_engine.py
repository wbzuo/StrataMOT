"""MOTIP-aligned full-clip parallel training engine for StrataMOT.

Runs DETR once across all T frames (uniformly sampling DETR_NUM_TRAIN_FRAMES with
gradients and chunking no_grad frames without caching unused backbone maps), then
constructs G independent perturbed causal trajectories and evaluates L1+L2 memory
and the sparse bipartite decoder across all B*G*T frames in batched GPU passes.

Strictly shares the exact same OursTracker weights and mathematical equations as
online frame-by-frame inference when RIDE_L1_DECOUPLED_STATE=True.
"""
from __future__ import annotations

import random

import torch
import torch.nn.functional as F

from models.stratamot.appearance import gate_foreground_bce_loss, pairwise_box_iou
from models.stratamot.detection_adapter import DetectionAdapter
from models.stratamot.track_memory import QUALITY_DIM, active_max_age
from tools.stratamot.criterion import query_supcon_loss, roi_reid_contrastive_loss
from tools.stratamot.diagnostics import identity_diagnostics
from tools.stratamot.engine import (
    METRIC_RATIOS,
    _detr_call,
    _no_grad_autocast_safe,
    _run_detector_criterion_fp32,
    _run_matcher_fp32,
    _slice_detr_outputs,
    finalize_metrics,
    normalize_images,
)
from utils.nested_tensor import NestedTensor


def _all_reduce_box_count(count_val, device):
    """Match SetCriterion's exact distributed mean box count normalization (clamp min=1)."""
    t = torch.as_tensor([float(count_val)], dtype=torch.float32, device=device)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(t)
        world_size = torch.distributed.get_world_size()
    else:
        world_size = 1
    return float(torch.clamp(t / float(world_size), min=1.0).item())


def _match_with_source(detector_criterion, raw_outputs, targets, matcher_source):
    """Unify Hungarian matching source across grad and no_grad frames."""
    if matcher_source == "official_aux" and raw_outputs.get("aux_outputs"):
        return _run_matcher_fp32(detector_criterion.matcher, raw_outputs["aux_outputs"][-1], targets)
    raw_no_aux = {k: v for k, v in raw_outputs.items() if k not in ("aux_outputs", "enc_outputs")}
    return _run_matcher_fp32(detector_criterion.matcher, raw_no_aux, targets)


def _run_parallel_detr(model, batch, detector_criterion, config, *, total, metrics):
    """Run MOTIP-aligned full-clip DETR forward: uniform grad frames + big-chunk no_grad."""
    images, annotations = batch["images"], batch["annotations"]
    batch_size, length = images.tensors.shape[:2]
    device = images.tensors.device
    padded_hw = tuple(images.tensors.shape[-2:])

    use_roi_reid = bool(getattr(model, "use_roi_reid", False))
    reid_use_ctx = use_roi_reid and bool(config.get("RIDE_ROI_REID_USE_CONTEXT", False))
    reid_clean_iou_max = float(config.get("RIDE_ROI_REID_CLEAN_IOU_MAX", 0.30))
    detr_train_cfg = config.get("DETR_NUM_TRAIN_FRAMES")
    detr_peft_mode = str(config.get("DETR_PEFT_MODE", "full")).strip().lower()
    matcher_source = str(config.get("RIDE_MATCHER_SOURCE", "official_aux")).strip().lower()
    if matcher_source not in ("official_aux", "final"):
        raise ValueError(f"Unsupported RIDE_MATCHER_SOURCE: {matcher_source!r}")
    full_clip_detr_norm = bool(config.get("RIDE_DETR_FULL_CLIP_NORM", True))
    freeze_detr = (
        detr_peft_mode == "frozen"
        or (detr_train_cfg is not None and int(detr_train_cfg) == 0)
        or not any(p.requires_grad for p in model.detector.parameters())
    )

    if freeze_detr:
        grad_frames = []
    elif detr_train_cfg is None or int(detr_train_cfg) >= length:
        grad_frames = list(range(length))
    else:
        k = max(1, min(length, int(detr_train_cfg)))
        grad_frames = sorted(random.sample(range(length), k))
    grad_set = set(grad_frames)
    nograd_frames = [t for t in range(length) if t not in grad_set]

    # When DETR is frozen, keep backbone C2/C3/C4 ONLY on a small subset of frames for RoI-ReID loss.
    if use_roi_reid and freeze_detr:
        reid_k = max(1, min(length, int(config.get("RIDE_FROZEN_REID_FRAMES", 4))))
        reid_anchor_frames = set(sorted(random.sample(range(length), reid_k)))
    elif use_roi_reid:
        reid_anchor_frames = set(grad_frames)
    else:
        reid_anchor_frames = set()

    raw_by_t = {}
    matches_by_t = {}
    reid_ctx_gallery = [([], []) for _ in range(batch_size)] if reid_use_ctx else None

    if grad_frames:
        g_len = len(grad_frames)
        g_imgs = normalize_images(images.tensors[:, grad_frames].reshape(batch_size * g_len, *images.tensors.shape[2:]))
        g_masks = images.mask[:, grad_frames].reshape(batch_size * g_len, *images.mask.shape[2:])
        g_imgs = g_imgs.masked_fill(g_masks[:, None], 0)
        detr_grad_chunk = int(config.get("RIDE_DETR_GRAD_CHUNK", 0))
        g_raw = _detr_call(
            model.detector,
            NestedTensor(g_imgs.contiguous(), g_masks.contiguous()),
            return_backbone_feats=use_roi_reid,
            grad_chunk=detr_grad_chunk,
        )
        g_targets = [
            {"boxes": annotations[b][t_idx]["bbox"].to(device),
             "labels": annotations[b][t_idx]["category"].to(device)}
            for b in range(batch_size) for t_idx in grad_frames
        ]
        losses, g_matches_crit = _run_detector_criterion_fp32(
            detector_criterion, g_raw, g_targets, batch_len=batch_size * g_len
        )
        if matcher_source == "final":
            with torch.no_grad():
                g_matches = _match_with_source(detector_criterion, g_raw, g_targets, "final")
        else:
            g_matches = g_matches_crit

        # Exact official MOTIP full-clip num_boxes normalization without running loss on no_grad frames:
        # SetCriterion divides every differentiable loss linearly by num_boxes_grad; rescaling by
        # (num_boxes_grad / num_boxes_full) yields bit-exact gradients to full-clip SetCriterion.
        if full_clip_detr_norm and len(grad_frames) < length:
            grad_box_sum = sum(len(t["labels"]) for t in g_targets)
            full_box_sum = sum(
                len(annotations[b][t_idx]["category"])
                for b in range(batch_size) for t_idx in range(length)
            )
            num_boxes_grad = _all_reduce_box_count(grad_box_sum, device)
            num_boxes_full = _all_reduce_box_count(full_box_sum, device)
            det_norm_scale = num_boxes_grad / num_boxes_full
        else:
            det_norm_scale = 1.0

        weighted_losses = {
            k: v * detector_criterion.weight_dict[k] * det_norm_scale
            for k, v in losses.items() if k in detector_criterion.weight_dict
        }
        det_loss = sum(weighted_losses.values())
        detr_loss_w = float(config.get("DETR_LOSS_WEIGHT", 1.0))
        total = total + det_loss * detr_loss_w
        det_metrics = {"loss_det": det_loss.detach()}
        det_metrics.update({f"loss_det_{k.removeprefix('loss_')}": v.detach() for k, v in weighted_losses.items()})
        for k, v in zip(det_metrics, torch.stack(tuple(det_metrics.values())).tolist()):
            metrics[k] = metrics.get(k, 0.0) + v
        for idx_in_g, t_idx in enumerate(grad_frames):
            sl = slice(idx_in_g, batch_size * g_len, g_len)
            raw_by_t[t_idx] = _slice_detr_outputs(g_raw, sl, batch_size * g_len)
            matches_by_t[t_idx] = [g_matches[b * g_len + idx_in_g] for b in range(batch_size)]

    if nograd_frames:
        det_chunk = max(1, int(config.get("RIDE_CONTEXT_DETR_CHUNK", 20)))
        with _no_grad_autocast_safe(device.type):
            for c0 in range(0, len(nograd_frames), det_chunk):
                chunk_ts = nograd_frames[c0:c0 + det_chunk]
                chunk_len = len(chunk_ts)
                need_chunk_bb = reid_use_ctx or any(t in reid_anchor_frames for t in chunk_ts)
                flat_imgs = normalize_images(
                    images.tensors[:, chunk_ts].reshape(batch_size * chunk_len, *images.tensors.shape[2:])
                )
                flat_masks = images.mask[:, chunk_ts].reshape(batch_size * chunk_len, *images.mask.shape[2:])
                flat_imgs = flat_imgs.masked_fill(flat_masks[:, None], 0)
                chunk_raw = _detr_call(
                    model.detector,
                    NestedTensor(flat_imgs.contiguous(), flat_masks.contiguous()),
                    return_backbone_feats=need_chunk_bb,
                )
                flat_targets = [
                    {"boxes": annotations[b][t_idx]["bbox"].to(device),
                     "labels": annotations[b][t_idx]["category"].to(device)}
                    for b in range(batch_size) for t_idx in chunk_ts
                ]
                chunk_matches = _match_with_source(detector_criterion, chunk_raw, flat_targets, matcher_source)
                for offset, t_idx in enumerate(chunk_ts):
                    sl = slice(offset, batch_size * chunk_len, chunk_len)
                    frame_raw = _slice_detr_outputs(chunk_raw, sl, batch_size * chunk_len)
                    if reid_use_ctx and t_idx not in reid_anchor_frames:
                        for b in range(batch_size):
                            gt_b = annotations[b][t_idx]["bbox"].to(device).float()
                            gt_ids = annotations[b][t_idx]["id"].to(device).long()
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
                            vhw = frame_raw.get("valid_hw")
                            if vhw is None:
                                vhw = (int((~images.mask[b, t_idx, :, 0]).sum().item()),
                                       int((~images.mask[b, t_idx, 0, :]).sum().item()))
                            emb = model.extract_roi_reid(frame_raw, gt_b[keep], vhw, padded_hw, batch_index=b)
                            if emb is not None and len(emb) > 0:
                                reid_ctx_gallery[b][0].append(emb.detach())
                                reid_ctx_gallery[b][1].append(gt_ids[keep].detach())
                    if t_idx not in reid_anchor_frames:
                        for bk in ("backbone_c2", "backbone_c3", "backbone_c4"):
                            frame_raw.pop(bk, None)
                    raw_by_t[t_idx] = frame_raw
                    matches_by_t[t_idx] = [chunk_matches[b * chunk_len + offset] for b in range(batch_size)]

    return raw_by_t, matches_by_t, grad_frames, reid_anchor_frames, reid_ctx_gallery, total


def _add_parallel_qsc_and_reid_losses(model, batch, raw_by_t, matches_by_t, grad_frames,
                                      reid_anchor_frames, reid_ctx_gallery, selected_by_bt,
                                      identities_by_bt, config, *, total, metrics):
    """Compute Orth-QSC and Pure-Visual RoI-ReID + Foreground BCE losses across the full clip."""
    images, annotations = batch["images"], batch["annotations"]
    batch_size, length = images.tensors.shape[:2]
    device = images.tensors.device
    padded_hw = tuple(images.tensors.shape[-2:])

    # 1. Orth-QSC across grad frames with optional full-clip detached gallery.
    q_supcon_w = float(config.get("RIDE_QUERY_SUPCON_WEIGHT", 0.0))
    if q_supcon_w > 0.0 and grad_frames:
        q_temp = float(config.get("RIDE_QUERY_SUPCON_TEMP", 0.07))
        q_use_ctx = bool(config.get("RIDE_QUERY_SUPCON_USE_CONTEXT", False))
        q_clean_iou = float(config.get("RIDE_QUERY_SUPCON_CLEAN_IOU_MAX", 0.0))
        grad_set = set(grad_frames)
        nograd_frames = [t for t in range(length) if t not in grad_set]

        def _gather_q(t_list, b_idx, detach):
            embs_l, ids_l = [], []
            for t_idx in t_list:
                q_idx, gt_idx = matches_by_t[t_idx][b_idx]
                if len(q_idx) == 0:
                    continue
                out_b = raw_by_t[t_idx]["outputs"][b_idx]
                q_t = torch.as_tensor(q_idx, dtype=torch.long, device=device)
                g_t = torch.as_tensor(gt_idx, dtype=torch.long, device=device)
                e_t = out_b[q_t]
                id_t = annotations[b_idx][t_idx]["id"].to(device)[g_t]
                if q_clean_iou > 0.0 and len(g_t) >= 2:
                    gt_boxes = annotations[b_idx][t_idx]["bbox"].to(device)[g_t].float()
                    iou_m = pairwise_box_iou(gt_boxes)
                    iou_m.fill_diagonal_(0.0)
                    keep = iou_m.amax(dim=1) < q_clean_iou
                    if not keep.any():
                        continue
                    e_t, id_t = e_t[keep], id_t[keep]
                if detach:
                    e_t, id_t = e_t.detach(), id_t.detach()
                embs_l.append(e_t)
                ids_l.append(id_t)
            return embs_l, ids_l

        q_loss_sum, q_pos_sum, q_neg_sum, q_valid_b, q_anchors = total * 0.0, 0.0, 0.0, 0, 0
        project_fn = getattr(model, "project_qsc", None)
        qsc_proj = getattr(model, "qsc_proj", None)
        for b in range(batch_size):
            a_l, a_id_l = _gather_q(grad_frames, b, detach=False)
            if not a_l:
                continue
            a_raw = torch.cat(a_l, dim=0)
            a_id = torch.cat(a_id_l, dim=0)
            if project_fn is not None:
                a_emb = project_fn(a_raw)
            else:
                a_emb = qsc_proj(a_raw) if qsc_proj is not None else a_raw
            g_emb = g_id = None
            if q_use_ctx and nograd_frames:
                g_l, g_id_l = _gather_q(nograd_frames, b, detach=True)
                if g_l:
                    g_raw = torch.cat(g_l, dim=0)
                    if project_fn is not None or qsc_proj is not None:
                        with _no_grad_autocast_safe(device.type):
                            g_emb = project_fn(g_raw) if project_fn is not None else qsc_proj(g_raw)
                    else:
                        g_emb = g_raw
                    g_id = torch.cat(g_id_l, dim=0)
            lb, pos_m, neg_m, cnt = query_supcon_loss(a_emb, a_id, gallery_embs=g_emb, gallery_ids=g_id, temperature=q_temp)
            if cnt > 0:
                q_loss_sum = q_loss_sum + lb
                q_pos_sum += float(pos_m)
                q_neg_sum += float(neg_m)
                q_valid_b += 1
                q_anchors += int(cnt)
        if q_valid_b > 0:
            q_term = q_loss_sum / float(q_valid_b)
            total = total + q_supcon_w * q_term
            metrics["loss_query_supcon"] = metrics.get("loss_query_supcon", 0.0) + float(q_term.detach())
            metrics["query_supcon_pos_sim_sum"] = metrics.get("query_supcon_pos_sim_sum", 0.0) + q_pos_sum
            metrics["query_supcon_neg_sim_sum"] = metrics.get("query_supcon_neg_sim_sum", 0.0) + q_neg_sum
            metrics["query_supcon_sim_count"] = metrics.get("query_supcon_sim_count", 0.0) + float(q_valid_b)
            metrics["query_supcon_anchors"] = metrics.get("query_supcon_anchors", 0.0) + float(q_anchors)

    # 2. Pure-Visual RoI-ReID + Foreground Gate BCE on anchor frames.
    use_roi_reid = bool(getattr(model, "use_roi_reid", False))
    reid_w = float(config.get("RIDE_ROI_REID_LOSS_WEIGHT", 0.0))
    fg_bce_w = float(config.get("RIDE_ROI_REID_FG_BCE_WEIGHT", 0.1))
    reid_clean_iou_max = float(config.get("RIDE_ROI_REID_CLEAN_IOU_MAX", 0.30))
    reid_clean_score_min = float(config.get("RIDE_ROI_REID_CLEAN_SCORE_MIN", 0.50))
    if use_roi_reid and reid_anchor_frames and (reid_w > 0.0 or fg_bce_w > 0.0):
        reid_sup_embs = [[] for _ in range(batch_size)]
        reid_sup_ids = [[] for _ in range(batch_size)]
        reid_clean_embs = [[] for _ in range(batch_size)]
        reid_clean_ids = [[] for _ in range(batch_size)]
        fg_bce_losses = []
        for t in sorted(reid_anchor_frames):
            raw = raw_by_t[t]
            vhw_all = raw.get("valid_hw")
            phw_all = raw.get("padded_hw", padded_hw)
            for b in range(batch_size):
                sel = selected_by_bt[b][t]
                identities = identities_by_bt[b][t]
                vhw = vhw_all
                if vhw is None:
                    vhw = (int((~images.mask[b, t, :, 0]).sum().item()),
                           int((~images.mask[b, t, 0, :]).sum().item()))
                need_gate = fg_bce_w > 0.0
                extracted = model.extract_roi_reid(raw, sel["boxes"], vhw, phw_all, batch_index=b, return_gate=need_gate)
                if need_gate:
                    det_reid, gate_2d = extracted
                    if gate_2d is not None:
                        vhw_b = vhw[b:b + 1] if isinstance(vhw, torch.Tensor) and vhw.ndim == 2 else [vhw]
                        phw_b = phw_all[b:b + 1] if isinstance(phw_all, torch.Tensor) and phw_all.ndim == 2 else phw_all
                        fg_bce_losses.append(gate_foreground_bce_loss(
                            gate_2d, [annotations[b][t]["bbox"].to(device)], vhw_b, phw_b
                        ))
                else:
                    det_reid = extracted
                if det_reid is not None and len(det_reid) > 0:
                    reid_sup_embs[b].append(det_reid)
                    reid_sup_ids[b].append(identities)
                    s_boxes = sel["boxes"].detach().float()
                    if len(s_boxes) >= 2:
                        iou_m = pairwise_box_iou(s_boxes)
                        iou_m.fill_diagonal_(0.0)
                        max_iou_r = iou_m.amax(dim=1)
                    else:
                        max_iou_r = s_boxes.new_zeros((len(s_boxes),))
                    c_mask = (identities >= 0) & (max_iou_r < reid_clean_iou_max) & (sel["scores"].detach() >= reid_clean_score_min)
                    if c_mask.any():
                        reid_clean_embs[b].append(det_reid[c_mask])
                        reid_clean_ids[b].append(identities[c_mask])
            for bk in ("backbone_c2", "backbone_c3", "backbone_c4"):
                raw.pop(bk, None)

        if reid_w > 0.0:
            temp = float(config.get("RIDE_ROI_REID_TEMP", 0.07))
            reid_loss_sum, pos_sum, neg_sum, valid_b = total * 0.0, 0.0, 0.0, 0
            for b in range(batch_size):
                g_emb = g_id = None
                if reid_ctx_gallery is not None and reid_ctx_gallery[b][0]:
                    g_emb = torch.cat(reid_ctx_gallery[b][0], dim=0)
                    g_id = torch.cat(reid_ctx_gallery[b][1], dim=0)
                lb, pos_m, neg_m, cnt = None, 0.0, 0.0, 0
                if reid_clean_embs[b]:
                    a_emb = torch.cat(reid_clean_embs[b], dim=0)
                    a_id = torch.cat(reid_clean_ids[b], dim=0)
                    if g_emb is not None:
                        lb, pos_m, neg_m, cnt = query_supcon_loss(a_emb, a_id, gallery_embs=g_emb, gallery_ids=g_id, temperature=temp)
                    else:
                        lb, pos_m, neg_m, cnt = roi_reid_contrastive_loss(a_emb, a_id, temperature=temp)
                if cnt == 0 and reid_sup_embs[b]:
                    a_emb = torch.cat(reid_sup_embs[b], dim=0)
                    a_id = torch.cat(reid_sup_ids[b], dim=0)
                    if g_emb is not None:
                        lb, pos_m, neg_m, cnt = query_supcon_loss(a_emb, a_id, gallery_embs=g_emb, gallery_ids=g_id, temperature=temp)
                    else:
                        lb, pos_m, neg_m, cnt = roi_reid_contrastive_loss(a_emb, a_id, temperature=temp)
                if cnt > 0:
                    reid_loss_sum = reid_loss_sum + lb
                    pos_sum += float(pos_m)
                    neg_sum += float(neg_m)
                    valid_b += 1
            if valid_b > 0:
                reid_term = reid_loss_sum / float(valid_b)
                total = total + reid_w * reid_term
                metrics["loss_reid"] = metrics.get("loss_reid", 0.0) + float(reid_term.detach())
                metrics["reid_pos_sim_sum"] = metrics.get("reid_pos_sim_sum", 0.0) + pos_sum
                metrics["reid_neg_sim_sum"] = metrics.get("reid_neg_sim_sum", 0.0) + neg_sum
                metrics["reid_sim_count"] = metrics.get("reid_sim_count", 0.0) + float(valid_b)
        if fg_bce_w > 0.0 and fg_bce_losses:
            fg_term = torch.stack(fg_bce_losses).mean()
            total = total + fg_bce_w * fg_term
            metrics["loss_fg_bce"] = metrics.get("loss_fg_bce", 0.0) + float(fg_term.detach())

    return total


def build_perturbed_trajectory_groups(selected_by_bt, identities_by_bt, max_iou_by_bt,
                                      frame_times_by_bt, config, *, rng=None, annotations=None):
    """Build G perturbed causal trajectory observation tables for all (b, g) groups.

    When RIDE_PARALLEL_USE_OFFICIAL_TRAJ=True and annotations contain MOTIP's
    TurnIntoTrajectoryAndUnknown fields, directly consumes official trajectory_ann_idxs
    and trajectory_id_masks (with optional additive overlap-switch). Otherwise constructs
    G StrataMOT perturbed trajectories (birth-drop, occlusion, dropout, overlap-switch).
    """
    r = rng if rng is not None else random
    batch_size = len(selected_by_bt)
    length = len(selected_by_bt[0])
    use_official_traj = bool(config.get("RIDE_PARALLEL_USE_OFFICIAL_TRAJ", False))
    num_groups = max(1, int(config.get("RIDE_PARALLEL_GROUPS", config.get("AUG_NUM_GROUPS", 4))))
    p_occ = float(config.get("RIDE_PARALLEL_OCCLUSION_PROB", config.get("AUG_TRAJECTORY_OCCLUSION_PROB", 0.5)))
    occ_max_span = int(config.get("RIDE_PARALLEL_OCCLUSION_MAX_SPAN", 0))
    p_drop = float(config.get("RIDE_OBSERVATION_DROPOUT", 0.0))
    p_birth_drop = float(config.get("RIDE_BIRTH_DROP_TRACK_PROB", 0.0))
    p_ov_switch = float(config.get("RIDE_OVERLAP_SWITCH_PROB", 0.0))
    ov_min_iou = float(config.get("RIDE_OVERLAP_SWITCH_IOU", 0.40))
    p_rand_switch = float(config.get("RIDE_PARALLEL_SWITCH_PROB", 0.0))
    min_birth_score = float(config.get("RIDE_PARALLEL_MIN_TRACK_SCORE", 0.0))

    device = selected_by_bt[0][0]["features"].device
    feat_dtype = selected_by_bt[0][0]["features"].dtype
    dim = selected_by_bt[0][0]["features"].shape[-1]

    # Pre-index per-(b, t) GT id -> detection row index in selected_by_bt[b][t].
    gt_map_bt = []
    unique_ids_b = []
    for b in range(batch_size):
        b_maps = []
        seen = []
        seen_set = set()
        for t in range(length):
            ids_cpu = identities_by_bt[b][t].detach().cpu().tolist()
            scores_cpu = selected_by_bt[b][t]["scores"].detach().float().cpu().tolist()
            fmap = {}
            for det_j, gid in enumerate(ids_cpu):
                if gid >= 0 and scores_cpu[det_j] >= min_birth_score and gid not in fmap:
                    fmap[gid] = det_j
                    if gid not in seen_set:
                        seen_set.add(gid)
                        seen.append(gid)
            b_maps.append(fmap)
        gt_map_bt.append(b_maps)
        unique_ids_b.append(seen)

    # Precompute overlapping GT pairs per (b, t) once for fast overlap switching across all G groups.
    ov_pairs_bt = []
    if p_ov_switch > 0.0:
        for b in range(batch_size):
            b_ov = []
            for t in range(length):
                fmap = gt_map_bt[b][t]
                gids = list(fmap.keys())
                pairs = []
                if len(gids) >= 2:
                    det_js = torch.tensor([fmap[g] for g in gids], dtype=torch.long, device=device)
                    boxes_t = selected_by_bt[b][t]["boxes"][det_js].detach().float()
                    iou_m = pairwise_box_iou(boxes_t).cpu()
                    for i1 in range(len(gids)):
                        for i2 in range(i1 + 1, len(gids)):
                            if float(iou_m[i1, i2]) >= ov_min_iou:
                                pairs.append((gids[i1], gids[i2]))
                b_ov.append(pairs)
            ov_pairs_bt.append(b_ov)

    track_b = []
    track_g = []
    track_gt = []
    # Store (b, t, det_j) index per (u, t), or -1 if missing/dropped.
    det_idx_rows = []
    drop_count = 0
    switch_count = 0

    has_official_fields = (
        use_official_traj
        and annotations is not None
        and length > 0
        and all("trajectory_ann_idxs" in annotations[b][0] and "trajectory_id_masks" in annotations[b][0]
                for b in range(batch_size))
    )

    for b in range(batch_size):
        gids = unique_ids_b[b]
        if has_official_fields:
            ann_g_cnt = int(annotations[b][0]["trajectory_ann_idxs"].shape[0])
            num_groups = min(num_groups, ann_g_cnt)
        for g in range(num_groups):
            if not gids:
                continue
            gid_to_local = {gid: idx for idx, gid in enumerate(gids)}
            n_trks = len(gids)
            if has_official_fields:
                # Directly consume official MOTIP TurnIntoTrajectoryAndUnknown slots (occlusion + switch).
                # Slot n corresponds to the same GT identity across all t via unknown_ann_idxs / ann["id"].
                n_slots = int(annotations[b][0]["trajectory_ann_idxs"].shape[-1])
                slot_gt_id = [-1] * n_slots
                for t in range(length):
                    unk_masks_t = annotations[b][t]["unknown_id_masks"][g, 0].tolist()
                    unk_aidx_t = annotations[b][t]["unknown_ann_idxs"][g, 0].tolist()
                    ann_ids_t = annotations[b][t]["id"].tolist()
                    for n_i in range(n_slots):
                        if slot_gt_id[n_i] < 0 and not unk_masks_t[n_i]:
                            ai = int(unk_aidx_t[n_i])
                            if 0 <= ai < len(ann_ids_t):
                                slot_gt_id[n_i] = int(ann_ids_t[ai])
                mat = [[-1] * length for _ in range(n_trks)]
                for t in range(length):
                    tr_masks_t = annotations[b][t]["trajectory_id_masks"][g, 0].tolist()
                    tr_aidx_t = annotations[b][t]["trajectory_ann_idxs"][g, 0].tolist()
                    ann_ids_t = annotations[b][t]["id"].tolist()
                    fmap = gt_map_bt[b][t]
                    for n_i in range(n_slots):
                        owner_gid = slot_gt_id[n_i]
                        if owner_gid not in gid_to_local or tr_masks_t[n_i]:
                            continue
                        ai = int(tr_aidx_t[n_i])
                        if 0 <= ai < len(ann_ids_t):
                            obs_gid = int(ann_ids_t[ai])
                            if obs_gid in fmap:
                                mat[gid_to_local[owner_gid]][t] = fmap[obs_gid]
                                if obs_gid != owner_gid:
                                    switch_count += 1
            else:
                mat = [[-1] * length for _ in range(n_trks)]
                for t in range(length):
                    for gid, det_j in gt_map_bt[b][t].items():
                        mat[gid_to_local[gid]][t] = det_j

                # 1. Birth-drop: erase history before a random frame so mid-clip births are supervised.
                if p_birth_drop > 0.0 and length > 2:
                    for row in mat:
                        valid_ts = [t for t in range(length) if row[t] >= 0]
                        if len(valid_ts) >= 2 and r.random() < p_birth_drop:
                            cut_pos = r.randint(1, len(valid_ts) - 1)
                            cut_t = valid_ts[cut_pos]
                            for t in range(cut_t):
                                if row[t] >= 0:
                                    row[t] = -1
                                    drop_count += 1

                # 2. Contiguous occlusion drop (MOTIP-aligned).
                if p_occ > 0.0 and length > 2:
                    for row in mat:
                        if r.random() < p_occ:
                            begin = r.randint(0, length - 2)
                            max_span = occ_max_span if occ_max_span > 0 else max(1, (length - 1 - begin) // 2)
                            span = r.randint(1, max(1, min(max_span, length - 1 - begin)))
                            for t in range(begin, min(length, begin + span)):
                                if row[t] >= 0:
                                    row[t] = -1
                                    drop_count += 1

                # 3. Per-frame random observation dropout.
                if p_drop > 0.0:
                    for row in mat:
                        for t in range(length):
                            if row[t] >= 0 and r.random() < p_drop:
                                row[t] = -1
                                drop_count += 1

                # 4. Optional MOTIP-style random trajectory switch.
                if p_rand_switch > 0.0 and n_trks >= 2:
                    for t in range(length):
                        active_l = [l_i for l_i in range(n_trks) if mat[l_i][t] >= 0 and r.random() < p_rand_switch]
                        if len(active_l) >= 2:
                            perm = list(active_l)
                            r.shuffle(perm)
                            orig = [mat[l_i][t] for l_i in active_l]
                            for l_dst, val in zip(perm, orig):
                                mat[l_dst][t] = val
                            switch_count += len(active_l)

            # Crowd overlap-switch (proposed StrataMOT self-protection perturbation; also composable).
            if p_ov_switch > 0.0:
                for t in range(length):
                    ov_pairs = ov_pairs_bt[b][t]
                    if not ov_pairs:
                        continue
                    order = list(ov_pairs)
                    r.shuffle(order)
                    swapped_local = set()
                    for g1, g2 in order:
                        l1, l2 = gid_to_local[g1], gid_to_local[g2]
                        if l1 in swapped_local or l2 in swapped_local:
                            continue
                        if mat[l1][t] >= 0 and mat[l2][t] >= 0 and r.random() < p_ov_switch:
                            mat[l1][t], mat[l2][t] = mat[l2][t], mat[l1][t]
                            swapped_local.add(l1)
                            swapped_local.add(l2)
                            switch_count += 2

            for l_i, gid in enumerate(gids):
                track_b.append(b)
                track_g.append(b * num_groups + g)
                track_gt.append(gid)
                det_idx_rows.append(mat[l_i])

    num_u = len(track_gt)
    obs_valid = torch.zeros((num_u, length), dtype=torch.bool, device=device)
    obs_feat = torch.zeros((num_u, length, dim), dtype=feat_dtype, device=device)
    obs_box = torch.zeros((num_u, length, 4), dtype=torch.float32, device=device)
    obs_score = torch.zeros((num_u, length), dtype=torch.float32, device=device)
    obs_max_iou = torch.zeros((num_u, length), dtype=torch.float32, device=device)
    frame_times = torch.zeros((num_u, length), dtype=torch.float32, device=device)

    if num_u > 0:
        for b in range(batch_size):
            u_b = [u for u, ub in enumerate(track_b) if ub == b]
            if not u_b:
                continue
            u_b_t = torch.tensor(u_b, dtype=torch.long, device=device)
            ft_b = torch.tensor(frame_times_by_bt[b], dtype=torch.float32, device=device)
            frame_times[u_b_t] = ft_b[None, :]
            for t in range(length):
                u_valid = [u for u in u_b if det_idx_rows[u][t] >= 0]
                if not u_valid:
                    continue
                det_js = [det_idx_rows[u][t] for u in u_valid]
                u_t = torch.tensor(u_valid, dtype=torch.long, device=device)
                j_t = torch.tensor(det_js, dtype=torch.long, device=device)
                sel = selected_by_bt[b][t]
                obs_valid[u_t, t] = True
                obs_feat[u_t, t] = sel["features"][j_t]
                obs_box[u_t, t] = sel["boxes"][j_t].float()
                obs_score[u_t, t] = sel["scores"][j_t].detach().float()
                obs_max_iou[u_t, t] = max_iou_by_bt[b][t][j_t].float()

    return dict(
        num_groups=num_groups,
        num_bg=batch_size * num_groups,
        num_u=num_u,
        track_b=torch.tensor(track_b, dtype=torch.long, device=device),
        track_bg=torch.tensor(track_g, dtype=torch.long, device=device),
        track_gt=torch.tensor(track_gt, dtype=torch.long, device=device),
        obs_valid=obs_valid,
        obs_feat=obs_feat,
        obs_box=obs_box,
        obs_score=obs_score,
        obs_max_iou=obs_max_iou,
        frame_times=frame_times,
        drop_count=drop_count,
        switch_count=switch_count,
    )


def rollout_decoupled_memory(model, traj, config):
    """Vectorized causal rollout of decoupled L1+L2+Velocity+Anchor across all U tracks & T frames.

    Produces per-frame snapshots of active track memory BEFORE observing frame t.
    Mathematically identical to online TrackMemory + TrackUpdater when RIDE_L1_DECOUPLED_STATE=True.
    """
    obs_valid = traj["obs_valid"]
    obs_feat = traj["obs_feat"]
    obs_box = traj["obs_box"]
    obs_score = traj["obs_score"]
    obs_max_iou = traj["obs_max_iou"]
    frame_times = traj["frame_times"]
    track_bg = traj["track_bg"]
    track_gt = traj["track_gt"]

    num_u, length, dim = obs_feat.shape
    device = obs_feat.device
    feat_dtype = obs_feat.dtype
    hist_len = int(config.get("RIDE_HISTORY_LENGTH", max(1, length - 1)))
    max_age = active_max_age(config)
    vel_ema = float(config.get("RIDE_VELOCITY_EMA", 1.0))
    vel_jump_gate = bool(config.get("RIDE_VELOCITY_JUMP_GATE", False))
    anchor_grace = float(config.get("RIDE_ANCHOR_GRACE_FRAMES", 0.0))
    anchor_half = float(config.get("RIDE_ANCHOR_HALFLIFE", 0.0))
    use_clean_gate = bool(getattr(model, "use_clean_residual_gate", False))
    use_gru_gate = bool(getattr(model, "use_memory_gru_gate", False))
    use_motion = bool(getattr(model, "use_motion", True))
    motion_damping = str(getattr(model, "motion_damping", "none"))
    bptt_steps = int(config.get("RIDE_PARALLEL_L1_BPTT_STEPS", 0))

    born = torch.zeros((num_u,), dtype=torch.bool, device=device)
    obs_count = torch.zeros((num_u,), dtype=torch.long, device=device)
    query = torch.zeros((num_u, dim), dtype=feat_dtype, device=device)
    velocity = torch.zeros((num_u, 4), dtype=torch.float32, device=device)
    last_time = torch.zeros((num_u,), dtype=torch.float32, device=device)
    last_box = torch.zeros((num_u, 4), dtype=torch.float32, device=device)
    last_feat = torch.zeros((num_u, dim), dtype=feat_dtype, device=device)
    hist_feat = torch.zeros((num_u, hist_len, dim), dtype=feat_dtype, device=device)
    hist_box = torch.zeros((num_u, hist_len, 4), dtype=torch.float32, device=device)
    hist_time = torch.zeros((num_u, hist_len), dtype=torch.float32, device=device)
    hist_qual = torch.zeros((num_u, hist_len, QUALITY_DIM), dtype=torch.float32, device=device)
    anc_feat = torch.zeros((num_u, dim), dtype=feat_dtype, device=device)
    anc_box = torch.zeros((num_u, 4), dtype=torch.float32, device=device)
    anc_time = torch.zeros((num_u,), dtype=torch.float32, device=device)
    anc_qual = torch.zeros((num_u, QUALITY_DIM), dtype=torch.float32, device=device)
    anc_score = torch.full((num_u,), -1.0, dtype=torch.float32, device=device)

    slots_arange = torch.arange(hist_len, device=device)[None, :]
    snapshots = []
    max_hist_obs = 0

    for t in range(length):
        now_t = frame_times[:, t] if num_u > 0 else torch.empty((0,), dtype=torch.float32, device=device)
        still_active = born & ((now_t - last_time) <= max_age) if num_u > 0 else born
        active_idx = still_active.nonzero(as_tuple=True)[0]
        if len(active_idx) > 0:
            cnt_a = obs_count[active_idx]
            max_hist_obs = max(max_hist_obs, int(cnt_a.amax().item()))
            if t > 0:
                vis_a = (last_time[active_idx] == frame_times[active_idx, t - 1]).to(dtype=feat_dtype)
            else:
                vis_a = torch.zeros((len(active_idx),), dtype=feat_dtype, device=device)
            snapshots.append(dict(
                active_idx=active_idx,
                track_bg=track_bg[active_idx],
                track_gt=track_gt[active_idx],
                queries=query[active_idx],
                features=hist_feat[active_idx],
                boxes=hist_box[active_idx],
                times=hist_time[active_idx],
                qualities=hist_qual[active_idx],
                masks=(slots_arange >= cnt_a[:, None]),
                anchor_features=anc_feat[active_idx],
                anchor_boxes=anc_box[active_idx],
                anchor_times=anc_time[active_idx],
                anchor_qualities=anc_qual[active_idx],
                anchor_valid=torch.ones((len(active_idx),), dtype=torch.bool, device=device),
                ages=(now_t[active_idx] - last_time[active_idx]),
                visibility=vis_a,
                velocities=velocity[active_idx],
                current_time=now_t[active_idx],
            ))
        else:
            snapshots.append(None)

        if t == length - 1 or num_u == 0:
            break

        valid_t = obs_valid[:, t]
        is_birth = valid_t & (~still_active)
        is_match = valid_t & still_active
        b_idx = is_birth.nonzero(as_tuple=True)[0]
        m_idx = is_match.nonzero(as_tuple=True)[0]
        if len(b_idx) == 0 and len(m_idx) == 0:
            continue

        # Non-grad geometry/metadata tensors are copied on fancy indexing in snapshots, so only
        # autograd-tracked feature/query buffers require out-of-place copies.
        new_query = query.clone()
        new_last_feat = last_feat.clone()
        new_hist_feat = hist_feat.clone()
        new_anc_feat = anc_feat.clone()

        if len(m_idx) > 0:
            f_m = obs_feat[m_idx, t]
            b_m = obs_box[m_idx, t]
            s_m = obs_score[m_idx, t]
            iou_m = obs_max_iou[m_idx, t]
            t_m = now_t[m_idx]
            gaps = (t_m - last_time[m_idx]).clamp_min(1e-6)
            prev_q = query[m_idx]
            prev_b = last_box[m_idx]
            prev_v = velocity[m_idx]
            if use_motion:
                eff_gap = model._damped_horizon(gaps, prev_q, prev_v) if motion_damping != "none" else gaps
                pred_b = prev_b + prev_v * eff_gap[:, None]
            else:
                pred_b = prev_b
            pred_h = pred_b[:, 3].detach().clamp_min(1e-4)
            dist = (b_m[:, :2].detach() - pred_b[:, :2].detach()).norm(dim=-1) / pred_h
            motion_jump = torch.tanh(dist)
            app_sim = F.cosine_similarity(f_m.detach().float(), anc_feat[m_idx].detach().float(), dim=-1)
            zeros_m = torch.zeros_like(s_m)
            q_mat = torch.stack((iou_m, s_m, zeros_m, zeros_m, zeros_m, motion_jump, app_sim), dim=-1)
            clean_m = s_m * (1.0 - iou_m).clamp_min(0.0) * 0.5 * (1.0 - 0.5 * motion_jump)

            write_alpha = None
            if use_clean_gate:
                write_alpha = model.compute_clean_write_gate(q_mat)
                upd_q = model.update_query(f_m, b_m, gaps, prev_q, quality=q_mat, prev_queries=prev_q)
                alpha_f = write_alpha.to(dtype=feat_dtype)
                l2_f = last_feat[m_idx] + alpha_f * (f_m - last_feat[m_idx])
            elif use_gru_gate:
                upd_q = model.update_query(f_m, b_m, gaps, prev_q, quality=q_mat)
                l2_f = f_m
            else:
                upd_q = model.update_query(f_m, b_m, gaps, prev_q)
                l2_f = f_m

            raw_v = (b_m - prev_b) / gaps[:, None]
            if vel_ema < 1.0:
                if write_alpha is not None:
                    alpha_v = (vel_ema * write_alpha.detach().reshape(-1, 1))
                elif vel_jump_gate:
                    alpha_v = (vel_ema * (1.0 - motion_jump).square())[:, None]
                else:
                    alpha_v = raw_v.new_full((len(m_idx), 1), vel_ema)
                has_two = (obs_count[m_idx] >= 2)[:, None]
                upd_v = torch.where(has_two, alpha_v * raw_v + (1.0 - alpha_v) * prev_v, raw_v)
            else:
                upd_v = raw_v

            new_query[m_idx] = upd_q.to(feat_dtype)
            velocity[m_idx] = upd_v
            last_time[m_idx] = t_m
            last_box[m_idx] = b_m
            new_last_feat[m_idx] = l2_f

            # Push into FIFO history buffer [hist_len].
            cnt_m = obs_count[m_idx]
            full_mask = cnt_m >= hist_len
            if (~full_mask).any():
                nf_pos = (~full_mask).nonzero(as_tuple=True)[0]
                u_nf = m_idx[nf_pos]
                slot_nf = cnt_m[nf_pos]
                new_hist_feat[u_nf, slot_nf] = l2_f[nf_pos]
                hist_box[u_nf, slot_nf] = b_m[nf_pos]
                hist_time[u_nf, slot_nf] = t_m[nf_pos]
                hist_qual[u_nf, slot_nf] = q_mat[nf_pos]
                obs_count[u_nf] = slot_nf + 1
            if full_mask.any():
                fl_pos = full_mask.nonzero(as_tuple=True)[0]
                u_fl = m_idx[fl_pos]
                new_hist_feat[u_fl] = torch.cat((hist_feat[u_fl, 1:], l2_f[fl_pos, None]), dim=1)
                hist_box[u_fl] = torch.cat((hist_box[u_fl, 1:], b_m[fl_pos, None]), dim=1)
                hist_time[u_fl] = torch.cat((hist_time[u_fl, 1:], t_m[fl_pos, None]), dim=1)
                hist_qual[u_fl] = torch.cat((hist_qual[u_fl, 1:], q_mat[fl_pos, None]), dim=1)
                obs_count[u_fl] = hist_len

            # Grace-period clean anchor refresh.
            if anchor_half > 0.0:
                dt_anc = (t_m - anc_time[m_idx] - anchor_grace).clamp_min(0.0)
                eff_anc = anc_score[m_idx] * torch.pow(2.0, -dt_anc / anchor_half)
            else:
                eff_anc = anc_score[m_idx]
            rep = clean_m > eff_anc
            if rep.any():
                r_pos = rep.nonzero(as_tuple=True)[0]
                u_rep = m_idx[r_pos]
                new_anc_feat[u_rep] = l2_f[r_pos]
                anc_box[u_rep] = b_m[r_pos]
                anc_time[u_rep] = t_m[r_pos]
                anc_qual[u_rep] = q_mat[r_pos]
                anc_score[u_rep] = clean_m[r_pos]

        if len(b_idx) > 0:
            f_b = obs_feat[b_idx, t]
            b_b = obs_box[b_idx, t]
            s_b = obs_score[b_idx, t]
            iou_b = obs_max_iou[b_idx, t]
            t_b = now_t[b_idx]
            zeros_b = torch.zeros_like(s_b)
            ones_b = torch.ones_like(s_b)
            q_birth = torch.stack((iou_b, s_b, zeros_b, zeros_b, ones_b, zeros_b, ones_b), dim=-1)
            clean_b = s_b * (1.0 - iou_b).clamp_min(0.0) * 0.5
            init_q = model.init_query(f_b, b_b).to(feat_dtype)

            born[b_idx] = True
            obs_count[b_idx] = 1
            new_query[b_idx] = init_q
            velocity[b_idx] = 0.0
            last_time[b_idx] = t_b
            last_box[b_idx] = b_b
            new_last_feat[b_idx] = f_b
            new_hist_feat[b_idx] = 0
            hist_box[b_idx] = 0
            hist_time[b_idx] = 0
            hist_qual[b_idx] = 0
            new_hist_feat[b_idx, 0] = f_b
            hist_box[b_idx, 0] = b_b
            hist_time[b_idx, 0] = t_b
            hist_qual[b_idx, 0] = q_birth
            new_anc_feat[b_idx] = f_b
            anc_box[b_idx] = b_b
            anc_time[b_idx] = t_b
            anc_qual[b_idx] = q_birth
            anc_score[b_idx] = clean_b

        query, last_feat, hist_feat, anc_feat = new_query, new_last_feat, new_hist_feat, new_anc_feat

        if bptt_steps > 0 and (t + 1) % bptt_steps == 0:
            query = query.detach()
            last_feat = last_feat.detach()
            hist_feat = hist_feat.detach()
            anc_feat = anc_feat.detach()

    return snapshots, max_hist_obs


def compute_clip_parallel(model, batch, detector_criterion, criterion, config, epoch=0, run_diagnostics=True):
    """MOTIP-aligned full-clip parallel training step across all T frames and G groups."""
    images, annotations, metas = batch["images"], batch["annotations"], batch["metas"]
    batch_size, length = images.tensors.shape[:2]
    device = images.tensors.device
    for row in metas:
        times = [meta["frame_idx"] for meta in row]
        if len(times) != length or any(meta.get("is_static", False) for meta in row) or any(
                b <= a for a, b in zip(times, times[1:])):
            raise ValueError("Training requires strictly chronological video frames")

    anchor_param = next((p for p in model.parameters() if p.requires_grad), next(model.parameters()))
    total = anchor_param.reshape(-1)[0] * 0
    metrics, gpu_metrics = {}, {}

    # 1. MOTIP-aligned full-clip DETR forward (uniform grad frames + big-chunk no_grad).
    raw_by_t, matches_by_t, grad_frames, reid_anchor_frames, reid_ctx_gallery, total = _run_parallel_detr(
        model, batch, detector_criterion, config, total=total, metrics=metrics
    )

    # 2. Adapt detections and map GT identities once per (b, t).
    adapter = DetectionAdapter(config=config)
    natural_only = bool(config.get("RIDE_PARALLEL_NATURAL_DETS", False))
    selected_by_bt = [[None] * length for _ in range(batch_size)]
    identities_by_bt = [[None] * length for _ in range(batch_size)]
    max_iou_by_bt = [[None] * length for _ in range(batch_size)]
    frame_times_by_bt = [[float(metas[b][t]["frame_idx"]) for t in range(length)] for b in range(batch_size)]
    gt_boxes_by_bt = [[annotations[b][t]["bbox"].to(device).float() for t in range(length)] for b in range(batch_size)]
    gt_ids_by_bt = [[annotations[b][t]["id"].to(device).long() for t in range(length)] for b in range(batch_size)]

    det_retained_sum = 0.0
    det_total_sum = 0.0
    for t in range(length):
        raw = raw_by_t[t]
        for b in range(batch_size):
            q_idx, g_idx = matches_by_t[t][b]
            sel = adapter.select(raw, batch_index=b, required_indices=None if natural_only else q_idx)
            sel_idx = sel["indices"]
            ann_ids = gt_ids_by_bt[b][t]
            identities = torch.full((len(sel_idx),), -1, dtype=torch.long, device=device)
            if len(sel_idx) and len(q_idx):
                q_t = torch.as_tensor(q_idx, dtype=sel_idx.dtype, device=device)
                g_t = torch.as_tensor(g_idx, dtype=torch.long, device=device)
                eq = sel_idx[:, None] == q_t[None, :]
                matched_ids = ann_ids[g_t[eq.float().argmax(dim=1)]]
                identities = torch.where(eq.any(dim=1), matched_ids, identities)
            boxes_f = sel["boxes"].detach().float()
            if len(boxes_f) >= 2:
                iou_m = pairwise_box_iou(boxes_f)
                iou_m.fill_diagonal_(0.0)
                max_iou = iou_m.amax(dim=1)
            else:
                max_iou = boxes_f.new_zeros((len(boxes_f),))
            selected_by_bt[b][t] = sel
            identities_by_bt[b][t] = identities
            max_iou_by_bt[b][t] = max_iou
            if len(q_idx):
                q_nat = torch.as_tensor(q_idx, dtype=sel["natural_indices"].dtype, device=device)
                det_retained_sum += float(torch.isin(q_nat, sel["natural_indices"]).sum().item())
                det_total_sum += float(len(q_idx))

    # 3. Orth-QSC + Pure-Visual RoI-ReID + Foreground BCE losses.
    total = _add_parallel_qsc_and_reid_losses(
        model, batch, raw_by_t, matches_by_t, grad_frames, reid_anchor_frames, reid_ctx_gallery,
        selected_by_bt, identities_by_bt, config, total=total, metrics=metrics,
    )

    # 4. Build G perturbed causal trajectory groups and roll out decoupled L1+L2 memory.
    traj = build_perturbed_trajectory_groups(
        selected_by_bt, identities_by_bt, max_iou_by_bt, frame_times_by_bt, config,
        annotations=annotations,
    )
    snapshots, max_hist_obs = rollout_decoupled_memory(model, traj, config)
    num_groups = traj["num_groups"]
    num_bg = traj["num_bg"]
    total_streams = num_bg * length
    feat_dtype = selected_by_bt[0][0]["features"].dtype
    hist_len = int(config.get("RIDE_HISTORY_LENGTH", max(1, length - 1)))
    dim = int(model.hidden_dim)
    min_birth_score = float(config.get("NEWBORN_THRESH", 0.6))
    allow_missing = natural_only

    # Organize per-stream (bg, t) descriptors for chunked forward_batched_frames.
    stream_meta = []
    # Pre-split snapshots by bg at each frame t for O(1) lookup.
    snap_by_bgt = [[None] * length for _ in range(num_bg)]
    for t in range(length):
        snap = snapshots[t]
        if snap is None:
            continue
        bg_t = snap["track_bg"]
        for bg in range(num_bg):
            pos = (bg_t == bg).nonzero(as_tuple=True)[0]
            if len(pos) > 0:
                snap_by_bgt[bg][t] = pos

    for bg in range(num_bg):
        b = bg // num_groups
        for t in range(length):
            stream_meta.append((b, bg, t))

    frame_chunk = max(1, int(config.get("RIDE_PARALLEL_FRAME_CHUNK", 60)))
    max_edges = 0.0
    for s0 in range(0, total_streams, frame_chunk):
        chunk_meta = stream_meta[s0:s0 + frame_chunk]
        det_feats_l, det_boxes_l, det_scores_l, det_ids_l = [], [], [], []
        det_counts = []
        trk_counts = []
        trk_gt_l = []
        trk_mem_parts = {
            "queries": [], "features": [], "boxes": [], "times": [], "qualities": [], "masks": [],
            "anchor_features": [], "anchor_boxes": [], "anchor_times": [], "anchor_qualities": [],
            "anchor_valid": [], "ages": [], "visibility": [], "velocities": [], "current_time": [],
        }
        forced_l = []
        d_off = 0
        t_off = 0
        for b, bg, t in chunk_meta:
            sel = selected_by_bt[b][t]
            d_ids = identities_by_bt[b][t]
            n_d = len(d_ids)
            det_feats_l.append(sel["features"])
            det_boxes_l.append(sel["boxes"])
            det_scores_l.append(sel["scores"])
            det_ids_l.append(d_ids)
            det_counts.append(n_d)

            pos = snap_by_bgt[bg][t]
            if pos is not None:
                snap = snapshots[t]
                m_t = len(pos)
                t_gt = snap["track_gt"][pos]
                trk_counts.append(m_t)
                trk_gt_l.append(t_gt)
                for key in trk_mem_parts:
                    trk_mem_parts[key].append(snap[key][pos])
                if not natural_only and n_d > 0:
                    fp = ((d_ids[:, None] == t_gt[None, :]) & (d_ids[:, None] >= 0)).nonzero(as_tuple=False)
                    if len(fp) > 0:
                        forced_l.append(fp + fp.new_tensor([d_off, t_off]))
                t_off += m_t
            else:
                trk_counts.append(0)
                trk_gt_l.append(torch.empty((0,), dtype=torch.long, device=device))
            d_off += n_d

        cat_det_feats = torch.cat(det_feats_l, dim=0) if d_off > 0 else torch.empty((0, dim), dtype=feat_dtype, device=device)
        cat_det_boxes = torch.cat(det_boxes_l, dim=0) if d_off > 0 else torch.empty((0, 4), dtype=torch.float32, device=device)
        cat_det_scores = torch.cat(det_scores_l, dim=0) if d_off > 0 else torch.empty((0,), dtype=torch.float32, device=device)
        if t_off > 0:
            merged_mem = {k: torch.cat(v, dim=0) for k, v in trk_mem_parts.items()}
            merged_mem["all_valid"] = True
        else:
            empty_f = torch.empty((0,), dtype=feat_dtype, device=device)
            empty_g = torch.empty((0,), dtype=torch.float32, device=device)
            merged_mem = dict(
                queries=empty_f.reshape(0, dim),
                features=empty_f.reshape(0, hist_len, dim),
                boxes=empty_g.reshape(0, hist_len, 4),
                times=empty_g.reshape(0, hist_len),
                qualities=empty_g.reshape(0, hist_len, QUALITY_DIM),
                masks=torch.empty((0, hist_len), dtype=torch.bool, device=device),
                anchor_features=empty_f.reshape(0, dim),
                anchor_boxes=empty_g.reshape(0, 4),
                anchor_times=empty_g,
                anchor_qualities=empty_g.reshape(0, QUALITY_DIM),
                anchor_valid=torch.empty((0,), dtype=torch.bool, device=device),
                ages=empty_g,
                visibility=empty_f,
                velocities=empty_g.reshape(0, 4),
                current_time=empty_g,
                all_valid=True,
            )
        merged_forced = torch.cat(forced_l, dim=0) if forced_l else None

        out = model.forward_batched_frames(
            cat_det_feats, cat_det_boxes, cat_det_scores, merged_mem,
            det_counts=det_counts, track_counts=trk_counts, forced_pairs=merged_forced,
        )
        max_edges = max(max_edges, float(len(out["pair_indices"])))

        chunk_len_s = len(chunk_meta)
        use_batched_crit = not (
            bool(config.get("RIDE_PM_SINKHORN_LOSS", False))
            or bool(config.get("RIDE_BIDIR_ASSIGN_LOSS", False))
            or float(config.get("RIDE_CROWD_ASSOC_WEIGHT", 1.0)) > 1.0
        )
        if use_batched_crit:
            cat_det_ids = torch.cat(det_ids_l, dim=0) if d_off > 0 else torch.empty((0,), dtype=torch.long, device=device)
            cat_trk_gt = torch.cat(trk_gt_l, dim=0) if t_off > 0 else torch.empty((0,), dtype=torch.long, device=device)
            m_targets_l = []
            m_valid_l = []
            for local_s, (b, bg, t) in enumerate(chunk_meta):
                m_t = trk_counts[local_s]
                if m_t == 0:
                    continue
                t_gt = trk_gt_l[local_s]
                ann_ids = gt_ids_by_bt[b][t]
                mt = cat_det_boxes.new_zeros((m_t, 4), dtype=torch.float32)
                mv = torch.zeros((m_t,), dtype=torch.bool, device=device)
                if len(ann_ids) > 0:
                    eq_m = (t_gt[:, None] == ann_ids[None, :]) & (t_gt[:, None] >= 0)
                    has_m = eq_m.any(dim=1)
                    if has_m.any():
                        mt[has_m] = gt_boxes_by_bt[b][t][eq_m[has_m].float().argmax(dim=1)]
                        mv[has_m] = True
                m_targets_l.append(mt)
                m_valid_l.append(mv)
            cat_mt = torch.cat(m_targets_l, dim=0) if m_targets_l else cat_det_boxes.new_zeros((0, 4), dtype=torch.float32)
            cat_mv = torch.cat(m_valid_l, dim=0) if m_valid_l else torch.zeros((0,), dtype=torch.bool, device=device)
            chunk_weight = float(chunk_len_s) / float(total_streams)
            record = criterion.forward_batched(
                out, cat_det_ids, cat_trk_gt, det_counts, trk_counts,
                motion_targets=cat_mt, motion_valid=cat_mv,
                allow_missing_targets=allow_missing, det_scores=cat_det_scores,
            )
            total = total + record["loss_total"] * chunk_weight
            for key, value in record.items():
                if torch.is_tensor(value) and value.numel() == 1 and key not in METRIC_RATIOS:
                    v = value.detach().float().reshape(())
                    v_scaled = v * chunk_weight if key.startswith("loss_") else v
                    gpu_metrics[key] = gpu_metrics[key] + v_scaled if key in gpu_metrics else v_scaled
            if run_diagnostics:
                d_offs = out["det_offsets"].tolist()
                t_offs = out["track_offsets"].tolist()
                for local_s, (b, bg, t) in enumerate(chunk_meta):
                    if bg % num_groups != 0:
                        continue
                    n_d, m_t = det_counts[local_s], trk_counts[local_s]
                    d0, d1 = d_offs[local_s], d_offs[local_s] + n_d
                    t0, t1 = t_offs[local_s], t_offs[local_s] + m_t
                    sub_out = dict(
                        assoc_logits=out["assoc_pad"][local_s, :n_d, :m_t],
                        coarse_logits=out["coarse_pad"][local_s, :n_d, :m_t],
                        natural_candidate_mask=out["natural_pad"][local_s, :n_d, :m_t],
                        birth_logits=out["birth_logits"][d0:d1],
                        miss_logits=out["miss_logits"][t0:t1],
                    )
                    diag = identity_diagnostics(
                        sub_out, det_ids_l[local_s], trk_gt_l[local_s],
                        det_scores=det_scores_l[local_s], min_birth_score=min_birth_score, config=config,
                    )
                    for key, value in diag.items():
                        if torch.is_tensor(value) and value.numel() == 1 and key not in METRIC_RATIOS:
                            v = value.detach().float().reshape(())
                            gpu_metrics[key] = gpu_metrics[key] + v if key in gpu_metrics else v
        else:
            d_offs = out["det_offsets"].tolist()
            t_offs = out["track_offsets"].tolist()
            for local_s, (b, bg, t) in enumerate(chunk_meta):
                n_d = det_counts[local_s]
                m_t = trk_counts[local_s]
                d0, d1 = d_offs[local_s], d_offs[local_s] + n_d
                t0, t1 = t_offs[local_s], t_offs[local_s] + m_t
                sub_out = dict(
                    assoc_logits=out["assoc_pad"][local_s, :n_d, :m_t],
                    coarse_logits=out["coarse_pad"][local_s, :n_d, :m_t],
                    natural_candidate_mask=out["natural_pad"][local_s, :n_d, :m_t],
                    candidate_mask=out["candidate_pad"][local_s, :n_d, :m_t],
                    birth_logits=out["birth_logits"][d0:d1],
                    miss_logits=out["miss_logits"][t0:t1],
                    motion_boxes=out["motion_boxes"][t0:t1],
                    motion_log_variance=out["motion_log_variance"][t0:t1],
                )
                t_gt = trk_gt_l[local_s]
                ann_ids = gt_ids_by_bt[b][t]
                motion_targets = cat_det_boxes.new_zeros((m_t, 4), dtype=torch.float32)
                motion_valid = torch.zeros((m_t,), dtype=torch.bool, device=device)
                if m_t > 0 and len(ann_ids) > 0:
                    eq_m = (t_gt[:, None] == ann_ids[None, :]) & (t_gt[:, None] >= 0)
                    has_m = eq_m.any(dim=1)
                    if has_m.any():
                        motion_targets[has_m] = gt_boxes_by_bt[b][t][eq_m[has_m].float().argmax(dim=1)]
                        motion_valid[has_m] = True
                record = criterion(
                    sub_out, det_ids_l[local_s], t_gt, motion_targets, motion_valid,
                    allow_missing_targets=allow_missing,
                    det_scores=det_scores_l[local_s],
                    det_boxes=det_boxes_l[local_s],
                )
                total = total + record["loss_total"] / float(total_streams)
                if run_diagnostics and bg % num_groups == 0:
                    record.update(identity_diagnostics(
                        sub_out, det_ids_l[local_s], t_gt,
                        det_scores=det_scores_l[local_s], min_birth_score=min_birth_score, config=config,
                    ))
                for key, value in record.items():
                    if torch.is_tensor(value) and value.numel() == 1 and key not in METRIC_RATIOS:
                        v = value.detach().float().reshape(())
                        scale = float(total_streams) if key.startswith("loss_") else 1.0
                        gpu_metrics[key] = gpu_metrics[key] + v / scale if key in gpu_metrics else v / scale

    if gpu_metrics:
        for key, value in zip(gpu_metrics, torch.stack(tuple(gpu_metrics.values())).tolist()):
            metrics[key] = metrics.get(key, 0.0) + value

    metrics["context_frames"] = 0.0
    metrics["supervised_frames"] = float(total_streams)
    metrics["candidate_edges_max"] = max_edges
    metrics["history_observations_max"] = float(max_hist_obs)
    metrics["augmentation_drop_count"] = float(traj["drop_count"])
    metrics["augmentation_switch_count"] = float(traj["switch_count"])
    metrics["detection_gt_retained"] = det_retained_sum
    metrics["detection_gt_total"] = det_total_sum
    metrics["sampling_probability"] = 0.0
    return total, finalize_metrics(metrics)
