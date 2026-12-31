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
from models.stratamot.track_memory import QUALITY_DIM, active_max_age, resolve_history_length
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
    resolve_detr_context_chunk,
    resolve_detr_grad_chunk,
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

    # Match official MOTIP order (train.py): run no_grad chunks FIRST, then grad frames.
    if nograd_frames:
        det_chunk = resolve_detr_context_chunk(config, len(nograd_frames), batch_size=batch_size)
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
                # Batch pure-visual context RoI-ReID extraction across the entire no_grad chunk (1 FPN pass per 10f).
                if reid_use_ctx:
                    chunk_vhw = chunk_raw.get("valid_hw")
                    if chunk_vhw is not None and torch.is_tensor(chunk_vhw) and chunk_vhw.ndim == 2:
                        vhw_rows = chunk_vhw.detach().cpu().tolist()
                    else:
                        vh_t = (~flat_masks[:, :, 0]).sum(dim=1)
                        vw_t = (~flat_masks[:, 0, :]).sum(dim=1)
                        vhw_rows = torch.stack((vh_t, vw_t), dim=-1).cpu().tolist()
                    ctx_slots, ctx_bs, ctx_boxes, ctx_ids, ctx_vhws = [], [], [], [], []
                    for offset, t_idx in enumerate(chunk_ts):
                        if t_idx in reid_anchor_frames:
                            continue
                        for b in range(batch_size):
                            gt_b_cpu = annotations[b][t_idx]["bbox"].detach().cpu().float()
                            gt_ids_cpu = annotations[b][t_idx]["id"].detach().cpu().long()
                            if len(gt_b_cpu) == 0:
                                continue
                            if len(gt_b_cpu) >= 2:
                                iou_m = pairwise_box_iou(gt_b_cpu)
                                iou_m.fill_diagonal_(0.0)
                                keep = (gt_ids_cpu >= 0) & (iou_m.amax(dim=1) < reid_clean_iou_max)
                            else:
                                keep = gt_ids_cpu >= 0
                            if not keep.any():
                                continue
                            flat_slot = b * chunk_len + offset
                            ctx_slots.append(flat_slot)
                            ctx_bs.append(b)
                            ctx_boxes.append(gt_b_cpu[keep])
                            ctx_ids.append(gt_ids_cpu[keep])
                            ctx_vhws.append((float(vhw_rows[flat_slot][0]), float(vhw_rows[flat_slot][1])))
                    if ctx_slots:
                        batch_embs = model.extract_roi_reid_batch(
                            chunk_raw, ctx_boxes, ctx_vhws, padded_hw, batch_indices=ctx_slots,
                        )
                        for b, emb, ids_cpu in zip(ctx_bs, batch_embs, ctx_ids):
                            if emb is not None and len(emb) > 0:
                                reid_ctx_gallery[b][0].append(emb.detach())
                                reid_ctx_gallery[b][1].append(ids_cpu.to(device=device))

                for offset, t_idx in enumerate(chunk_ts):
                    sl = slice(offset, batch_size * chunk_len, chunk_len)
                    frame_raw = _slice_detr_outputs(chunk_raw, sl, batch_size * chunk_len)
                    frame_raw.pop("aux_outputs", None)
                    if t_idx not in reid_anchor_frames:
                        for bk in ("backbone_c2", "backbone_c3", "backbone_c4"):
                            frame_raw.pop(bk, None)
                    raw_by_t[t_idx] = frame_raw
                    matches_by_t[t_idx] = [chunk_matches[b * chunk_len + offset] for b in range(batch_size)]
                # Free outer chunk_raw (holding up to 20 frames of C2/C3/C4) before allocating the next chunk.
                del chunk_raw, flat_imgs, flat_masks, chunk_matches

    if grad_frames:
        g_len = len(grad_frames)
        g_imgs = normalize_images(images.tensors[:, grad_frames].reshape(batch_size * g_len, *images.tensors.shape[2:]))
        g_masks = images.mask[:, grad_frames].reshape(batch_size * g_len, *images.mask.shape[2:])
        g_imgs = g_imgs.masked_fill(g_masks[:, None], 0)
        detr_grad_chunk = resolve_detr_grad_chunk(config, batch_size * g_len)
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
        del g_raw, g_imgs, g_masks, g_matches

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

    # Concatenate per-(b, t) selected detections once so overlap check & trajectory gather avoid per-frame syncs.
    bt_det_off = [[0] * length for _ in range(batch_size)]
    flat_feats_l, flat_boxes_l, flat_scores_l, flat_miou_l = [], [], [], []
    running_off = 0
    for b in range(batch_size):
        for t in range(length):
            bt_det_off[b][t] = running_off
            sel = selected_by_bt[b][t]
            n_sel = len(sel["boxes"])
            if n_sel > 0:
                flat_feats_l.append(sel["features"])
                flat_boxes_l.append(sel["boxes"].float())
                flat_scores_l.append(sel["scores"].detach().float())
                flat_miou_l.append(max_iou_by_bt[b][t].float())
                running_off += n_sel

    # Precompute overlapping GT pairs per (b, t) on CPU from a single D2H copy (0 per-frame GPU syncs).
    ov_pairs_bt = []
    if p_ov_switch > 0.0:
        all_boxes_cpu = (
            torch.cat(flat_boxes_l, dim=0).detach().cpu()
            if flat_boxes_l else torch.empty((0, 4), dtype=torch.float32)
        )
        for b in range(batch_size):
            b_ov = []
            for t in range(length):
                fmap = gt_map_bt[b][t]
                gids = list(fmap.keys())
                pairs = []
                if len(gids) >= 2:
                    off = bt_det_off[b][t]
                    det_js = torch.tensor([off + fmap[g] for g in gids], dtype=torch.long)
                    boxes_t = all_boxes_cpu[det_js]
                    iou_m = pairwise_box_iou(boxes_t)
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
    track_b_t = torch.tensor(track_b, dtype=torch.long, device=device)
    track_g_t = torch.tensor(track_g, dtype=torch.long, device=device)
    track_gt_t = torch.tensor(track_gt, dtype=torch.long, device=device)

    if num_u > 0 and flat_feats_l:
        all_feat = torch.cat(flat_feats_l, dim=0)
        all_box = torch.cat(flat_boxes_l, dim=0)
        all_score = torch.cat(flat_scores_l, dim=0)
        all_miou = torch.cat(flat_miou_l, dim=0)
        flat_idx_rows = [
            [bt_det_off[ub][t] + dj if dj >= 0 else -1 for t, dj in enumerate(row)]
            for ub, row in zip(track_b, det_idx_rows)
        ]
        flat_idx_t = torch.tensor(flat_idx_rows, dtype=torch.long, device=device)
        obs_valid = flat_idx_t >= 0
        safe_idx = flat_idx_t.clamp_min(0)
        m1 = obs_valid.unsqueeze(-1)
        obs_feat = torch.where(m1, all_feat[safe_idx], all_feat.new_zeros((1, 1, dim)))
        obs_box = torch.where(m1, all_box[safe_idx], all_box.new_zeros((1, 1, 4)))
        obs_score = torch.where(obs_valid, all_score[safe_idx], all_score.new_zeros((1, 1)))
        obs_max_iou = torch.where(obs_valid, all_miou[safe_idx], all_miou.new_zeros((1, 1)))
        ft_all = torch.tensor(frame_times_by_bt, dtype=torch.float32, device=device)
        frame_times = ft_all[track_b_t]
    else:
        obs_valid = torch.zeros((num_u, length), dtype=torch.bool, device=device)
        obs_feat = torch.zeros((num_u, length, dim), dtype=feat_dtype, device=device)
        obs_box = torch.zeros((num_u, length, 4), dtype=torch.float32, device=device)
        obs_score = torch.zeros((num_u, length), dtype=torch.float32, device=device)
        obs_max_iou = torch.zeros((num_u, length), dtype=torch.float32, device=device)
        if num_u > 0:
            ft_all = torch.tensor(frame_times_by_bt, dtype=torch.float32, device=device)
            frame_times = ft_all[track_b_t]
        else:
            frame_times = torch.zeros((0, length), dtype=torch.float32, device=device)

    return dict(
        num_groups=num_groups,
        num_bg=batch_size * num_groups,
        num_u=num_u,
        track_b=track_b_t,
        track_bg=track_g_t,
        track_gt=track_gt_t,
        obs_valid=obs_valid,
        obs_feat=obs_feat,
        obs_box=obs_box,
        obs_score=obs_score,
        obs_max_iou=obs_max_iou,
        frame_times=frame_times,
        drop_count=drop_count,
        switch_count=switch_count,
    )


def _empty_packed_memory(dim, hist_len, feat_dtype, device):
    empty_f = torch.empty((0,), dtype=feat_dtype, device=device)
    empty_g = torch.empty((0,), dtype=torch.float32, device=device)
    return dict(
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


def rollout_decoupled_memory(model, traj, config, *, return_packed=False):
    """Vectorized, sync-free causal rollout of decoupled L1+L2+Velocity+Anchor across all U tracks & T frames.

    Uses pure masked GPU updates inside the time loop (zero per-frame .nonzero()/.item() CPU-GPU syncs),
    producing mathematically identical snapshots to online TrackMemory + TrackUpdater.
    When ``return_packed=True``, returns all active track snapshots sorted by (bg, t) stream order in a
    single contiguous memory dict for zero-copy full-window decoder input.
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
    hist_len = resolve_history_length(config, default=max(1, length - 1))
    total_streams = int(traj.get("num_bg", 1)) * length

    if num_u == 0 or length <= 1:
        if return_packed:
            return dict(
                mem=_empty_packed_memory(dim, hist_len, feat_dtype, device),
                track_gt=torch.empty((0,), dtype=torch.long, device=device),
                stream_ids=torch.empty((0,), dtype=torch.long, device=device),
                trk_counts=[0] * total_streams,
            ), 0
        return [None] * length, 0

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
    slot0_mask = (slots_arange == 0)
    slot_gt0_mask = (slots_arange > 0)
    zeros_u = torch.zeros((num_u,), dtype=torch.float32, device=device)
    ones_u = torch.ones((num_u,), dtype=torch.float32, device=device)
    ones_long = torch.ones((num_u,), dtype=torch.long, device=device)
    zeros_vel = torch.zeros((num_u, 4), dtype=torch.float32, device=device)
    zero_f_1 = torch.zeros((1, 1, 1), dtype=feat_dtype, device=device)
    zero_g_1 = torch.zeros((1, 1, 1), dtype=torch.float32, device=device)
    zero_g_2 = torch.zeros((1, 1), dtype=torch.float32, device=device)

    # Parallel per-key snapshot buffers for t = 1..length-1 (t=0 always has 0 active tracks).
    raw_active = []
    s_queries, s_hfeat, s_hbox, s_htime, s_hqual, s_cnt = [], [], [], [], [], []
    s_afeat, s_abox, s_atime, s_aqual, s_ages, s_vis, s_vel, s_now = [], [], [], [], [], [], [], []

    for t in range(length):
        now_t = frame_times[:, t]
        if t > 0:
            still_active = born & ((now_t - last_time) <= max_age)
            raw_active.append(still_active)
            s_queries.append(query)
            s_hfeat.append(hist_feat)
            s_hbox.append(hist_box)
            s_htime.append(hist_time)
            s_hqual.append(hist_qual)
            s_cnt.append(obs_count)
            s_afeat.append(anc_feat)
            s_abox.append(anc_box)
            s_atime.append(anc_time)
            s_aqual.append(anc_qual)
            s_ages.append(now_t - last_time)
            s_vis.append((last_time == frame_times[:, t - 1]).to(dtype=feat_dtype))
            s_vel.append(velocity)
            s_now.append(now_t)
            if t == length - 1:
                break
        else:
            still_active = born

        valid_t = obs_valid[:, t]
        f_t = obs_feat[:, t]
        b_t = obs_box[:, t]
        s_t = obs_score[:, t]
        iou_t = obs_max_iou[:, t]

        q_birth = torch.stack((iou_t, s_t, zeros_u, zeros_u, ones_u, zeros_u, ones_u), dim=-1)
        clean_b = s_t * (1.0 - iou_t).clamp_min(0.0) * 0.5
        init_q = model.init_query(f_t, b_t).to(feat_dtype)

        if t == 0:
            is_birth = valid_t
            b_col = is_birth[:, None]
            born = is_birth
            obs_count = torch.where(is_birth, ones_long, obs_count)
            query = torch.where(b_col, init_q, query)
            last_time = torch.where(is_birth, now_t, last_time)
            last_box = torch.where(b_col, b_t, last_box)
            last_feat = torch.where(b_col, f_t, last_feat)
            b_s0 = b_col & slot0_mask
            hist_feat = torch.where(b_s0[:, :, None], f_t[:, None, :], hist_feat)
            hist_box = torch.where(b_s0[:, :, None], b_t[:, None, :], hist_box)
            hist_time = torch.where(b_s0, now_t[:, None], hist_time)
            hist_qual = torch.where(b_s0[:, :, None], q_birth[:, None, :], hist_qual)
            anc_feat = torch.where(b_col, f_t, anc_feat)
            anc_box = torch.where(b_col, b_t, anc_box)
            anc_time = torch.where(is_birth, now_t, anc_time)
            anc_qual = torch.where(b_col, q_birth, anc_qual)
            anc_score = torch.where(is_birth, clean_b, anc_score)
        else:
            is_birth = valid_t & (~still_active)
            is_match = valid_t & still_active
            m_col = is_match[:, None]
            b_col = is_birth[:, None]
            v_col = valid_t[:, None]

            gaps = (now_t - last_time).clamp_min(1e-6)
            if use_motion:
                eff_gap = model._damped_horizon(gaps, query, velocity) if motion_damping != "none" else gaps
                pred_b = last_box + velocity * eff_gap[:, None]
            else:
                pred_b = last_box
            pred_h = pred_b[:, 3].detach().clamp_min(1e-4)
            dist = (b_t[:, :2].detach() - pred_b[:, :2].detach()).norm(dim=-1) / pred_h
            motion_jump = torch.tanh(dist)
            app_sim = F.cosine_similarity(f_t.detach().float(), anc_feat.detach().float(), dim=-1)
            q_mat = torch.stack((iou_t, s_t, zeros_u, zeros_u, zeros_u, motion_jump, app_sim), dim=-1)
            clean_m = s_t * (1.0 - iou_t).clamp_min(0.0) * 0.5 * (1.0 - 0.5 * motion_jump)

            write_alpha = None
            if use_clean_gate:
                write_alpha = model.compute_clean_write_gate(q_mat)
                upd_q = model.update_query(f_t, b_t, gaps, query, quality=q_mat, prev_queries=query)
                l2_f = last_feat + write_alpha.to(dtype=feat_dtype) * (f_t - last_feat)
            elif use_gru_gate:
                upd_q = model.update_query(f_t, b_t, gaps, query, quality=q_mat)
                l2_f = f_t
            else:
                upd_q = model.update_query(f_t, b_t, gaps, query)
                l2_f = f_t

            raw_v = (b_t - last_box) / gaps[:, None]
            if vel_ema < 1.0:
                if write_alpha is not None:
                    alpha_v = vel_ema * write_alpha.detach().reshape(-1, 1)
                elif vel_jump_gate:
                    alpha_v = (vel_ema * (1.0 - motion_jump).square())[:, None]
                else:
                    alpha_v = vel_ema
                has_two = (obs_count >= 2)[:, None]
                upd_v = torch.where(has_two, alpha_v * raw_v + (1.0 - alpha_v) * velocity, raw_v)
            else:
                upd_v = raw_v

            query = torch.where(m_col, upd_q.to(feat_dtype), torch.where(b_col, init_q, query))
            velocity = torch.where(m_col, upd_v, torch.where(b_col, zeros_vel, velocity))
            last_time = torch.where(valid_t, now_t, last_time)
            last_box = torch.where(v_col, b_t, last_box)
            last_feat = torch.where(m_col, l2_f, torch.where(b_col, f_t, last_feat))
            born = born | is_birth

            # FIFO history update without per-frame .nonzero() / .any() syncs.
            is_nf_m = is_match & (obs_count < hist_len)
            slot_m = is_nf_m[:, None] & (slots_arange == obs_count[:, None])
            b_s0 = b_col & slot0_mask
            b_rest = b_col & slot_gt0_mask
            nf_feat = torch.where(
                slot_m[:, :, None], l2_f[:, None, :],
                torch.where(b_s0[:, :, None], f_t[:, None, :], torch.where(b_rest[:, :, None], zero_f_1, hist_feat)),
            )
            nf_box = torch.where(
                slot_m[:, :, None], b_t[:, None, :],
                torch.where(b_s0[:, :, None], b_t[:, None, :], torch.where(b_rest[:, :, None], zero_g_1, hist_box)),
            )
            nf_time = torch.where(
                slot_m, now_t[:, None],
                torch.where(b_s0, now_t[:, None], torch.where(b_rest, zero_g_2, hist_time)),
            )
            nf_qual = torch.where(
                slot_m[:, :, None], q_mat[:, None, :],
                torch.where(b_s0[:, :, None], q_birth[:, None, :], torch.where(b_rest[:, :, None], zero_g_1, hist_qual)),
            )
            if t >= hist_len:
                full_m = is_match & (obs_count >= hist_len)
                full_3 = full_m[:, None, None]
                full_2 = full_m[:, None]
                hist_feat = torch.where(full_3, torch.cat((hist_feat[:, 1:], l2_f[:, None, :]), dim=1), nf_feat)
                hist_box = torch.where(full_3, torch.cat((hist_box[:, 1:], b_t[:, None, :]), dim=1), nf_box)
                hist_time = torch.where(full_2, torch.cat((hist_time[:, 1:], now_t[:, None]), dim=1), nf_time)
                hist_qual = torch.where(full_3, torch.cat((hist_qual[:, 1:], q_mat[:, None, :]), dim=1), nf_qual)
            else:
                hist_feat, hist_box, hist_time, hist_qual = nf_feat, nf_box, nf_time, nf_qual
            obs_count = torch.where(
                is_match, (obs_count + 1).clamp_max(hist_len), torch.where(is_birth, ones_long, obs_count)
            )

            # Grace-period clean anchor refresh.
            if anchor_half > 0.0:
                dt_anc = (now_t - anc_time - anchor_grace).clamp_min(0.0)
                eff_anc = anc_score * torch.pow(2.0, -dt_anc / anchor_half)
            else:
                eff_anc = anc_score
            upd_anc = is_birth | (is_match & (clean_m > eff_anc))
            u_col = upd_anc[:, None]
            anc_feat = torch.where(u_col, torch.where(b_col, f_t, l2_f), anc_feat)
            anc_box = torch.where(u_col, b_t, anc_box)
            anc_time = torch.where(upd_anc, now_t, anc_time)
            anc_qual = torch.where(u_col, torch.where(b_col, q_birth, q_mat), anc_qual)
            anc_score = torch.where(upd_anc, torch.where(is_birth, clean_b, clean_m), anc_score)

        if bptt_steps > 0 and (t + 1) % bptt_steps == 0:
            query = query.detach()
            last_feat = last_feat.detach()
            hist_feat = hist_feat.detach()
            anc_feat = anc_feat.detach()

    active_2d = torch.stack(raw_active, dim=0)  # [T - 1, U], row r -> frame t = r + 1
    cnt_2d = torch.stack(s_cnt, dim=0)
    max_hist_obs = int(cnt_2d.masked_fill(~active_2d, 0).amax().item())

    if return_packed:
        act_r, act_u = active_2d.nonzero(as_tuple=True)
        if len(act_u) == 0:
            return dict(
                mem=_empty_packed_memory(dim, hist_len, feat_dtype, device),
                track_gt=torch.empty((0,), dtype=torch.long, device=device),
                stream_ids=torch.empty((0,), dtype=torch.long, device=device),
                trk_counts=[0] * total_streams,
            ), max_hist_obs
        act_stream = track_bg[act_u] * length + (act_r + 1)
        order = act_stream.argsort(stable=True)
        ord_r, ord_u, ord_stream = act_r[order], act_u[order], act_stream[order]
        trk_counts = torch.bincount(ord_stream, minlength=total_streams).tolist()

        def _pack_free(lst):
            st = torch.stack(lst, dim=0)
            lst.clear()
            out = st[ord_r, ord_u]
            del st
            return out

        packed_cnt = cnt_2d[ord_r, ord_u]
        del cnt_2d
        s_cnt.clear()
        packed_mem = dict(
            queries=_pack_free(s_queries),
            features=_pack_free(s_hfeat),
            boxes=_pack_free(s_hbox),
            times=_pack_free(s_htime),
            qualities=_pack_free(s_hqual),
            masks=(slots_arange >= packed_cnt[:, None]),
            anchor_features=_pack_free(s_afeat),
            anchor_boxes=_pack_free(s_abox),
            anchor_times=_pack_free(s_atime),
            anchor_qualities=_pack_free(s_aqual),
            anchor_valid=torch.ones((len(ord_u),), dtype=torch.bool, device=device),
            ages=_pack_free(s_ages),
            visibility=_pack_free(s_vis),
            velocities=_pack_free(s_vel),
            current_time=_pack_free(s_now),
            all_valid=True,
        )
        return dict(
            mem=packed_mem,
            track_gt=track_gt[ord_u],
            stream_ids=ord_stream,
            trk_counts=trk_counts,
        ), max_hist_obs

    snapshots = [None]
    for r in range(length - 1):
        active_idx = active_2d[r].nonzero(as_tuple=True)[0]
        if len(active_idx) == 0:
            snapshots.append(None)
            continue
        cnt_a = s_cnt[r][active_idx]
        snapshots.append(dict(
            active_idx=active_idx,
            track_bg=track_bg[active_idx],
            track_gt=track_gt[active_idx],
            queries=s_queries[r][active_idx],
            features=s_hfeat[r][active_idx],
            boxes=s_hbox[r][active_idx],
            times=s_htime[r][active_idx],
            qualities=s_hqual[r][active_idx],
            masks=(slots_arange >= cnt_a[:, None]),
            anchor_features=s_afeat[r][active_idx],
            anchor_boxes=s_abox[r][active_idx],
            anchor_times=s_atime[r][active_idx],
            anchor_qualities=s_aqual[r][active_idx],
            anchor_valid=torch.ones((len(active_idx),), dtype=torch.bool, device=device),
            ages=s_ages[r][active_idx],
            visibility=s_vis[r][active_idx],
            velocities=s_vel[r][active_idx],
            current_time=s_now[r][active_idx],
        ))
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
    track_cuda_mem = device.type == "cuda"
    raw_by_t, matches_by_t, grad_frames, reid_anchor_frames, reid_ctx_gallery, total = _run_parallel_detr(
        model, batch, detector_criterion, config, total=total, metrics=metrics
    )
    if track_cuda_mem:
        metrics["mem_detr_alloc_mb_max"] = torch.cuda.memory_allocated(device) / (1024 ** 2)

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
    # Release full-clip DETR dicts and context galleries before rollout & decoder stages.
    del raw_by_t, matches_by_t, reid_ctx_gallery
    if track_cuda_mem:
        metrics["mem_reid_alloc_mb_max"] = torch.cuda.memory_allocated(device) / (1024 ** 2)

    # 4. Build G perturbed causal trajectory groups and roll out decoupled L1+L2 memory.
    traj = build_perturbed_trajectory_groups(
        selected_by_bt, identities_by_bt, max_iou_by_bt, frame_times_by_bt, config,
        annotations=annotations,
    )
    packed_trk, max_hist_obs = rollout_decoupled_memory(model, traj, config, return_packed=True)
    if track_cuda_mem:
        metrics["mem_rollout_alloc_mb_max"] = torch.cuda.memory_allocated(device) / (1024 ** 2)
    num_groups = traj["num_groups"]
    num_bg = traj["num_bg"]
    total_streams = num_bg * length
    feat_dtype = selected_by_bt[0][0]["features"].dtype
    hist_len = resolve_history_length(config, default=max(1, length - 1))
    dim = int(model.hidden_dim)
    min_birth_score = float(config.get("NEWBORN_THRESH", 0.6))
    allow_missing = natural_only

    # Organize per-stream (bg, t) descriptors & prefix offsets for zero-sync full-window / chunked decoding.
    stream_meta = [(bg // num_groups, bg, t) for bg in range(num_bg) for t in range(length)]
    all_trk_counts = packed_trk["trk_counts"]
    trk_stream_offs = [0] * (total_streams + 1)
    for s_i, cnt_i in enumerate(all_trk_counts):
        trk_stream_offs[s_i + 1] = trk_stream_offs[s_i] + cnt_i

    # Pre-pad per-(b, t) GT ids & boxes once for vectorized motion-target lookup (0 per-stream syncs).
    g_max = max((len(gt_ids_by_bt[b][t]) for b in range(batch_size) for t in range(length)), default=0)
    if g_max > 0:
        gt_ids_pad = torch.full((batch_size * length, g_max), -1, dtype=torch.long, device=device)
        gt_boxes_pad = torch.zeros((batch_size * length, g_max, 4), dtype=torch.float32, device=device)
        for b in range(batch_size):
            for t in range(length):
                g_ids = gt_ids_by_bt[b][t]
                if len(g_ids) > 0:
                    bt = b * length + t
                    gt_ids_pad[bt, :len(g_ids)] = g_ids
                    gt_boxes_pad[bt, :len(g_ids)] = gt_boxes_by_bt[b][t]
    else:
        gt_ids_pad = torch.empty((batch_size * length, 0), dtype=torch.long, device=device)
        gt_boxes_pad = torch.empty((batch_size * length, 0, 4), dtype=torch.float32, device=device)

    frame_chunk_cfg = config.get("RIDE_PARALLEL_FRAME_CHUNK")
    frame_chunk = max(1, int(frame_chunk_cfg)) if frame_chunk_cfg is not None else max(1, total_streams)
    max_edges = 0.0
    for s0 in range(0, total_streams, frame_chunk):
        s1 = min(s0 + frame_chunk, total_streams)
        chunk_meta = stream_meta[s0:s1]
        chunk_len_s = len(chunk_meta)
        det_feats_l, det_boxes_l, det_scores_l, det_ids_l = [], [], [], []
        det_counts = []
        d_off = 0
        for b, bg, t in chunk_meta:
            sel = selected_by_bt[b][t]
            d_ids = identities_by_bt[b][t]
            n_d = len(d_ids)
            det_feats_l.append(sel["features"])
            det_boxes_l.append(sel["boxes"])
            det_scores_l.append(sel["scores"])
            det_ids_l.append(d_ids)
            det_counts.append(n_d)
            d_off += n_d

        trk_counts = all_trk_counts[s0:s1]
        t_start, t_end = trk_stream_offs[s0], trk_stream_offs[s1]
        t_off = t_end - t_start

        cat_det_feats = torch.cat(det_feats_l, dim=0) if d_off > 0 else torch.empty((0, dim), dtype=feat_dtype, device=device)
        cat_det_boxes = torch.cat(det_boxes_l, dim=0) if d_off > 0 else torch.empty((0, 4), dtype=torch.float32, device=device)
        cat_det_scores = torch.cat(det_scores_l, dim=0) if d_off > 0 else torch.empty((0,), dtype=torch.float32, device=device)
        cat_det_ids = torch.cat(det_ids_l, dim=0) if d_off > 0 else torch.empty((0,), dtype=torch.long, device=device)

        if t_off > 0:
            if s0 == 0 and s1 == total_streams:
                merged_mem = packed_trk["mem"]
                cat_trk_gt = packed_trk["track_gt"]
                chunk_trk_streams = packed_trk["stream_ids"]
            else:
                merged_mem = {
                    k: (v[t_start:t_end] if torch.is_tensor(v) else v)
                    for k, v in packed_trk["mem"].items()
                }
                cat_trk_gt = packed_trk["track_gt"][t_start:t_end]
                chunk_trk_streams = packed_trk["stream_ids"][t_start:t_end]
        else:
            merged_mem = _empty_packed_memory(dim, hist_len, feat_dtype, device)
            cat_trk_gt = torch.empty((0,), dtype=torch.long, device=device)
            chunk_trk_streams = torch.empty((0,), dtype=torch.long, device=device)

        # Vectorized forced positive pairs across all streams in this chunk (1 GPU kernel instead of S syncs).
        merged_forced = None
        if not natural_only and d_off > 0 and t_off > 0:
            det_c_t = torch.tensor(det_counts, dtype=torch.long, device=device)
            trk_c_t = torch.tensor(trk_counts, dtype=torch.long, device=device)
            n_max = max(det_counts)
            m_max = max(trk_counts)
            det_offs_t = torch.cumsum(det_c_t, dim=0) - det_c_t
            trk_offs_t = torch.cumsum(trk_c_t, dim=0) - trk_c_t
            det_s = torch.repeat_interleave(torch.arange(chunk_len_s, device=device), det_c_t)
            trk_s = torch.repeat_interleave(torch.arange(chunk_len_s, device=device), trk_c_t)
            det_loc = torch.arange(d_off, device=device) - det_offs_t[det_s]
            trk_loc = torch.arange(t_off, device=device) - trk_offs_t[trk_s]
            det_ids_pad = torch.full((chunk_len_s, n_max), -1, dtype=torch.long, device=device)
            trk_gt_pad = torch.full((chunk_len_s, m_max), -2, dtype=torch.long, device=device)
            det_ids_pad[det_s, det_loc] = cat_det_ids
            trk_gt_pad[trk_s, trk_loc] = cat_trk_gt
            match_3d = (det_ids_pad[:, :, None] == trk_gt_pad[:, None, :]) & (det_ids_pad[:, :, None] >= 0)
            ms, md, mt = match_3d.nonzero(as_tuple=True)
            if len(ms) > 0:
                merged_forced = torch.stack((det_offs_t[ms] + md, trk_offs_t[ms] + mt), dim=-1)

        out = model.forward_batched_frames(
            cat_det_feats, cat_det_boxes, cat_det_scores, merged_mem,
            det_counts=det_counts, track_counts=trk_counts, forced_pairs=merged_forced,
        )
        max_edges = max(max_edges, float(len(out["pair_indices"])))

        use_batched_crit = not (
            bool(config.get("RIDE_PM_SINKHORN_LOSS", False))
            or bool(config.get("RIDE_BIDIR_ASSIGN_LOSS", False))
            or float(config.get("RIDE_CROWD_ASSOC_WEIGHT", 1.0)) > 1.0
        )
        if use_batched_crit:
            if t_off > 0 and g_max > 0:
                bt_idx = (chunk_trk_streams // (num_groups * length)) * length + (chunk_trk_streams % length)
                eq_m = (cat_trk_gt[:, None] == gt_ids_pad[bt_idx]) & (cat_trk_gt[:, None] >= 0)
                cat_mv = eq_m.any(dim=1)
                best_g = eq_m.float().argmax(dim=1)
                cat_mt = gt_boxes_pad[bt_idx, best_g] * cat_mv[:, None].to(gt_boxes_pad.dtype)
            else:
                cat_mt = cat_det_boxes.new_zeros((t_off, 4), dtype=torch.float32)
                cat_mv = torch.zeros((t_off,), dtype=torch.bool, device=device)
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
                        sub_out, det_ids_l[local_s], cat_trk_gt[t0:t1],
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
                t_gt = cat_trk_gt[t0:t1]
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

    if track_cuda_mem:
        metrics["mem_decoder_alloc_mb_max"] = torch.cuda.memory_allocated(device) / (1024 ** 2)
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
