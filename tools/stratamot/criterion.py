"""Unified StrataMOT objectives (Single Source of Truth for assignment, motion, Orth-QSC, and L3 RoI-ReID).

GT identity labels remain strictly outside model forward.
"""
import torch
from torch import nn
import torch.nn.functional as F

from models.stratamot.appearance import pairwise_box_iou


def aligned_giou(boxes, targets):
    """GIoU for corresponding normalized cxcywh boxes without an NxN allocation."""
    lo1, hi1 = boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2
    lo2, hi2 = targets[:, :2] - targets[:, 2:] / 2, targets[:, :2] + targets[:, 2:] / 2
    intersection = (torch.minimum(hi1, hi2) - torch.maximum(lo1, lo2)).clamp_min(0).prod(-1)
    union = boxes[:, 2:].prod(-1) + targets[:, 2:].prod(-1) - intersection
    enclosure = (torch.maximum(hi1, hi2) - torch.minimum(lo1, lo2)).clamp_min(0).prod(-1)
    return intersection / union.clamp_min(1e-8) - (enclosure - union) / enclosure.clamp_min(1e-8)


def clean_detection_mask(boxes, ids, scores=None, *, iou_max: float = 0.30, score_min: float = 0.50):
    """Unified clean-sample filter shared by Orth-QSC and L3 RoI-ReID across Stage A and Stage B."""
    n = len(ids)
    device = ids.device
    if n == 0:
        return torch.empty((0,), dtype=torch.bool, device=device)
    keep = ids >= 0
    if iou_max > 0.0 and n >= 2:
        iou_m = pairwise_box_iou(boxes.detach().float())
        iou_m.fill_diagonal_(0.0)
        keep = keep & (iou_m.amax(dim=1) < float(iou_max))
    if score_min > 0.0 and scores is not None:
        keep = keep & (scores.detach().float() >= float(score_min))
    return keep


def query_supcon_loss(anchor_embs, anchor_ids, gallery_embs=None, gallery_ids=None, temperature=0.07):
    """Cross-frame SupCon with anchors restricted to grad frames and detached gallery keys."""
    if anchor_embs is None or len(anchor_embs) < 1:
        zero = (anchor_embs.sum() * 0.0 if anchor_embs is not None and len(anchor_embs) > 0
                else torch.tensor(0.0, device=anchor_ids.device if torch.is_tensor(anchor_ids) else None))
        return zero, zero.detach(), zero.detach(), 0
    valid_a = anchor_ids >= 0
    if int(valid_a.sum()) < 1:
        zero = anchor_embs.sum() * 0.0
        return zero, zero.detach(), zero.detach(), 0
    qa = F.normalize(anchor_embs[valid_a].float(), dim=-1)
    qa_ids = anchor_ids[valid_a]
    na = len(qa)
    if gallery_embs is not None and len(gallery_embs) > 0:
        valid_g = gallery_ids >= 0
        if int(valid_g.sum()) > 0:
            qg = F.normalize(gallery_embs[valid_g].detach().float(), dim=-1)
            qg_ids = gallery_ids[valid_g].detach()
            keys = torch.cat((qa, qg), dim=0)
            k_ids = torch.cat((qa_ids, qg_ids), dim=0)
        else:
            keys, k_ids = qa, qa_ids
    else:
        keys, k_ids = qa, qa_ids
    nk = len(keys)
    if nk < 2:
        zero = anchor_embs.sum() * 0.0
        return zero, zero.detach(), zero.detach(), 0
    sim = qa @ keys.T
    self_mask = torch.zeros((na, nk), dtype=torch.bool, device=qa.device)
    idx = torch.arange(na, device=qa.device)
    self_mask[idx, idx] = True
    pos_mask = (qa_ids[:, None] == k_ids[None, :]) & ~self_mask
    neg_mask = (qa_ids[:, None] != k_ids[None, :]) & ~self_mask
    has_both = pos_mask.any(dim=1) & neg_mask.any(dim=1)
    if not has_both.any():
        zero = anchor_embs.sum() * 0.0
        return zero, zero.detach(), zero.detach(), 0
    logits = (sim / float(temperature)).masked_fill(self_mask, -1e4)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    pos_log_prob = (log_prob * pos_mask.float()).sum(dim=1) / pos_mask.float().sum(dim=1).clamp_min(1.0)
    loss = -pos_log_prob[has_both].mean()
    with torch.no_grad():
        pos_mean = sim[pos_mask].mean()
        neg_mean = sim[neg_mask].mean()
    return loss, pos_mean, neg_mean, int(has_both.sum())


def roi_reid_contrastive_loss(embeddings, gt_ids, temperature=0.07):
    """Supervised contrastive InfoNCE loss over clean GT-matched detections."""
    return query_supcon_loss(embeddings, gt_ids, temperature=temperature)


class StrataMOTCriterion(nn.Module):
    """Unified loss suite for StrataMOT:
    1. Assignment & motion core (forward / forward_batched share ONE exact vectorized implementation).
    2. Packaged auxiliary representation losses (Orth-QSC + Pure-Visual RoI-ReID + Gate FG-BCE),
       shared identically between Stage A parallel and Stage B closed-loop training.
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = dict(config or {})

    def _loss_weights(self, use_bidir: bool) -> dict[str, float]:
        cfg = self.config
        return {
            "assoc": float(cfg.get("ID_LOSS_WEIGHT", 1.0)),
            "col_assoc": float(cfg.get("COL_ASSOC_LOSS_WEIGHT", 0.5 if use_bidir else 0.0)),
            "coarse": float(cfg.get("COARSE_LOSS_WEIGHT", 0.1)),
            "unmatched": float(cfg.get("UNMATCHED_LOSS_WEIGHT", 0.2)),
            "birth": float(cfg.get("BIRTH_LOSS_WEIGHT", 0.2)),
            "miss": float(cfg.get("MISS_LOSS_WEIGHT", 0.1)),
            "motion": float(cfg.get("MOTION_LOSS_WEIGHT", 0.1)),
        }

    def forward(self, outputs, det_ids, track_gt_ids, motion_targets=None, motion_valid=None,
                allow_missing_targets=False, det_scores=None, det_boxes=None):
        """Single-stream assignment + motion loss, delegating directly to forward_batched (S=1)."""
        del det_boxes
        a = outputs["assoc_logits"]
        b, m = outputs["birth_logits"], outputs["miss_logits"]
        n_d, m_t = a.shape
        device = a.device
        det_ids_t = torch.as_tensor(det_ids, dtype=torch.long, device=device)
        track_gt_t = torch.as_tensor(track_gt_ids, dtype=torch.long, device=device)
        if det_ids_t.shape != (n_d,) or track_gt_t.shape != (m_t,):
            raise ValueError("Identity labels must align with detection and memory slots")
        if det_scores is not None:
            ds_t = torch.as_tensor(det_scores, dtype=torch.float32, device=device)
            if ds_t.shape != (n_d,):
                raise ValueError("det_scores must align with detections")
        else:
            ds_t = None
        if motion_targets is not None:
            mt_t = torch.as_tensor(motion_targets, dtype=torch.float32, device=device)
            mv_t = (torch.ones(m_t, dtype=torch.bool, device=device) if motion_valid is None
                    else torch.as_tensor(motion_valid, dtype=torch.bool, device=device))
            if mt_t.shape != (m_t, 4) or mv_t.shape != (m_t,):
                raise ValueError("Motion targets must align with memory slots")
        else:
            mt_t = mv_t = None

        batched_out = dict(
            assoc_pad=a.unsqueeze(0),
            coarse_pad=outputs["coarse_logits"].unsqueeze(0) if "coarse_logits" in outputs else None,
            natural_pad=(outputs["natural_candidate_mask"].unsqueeze(0)
                         if "natural_candidate_mask" in outputs else torch.isfinite(a).unsqueeze(0)),
            birth_logits=b,
            miss_logits=m,
        )
        if "motion_boxes" in outputs:
            batched_out["motion_boxes"] = outputs["motion_boxes"]
        return self.forward_batched(
            batched_out, det_ids_t, track_gt_t, [n_d], [m_t],
            motion_targets=mt_t, motion_valid=mv_t,
            allow_missing_targets=allow_missing_targets, det_scores=ds_t,
        )

    def forward_batched(self, outputs, det_ids, track_gt_ids, det_counts, track_counts,
                        motion_targets=None, motion_valid=None, allow_missing_targets=False,
                        det_scores=None):
        """Vectorized O(S * N_max * M_max) assignment + motion objective averaged across S streams."""
        a_pad = outputs["assoc_pad"].float()
        c_pad = outputs["coarse_pad"].float() if outputs.get("coarse_pad") is not None else None
        nat_pad = outputs["natural_pad"] if outputs.get("natural_pad") is not None else torch.isfinite(a_pad)
        b_flat = outputs["birth_logits"].float()
        m_flat = outputs["miss_logits"].float()
        device = a_pad.device
        s_cnt, n_max, m_max = a_pad.shape
        n_tot, m_tot = len(b_flat), len(m_flat)

        det_counts_t = torch.as_tensor(det_counts, dtype=torch.long, device=device)
        trk_counts_t = torch.as_tensor(track_counts, dtype=torch.long, device=device)
        det_ids = torch.as_tensor(det_ids, dtype=torch.long, device=device)
        track_gt_ids = torch.as_tensor(track_gt_ids, dtype=torch.long, device=device)

        det_offsets = torch.cumsum(det_counts_t, dim=0) - det_counts_t
        trk_offsets = torch.cumsum(trk_counts_t, dim=0) - trk_counts_t
        s_arange = torch.arange(s_cnt, device=device, dtype=torch.long)
        det_s = torch.repeat_interleave(s_arange, det_counts_t)
        trk_s = torch.repeat_interleave(s_arange, trk_counts_t)
        det_slot = torch.arange(n_tot, device=device, dtype=torch.long) - det_offsets[det_s]
        trk_slot = torch.arange(m_tot, device=device, dtype=torch.long) - trk_offsets[trk_s]

        zero = b_flat.sum() * 0 + m_flat.sum() * 0 + a_pad[torch.isfinite(a_pad)].sum() * 0
        if "motion_boxes" in outputs:
            mb_t = outputs["motion_boxes"].float()
            zero = zero + mb_t[torch.isfinite(mb_t)].sum() * 0

        valid_d = torch.arange(n_max, device=device)[None, :] < det_counts_t[:, None]
        valid_t = torch.arange(m_max, device=device)[None, :] < trk_counts_t[:, None]

        det_ids_pad = torch.full((s_cnt, n_max), -1, dtype=torch.long, device=device)
        trk_gt_pad = torch.full((s_cnt, m_max), -2, dtype=torch.long, device=device)
        b_pad = torch.zeros((s_cnt, n_max), dtype=torch.float32, device=device)
        m_pad = torch.zeros((s_cnt, m_max), dtype=torch.float32, device=device)
        if n_tot:
            det_ids_pad[det_s, det_slot] = det_ids
            b_pad[det_s, det_slot] = b_flat
        if m_tot:
            trk_gt_pad[trk_s, trk_slot] = track_gt_ids
            m_pad[trk_s, trk_slot] = m_flat

        valid = valid_d & (det_ids_pad >= 0)
        targets = torch.full((s_cnt, n_max), -1, dtype=torch.long, device=device)
        if m_max > 0:
            same_id = (det_ids_pad[:, :, None] == trk_gt_pad[:, None, :]) & valid[:, :, None] & valid_t[:, None, :]
            priority = same_id.long() + (same_id & torch.isfinite(a_pad)).long()
            rank, owner = priority.max(dim=2)
            targets = torch.where(rank > 0, owner, targets)

        continuing = valid & (targets >= 0)
        supported = torch.ones_like(valid)
        if m_max > 0 and continuing.any():
            gathered_fin = torch.isfinite(a_pad).gather(2, targets.clamp_min(0)[:, :, None]).squeeze(2)
            supported = torch.where(continuing, gathered_fin, supported)
        missing = continuing & ~supported
        if missing.any() and not allow_missing_targets:
            raise ValueError("Training candidates dropped a GT identity: inject forced_pairs before decoding")

        supervised = valid & supported
        labels = torch.where(targets >= 0, targets, m_max)
        recalled = (nat_pad.gather(2, targets.clamp_min(0)[:, :, None]).squeeze(2) & continuing).sum() if m_max > 0 else zero.detach()
        candidate_count = continuing.sum()

        birth_align_score = bool(self.config.get("BIRTH_ALIGN_SCORE", True))
        min_birth_score = float(self.config.get("NEWBORN_THRESH", 0.6))
        strict_birth = bool(self.config.get("MOTIP_PROTOCOL", True))
        can_birth = valid_d.clone()
        if birth_align_score and det_scores is not None and n_tot:
            ds_pad = torch.zeros((s_cnt, n_max), dtype=torch.float32, device=device)
            ds_pad[det_s, det_slot] = torch.as_tensor(det_scores, dtype=torch.float32, device=device)
            eligible = ds_pad > min_birth_score if strict_birth else ds_pad >= min_birth_score
            can_birth = valid_d & eligible
        birth_pos = supervised & (targets < 0) & can_birth
        unmatched = valid_d & ~valid
        birth_neg = unmatched & can_birth

        b_eff_pad = torch.where(can_birth, b_pad, b_pad.new_full((), -1e4)) if birth_align_score else b_pad
        b_eff_coarse_pad = b_eff_pad.detach()
        reject_pad = torch.zeros((s_cnt, n_max, 1), dtype=torch.float32, device=device)
        logits_pad = torch.cat((a_pad, b_eff_pad[:, :, None], reject_pad), dim=2)
        assoc_labels = torch.where((targets < 0) & ~can_birth, m_max + 1, labels) if birth_align_score else labels
        label_smooth = float(self.config.get("ASSOC_LABEL_SMOOTHING", 0.0))

        def _per_row_ce(logits_3d, lbl_2d, mask_2d):
            if not mask_2d.any():
                return zero
            sel_l = logits_3d[mask_2d]
            sel_y = lbl_2d[mask_2d]
            if label_smooth <= 0.0:
                row_loss = F.cross_entropy(sel_l, sel_y, reduction="none")
            else:
                finite = torch.isfinite(sel_l)
                log_z = torch.logsumexp(sel_l, dim=-1, keepdim=True)
                log_p = torch.where(finite, sel_l - log_z, torch.zeros_like(sel_l))
                nll = -log_p.gather(1, sel_y[:, None]).squeeze(1)
                valid_cnt = finite.float().sum(dim=-1).clamp_min(1.0)
                smooth = -log_p.sum(dim=-1) / valid_cnt
                row_loss = (1.0 - label_smooth) * nll + label_smooth * smooth
            loss_2d = logits_3d.new_zeros((s_cnt, n_max))
            loss_2d[mask_2d] = row_loss
            cnt_s = mask_2d.sum(dim=1)
            has_s = cnt_s > 0
            per_s = torch.where(has_s, loss_2d.sum(dim=1) / cnt_s.clamp_min(1).float(), torch.zeros_like(cnt_s, dtype=torch.float32))
            return per_s.sum() / float(s_cnt)

        # 1. Final row competition (valid detections + unmatched FP rejection cleanly separated)
        assoc_loss = _per_row_ce(logits_pad, assoc_labels, supervised)
        unm_targets = torch.full((s_cnt, n_max), m_max + 1, dtype=torch.long, device=device)
        unmatched_loss = _per_row_ce(logits_pad, unm_targets, unmatched)

        # 2. Coarse Top-K recall supervision (valid + 0.2 * unmatched owned cleanly by loss_coarse)
        coarse_loss = unmatched_coarse_loss = zero
        if c_pad is not None:
            coarse_logits_pad = torch.cat((c_pad, b_eff_coarse_pad[:, :, None], reject_pad), dim=2)
            coarse_valid_loss = _per_row_ce(coarse_logits_pad, assoc_labels, valid)
            unmatched_coarse_loss = _per_row_ce(coarse_logits_pad, unm_targets, unmatched)
            coarse_loss = coarse_valid_loss + 0.2 * unmatched_coarse_loss

        # 3. Birth calibration around 0.0 (balanced pos/neg terms)
        bp_cnt = birth_pos.sum(dim=1)
        bn_cnt = birth_neg.sum(dim=1)
        bp_has = bp_cnt > 0
        bn_has = bn_cnt > 0
        bp_per_s = b_pad.new_zeros((s_cnt,))
        bn_per_s = b_pad.new_zeros((s_cnt,))
        if birth_pos.any():
            bp_2d = b_pad.new_zeros((s_cnt, n_max))
            bp_2d[birth_pos] = F.binary_cross_entropy_with_logits(b_pad[birth_pos], torch.ones_like(b_pad[birth_pos]), reduction="none")
            bp_per_s = torch.where(bp_has, bp_2d.sum(dim=1) / bp_cnt.clamp_min(1).float(), bp_per_s)
        if birth_neg.any():
            bn_2d = b_pad.new_zeros((s_cnt, n_max))
            bn_2d[birth_neg] = F.binary_cross_entropy_with_logits(b_pad[birth_neg], torch.zeros_like(b_pad[birth_neg]), reduction="none")
            bn_per_s = torch.where(bn_has, bn_2d.sum(dim=1) / bn_cnt.clamp_min(1).float(), bn_per_s)
        if bool(self.config.get("BIRTH_BALANCED_TERMS", True)):
            birth_per_s = 0.5 * bp_per_s + 0.5 * bn_per_s
        else:
            n_terms = bp_has.float() + bn_has.float()
            birth_per_s = torch.where(n_terms > 0, (bp_per_s + bn_per_s) / n_terms.clamp_min(1.0), b_pad.new_zeros((s_cnt,)))
        birth_loss = birth_per_s.sum() / float(s_cnt)
        birth_pos_loss = bp_per_s.sum() / float(s_cnt)
        birth_neg_loss = bn_per_s.sum() / float(s_cnt)

        # 4. Miss calibration around 0.0 (covers both competing and isolated tracks)
        if m_tot > 0:
            miss_target_pad = torch.ones((s_cnt, m_max), dtype=torch.float32, device=device)
            if continuing.any():
                c_s, c_d = continuing.nonzero(as_tuple=True)
                c_t = targets[c_s, c_d]
                miss_target_pad[c_s, c_t] = 0.0
            miss_target_flat = miss_target_pad[trk_s, trk_slot]
            miss_rows = F.binary_cross_entropy_with_logits(m_flat, miss_target_flat, reduction="none")
            miss_sum_s = m_flat.new_zeros((s_cnt,)).scatter_add(0, trk_s, miss_rows)
            m_has = trk_counts_t > 0
            miss_loss = torch.where(m_has, miss_sum_s / trk_counts_t.clamp_min(1).float(), m_flat.new_zeros((s_cnt,))).sum() / float(s_cnt)
        else:
            miss_loss = zero

        # 5. Column competition CE (BIDIR_ASSIGN_LOSS)
        use_bidir = bool(self.config.get("BIDIR_ASSIGN_LOSS", True))
        col_assoc_loss = zero
        if use_bidir and m_max > 0 and n_max > 0:
            col_targets = torch.full((s_cnt, m_max), n_max, dtype=torch.long, device=device)
            col_supervised = valid_t & torch.isfinite(a_pad).any(dim=1)
            matched_mask = continuing & supported
            if matched_mask.any():
                ms, md = matched_mask.nonzero(as_tuple=True)
                col_targets[ms, targets[ms, md]] = md
            if missing.any():
                xs, xd = missing.nonzero(as_tuple=True)
                col_supervised[xs, targets[xs, xd]] = False
            if col_supervised.any():
                col_logits_pad = torch.cat((a_pad.transpose(1, 2), m_pad[:, :, None]), dim=2)
                col_rows = F.cross_entropy(col_logits_pad[col_supervised], col_targets[col_supervised], reduction="none")
                col_2d = col_logits_pad.new_zeros((s_cnt, m_max))
                col_2d[col_supervised] = col_rows
                c_cnt = col_supervised.sum(dim=1)
                c_has = c_cnt > 0
                col_assoc_loss = (
                    torch.where(c_has, col_2d.sum(dim=1) / c_cnt.clamp_min(1).float(),
                                torch.zeros_like(c_cnt, dtype=torch.float32)).sum() / float(s_cnt)
                )

        # 6. Motion box regression (SmoothL1 + 1 - GIoU)
        motion_loss = regression = giou = zero
        if motion_targets is not None and m_tot > 0:
            motion_targets = motion_targets.to(device=device, dtype=torch.float32)
            motion_valid = (torch.ones((m_tot,), dtype=torch.bool, device=device) if motion_valid is None
                            else motion_valid.to(device=device, dtype=torch.bool))
            if motion_valid.any():
                mv_s = trk_s[motion_valid]
                boxes = outputs["motion_boxes"].float()[motion_valid]
                target = motion_targets[motion_valid]
                reg_rows = F.smooth_l1_loss(boxes, target, beta=0.05, reduction="none").mean(dim=-1)
                giou_rows = 1.0 - aligned_giou(boxes, target)
                mv_cnt = torch.zeros((s_cnt,), dtype=torch.float32, device=device).scatter_add(
                    0, mv_s, torch.ones_like(reg_rows)
                )
                mv_has = mv_cnt > 0
                reg_s = torch.zeros((s_cnt,), dtype=torch.float32, device=device).scatter_add(0, mv_s, reg_rows)
                giou_s = torch.zeros((s_cnt,), dtype=torch.float32, device=device).scatter_add(0, mv_s, giou_rows)
                regression = torch.where(mv_has, reg_s / mv_cnt.clamp_min(1.0), reg_s.new_zeros((s_cnt,))).sum() / float(s_cnt)
                giou = torch.where(mv_has, giou_s / mv_cnt.clamp_min(1.0), giou_s.new_zeros((s_cnt,))).sum() / float(s_cnt)
                motion_loss = regression + giou

        result = dict(
            loss_assoc=assoc_loss + zero,
            loss_col_assoc=col_assoc_loss + zero,
            loss_coarse=coarse_loss + zero,
            loss_unmatched=unmatched_loss + zero,
            loss_birth=birth_loss + zero,
            loss_miss=miss_loss + zero,
            loss_motion=motion_loss + zero,
        )
        weights = self._loss_weights(use_bidir)
        result["loss_total"] = sum(result["loss_" + key] * w for key, w in weights.items())
        result.update(
            loss_motion_l1=regression.detach(),
            loss_motion_giou=giou.detach(),
            loss_birth_pos=birth_pos_loss.detach(),
            loss_birth_neg=birth_neg_loss.detach(),
            loss_unmatched_final=unmatched_loss.detach(),
            loss_unmatched_coarse=unmatched_coarse_loss.detach(),
            candidate_recall=recalled.float() / candidate_count.clamp_min(1),
            missing_gt_candidates=missing.sum().detach(),
            candidate_recalled=recalled.detach(),
            candidate_count=candidate_count.detach(),
            birth_pos_count=birth_pos.sum().float().detach(),
            birth_pos_logit_sum=(b_pad[birth_pos].detach().sum() if birth_pos.any() else zero.detach()),
            birth_pos_correct=((b_pad[birth_pos].detach() > 0).float().sum() if birth_pos.any() else zero.detach()),
            birth_neg_count=birth_neg.sum().float().detach(),
            birth_neg_logit_sum=(b_pad[birth_neg].detach().sum() if birth_neg.any() else zero.detach()),
            birth_neg_rejected=((b_pad[birth_neg].detach() <= 0).float().sum() if birth_neg.any() else zero.detach()),
        )
        return result

    def compute_qsc_loss(self, model, anchors_by_b, galleries_by_b=None, *, scale: float = 1.0, total_zero=None):
        """Packaged Orth-QSC loss shared identically by Stage A and Stage B (scaled by det_norm_scale)."""
        q_w = float(self.config.get("QUERY_SUPCON_WEIGHT", 0.2))
        if q_w <= 0.0:
            return total_zero, {}
        temp = float(self.config.get("QUERY_SUPCON_TEMP", 0.07))
        project_fn = getattr(model, "project_qsc", None)
        loss_sum = total_zero
        pos_sum = neg_sum = 0.0
        valid_b = anchors_cnt = 0

        for b, (a_embs_l, a_ids_l) in enumerate(anchors_by_b):
            if not a_embs_l:
                continue
            a_raw = torch.cat(a_embs_l, dim=0)
            a_id = torch.cat(a_ids_l, dim=0)
            a_emb = project_fn(a_raw) if project_fn is not None else a_raw
            g_emb = g_id = None
            if galleries_by_b is not None and galleries_by_b[b][0]:
                g_raw = torch.cat(galleries_by_b[b][0], dim=0)
                if project_fn is not None:
                    with torch.no_grad():
                        g_emb = project_fn(g_raw)
                else:
                    g_emb = g_raw
                g_id = torch.cat(galleries_by_b[b][1], dim=0)
            lb, pos_m, neg_m, cnt = query_supcon_loss(a_emb, a_id, gallery_embs=g_emb, gallery_ids=g_id, temperature=temp)
            if cnt > 0:
                loss_sum = lb if loss_sum is None else (loss_sum + lb)
                pos_sum += float(pos_m)
                neg_sum += float(neg_m)
                valid_b += 1
                anchors_cnt += int(cnt)

        if valid_b == 0:
            return total_zero, {}
        q_term = (loss_sum / float(valid_b)) * float(scale)
        stats = {
            "loss_query_supcon": float(q_term.detach()),
            "query_supcon_pos_sim_sum": pos_sum,
            "query_supcon_neg_sim_sum": neg_sum,
            "query_supcon_sim_count": float(valid_b),
            "query_supcon_anchors": float(anchors_cnt),
        }
        return q_w * q_term, stats

    def compute_reid_loss(self, clean_by_b, galleries_by_b=None, fg_bce_losses=None, *, scale: float = 1.0, total_zero=None):
        """Packaged Pure-Visual L3 RoI-ReID SupCon + Foreground Gate BCE loss (strictly clean samples only)."""
        reid_w = float(self.config.get("ROI_REID_LOSS_WEIGHT", 0.2))
        fg_w = float(self.config.get("ROI_REID_FG_BCE_WEIGHT", 0.1))
        temp = float(self.config.get("ROI_REID_TEMP", 0.07))
        aux_total = total_zero
        stats = {}

        if reid_w > 0.0:
            loss_sum = None
            pos_sum = neg_sum = 0.0
            valid_b = 0
            for b, (c_embs_l, c_ids_l) in enumerate(clean_by_b):
                if not c_embs_l:
                    continue
                a_emb = torch.cat(c_embs_l, dim=0)
                a_id = torch.cat(c_ids_l, dim=0)
                g_emb = g_id = None
                if galleries_by_b is not None and galleries_by_b[b][0]:
                    g_emb = torch.cat(galleries_by_b[b][0], dim=0)
                    g_id = torch.cat(galleries_by_b[b][1], dim=0)
                lb, pos_m, neg_m, cnt = query_supcon_loss(a_emb, a_id, gallery_embs=g_emb, gallery_ids=g_id, temperature=temp)
                if cnt > 0:
                    loss_sum = lb if loss_sum is None else (loss_sum + lb)
                    pos_sum += float(pos_m)
                    neg_sum += float(neg_m)
                    valid_b += 1
            if valid_b > 0:
                reid_term = (loss_sum / float(valid_b)) * float(scale)
                aux_total = (reid_w * reid_term) if aux_total is None else (aux_total + reid_w * reid_term)
                stats.update(
                    loss_reid=float(reid_term.detach()),
                    reid_pos_sim_sum=pos_sum,
                    reid_neg_sim_sum=neg_sum,
                    reid_sim_count=float(valid_b),
                )

        if fg_w > 0.0 and fg_bce_losses:
            fg_term = torch.stack(fg_bce_losses).mean() * float(scale)
            aux_total = (fg_w * fg_term) if aux_total is None else (aux_total + fg_w * fg_term)
            stats["loss_fg_bce"] = float(fg_term.detach())

        return aux_total, stats
