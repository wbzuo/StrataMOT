"""StrataMOT identity objectives; GT labels remain strictly outside model forward."""
import torch
from torch import nn
import torch.nn.functional as F
from .losses import aligned_giou


def _masked_ce_loss(logits, targets, label_smoothing=0.0, weights=None):
    """Cross-entropy with label smoothing restricted strictly to finite candidate entries."""
    if label_smoothing <= 0.0:
        if weights is None:
            return F.cross_entropy(logits, targets)
        per_row = F.cross_entropy(logits, targets, reduction="none")
        return (per_row * weights).sum() / weights.sum().clamp_min(1.0)
    finite = torch.isfinite(logits)
    log_z = torch.logsumexp(logits, dim=-1, keepdim=True)
    log_p = torch.where(finite, logits - log_z, torch.zeros_like(logits))
    nll = -log_p.gather(1, targets[:, None]).squeeze(1)
    valid_cnt = finite.float().sum(dim=-1).clamp_min(1.0)
    smooth = -log_p.sum(dim=-1) / valid_cnt
    per_row = (1.0 - label_smoothing) * nll + label_smoothing * smooth
    if weights is None:
        return per_row.mean()
    return (per_row * weights).sum() / weights.sum().clamp_min(1.0)


class StrataMOTCriterion(nn.Module):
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
        a = outputs["assoc_logits"].float()
        b, m = outputs["birth_logits"].float(), outputs["miss_logits"].float()
        device = a.device
        det_ids = torch.as_tensor(det_ids, dtype=torch.long, device=device)
        track_gt_ids = torch.as_tensor(track_gt_ids, dtype=torch.long, device=device)
        if det_ids.shape != (a.shape[0],) or track_gt_ids.shape != (a.shape[1],):
            raise ValueError("Identity labels must align with detection and memory slots")

        zero = b.sum() * 0 + m.sum() * 0 + a[torch.isfinite(a)].sum() * 0
        for key in ("motion_boxes", "motion_log_variance"):
            if key in outputs:
                tensor = outputs[key].float()
                zero = zero + tensor[torch.isfinite(tensor)].sum() * 0

        valid = det_ids >= 0
        targets = torch.full_like(det_ids, -1)
        if len(track_gt_ids):
            same_id = (det_ids[:, None] == track_gt_ids[None, :]) & valid[:, None]
            priority = same_id.long() + (same_id & torch.isfinite(a)).long()
            rank, owner = priority.max(dim=1)
            targets = torch.where(rank > 0, owner, targets)

        continuing = valid & (targets >= 0)
        j = continuing.nonzero(as_tuple=True)[0]
        supported = torch.ones_like(valid)
        if len(j):
            supported[j] = torch.isfinite(a[j, targets[j]])
        missing = continuing & ~supported
        if missing.any() and not allow_missing_targets:
            raise ValueError("Training candidates dropped a GT identity: inject forced_pairs before decoding")

        supervised = valid & supported
        labels = torch.where(targets >= 0, targets, a.shape[1])
        reject = torch.zeros_like(b[:, None])
        natural = outputs.get("natural_candidate_mask", torch.isfinite(a))
        recalled = natural[j, targets[j]].sum() if len(j) else zero.detach()
        candidate_count = continuing.sum()

        birth_align_score = bool(self.config.get("BIRTH_ALIGN_SCORE", True))
        birth_cap_std = float(self.config.get("BIRTH_LOGIT_CAP", 0.0))
        birth_cap_w = float(self.config.get("BIRTH_CAP_WEIGHT", 0.0))
        min_birth_score = float(self.config.get("NEWBORN_THRESH", 0.6))
        strict_birth = bool(self.config.get("MOTIP_PROTOCOL", True))
        can_birth = torch.ones_like(valid)
        if birth_align_score and det_scores is not None:
            ds = torch.as_tensor(det_scores, dtype=torch.float32, device=device)
            if ds.shape != (a.shape[0],):
                raise ValueError("det_scores must align with detections")
            can_birth = ds > min_birth_score if strict_birth else ds >= min_birth_score
        birth_pos = supervised & (targets < 0) & can_birth
        unmatched = ~valid
        birth_neg = unmatched & can_birth

        b_eff = torch.where(can_birth, b, b.new_full((), -1e4)) if birth_align_score else b
        logits = torch.cat((a, b_eff[:, None], reject), dim=1)
        assoc_labels = (torch.where((targets < 0) & ~can_birth, a.shape[1] + 1, labels)
                        if birth_align_score else labels)
        label_smooth = float(self.config.get("ASSOC_LABEL_SMOOTHING", 0.0))
        crowd_w = float(self.config.get("CROWD_ASSOC_WEIGHT", 1.0))
        crowd_iou = float(self.config.get("CROWD_ASSOC_IOU", 0.30))
        row_weights = None
        if crowd_w > 1.0 and det_boxes is not None and supervised.any() and len(det_boxes) >= 2:
            from models.stratamot.appearance import pairwise_box_iou
            iou_m = pairwise_box_iou(det_boxes.detach().float())
            iou_m.fill_diagonal_(0.0)
            crowded = (targets >= 0) & (iou_m.amax(dim=1) >= crowd_iou)
            sup_crowd = crowded[supervised]
            row_weights = torch.where(
                sup_crowd,
                torch.full((len(sup_crowd),), crowd_w, device=device, dtype=torch.float32),
                torch.ones((len(sup_crowd),), device=device, dtype=torch.float32),
            )
        assoc_loss = (
            _masked_ce_loss(logits[supervised], assoc_labels[supervised],
                            label_smoothing=label_smooth, weights=row_weights)
            if supervised.any() else zero
        )

        coarse_loss = zero
        if "coarse_logits" in outputs and valid.any():
            coarse_loss = _masked_ce_loss(
                torch.cat((outputs["coarse_logits"].float(), b_eff[:, None], reject), 1)[valid],
                assoc_labels[valid],
                label_smoothing=label_smooth,
            )

        unmatched_loss = unmatched_final_loss = unmatched_coarse_loss = zero
        if unmatched.any():
            unmatched_target = torch.full((int(unmatched.sum()),), a.shape[1] + 1, dtype=torch.long, device=device)
            unmatched_loss = unmatched_final_loss = F.cross_entropy(logits[unmatched], unmatched_target)
            if "coarse_logits" in outputs:
                coarse_unmatched = outputs["coarse_logits"].float()[unmatched]
                unmatched_coarse_loss = F.cross_entropy(
                    torch.cat((coarse_unmatched, b_eff[unmatched, None], reject[unmatched]), dim=1),
                    unmatched_target,
                )
                unmatched_loss = unmatched_final_loss + 0.1 * unmatched_coarse_loss

        birth_loss_terms = []
        birth_pos_loss = birth_neg_loss = zero
        if birth_pos.any():
            birth_pos_loss = F.binary_cross_entropy_with_logits(b[birth_pos], torch.ones_like(b[birth_pos]))
            birth_loss_terms.append(birth_pos_loss)
        if birth_neg.any():
            birth_neg_loss = F.binary_cross_entropy_with_logits(b[birth_neg], torch.zeros_like(b[birth_neg]))
            birth_loss_terms.append(birth_neg_loss)
        if bool(self.config.get("BIRTH_BALANCED_TERMS", False)):
            birth_loss = 0.5 * birth_pos_loss + 0.5 * birth_neg_loss
        else:
            birth_loss = sum(birth_loss_terms) / len(birth_loss_terms) if birth_loss_terms else zero

        miss_target = torch.ones_like(m)
        miss_target[targets[j]] = 0
        miss_loss = F.binary_cross_entropy_with_logits(m, miss_target) if len(m) else zero

        use_bidir = bool(self.config.get("BIDIR_ASSIGN_LOSS", True))
        col_assoc_loss = zero
        num_det, num_trk = a.shape
        if use_bidir and num_trk > 0 and num_det > 0:
            col_targets = torch.full((num_trk,), num_det, dtype=torch.long, device=device)
            col_supervised = torch.isfinite(a).any(dim=0)
            matched = j[supported[j]]
            col_targets[targets[matched]] = matched
            col_supervised[targets[missing]] = False
            if col_supervised.any():
                col_logits = torch.cat((a.T, m[:, None]), dim=1)
                col_assoc_loss = F.cross_entropy(col_logits[col_supervised], col_targets[col_supervised])

        motion_loss = regression = giou = zero
        if motion_targets is not None:
            motion_targets = motion_targets.to(device=device, dtype=torch.float32)
            motion_valid = (torch.ones(len(m), dtype=torch.bool, device=device) if motion_valid is None
                            else motion_valid.to(device=device, dtype=torch.bool))
            if motion_targets.shape != (len(m), 4) or motion_valid.shape != (len(m),):
                raise ValueError("Motion targets must align with memory slots")
            if motion_valid.any():
                boxes = outputs["motion_boxes"].float()[motion_valid]
                target = motion_targets[motion_valid]
                regression = F.smooth_l1_loss(boxes, target, beta=0.05)
                giou = (1 - aligned_giou(boxes, target)).mean()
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
        birth_cap_loss = (
            birth_cap_w * F.relu(b.abs() - birth_cap_std).square().mean()
            if (len(b) and birth_cap_std > 0.0 and birth_cap_w > 0.0)
            else zero
        )
        result["loss_total"] = sum(result["loss_" + key] * w for key, w in weights.items()) + birth_cap_loss
        result["loss_birth_cap"] = birth_cap_loss.detach()
        result.update(
            loss_motion_l1=regression.detach(),
            loss_motion_giou=giou.detach(),
            loss_birth_pos=birth_pos_loss.detach(),
            loss_birth_neg=birth_neg_loss.detach(),
            loss_unmatched_final=unmatched_final_loss.detach(),
            loss_unmatched_coarse=unmatched_coarse_loss.detach(),
            candidate_recall=recalled.float() / candidate_count.clamp_min(1),
            missing_gt_candidates=missing.sum().detach(),
            candidate_recalled=recalled.detach(),
            candidate_count=candidate_count.detach(),
            birth_pos_count=birth_pos.sum().float().detach(),
            birth_pos_logit_sum=(b[birth_pos].detach().sum() if birth_pos.any() else zero.detach()),
            birth_pos_correct=((b[birth_pos].detach() > 0).float().sum() if birth_pos.any() else zero.detach()),
            birth_neg_count=birth_neg.sum().float().detach(),
            birth_neg_logit_sum=(b[birth_neg].detach().sum() if birth_neg.any() else zero.detach()),
            birth_neg_rejected=((b[birth_neg].detach() <= 0).float().sum() if birth_neg.any() else zero.detach()),
        )
        return result

    def forward_batched(self, outputs, det_ids, track_gt_ids, det_counts, track_counts,
                        motion_targets=None, motion_valid=None, allow_missing_targets=False,
                        det_scores=None):
        """Vectorized O(S * N_max * M_max) equivalent of averaging StrataMOTCriterion over S streams.

        Supports standard CE/BCE + bidirectional column competition (BIDIR_ASSIGN_LOSS) + score-aligned births.
        """
        if float(self.config.get("CROWD_ASSOC_WEIGHT", 1.0)) > 1.0:
            raise ValueError("forward_batched does not support CROWD_ASSOC_WEIGHT > 1.0")

        a_pad = outputs["assoc_pad"].float()
        c_pad = outputs["coarse_pad"].float()
        nat_pad = outputs["natural_pad"]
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
        for key in ("motion_boxes", "motion_log_variance"):
            if key in outputs:
                tensor = outputs[key].float()
                zero = zero + tensor[torch.isfinite(tensor)].sum() * 0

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
        birth_cap_std = float(self.config.get("BIRTH_LOGIT_CAP", 0.0))
        birth_cap_w = float(self.config.get("BIRTH_CAP_WEIGHT", 0.0))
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
        reject_pad = torch.zeros((s_cnt, n_max, 1), dtype=torch.float32, device=device)
        logits_pad = torch.cat((a_pad, b_eff_pad[:, :, None], reject_pad), dim=2)
        coarse_logits_pad = torch.cat((c_pad, b_eff_pad[:, :, None], reject_pad), dim=2)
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

        assoc_loss = _per_row_ce(logits_pad, assoc_labels, supervised)
        coarse_loss = _per_row_ce(coarse_logits_pad, assoc_labels, valid)

        unm_targets = torch.full((s_cnt, n_max), m_max + 1, dtype=torch.long, device=device)
        if unmatched.any():
            u_final_rows = F.cross_entropy(logits_pad[unmatched], unm_targets[unmatched], reduction="none")
            u_final_2d = logits_pad.new_zeros((s_cnt, n_max))
            u_final_2d[unmatched] = u_final_rows
            u_cnt = unmatched.sum(dim=1)
            u_has = u_cnt > 0
            unmatched_final_loss = (
                torch.where(u_has, u_final_2d.sum(dim=1) / u_cnt.clamp_min(1).float(),
                            torch.zeros_like(u_cnt, dtype=torch.float32)).sum() / float(s_cnt)
            )
            u_coarse_rows = F.cross_entropy(coarse_logits_pad[unmatched], unm_targets[unmatched], reduction="none")
            u_coarse_2d = coarse_logits_pad.new_zeros((s_cnt, n_max))
            u_coarse_2d[unmatched] = u_coarse_rows
            unmatched_coarse_loss = (
                torch.where(u_has, u_coarse_2d.sum(dim=1) / u_cnt.clamp_min(1).float(),
                            torch.zeros_like(u_cnt, dtype=torch.float32)).sum() / float(s_cnt)
            )
            unmatched_loss = unmatched_final_loss + 0.1 * unmatched_coarse_loss
        else:
            unmatched_loss = unmatched_final_loss = unmatched_coarse_loss = zero

        # Birth BCE: exact per-stream mean of pos/neg terms matching forward().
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
        if bool(self.config.get("BIRTH_BALANCED_TERMS", False)):
            birth_per_s = 0.5 * bp_per_s + 0.5 * bn_per_s
        else:
            n_terms = bp_has.float() + bn_has.float()
            birth_per_s = torch.where(n_terms > 0, (bp_per_s + bn_per_s) / n_terms.clamp_min(1.0), b_pad.new_zeros((s_cnt,)))
        birth_loss = birth_per_s.sum() / float(s_cnt)
        birth_pos_loss = bp_per_s.sum() / float(s_cnt)
        birth_neg_loss = bn_per_s.sum() / float(s_cnt)

        # Miss BCE: exact per-stream mean over tracks.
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

        # Column competition CE (BIDIR_ASSIGN_LOSS): exact vectorized equivalent of forward().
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

        # Motion loss: exact per-stream mean over motion_valid tracks.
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

        birth_cap_loss = zero
        if n_tot > 0 and birth_cap_std > 0.0 and birth_cap_w > 0.0:
            cap_rows = F.relu(b_flat.abs() - birth_cap_std).square()
            cap_sum_s = b_flat.new_zeros((s_cnt,)).scatter_add(0, det_s, cap_rows)
            d_has = det_counts_t > 0
            birth_cap_loss = birth_cap_w * (
                torch.where(d_has, cap_sum_s / det_counts_t.clamp_min(1).float(), b_flat.new_zeros((s_cnt,))).sum() / float(s_cnt)
            )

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
        result["loss_total"] = sum(result["loss_" + key] * w for key, w in weights.items()) + birth_cap_loss
        result["loss_birth_cap"] = birth_cap_loss.detach()
        result.update(
            loss_motion_l1=regression.detach(),
            loss_motion_giou=giou.detach(),
            loss_birth_pos=birth_pos_loss.detach(),
            loss_birth_neg=birth_neg_loss.detach(),
            loss_unmatched_final=unmatched_final_loss.detach(),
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


def query_supcon_loss(anchor_embs, anchor_ids, gallery_embs=None, gallery_ids=None, temperature=0.07):
    """Cross-frame SupCon with anchors restricted to the current grad window and detached gallery keys."""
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
    """Supervised contrastive InfoNCE loss over GT-matched detections."""
    return query_supcon_loss(embeddings, gt_ids, temperature=temperature)
