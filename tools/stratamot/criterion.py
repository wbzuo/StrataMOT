"""RIDE identity objectives; GT labels remain strictly outside model forward."""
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


def _pm_sinkhorn(tilde_a, iters=15, tau=1.0):
    """Exact log-domain Entropic Partial Matching on the bipartite partial-matching polytope M(N, M).

    Solves max_{P in M(N, M)} <P, tilde_a> + tau * H(P) where:
        sum_i P[j, i] + P_unm[j] = 1  for every detection j
        sum_j P[j, i] + P_miss[i] = 1 for every track i
    Uses detached asymptotic 1-to-1 fixed-point warm-start beta_0 = 0.5 * log(1 + sum_j exp(s_{ji}))
    to eliminate the O(log((K+1)/K)) cold-start floor on sharp logits, and concatenates the zero
    unmatched/miss slot inside logsumexp for exact zero gradients on all -inf entries.
    """
    n, m = tilde_a.shape
    device = tilde_a.device
    s = tilde_a.float() / float(tau)
    if n == 0 or m == 0:
        return (
            s.new_empty((n, m)),
            torch.zeros(n, device=device, dtype=torch.float32),
            torch.zeros(m, device=device, dtype=torch.float32),
        )
    finite = torch.isfinite(s)
    neg_inf = torch.full_like(s, -float("inf"))
    s_clean = torch.where(finite, s, torch.zeros_like(s))
    zn = torch.zeros((n, 1), device=device, dtype=torch.float32)
    zm = torch.zeros((1, m), device=device, dtype=torch.float32)
    with torch.no_grad():
        col0 = torch.where(finite, s_clean, neg_inf)
        beta = 0.5 * torch.logsumexp(torch.cat((col0, zm), dim=0), dim=0)
    alpha = torch.zeros(n, device=device, dtype=torch.float32)
    for _ in range(int(iters)):
        row_in = torch.where(finite, s_clean - beta[None, :], neg_inf)
        alpha = torch.logsumexp(torch.cat((row_in, zn), dim=1), dim=1)
        col_in = torch.where(finite, s_clean - alpha[:, None], neg_inf)
        beta = torch.logsumexp(torch.cat((col_in, zm), dim=0), dim=0)
    log_p = torch.where(finite, s_clean - alpha[:, None] - beta[None, :], neg_inf)
    return log_p, -alpha, -beta


class RIDECriterion(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = dict(config or {})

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

        birth_align_score = bool(self.config.get("RIDE_BIRTH_ALIGN_SCORE", False))
        birth_cap_std = float(self.config.get("RIDE_BIRTH_LOGIT_CAP", 0.0))
        birth_cap_w = float(self.config.get("RIDE_BIRTH_CAP_WEIGHT", 0.0))
        min_birth_score = float(self.config.get("NEWBORN_THRESH", 0.6))
        can_birth = torch.ones_like(valid)
        if birth_align_score and det_scores is not None:
            ds = torch.as_tensor(det_scores, dtype=torch.float32, device=device)
            if ds.shape != (a.shape[0],):
                raise ValueError("det_scores must align with detections")
            can_birth = ds > min_birth_score if self.config.get("RIDE_MOTIP_PROTOCOL") else ds >= min_birth_score
        birth_pos = supervised & (targets < 0) & can_birth
        unmatched = ~valid
        birth_neg = unmatched & can_birth
        use_pm_sinkhorn = bool(self.config.get("RIDE_PM_SINKHORN_LOSS", False))

        if use_pm_sinkhorn:
            iters = int(self.config.get("RIDE_PM_SINKHORN_ITERS", 15))
            tau = float(self.config.get("RIDE_PM_SINKHORN_TAU", 1.0))
            gauge_w = float(self.config.get("RIDE_PM_SINKHORN_GAUGE_WEIGHT", 0.02))
            sp_beta = float(self.config.get("RIDE_PM_SINKHORN_SOFTPLUS_BETA", 4.0))
            birth_cap = float(self.config.get("RIDE_PM_SINKHORN_BIRTH_CAP", 3.0))
            u = F.softplus(b, beta=sp_beta)
            finite_a = torch.isfinite(a)
            a_safe = torch.where(finite_a, a, torch.zeros_like(a))
            tilde_a = torch.where(finite_a, a_safe - u[:, None] - m[None, :], torch.full_like(a, -float("inf")))
            log_p, log_pu, log_pm = _pm_sinkhorn(tilde_a, iters=iters, tau=tau)

            matched_j = j[supported[j]]
            matched_i = targets[matched_j]
            n_det_pos = max(int(len(matched_j) + birth_pos.sum().item()), 1)
            n_det_all = max(int(len(matched_j) + birth_pos.sum().item() + unmatched.sum().item()), 1)
            n_trk = max(len(m), 1)

            match_nll = (-log_p[matched_j, matched_i]).sum() if len(matched_j) else zero
            birth_nll = (-(log_pu[birth_pos] + F.logsigmoid(b[birth_pos]))).sum() if birth_pos.any() else zero
            birth_gauge = (gauge_w * F.relu(b.abs() - birth_cap).square().mean()
                           if (len(b) and birth_cap > 0.0 and gauge_w > 0.0) else zero)
            assoc_loss = (match_nll + birth_nll) / float(n_det_pos) + birth_gauge

            unmatched_final_loss = (
                (-(log_pu[unmatched] + F.logsigmoid(-b[unmatched]))).sum() / float(n_det_all)
                if unmatched.any() else zero
            )
            unmatched_coarse_loss = zero
            if "coarse_logits" in outputs and unmatched.any():
                unmatched_target = torch.full((int(unmatched.sum()),), a.shape[1] + 1, dtype=torch.long, device=device)
                unmatched_coarse_loss = F.cross_entropy(
                    torch.cat((outputs["coarse_logits"].float()[unmatched], b.detach()[unmatched, None], reject[unmatched]), dim=1),
                    unmatched_target,
                )
            unmatched_loss = unmatched_final_loss + 0.1 * unmatched_coarse_loss

            miss_mask = torch.ones(len(m), dtype=torch.bool, device=device)
            if len(matched_i):
                miss_mask[matched_i] = False
            if missing.any():
                miss_mask[targets[missing]] = False
            miss_nll = (-log_pm[miss_mask]).sum() / float(n_trk) if miss_mask.any() else zero
            # Lock the global additive shift gauge (mean(m) -> 0) without crushing per-track m_i variance.
            miss_gauge = gauge_w * (m.mean().square() + 0.05 * m.square().mean()) if len(m) else zero
            miss_loss = miss_nll + miss_gauge

            coarse_loss = zero
            if "coarse_logits" in outputs and valid.any():
                coarse_loss = F.cross_entropy(
                    torch.cat((outputs["coarse_logits"].float(), b.detach()[:, None], reject), 1)[valid],
                    labels[valid],
                )
            birth_pos_loss = (F.binary_cross_entropy_with_logits(b[birth_pos], torch.ones_like(b[birth_pos])).detach()
                              if birth_pos.any() else zero.detach())
            birth_neg_loss = (F.binary_cross_entropy_with_logits(b[birth_neg], torch.zeros_like(b[birth_neg])).detach()
                              if birth_neg.any() else zero.detach())
            birth_loss = zero
            col_assoc_loss = zero
            use_bidir = False
        else:
            b_eff = torch.where(can_birth, b, b.new_full((), -1e4)) if birth_align_score else b
            logits = torch.cat((a, b_eff[:, None], reject), dim=1)
            assoc_labels = (torch.where((targets < 0) & ~can_birth, a.shape[1] + 1, labels)
                            if birth_align_score else labels)
            label_smooth = float(self.config.get("RIDE_ASSOC_LABEL_SMOOTHING", 0.0))
            crowd_w = float(self.config.get("RIDE_CROWD_ASSOC_WEIGHT", 1.0))
            crowd_iou = float(self.config.get("RIDE_CROWD_ASSOC_IOU", 0.30))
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
            if bool(self.config.get("RIDE_BIRTH_BALANCED_TERMS", False)):
                # Fixed 0.5/0.5 weighting prevents doubling birth_pos when birth_neg is empty.
                birth_loss = 0.5 * birth_pos_loss + 0.5 * birth_neg_loss
            else:
                birth_loss = sum(birth_loss_terms) / len(birth_loss_terms) if birth_loss_terms else zero

            miss_target = torch.ones_like(m)
            miss_target[targets[j]] = 0
            miss_loss = F.binary_cross_entropy_with_logits(m, miss_target) if len(m) else zero

            use_bidir = bool(self.config.get("RIDE_BIDIR_ASSIGN_LOSS", False))
            col_assoc_loss = zero
            num_det, num_trk = a.shape
            if use_bidir and num_trk > 0 and num_det > 0:
                col_targets = torch.full((num_trk,), num_det, dtype=torch.long, device=device)
                # Miss-only columns have no competition. Keep their BCE supervision
                # without diluting the mean CE for tracks with candidate detections.
                col_supervised = torch.isfinite(a).any(dim=0)
                matched = j[supported[j]]
                col_targets[targets[matched]] = matched
                col_supervised[targets[missing]] = False
                if col_supervised.any():
                    col_logits = torch.cat((a.T, m[:, None]), dim=1)
                    col_assoc_loss = F.cross_entropy(col_logits[col_supervised], col_targets[col_supervised])

        rel_loss, rel_correct, rel_count = zero, zero.detach(), 0

        motion_loss = regression = giou = nll = zero
        if motion_targets is not None:
            motion_targets = motion_targets.to(device=device, dtype=torch.float32)
            motion_valid = (torch.ones(len(m), dtype=torch.bool, device=device) if motion_valid is None
                            else motion_valid.to(device=device, dtype=torch.bool))
            if motion_targets.shape != (len(m), 4) or motion_valid.shape != (len(m),):
                raise ValueError("Motion targets must align with memory slots")
            if motion_valid.any():
                boxes = outputs["motion_boxes"].float()[motion_valid]
                lv_min = float(self.config.get("RIDE_MOTION_LOGVAR_MIN", -10.0))
                log_var = outputs["motion_log_variance"].float()[motion_valid].clamp(lv_min, 4.0)
                target = motion_targets[motion_valid]
                regression = F.smooth_l1_loss(boxes, target, beta=0.05)
                giou = (1 - aligned_giou(boxes, target)).mean()
                nll = 0.5 * (log_var + (boxes - target).square() * (-log_var).exp()).mean()
                motion_loss = regression + giou + float(self.config.get("RIDE_MOTION_NLL_WEIGHT", 0.0)) * nll

        result = dict(
            loss_assoc=assoc_loss + zero,
            loss_col_assoc=col_assoc_loss + zero,
            loss_coarse=coarse_loss + zero,
            loss_unmatched=unmatched_loss + zero,
            loss_birth=birth_loss + zero,
            loss_rel=rel_loss + zero,
            loss_miss=miss_loss + zero,
            loss_motion=motion_loss + zero,
        )
        col_w = 0.5 if use_bidir else 0.0
        defaults = dict(assoc=1.0, col_assoc=col_w, coarse=0.1, unmatched=0.2, birth=0.2, rel=0.2, miss=0.1, motion=0.1)
        birth_cap_loss = (
            birth_cap_w * F.relu(b.abs() - birth_cap_std).square().mean()
            if (not use_pm_sinkhorn and len(b) and birth_cap_std > 0.0 and birth_cap_w > 0.0)
            else zero
        )
        result["loss_total"] = sum(
            result["loss_" + key] * float(self.config.get("RIDE_" + key.upper() + "_LOSS_WEIGHT", w))
            for key, w in defaults.items()
        ) + birth_cap_loss
        result["loss_birth_cap"] = birth_cap_loss.detach()
        result.update(
            loss_motion_l1=regression.detach(),
            loss_motion_giou=giou.detach(),
            loss_motion_nll=nll.detach(),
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
            relation_accuracy=rel_correct / max(1, rel_count),
            relation_count=b.new_tensor(rel_count),
        )
        return result

    def forward_batched(self, outputs, det_ids, track_gt_ids, det_counts, track_counts,
                        motion_targets=None, motion_valid=None, allow_missing_targets=False,
                        det_scores=None):
        """Vectorized O(S * N_max * M_max) equivalent of averaging RIDECriterion over S streams.

        Eliminates S sequential Python criterion calls and autograd subgraphs in MOTIP-aligned
        parallel training while matching per-stream RIDECriterion mathematically.
        """
        if (bool(self.config.get("RIDE_PM_SINKHORN_LOSS", False))
                or bool(self.config.get("RIDE_BIDIR_ASSIGN_LOSS", False))
                or float(self.config.get("RIDE_CROWD_ASSOC_WEIGHT", 1.0)) > 1.0):
            raise ValueError("forward_batched supports standard CE/BCE RIDECriterion mode only")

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
        if n_tot:
            det_ids_pad[det_s, det_slot] = det_ids
            b_pad[det_s, det_slot] = b_flat
        if m_tot:
            trk_gt_pad[trk_s, trk_slot] = track_gt_ids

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

        birth_align_score = bool(self.config.get("RIDE_BIRTH_ALIGN_SCORE", False))
        birth_cap_std = float(self.config.get("RIDE_BIRTH_LOGIT_CAP", 0.0))
        birth_cap_w = float(self.config.get("RIDE_BIRTH_CAP_WEIGHT", 0.0))
        min_birth_score = float(self.config.get("NEWBORN_THRESH", 0.6))
        can_birth = valid_d.clone()
        if birth_align_score and det_scores is not None and n_tot:
            ds_pad = torch.zeros((s_cnt, n_max), dtype=torch.float32, device=device)
            ds_pad[det_s, det_slot] = torch.as_tensor(det_scores, dtype=torch.float32, device=device)
            eligible = ds_pad > min_birth_score if self.config.get("RIDE_MOTIP_PROTOCOL") else ds_pad >= min_birth_score
            can_birth = valid_d & eligible
        birth_pos = supervised & (targets < 0) & can_birth
        unmatched = valid_d & ~valid
        birth_neg = unmatched & can_birth

        b_eff_pad = torch.where(can_birth, b_pad, b_pad.new_full((), -1e4)) if birth_align_score else b_pad
        reject_pad = torch.zeros((s_cnt, n_max, 1), dtype=torch.float32, device=device)
        logits_pad = torch.cat((a_pad, b_eff_pad[:, :, None], reject_pad), dim=2)
        coarse_logits_pad = torch.cat((c_pad, b_eff_pad[:, :, None], reject_pad), dim=2)
        assoc_labels = torch.where((targets < 0) & ~can_birth, m_max + 1, labels) if birth_align_score else labels
        label_smooth = float(self.config.get("RIDE_ASSOC_LABEL_SMOOTHING", 0.0))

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
            # Unmatched CE never uses label smoothing in RIDECriterion.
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

        # Birth BCE: exact per-stream mean of pos/neg terms matching RIDECriterion.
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
        if bool(self.config.get("RIDE_BIRTH_BALANCED_TERMS", False)):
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

        # Motion loss: exact per-stream mean over motion_valid tracks.
        motion_loss = regression = giou = nll = zero
        if motion_targets is not None and m_tot > 0:
            motion_targets = motion_targets.to(device=device, dtype=torch.float32)
            motion_valid = (torch.ones((m_tot,), dtype=torch.bool, device=device) if motion_valid is None
                            else motion_valid.to(device=device, dtype=torch.bool))
            if motion_valid.any():
                mv_s = trk_s[motion_valid]
                boxes = outputs["motion_boxes"].float()[motion_valid]
                lv_min = float(self.config.get("RIDE_MOTION_LOGVAR_MIN", -10.0))
                log_var = outputs["motion_log_variance"].float()[motion_valid].clamp(lv_min, 4.0)
                target = motion_targets[motion_valid]
                reg_rows = F.smooth_l1_loss(boxes, target, beta=0.05, reduction="none").mean(dim=-1)
                giou_rows = 1.0 - aligned_giou(boxes, target)
                nll_rows = 0.5 * (log_var + (boxes - target).square() * (-log_var).exp()).mean(dim=-1)
                mv_cnt = torch.zeros((s_cnt,), dtype=torch.float32, device=device).scatter_add(
                    0, mv_s, torch.ones_like(reg_rows)
                )
                mv_has = mv_cnt > 0
                reg_s = torch.zeros((s_cnt,), dtype=torch.float32, device=device).scatter_add(0, mv_s, reg_rows)
                giou_s = torch.zeros((s_cnt,), dtype=torch.float32, device=device).scatter_add(0, mv_s, giou_rows)
                nll_s = torch.zeros((s_cnt,), dtype=torch.float32, device=device).scatter_add(0, mv_s, nll_rows)
                regression = torch.where(mv_has, reg_s / mv_cnt.clamp_min(1.0), reg_s.new_zeros((s_cnt,))).sum() / float(s_cnt)
                giou = torch.where(mv_has, giou_s / mv_cnt.clamp_min(1.0), giou_s.new_zeros((s_cnt,))).sum() / float(s_cnt)
                nll = torch.where(mv_has, nll_s / mv_cnt.clamp_min(1.0), nll_s.new_zeros((s_cnt,))).sum() / float(s_cnt)
                motion_loss = regression + giou + float(self.config.get("RIDE_MOTION_NLL_WEIGHT", 0.0)) * nll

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
            loss_col_assoc=zero,
            loss_coarse=coarse_loss + zero,
            loss_unmatched=unmatched_loss + zero,
            loss_birth=birth_loss + zero,
            loss_rel=zero,
            loss_miss=miss_loss + zero,
            loss_motion=motion_loss + zero,
        )
        defaults = dict(assoc=1.0, col_assoc=0.0, coarse=0.1, unmatched=0.2, birth=0.2, rel=0.2, miss=0.1, motion=0.1)
        result["loss_total"] = sum(
            result["loss_" + key] * float(self.config.get("RIDE_" + key.upper() + "_LOSS_WEIGHT", w))
            for key, w in defaults.items()
        ) + birth_cap_loss
        result["loss_birth_cap"] = birth_cap_loss.detach()
        result.update(
            loss_motion_l1=regression.detach(),
            loss_motion_giou=giou.detach(),
            loss_motion_nll=nll.detach(),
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
            relation_accuracy=zero.detach(),
            relation_count=b_flat.new_tensor(0),
        )
        return result


def query_supcon_loss(anchor_embs, anchor_ids, gallery_embs=None, gallery_ids=None, temperature=0.07):
    """Cross-frame SupCon with anchors restricted to the current grad window and detached gallery keys.

    Reduces identically to roi_reid_contrastive_loss() when gallery_embs is None.
    """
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
