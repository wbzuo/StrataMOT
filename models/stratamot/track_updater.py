"""Write only accepted real observations after the current frame is decoded."""
import torch
import torch.nn.functional as F
from .appearance import pairwise_box_iou
from .assignment import StructuredAssignment
from .track_memory import TrackRecord, append_observations


def _batch_edge_margins(assoc_logits, birth_logits, match_j, match_i,
                        det_scores=None, min_birth_score=0.0, *, validated=False, strict_birth=False):
    """Vectorized GPU computation of tanh-scaled row/col margins for matched pairs."""
    k = len(match_j)
    device = match_j.device
    if k == 0 or assoc_logits is None:
        return torch.zeros(k, dtype=torch.float32, device=device), torch.zeros(k, dtype=torch.float32, device=device)
    n, m = assoc_logits.shape
    if not validated:
        valid = (match_j < n) & (match_i < m)
        if not valid.all():
            return torch.zeros(k, dtype=torch.float32, device=device), torch.zeros(k, dtype=torch.float32, device=device)

    scores = assoc_logits[match_j, match_i]
    finite_scores = torch.isfinite(scores)

    rows = assoc_logits[match_j].clone()
    rows[torch.arange(k, device=device), match_i] = -torch.inf
    alt_row = rows.amax(dim=1)
    alt_row = torch.where(torch.isfinite(alt_row), alt_row, torch.zeros_like(alt_row))
    if birth_logits is not None and len(birth_logits) == n:
        b = birth_logits[match_j]
        b = torch.where(torch.isfinite(b), b, torch.zeros_like(b))
        # Match StructuredAssignment: detections below min_birth_score cannot birth (compete only with reject=0).
        if det_scores is not None and len(det_scores) == n and float(min_birth_score) > 0.0:
            ds = det_scores.detach().to(device=device, dtype=torch.float32)[match_j]
            eligible = ds > min_birth_score if strict_birth else ds >= min_birth_score
            b = torch.where(eligible, b, torch.zeros_like(b))
        alt_row = torch.maximum(alt_row, b)
    alt_row = alt_row.clamp_min(0.0)
    row_m = torch.where(finite_scores, torch.tanh((scores - alt_row) * 0.5), torch.zeros_like(scores))

    cols = assoc_logits[:, match_i].T.clone()
    cols[torch.arange(k, device=device), match_j] = -torch.inf
    alt_col = cols.amax(dim=1)
    alt_col = torch.where(torch.isfinite(alt_col), alt_col, torch.zeros_like(alt_col))
    col_m = torch.where(finite_scores, torch.tanh((scores - alt_col) * 0.5), torch.zeros_like(scores))
    return row_m, col_m


class TrackUpdater:
    def __init__(self, min_birth_score=0.6, *, bootstrap_empty=False, velocity_ema=1.0,
                 reid_ema_min=0.01, dual_softmax=False, velocity_jump_gate=False, reject_bias=0.0,
                 strict_birth=False, protocol="hungarian", id_thresh=0.2):
        if not 0 <= min_birth_score <= 1:
            raise ValueError("min_birth_score must be a probability")
        if not 0 < velocity_ema <= 1:
            raise ValueError("velocity_ema must be in (0, 1]")
        self.min_birth_score = float(min_birth_score)
        self.strict_birth = strict_birth
        self.velocity_ema = float(velocity_ema)
        self.velocity_jump_gate = bool(velocity_jump_gate)
        self.reid_ema_min = float(reid_ema_min)
        self.reject_bias = float(reject_bias)
        self.assignment = StructuredAssignment(min_birth_score=self.min_birth_score,
                                               bootstrap_empty=bootstrap_empty,
                                               dual_softmax=dual_softmax,
                                               reject_bias=self.reject_bias, strict_birth=strict_birth,
                                               protocol=protocol, id_thresh=id_thresh)

    def _matched_velocities(self, records, boxes, gaps, write_alpha, motion_jump):
        """Batch equal scalar updates, preserving first-observation and gated EMA semantics."""
        alphas = [self.velocity_ema] * len(records)
        if self.velocity_ema < 1.0:
            if write_alpha is not None:
                alphas = [self.velocity_ema * a for a in write_alpha.detach().flatten().tolist()]
            elif self.velocity_jump_gate:
                alphas = [self.velocity_ema * (1.0 - jump) ** 2 for jump in motion_jump.tolist()]

        groups = {}
        for k, record in enumerate(records):
            alpha = alphas[k] if self.velocity_ema < 1.0 and len(record.boxes) >= 2 else None
            groups.setdefault((gaps[k], alpha), []).append(k)

        # Scalar division matches the original CUDA arithmetic even for non-unit gaps.
        velocities = [None] * len(records)
        for (gap, alpha), indices in groups.items():
            current = boxes if len(indices) == len(records) else torch.stack([boxes[k] for k in indices])
            previous = torch.stack([records[k].boxes[-1] for k in indices])
            velocity = (current - previous) / gap
            if alpha is not None:
                old = torch.stack([records[k].velocity for k in indices])
                velocity = alpha * velocity + (1.0 - alpha) * old
            for k, value in zip(indices, velocity.unbind()):
                velocities[k] = value
        return velocities

    @staticmethod
    def flush_queries(model, pending):
        """Only independent GRU rows from the same time step may share a call."""
        if not pending:
            return
        records, *columns = zip(*pending)
        args = [torch.cat(col) if len(col) > 1 else col[0] for col in columns]
        updated = model.update_query(*args)
        for record, query in zip((r for group in records for r in group), updated.unbind()):
            record.query = query

    def __call__(self, memory, model, outputs, det_features, det_boxes, det_scores,
                 current_time, assignment=None, det_gt_ids=None, det_reid=None, pending_queries=None,
                 batch_history=False):
        now = float(current_time)
        if memory.current_time is not None and now <= memory.current_time:
            raise ValueError("Stream timestamps must strictly increase")
        assignment = self.assignment(outputs, det_scores=det_scores) if assignment is None else assignment
        det_boxes = det_boxes.float()
        device = det_features.device
        max_other_iou = outputs.get("det_max_other_iou") if isinstance(outputs, dict) else None
        if max_other_iou is None and len(det_boxes) >= 2:
            iou_mat = pairwise_box_iou(det_boxes.detach())
            iou_mat.fill_diagonal_(0.0)
            max_other_iou = iou_mat.amax(dim=1)
        elif max_other_iou is None:
            max_other_iou = det_boxes.new_zeros((len(det_boxes),))
        assoc_logits = (outputs["assoc_logits"].detach().float()
                        if isinstance(outputs, dict) and "assoc_logits" in outputs else None)
        birth_logits = (outputs["birth_logits"].detach().float()
                        if isinstance(outputs, dict) and "birth_logits" in outputs else None)
        id_list = [-1] * len(det_features)
        used_det, used_track = set(), set()

        matches = assignment["matches"]
        match_pairs = assignment["_matches_list"] if "_matches_list" in assignment else matches.tolist()
        if match_pairs:
            gaps_list = []
            for j, i in match_pairs:
                if j in used_det or i in used_track:
                    raise ValueError("Writeback assignment must be one-to-one")
                used_det.add(j)
                used_track.add(i)
                gap = now - memory.records[i].last_time
                if gap <= 0:
                    raise ValueError("Observation timestamps must strictly increase")
                gaps_list.append(gap)

            mj = matches[:, 0].to(device=device, dtype=torch.long)
            mi = matches[:, 1].to(device=device, dtype=torch.long)
            matched_features = det_features[mj]
            matched_boxes = det_boxes[mj]
            gaps_t = torch.tensor(gaps_list, dtype=torch.float32, device=device)
            in_bounds = (
                assoc_logits is not None
                and all(0 <= j < assoc_logits.shape[0] and 0 <= i < assoc_logits.shape[1] for j, i in match_pairs)
            )
            decoupled_l1 = bool(getattr(model, "l1_decoupled_state", False))
            records = [memory.records[i] for _, i in match_pairs]
            if decoupled_l1:
                row_m = torch.zeros(len(match_pairs), dtype=torch.float32, device=device)
                col_m = torch.zeros(len(match_pairs), dtype=torch.float32, device=device)
                prev_queries = torch.stack([r.query for r in records]).to(device=device, dtype=det_features.dtype)
                prev_boxes = torch.stack([r.boxes[-1] for r in records]).to(device=device, dtype=torch.float32)
                prev_vels = torch.stack([r.velocity for r in records]).to(device=device, dtype=torch.float32)
                if bool(getattr(model, "use_motion", True)):
                    eff_gap = (
                        model._damped_horizon(gaps_t, prev_queries, prev_vels)
                        if getattr(model, "motion_damping", "none") != "none" else gaps_t
                    )
                    pred_b = prev_boxes + prev_vels * eff_gap[:, None]
                else:
                    pred_b = prev_boxes
                pred_h = pred_b[:, 3].detach().clamp_min(1e-4)
                dist = (det_boxes[mj, :2].detach().float() - pred_b[:, :2].detach()).norm(dim=-1) / pred_h
                motion_jump = torch.tanh(dist)
            else:
                row_m, col_m = _batch_edge_margins(
                    assoc_logits, birth_logits, mj, mi,
                    det_scores=det_scores, min_birth_score=self.min_birth_score,
                    validated=in_bounds, strict_birth=self.strict_birth,
                )
                motion_boxes = (outputs["motion_boxes"].detach().float()
                                if isinstance(outputs, dict) and "motion_boxes" in outputs else None)
                if motion_boxes is not None and len(motion_boxes) == len(memory.records):
                    pred_b = motion_boxes[mi]
                    pred_h = pred_b[:, 3].clamp_min(1e-4)
                    dist = (det_boxes[mj, :2].detach().float() - pred_b[:, :2]).norm(dim=-1) / pred_h
                    motion_jump = torch.tanh(dist)
                else:
                    motion_jump = torch.zeros(len(match_pairs), dtype=torch.float32, device=device)

            ref_feats = torch.stack([
                (r.anchor_feature if r.anchor_feature is not None else r.features[-1]).detach().float()
                for r in records
            ])
            app_sim = F.cosine_similarity(matched_features.detach().float(), ref_feats, dim=-1)

            q_mat = torch.stack((
                max_other_iou[mj].float(),
                det_scores[mj].detach().float(),
                row_m,
                col_m,
                torch.zeros(len(match_pairs), dtype=torch.float32, device=device),
                motion_jump,
                app_sim,
            ), dim=-1)

            clean_scores = (
                det_scores[mj].detach().float()
                * (1.0 - max_other_iou[mj].float()).clamp_min(0.0)
                * (0.5 + 0.5 * torch.minimum(row_m, col_m).clamp_min(0.0))
                * (1.0 - 0.5 * motion_jump)
            )

            use_clean_gate = bool(getattr(model, "use_clean_residual_gate", False))
            write_alpha = None
            l2_write_feats = None
            h_prev = prev_queries if decoupled_l1 else outputs["track_nodes"][mi]
            if use_clean_gate:
                base_queries = (prev_queries if decoupled_l1 else
                                torch.stack([r.query for r in records]).to(device=device, dtype=h_prev.dtype))
                write_alpha = model.compute_clean_write_gate(q_mat)
                new_queries = model.update_query(
                    matched_features, matched_boxes, gaps_t, h_prev,
                    quality=q_mat, prev_queries=base_queries,
                )
                prev_feats = torch.stack([r.features[-1] for r in records]).to(
                    device=device, dtype=det_features.dtype
                )
                alpha_f = write_alpha.to(dtype=det_features.dtype)
                l2_write_feats = prev_feats + alpha_f * (matched_features - prev_feats)
            elif getattr(model, "use_memory_gru_gate", False):
                new_queries = model.update_query(
                    matched_features, matched_boxes, gaps_t, h_prev, quality=q_mat
                )
            elif pending_queries is not None and memory.dormant_bank is None:
                pending_queries.append((records, matched_features, matched_boxes, gaps_t, h_prev))
                new_queries = None
            else:
                new_queries = model.update_query(
                    matched_features, matched_boxes, gaps_t, h_prev
                )

            use_roi_rerank = bool(getattr(model, "use_roi_rerank", False))
            use_legacy_reid = bool(
                getattr(model, "use_pair_reid", False) or getattr(model, "use_reid_gate_bias", False)
            )
            need_online_reid = use_legacy_reid or use_roi_rerank
            clean_only_reid = use_roi_rerank and not use_legacy_reid
            m_cfg = getattr(model, "config", {}) or {}
            clean_score_min = float(m_cfg.get("RIDE_ROI_REID_CLEAN_SCORE_MIN", 0.50))
            clean_iou_max = float(m_cfg.get("RIDE_ROI_REID_CLEAN_IOU_MAX", 0.30))
            reid_norm = (F.normalize(det_reid[mj].float(), dim=-1)
                         if (det_reid is not None and need_online_reid) else None)
            clean_match_flags = None
            if clean_only_reid and reid_norm is not None:
                clean_match_flags = (
                    (det_scores[mj].detach().float() >= clean_score_min)
                    & (max_other_iou[mj].float() <= clean_iou_max)
                ).cpu().tolist()
            velocities = self._matched_velocities(records, matched_boxes, gaps_list, write_alpha, motion_jump)
            clean_scores = clean_scores.cpu().tolist()
            anchor_grace = float(getattr(memory, "anchor_grace_frames", 0.0))
            anchor_half = float(getattr(memory, "anchor_halflife", 0.0))
            if batch_history:
                append_observations(records, matched_features if l2_write_feats is None else l2_write_feats,
                                    matched_boxes, now, q_mat, memory.history_length, clean_scores,
                                    anchor_grace_frames=anchor_grace, anchor_halflife=anchor_half)
            else:
                # Single scalar tensor avoids per-track CPU->GPU timestamp copies inside append_obs.
                now_t = det_boxes.new_tensor(now, dtype=torch.float32)
            for idx_k, (j, _) in enumerate(match_pairs):
                r = records[idx_k]
                if new_queries is not None:
                    r.query = new_queries[idx_k]
                r.velocity = velocities[idx_k]
                r.last_time = now
                if not batch_history:
                    obs_feat = l2_write_feats[idx_k] if l2_write_feats is not None else det_features[j]
                    r.append_obs(obs_feat, det_boxes[j], now, q_mat[idx_k], memory.history_length,
                                 cleanliness=clean_scores[idx_k], time_tensor=now_t,
                                 anchor_grace_frames=anchor_grace, anchor_halflife=anchor_half)
                if reid_norm is not None and (clean_match_flags is None or clean_match_flags[idx_k]):
                    z = reid_norm[idx_k]
                    if r.reid_proto is None or r.reid_count <= 0:
                        r.reid_proto = z
                        r.reid_count = 1
                    else:
                        eta = max(self.reid_ema_min, 1.0 / float(r.reid_count + 1))
                        r.reid_proto = F.normalize((1.0 - eta) * r.reid_proto.float() + eta * z, dim=-1)
                        r.reid_count += 1
                id_list[j] = r.track_id

        birth_list = assignment["_births_list"] if "_births_list" in assignment else assignment["births"].tolist()
        if birth_list:
            scores = det_scores.detach().float()
            eligible_cpu = ((scores > self.min_birth_score).cpu().tolist() if self.strict_birth
                            else [score >= self.min_birth_score for score in scores.cpu().tolist()])
            valid_births = []
            for j in birth_list:
                if j in used_det:
                    raise ValueError("Detection cannot be both a match and a birth")
                used_det.add(j)
                if eligible_cpu[j]:
                    valid_births.append(j)
            if valid_births:
                bj = torch.tensor(valid_births, dtype=torch.long, device=device)
                birth_features, birth_boxes = det_features[bj], det_boxes[bj]
                init_queries = model.init_query(birth_features, birth_boxes)
                q_birth_mat = torch.stack((
                    max_other_iou[bj].float(),
                    det_scores[bj].detach().float(),
                    torch.zeros(len(valid_births), dtype=torch.float32, device=device),
                    torch.zeros(len(valid_births), dtype=torch.float32, device=device),
                    torch.ones(len(valid_births), dtype=torch.float32, device=device),
                    torch.zeros(len(valid_births), dtype=torch.float32, device=device),
                    torch.ones(len(valid_births), dtype=torch.float32, device=device),
                ), dim=-1)
                birth_clean = (
                    det_scores[bj].detach().float()
                    * (1.0 - max_other_iou[bj].float()).clamp_min(0.0)
                    * 0.5
                ).cpu().tolist()
                use_roi_rerank = bool(getattr(model, "use_roi_rerank", False))
                use_legacy_reid = bool(
                    getattr(model, "use_pair_reid", False) or getattr(model, "use_reid_gate_bias", False)
                )
                need_online_reid = use_legacy_reid or use_roi_rerank
                clean_only_reid = use_roi_rerank and not use_legacy_reid
                m_cfg = getattr(model, "config", {}) or {}
                clean_score_min = float(m_cfg.get("RIDE_ROI_REID_CLEAN_SCORE_MIN", 0.50))
                clean_iou_max = float(m_cfg.get("RIDE_ROI_REID_CLEAN_IOU_MAX", 0.30))
                reid_birth = (F.normalize(det_reid[bj].float(), dim=-1)
                              if (det_reid is not None and need_online_reid) else None)
                clean_birth_flags = None
                if clean_only_reid and reid_birth is not None:
                    clean_birth_flags = (
                        (det_scores[bj].detach().float() >= clean_score_min)
                        & (max_other_iou[bj].float() <= clean_iou_max)
                    ).cpu().tolist()
                gt_list = None if det_gt_ids is None else (
                    det_gt_ids.detach().cpu().tolist() if isinstance(det_gt_ids, torch.Tensor) else list(det_gt_ids)
                )
                newborn = []
                velocities = det_boxes.new_zeros(len(valid_births), 4)
                for idx_b, j in enumerate(valid_births):
                    gt_id = -1 if gt_list is None else int(gt_list[j])
                    keep_proto = reid_birth is not None and (clean_birth_flags is None or clean_birth_flags[idx_b])
                    reid_proto = reid_birth[idx_b] if keep_proto else None
                    reid_count = 1 if keep_proto else 0
                    r = TrackRecord(
                        memory.next_id, gt_id, init_queries[idx_b], velocities[idx_b], now,
                        reid_proto=reid_proto, reid_count=reid_count, anchor_score=birth_clean[idx_b],
                    )
                    if not batch_history:
                        r.append_obs(det_features[j], det_boxes[j], now, q_birth_mat[idx_b],
                                     memory.history_length, cleanliness=birth_clean[idx_b])
                    newborn.append(r)
                    id_list[j] = memory.next_id
                    memory.next_id += 1
                if batch_history:
                    append_observations(newborn, birth_features, birth_boxes, now,
                                        q_birth_mat, memory.history_length, birth_clean)
                memory.records.extend(newborn)

        memory.records = [r for r in memory.records if now - r.last_time <= memory.max_age]
        memory.current_time = now
        ids = torch.tensor(id_list, dtype=torch.long, device=device)
        if getattr(memory, "dormant_bank", None) is not None:
            bank = memory.dormant_bank
            use_roi = bool(getattr(bank, "use_roi_reid", False)) and (det_reid is not None)
            id_feats = det_reid if use_roi else det_features
            need_aux = (
                getattr(bank, "aux_weight", 0.0) > 0.0
                or getattr(bank, "fusion_mode", "weighted") == "zscore"
            )
            aux_feats = det_features if (use_roi and need_aux) else None
            ids = bank.step(
                memory=memory,
                prev_records=getattr(memory, "_prev_records", {}),
                ids=ids,
                id_feats=id_feats,
                det_scores=det_scores,
                max_other_iou=max_other_iou.detach().float().cpu().tolist(),
                birth_indices=birth_list,
                frame_idx=now,
                det_boxes=det_boxes,
                aux_feats=aux_feats,
            )
        return ids
