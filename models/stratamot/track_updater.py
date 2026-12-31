"""Causal memory writeback from accepted detections and one-to-one assignments."""
import torch
import torch.nn.functional as F

from .appearance import pairwise_box_iou
from .assignment import StructuredAssignment
from .track_memory import TrackRecord, append_observations


def _batch_edge_margins(assoc_logits, birth_logits, mj, mi, *, det_scores=None,
                        min_birth_score=0.0, validated=False, strict_birth=True):
    """Vectorized [K] (row_margin, col_margin) in [0, 1] for matched pairs (mj, mi)."""
    k = len(mj)
    device = mj.device
    if k == 0 or assoc_logits is None:
        z = torch.zeros(k, dtype=torch.float32, device=device)
        return z, z
    n, m = assoc_logits.shape
    if not validated and not bool(((mj >= 0) & (mj < n) & (mi >= 0) & (mi < m)).all()):
        z = torch.zeros(k, dtype=torch.float32, device=device)
        return z, z
    edge = assoc_logits[mj, mi]
    neg_inf = torch.tensor(-float("inf"), dtype=torch.float32, device=device)
    rows = assoc_logits[mj].clone()
    rows[torch.arange(k, device=device), mi] = neg_inf
    row_max = rows.amax(dim=1)
    if birth_logits is not None and len(birth_logits) == n:
        if det_scores is not None:
            eligible = det_scores[mj] > min_birth_score if strict_birth else det_scores[mj] >= min_birth_score
            b_eff = torch.where(eligible, birth_logits[mj], torch.zeros_like(birth_logits[mj]))
        else:
            b_eff = birth_logits[mj]
        row_max = torch.maximum(row_max, b_eff.clamp_min(0.0))
    else:
        row_max = row_max.clamp_min(0.0)
    row_m = torch.where(torch.isfinite(row_max), torch.tanh((edge - row_max).clamp_min(0.0) / 5.0),
                        torch.ones(k, dtype=torch.float32, device=device))

    cols = assoc_logits[:, mi].clone()
    cols[mj, torch.arange(k, device=device)] = neg_inf
    col_max = cols.amax(dim=0)
    col_m = torch.where(torch.isfinite(col_max), torch.tanh((edge - col_max).clamp_min(0.0) / 5.0),
                        torch.ones(k, dtype=torch.float32, device=device))
    return row_m, col_m


class TrackUpdater:
    def __init__(self, min_birth_score=0.6, *, bootstrap_empty=False, velocity_ema=0.6, reid_ema_min=0.01,
                 dual_softmax=False, velocity_jump_gate=False, reject_bias=0.0, strict_birth=True,
                 protocol="object-max", id_thresh=0.2):
        if not 0.0 < velocity_ema <= 1.0:
            raise ValueError("velocity_ema must be in (0, 1]")
        if not 0.0 < reid_ema_min <= 1.0:
            raise ValueError("reid_ema_min must be in (0, 1]")
        self.min_birth_score = float(min_birth_score)
        self.strict_birth = bool(strict_birth)
        self.velocity_ema = float(velocity_ema)
        self.reid_ema_min = float(reid_ema_min)
        self.velocity_jump_gate = bool(velocity_jump_gate)
        self.reject_bias = float(reject_bias)
        self.assignment = StructuredAssignment(
            min_birth_score, bootstrap_empty=bootstrap_empty,
            dual_softmax=dual_softmax,
            reject_bias=self.reject_bias, strict_birth=strict_birth,
            protocol=protocol, id_thresh=id_thresh,
        )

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

        velocities = [None] * len(records)
        for (gap, alpha), indices in groups.items():
            current = boxes if len(indices) == len(records) else torch.stack([boxes[k] for k in indices])
            previous = torch.stack([records[k].boxes[-1].detach().float() for k in indices])
            velocity = (current.detach().float() - previous) / gap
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
            decoupled_l1 = bool(getattr(model, "l1_decoupled_state", True))
            records = [memory.records[i] for _, i in match_pairs]
            prev_queries = torch.stack([r.query for r in records]).to(device=device, dtype=det_features.dtype)
            prev_boxes = torch.stack([r.boxes[-1].detach().float() for r in records]).to(device=device, dtype=torch.float32)
            prev_vels = torch.stack([r.velocity for r in records]).to(device=device, dtype=torch.float32)
            if decoupled_l1:
                row_m = torch.zeros(len(match_pairs), dtype=torch.float32, device=device)
                col_m = torch.zeros(len(match_pairs), dtype=torch.float32, device=device)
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
                    pred_b = prev_boxes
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
            use_clean_gate_box = bool(getattr(model, "use_clean_gate_box", False))
            write_alpha = None
            l2_write_feats = None
            write_boxes = matched_boxes
            h_prev = prev_queries if decoupled_l1 else outputs["track_nodes"][mi]
            if use_clean_gate:
                base_queries = prev_queries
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
                if use_clean_gate_box:
                    pred_b_det = torch.cat((pred_b[:, :2].detach(), pred_b[:, 2:].detach().clamp_min(1e-5)), dim=-1)
                    b_det = matched_boxes.detach().float()
                    eff_box = pred_b_det + write_alpha.float() * (b_det - pred_b_det)
                    write_boxes = torch.cat((eff_box[:, :2], eff_box[:, 2:].clamp_min(1e-5)), dim=-1)
            elif pending_queries is not None and memory.dormant_bank is None:
                pending_queries.append((records, matched_features, matched_boxes, gaps_t, h_prev))
                new_queries = None
            else:
                new_queries = model.update_query(
                    matched_features, matched_boxes, gaps_t, h_prev
                )

            need_online_reid = bool(getattr(model, "use_pair_reid", False))
            reid_norm = (F.normalize(det_reid[mj].float(), dim=-1)
                         if (det_reid is not None and need_online_reid) else None)
            velocities = self._matched_velocities(records, matched_boxes, gaps_list, write_alpha, motion_jump)
            clean_scores = clean_scores.cpu().tolist()
            anchor_grace = float(getattr(memory, "anchor_grace_frames", 0.0))
            anchor_half = float(getattr(memory, "anchor_halflife", 0.0))
            if batch_history:
                append_observations(records, matched_features if l2_write_feats is None else l2_write_feats,
                                    write_boxes, now, q_mat, memory.history_length, clean_scores,
                                    anchor_grace_frames=anchor_grace, anchor_halflife=anchor_half)
            else:
                now_t = det_boxes.new_tensor(now, dtype=torch.float32)
            for idx_k, (j, _) in enumerate(match_pairs):
                r = records[idx_k]
                if new_queries is not None:
                    r.query = new_queries[idx_k]
                r.velocity = velocities[idx_k]
                r.last_time = now
                if not batch_history:
                    obs_feat = l2_write_feats[idx_k] if l2_write_feats is not None else det_features[j]
                    r.append_obs(obs_feat, write_boxes[idx_k], now, q_mat[idx_k], memory.history_length,
                                 cleanliness=clean_scores[idx_k], time_tensor=now_t,
                                 anchor_grace_frames=anchor_grace, anchor_halflife=anchor_half)
                if reid_norm is not None:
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
                need_online_reid = bool(getattr(model, "use_pair_reid", False))
                reid_birth = (F.normalize(det_reid[bj].float(), dim=-1)
                              if (det_reid is not None and need_online_reid) else None)
                gt_list = None if det_gt_ids is None else (
                    det_gt_ids.detach().cpu().tolist() if isinstance(det_gt_ids, torch.Tensor) else list(det_gt_ids)
                )
                newborn = []
                velocities = det_boxes.new_zeros(len(valid_births), 4)
                for idx_b, j in enumerate(valid_births):
                    gt_id = -1 if gt_list is None else int(gt_list[j])
                    reid_proto = reid_birth[idx_b] if reid_birth is not None else None
                    reid_count = 1 if reid_proto is not None else 0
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
