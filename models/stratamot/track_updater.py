"""Causal memory writeback from accepted detections and one-to-one assignments."""
import torch
import torch.nn.functional as F

from .appearance import pairwise_box_iou
from .assignment import StructuredAssignment
from .track_memory import TrackRecord, append_observations


class TrackUpdater:
    def __init__(self, min_birth_score=0.6, *, bootstrap_empty=False, velocity_ema=0.6,
                 dual_softmax=False, reject_bias=0.0, strict_birth=True,
                 protocol="hungarian", id_thresh=0.2):
        if not 0.0 < velocity_ema <= 1.0:
            raise ValueError("velocity_ema must be in (0, 1]")
        self.min_birth_score = float(min_birth_score)
        self.strict_birth = bool(strict_birth)
        self.velocity_ema = float(velocity_ema)
        self.reject_bias = float(reject_bias)
        self.assignment = StructuredAssignment(
            min_birth_score, bootstrap_empty=bootstrap_empty,
            dual_softmax=dual_softmax,
            reject_bias=self.reject_bias, strict_birth=strict_birth,
            protocol=protocol, id_thresh=id_thresh,
        )

    def _matched_velocities(self, records, boxes, gaps, write_alpha):
        """Update 2D center velocity (vcx, vcy) with gate-protected EMA even on the 2nd observation."""
        alpha_list = write_alpha.detach().flatten().tolist() if write_alpha is not None else None
        velocities = [None] * len(records)
        groups = {}
        for k, record in enumerate(records):
            has_two = len(record.boxes) >= 2
            base_ema = self.velocity_ema if has_two else 1.0
            eff_a = base_ema * alpha_list[k] if alpha_list is not None else base_ema
            groups.setdefault((gaps[k], eff_a, has_two or alpha_list is not None), []).append(k)

        for (gap, eff_a, use_blend), indices in groups.items():
            current_xy = (boxes[:, :2] if len(indices) == len(records)
                          else torch.stack([boxes[k, :2] for k in indices]))
            previous_xy = torch.stack([records[k].boxes[-1][:2].detach().float() for k in indices])
            raw_v = (current_xy.detach().float() - previous_xy) / gap
            if use_blend and eff_a < 1.0:
                old = torch.stack([records[k].velocity[..., :2] for k in indices])
                vel = eff_a * raw_v + (1.0 - eff_a) * old
            else:
                vel = raw_v
            for k, value in zip(indices, vel.unbind()):
                velocities[k] = value
        return velocities

    def __call__(self, memory, model, outputs, det_features, det_boxes, det_scores,
                 current_time, assignment=None, det_gt_ids=None, det_reid=None,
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
            matched_features = det_features[mj]
            matched_boxes = det_boxes[mj]
            gaps_t = torch.tensor(gaps_list, dtype=torch.float32, device=device)
            records = [memory.records[i] for _, i in match_pairs]
            prev_queries = torch.stack([r.query for r in records]).to(device=device, dtype=det_features.dtype)
            prev_boxes = torch.stack([r.boxes[-1].detach().float() for r in records]).to(device=device, dtype=torch.float32)
            prev_vels = torch.stack([r.velocity[..., :2] for r in records]).to(device=device, dtype=torch.float32)
            if bool(getattr(model, "use_motion", True)):
                eff_gap = (
                    model._damped_horizon(gaps_t, prev_queries, prev_vels)
                    if getattr(model, "motion_damping", "none") != "none" else gaps_t
                )
                pred_xy = prev_boxes[:, :2] + prev_vels * eff_gap[:, None]
                pred_b = torch.cat((pred_xy, prev_boxes[:, 2:].clamp_min(1e-4)), dim=-1)
            else:
                pred_b = prev_boxes
            pred_h = pred_b[:, 3].detach().clamp_min(1e-4)
            dist = (det_boxes[mj, :2].detach().float() - pred_b[:, :2].detach()).norm(dim=-1) / pred_h
            motion_jump = torch.tanh(dist)

            ref_feats = torch.stack([
                (r.anchor_feature if r.anchor_feature is not None else r.features[-1]).detach().float()
                for r in records
            ])
            app_sim = F.cosine_similarity(matched_features.detach().float(), ref_feats, dim=-1)

            # 4 raw reliability signals -> clean_write_gate -> alpha appended as 5th quality channel
            q_raw = torch.stack((
                max_other_iou[mj].float(),
                det_scores[mj].detach().float(),
                motion_jump,
                app_sim,
            ), dim=-1)

            use_clean_gate = bool(getattr(model, "use_clean_residual_gate", False))
            use_clean_gate_box = bool(getattr(model, "use_clean_gate_box", False))
            write_alpha = None
            write_boxes = matched_boxes
            if use_clean_gate:
                write_alpha = model.compute_clean_write_gate(q_raw)
                new_queries = model.update_query(
                    matched_features, matched_boxes, gaps_t, prev_queries,
                    quality=q_raw, prev_queries=prev_queries, write_alpha=write_alpha,
                )
                if use_clean_gate_box:
                    pred_b_det = torch.cat((pred_b[:, :2].detach(), pred_b[:, 2:].detach().clamp_min(1e-4)), dim=-1)
                    b_det = matched_boxes.detach().float()
                    eff_box = pred_b_det + write_alpha.float() * (b_det - pred_b_det)
                    write_boxes = torch.cat((eff_box[:, :2], eff_box[:, 2:].clamp_min(1e-4)), dim=-1)
                alpha_col = write_alpha.float()
            else:
                new_queries = model.update_query(matched_features, matched_boxes, gaps_t, prev_queries)
                alpha_col = torch.ones((len(match_pairs), 1), dtype=torch.float32, device=device)

            # Store crisp raw matched_features in L2 (zero EMA smearing); alpha controls L2 attention reliability.
            q_mat = torch.cat((q_raw, alpha_col), dim=-1)
            clean_scores = (
                det_scores[mj].detach().float()
                * (1.0 - max_other_iou[mj].float()).clamp_min(0.0)
                * (1.0 - 0.5 * motion_jump)
                * alpha_col.detach().squeeze(-1)
            ).cpu().tolist()

            velocities = self._matched_velocities(records, matched_boxes, gaps_list, write_alpha)
            anchor_grace = float(getattr(memory, "anchor_grace_frames", 0.0))
            anchor_half = float(getattr(memory, "anchor_halflife", 0.0))
            if batch_history:
                append_observations(records, matched_features, write_boxes, now, q_mat,
                                    memory.history_length, clean_scores,
                                    anchor_grace_frames=anchor_grace, anchor_halflife=anchor_half)
            else:
                now_t = det_boxes.new_tensor(now, dtype=torch.float32)
            for idx_k, (j, _) in enumerate(match_pairs):
                r = records[idx_k]
                r.query = new_queries[idx_k]
                r.velocity = velocities[idx_k]
                r.last_time = now
                if not batch_history:
                    r.append_obs(matched_features[idx_k], write_boxes[idx_k], now, q_mat[idx_k],
                                 memory.history_length, cleanliness=clean_scores[idx_k], time_tensor=now_t,
                                 anchor_grace_frames=anchor_grace, anchor_halflife=anchor_half)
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
                    torch.ones(len(valid_births), dtype=torch.float32, device=device),
                    torch.ones(len(valid_births), dtype=torch.float32, device=device),
                ), dim=-1)
                birth_clean = (
                    det_scores[bj].detach().float()
                    * (1.0 - max_other_iou[bj].float()).clamp_min(0.0)
                ).cpu().tolist()
                gt_list = None if det_gt_ids is None else (
                    det_gt_ids.detach().cpu().tolist() if isinstance(det_gt_ids, torch.Tensor) else list(det_gt_ids)
                )
                newborn = []
                velocities = det_boxes.new_zeros(len(valid_births), 2)
                for idx_b, j in enumerate(valid_births):
                    gt_id = -1 if gt_list is None else int(gt_list[j])
                    r = TrackRecord(
                        memory.next_id, gt_id, init_queries[idx_b], velocities[idx_b], now,
                        anchor_score=birth_clean[idx_b],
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
            ids = bank.step(
                memory=memory,
                prev_records=getattr(memory, "_prev_records", {}),
                ids=ids,
                id_feats=id_feats,
                det_scores=det_scores,
                max_other_iou=max_other_iou.detach().float().cpu().tolist(),
                birth_indices=birth_list,
                frame_idx=now,
            )
        return ids
