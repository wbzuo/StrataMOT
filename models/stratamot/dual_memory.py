"""Strictly online Read-Only Dormant Identity Bank (L3) for Birth-only reactivation."""
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F


@dataclass
class IdentityEntry:
    track_id: int
    ema_proto: torch.Tensor | None = None
    recent_proto: torch.Tensor | None = None
    aux_ema_proto: torch.Tensor | None = None
    aux_recent_proto: torch.Tensor | None = None
    clean_count: int = 0
    last_time: float = 0.0
    last_box: list[float] | None = None
    saved_anchor_feature: torch.Tensor | None = None
    saved_anchor_box: torch.Tensor | None = None
    saved_anchor_time: float = 0.0
    saved_anchor_quality: torch.Tensor | None = None
    saved_anchor_score: float = -1.0
    saved_anchor_version: int = -1
    saved_anchor_source_id: int = -1
    saved_query: torch.Tensor | None = None
    saved_reid_proto: torch.Tensor | None = None
    saved_reid_count: int = 0


class DualTimescaleIdentityBank:
    """Per-sequence causal identity bank for Birth-only reactivation."""

    def __init__(
        self,
        *,
        cos_thresh: float = 0.60,
        zscore_thresh: float = 1.0,
        min_margin: float = 0.03,
        ema: float = 0.98,
        recent_ema: float = 0.80,
        dual_ema_mode: str = "max",
        max_dormant_age: int = 240,
        max_dormant_size: int = 64,
        min_clean_obs: int = 5,
        clean_iou_max: float = 0.30,
        clean_score_min: float = 0.50,
        spatial_base: float = 2.0,
        spatial_vel: float = 1.2,
        spatial_penalty: float = 0.08,
        aux_weight: float = 0.35,
        fusion_mode: str = "weighted",
        restore_anchor: bool = True,
        restore_query_alpha: float = 0.5,
        use_roi_reid: bool = True,
    ):
        self.cos_thresh = float(cos_thresh)
        self.zscore_thresh = float(zscore_thresh)
        self.min_margin = float(min_margin)
        self.ema = float(ema)
        self.recent_ema = float(recent_ema)
        self.dual_ema_mode = str(dual_ema_mode).lower()
        self.max_dormant_age = int(max_dormant_age)
        self.max_dormant_size = int(max_dormant_size)
        self.min_clean_obs = int(min_clean_obs)
        self.clean_iou_max = float(clean_iou_max)
        self.clean_score_min = float(clean_score_min)
        self.spatial_base = float(spatial_base)
        self.spatial_vel = float(spatial_vel)
        self.spatial_penalty = float(spatial_penalty)
        self.aux_weight = float(aux_weight)
        self.fusion_mode = str(fusion_mode).lower()
        self.restore_anchor = bool(restore_anchor)
        self.restore_query_alpha = float(restore_query_alpha)
        self.use_roi_reid = bool(use_roi_reid)

        self.active_entries: dict[int, IdentityEntry] = {}
        self.dormant_pool: dict[int, IdentityEntry] = {}
        self.total_births: int = 0
        self.total_reactivations: int = 0

    @staticmethod
    def _save_record_anchor(entry: IdentityEntry, rec) -> None:
        if rec is None or rec.anchor_feature is None:
            return
        rec_ver = int(getattr(rec, "anchor_version", -1))
        rec_src = id(rec)
        if (
            entry.saved_anchor_feature is not None
            and rec_ver >= 0
            and rec_ver == entry.saved_anchor_version
            and rec_src == entry.saved_anchor_source_id
        ):
            return
        if entry.saved_anchor_feature is None or float(rec.anchor_score) >= entry.saved_anchor_score:
            entry.saved_anchor_feature = rec.anchor_feature.detach().clone()
            entry.saved_anchor_box = rec.anchor_box.detach().clone() if rec.anchor_box is not None else None
            entry.saved_anchor_time = float(rec.anchor_time)
            entry.saved_anchor_quality = rec.anchor_quality.detach().clone() if rec.anchor_quality is not None else None
            entry.saved_anchor_score = float(rec.anchor_score)
            entry.saved_anchor_version = rec_ver
            entry.saved_anchor_source_id = rec_src

    @staticmethod
    def _save_record_reid(entry: IdentityEntry, rec) -> None:
        proto = getattr(rec, "reid_proto", None)
        entry.saved_reid_proto = proto.detach().clone() if proto is not None else None
        entry.saved_reid_count = getattr(rec, "reid_count", 0)

    @staticmethod
    def _restore_record_anchor(entry: IdentityEntry, rec, restore_anchor: bool,
                               restore_query_alpha: float, gap: float) -> None:
        if rec is None:
            return
        device, dtype = rec.features[0].device, rec.features[0].dtype
        if restore_anchor and entry.saved_anchor_feature is not None:
            rec.anchor_feature = entry.saved_anchor_feature.to(device=device, dtype=dtype)
            if entry.saved_anchor_box is not None:
                rec.anchor_box = entry.saved_anchor_box.to(device=device, dtype=torch.float32)
            rec.anchor_time = float(entry.saved_anchor_time)
            if entry.saved_anchor_quality is not None:
                rec.anchor_quality = entry.saved_anchor_quality.to(device=device, dtype=torch.float32)
            if hasattr(rec, "anchor_version"):
                rec.anchor_version = int(rec.anchor_version) + 1
            rec.anchor_score = float(entry.saved_anchor_score)
        if restore_query_alpha > 0.0 and entry.saved_query is not None and getattr(rec, "query", None) is not None:
            a = float(restore_query_alpha) * math.exp(-max(0.0, float(gap)) / 100.0)
            old_q = entry.saved_query.to(device=rec.query.device, dtype=rec.query.dtype)
            rec.query = (1.0 - a) * rec.query + a * old_q

    @staticmethod
    def _update_proto(previous, value, step):
        if previous is None:
            return value.clone()
        return F.normalize((1.0 - step) * previous + step * value, dim=-1)

    def _dual_sim(self, query_vecs: torch.Tensor, entries: list[IdentityEntry], *, aux: bool = False) -> torch.Tensor:
        if not entries or query_vecs.numel() == 0:
            return query_vecs.new_empty((len(query_vecs), len(entries)))
        device = query_vecs.device
        slow_attr = "aux_ema_proto" if aux else "ema_proto"
        rec_attr = "aux_recent_proto" if aux else "recent_proto"
        slow = torch.stack([getattr(e, slow_attr) for e in entries], dim=0).to(device=device, dtype=torch.float32)
        sim = query_vecs @ slow.T
        if self.dual_ema_mode in ("max", "mean"):
            rec = torch.stack(
                [getattr(e, rec_attr) if getattr(e, rec_attr) is not None else getattr(e, slow_attr) for e in entries],
                dim=0,
            ).to(device=device, dtype=torch.float32)
            sim_rec = query_vecs @ rec.T
            sim = torch.maximum(sim, sim_rec) if self.dual_ema_mode == "max" else 0.5 * (sim + sim_rec)
        return sim

    def _sim_matrix(self, query_vecs: torch.Tensor, entries: list[IdentityEntry],
                    aux_vecs: torch.Tensor = None) -> torch.Tensor:
        sim = self._dual_sim(query_vecs, entries, aux=False)
        if aux_vecs is not None and self.aux_weight > 0.0 and all(e.aux_ema_proto is not None for e in entries):
            sim_aux = self._dual_sim(aux_vecs, entries, aux=True)
            sim = (1.0 - self.aux_weight) * sim + self.aux_weight * sim_aux
        return sim

    def _commit_reactivation(
        self,
        bi: int,
        ci: int,
        valid_births: list[int],
        cand_entries: list[IdentityEntry],
        curr_records: dict,
        ids: torch.Tensor,
        ids_list: list[int],
        now: float,
        used_b: set[int],
        used_c: set[int],
    ) -> bool:
        """Commit a single (birth_det, dormant_entry) reactivation into active TrackMemory."""
        j_det = valid_births[bi]
        new_tid = ids_list[j_det]
        entry = cand_entries[ci]
        old_tid = entry.track_id
        new_rec = curr_records.get(new_tid)
        if new_rec is None:
            return False
        gap = max(1.0, now - entry.last_time)
        self.dormant_pool.pop(old_tid, None)
        new_rec.track_id = old_tid
        # A new record can reuse both the old object ID and its local version.
        entry.saved_anchor_version = -1
        entry.saved_anchor_source_id = -1
        proto = entry.saved_reid_proto
        new_rec.reid_proto = proto.to(device=new_rec.query.device) if proto is not None else None
        new_rec.reid_count = entry.saved_reid_count
        if self.restore_anchor or self.restore_query_alpha > 0.0:
            self._restore_record_anchor(entry, new_rec, self.restore_anchor, self.restore_query_alpha, gap)
        ids[j_det] = old_tid
        ids_list[j_det] = old_tid
        curr_records.pop(new_tid, None)
        curr_records[old_tid] = new_rec
        entry.last_time = now
        self.active_entries[old_tid] = entry
        used_b.add(bi)
        used_c.add(ci)
        self.total_reactivations += 1
        return True

    def snapshot_before_step(self, memory) -> dict:
        return {r.track_id: r for r in memory.records}

    def step(
        self,
        *,
        memory,
        prev_records: dict,
        ids: torch.Tensor,
        id_feats: torch.Tensor,
        det_scores: torch.Tensor,
        max_other_iou: list[float],
        birth_indices: list[int],
        frame_idx: float,
        det_boxes: torch.Tensor = None,
        aux_feats: torch.Tensor = None,
    ) -> torch.Tensor:
        now = float(frame_idx)
        curr_records = {r.track_id: r for r in memory.records}

        for tid in set(prev_records.keys()) - set(curr_records.keys()):
            entry = self.active_entries.pop(tid, None)
            if entry is not None:
                self._save_record_anchor(entry, prev_records.get(tid))
                if entry.ema_proto is not None and entry.clean_count >= self.min_clean_obs:
                    self._save_record_reid(entry, prev_records[tid])
                    self.dormant_pool[tid] = entry

        self.dormant_pool = {
            tid: e for tid, e in self.dormant_pool.items()
            if (now - e.last_time) <= self.max_dormant_age
        }
        if self.max_dormant_size > 0 and len(self.dormant_pool) > self.max_dormant_size:
            keep = sorted(self.dormant_pool.items(), key=lambda kv: kv[1].last_time, reverse=True)[:self.max_dormant_size]
            self.dormant_pool = dict(keep)

        ids_list = ids.cpu().tolist()
        scores_list = det_scores.detach().float().cpu().tolist()
        boxes_list = det_boxes.detach().float().cpu().tolist() if det_boxes is not None and len(det_boxes) else None
        birth_set = set(birth_indices)
        valid_births = [j for j in birth_indices if 0 <= j < len(ids_list) and ids_list[j] >= 0]
        self.total_births += len(valid_births)
        matched_tids = {tid for j, tid in enumerate(ids_list) if tid >= 0 and j not in birth_set}
        cand_entries = list(self.dormant_pool.values())

        if valid_births and cand_entries and self.cos_thresh <= 1.0:
            use_z_fusion = (
                self.fusion_mode == "zscore"
                and aux_feats is not None
                and all(e.aux_ema_proto is not None for e in cand_entries)
            )
            b_vecs = F.normalize(id_feats[valid_births].detach().float(), dim=-1)
            b_aux = (F.normalize(aux_feats[valid_births].detach().float(), dim=-1)
                     if (aux_feats is not None and (self.aux_weight > 0.0 or use_z_fusion)) else None)
            if use_z_fusion:
                sim_pri = self._dual_sim(b_vecs, cand_entries, aux=False)
                sim_aux = self._dual_sim(b_aux, cand_entries, aux=True)
                sim = 0.5 * (sim_pri + sim_aux)
            else:
                sim_pri = sim_aux = None
                sim = self._sim_matrix(b_vecs, cand_entries, aux_vecs=b_aux)

            if boxes_list is not None and (self.spatial_vel > 0.0 or self.spatial_penalty > 0.0):
                for bi, j_det in enumerate(valid_births):
                    bx, by, _, bh = boxes_list[j_det]
                    for ci, entry in enumerate(cand_entries):
                        if entry.last_box is None:
                            continue
                        ex, ey, _, eh = entry.last_box
                        gap = max(1.0, now - entry.last_time)
                        norm_dist = math.hypot(bx - ex, by - ey) / max(bh, eh, 1e-3)
                        max_dist = self.spatial_base + self.spatial_vel * math.sqrt(gap)
                        if self.spatial_vel > 0.0 and norm_dist > max_dist:
                            sim[bi, ci] = -2.0
                            if use_z_fusion:
                                sim_pri[bi, ci] = sim_aux[bi, ci] = -2.0
                            continue
                        if self.spatial_penalty > 0.0 and max_dist > 1e-6:
                            pen = self.spatial_penalty * min(1.0, norm_dist / max_dist)
                            sim[bi, ci] = sim[bi, ci] - pen
                            if use_z_fusion:
                                sim_pri[bi, ci] = sim_pri[bi, ci] - pen
                                sim_aux[bi, ci] = sim_aux[bi, ci] - pen

            active_row_mu = active_row_std = z_fused_mat = None
            if self.zscore_thresh > -9.0 or use_z_fusion:
                act_entries = [
                    self.active_entries[t] for t in matched_tids
                    if t in self.active_entries and self.active_entries[t].clean_count >= 1
                ]
                if len(act_entries) >= 2:
                    if use_z_fusion and all(e.aux_ema_proto is not None for e in act_entries):
                        act_pri = self._dual_sim(b_vecs, act_entries, aux=False)
                        act_aux = self._dual_sim(b_aux, act_entries, aux=True)
                        mu_p, std_p = act_pri.mean(dim=1, keepdim=True), act_pri.std(dim=1, unbiased=False, keepdim=True).clamp_min(0.03)
                        mu_a, std_a = act_aux.mean(dim=1, keepdim=True), act_aux.std(dim=1, unbiased=False, keepdim=True).clamp_min(0.03)
                        z_p, z_a = (sim_pri - mu_p) / std_p, (sim_aux - mu_a) / std_a
                        act_f = 0.5 * ((act_pri - mu_p) / std_p + (act_aux - mu_a) / std_a)
                        std_f = act_f.std(dim=1, unbiased=False, keepdim=True).clamp_min(0.5)
                        z_fused_mat = torch.where(sim > -1.5, 0.5 * (z_p + z_a) / std_f, torch.full_like(z_p, -1e4))
                    elif not use_z_fusion:
                        act_sim = self._sim_matrix(b_vecs, act_entries, aux_vecs=b_aux)
                        active_row_mu = act_sim.mean(dim=1)
                        active_row_std = act_sim.std(dim=1, unbiased=False).clamp_min(0.03)

            used_b, used_c = set(), set()
            rank_mat = z_fused_mat if z_fused_mat is not None else sim
            n_c = len(cand_entries)
            for flat_idx in torch.argsort(rank_mat.reshape(-1), descending=True).tolist():
                bi, ci = flat_idx // n_c, flat_idx % n_c
                if bi in used_b or ci in used_c:
                    continue
                best_s = float(sim[bi, ci].item())
                if best_s < self.cos_thresh:
                    if z_fused_mat is None:
                        break
                    continue
                if n_c >= 2 and self.min_margin > 0.0:
                    row = sim[bi].clone()
                    row[ci] = -2.0
                    second_s = float(row.max().item())
                    if second_s > -1.5 and (best_s - second_s) < self.min_margin:
                        continue
                if z_fused_mat is not None:
                    if float(z_fused_mat[bi, ci].item()) < self.zscore_thresh:
                        break
                elif active_row_mu is not None:
                    z_val = (best_s - float(active_row_mu[bi].item())) / float(active_row_std[bi].item())
                    if z_val < self.zscore_thresh:
                        continue

                self._commit_reactivation(
                    bi, ci, valid_births, cand_entries, curr_records,
                    ids, ids_list, now, used_b, used_c,
                )

        feats_norm = F.normalize(id_feats.detach().float(), dim=-1) if len(id_feats) else None
        need_aux = (self.aux_weight > 0.0) or (self.fusion_mode == "zscore")
        aux_norm = (F.normalize(aux_feats.detach().float(), dim=-1)
                    if (aux_feats is not None and len(aux_feats) and need_aux) else None)
        step_slow, step_rec = 1.0 - self.ema, 1.0 - self.recent_ema
        for j, tid in enumerate(ids_list):
            if tid < 0:
                continue
            entry = self.active_entries.get(tid)
            if entry is None:
                entry = IdentityEntry(track_id=tid)
                self.active_entries[tid] = entry
            entry.last_time = now
            if boxes_list is not None:
                entry.last_box = boxes_list[j]
            rec = curr_records.get(tid)
            self._save_record_anchor(entry, rec)
            if max_other_iou[j] >= self.clean_iou_max or scores_list[j] < self.clean_score_min:
                continue
            if getattr(rec, "query", None) is not None:
                entry.saved_query = rec.query.detach().clone()
            z = feats_norm[j]
            entry.ema_proto = self._update_proto(entry.ema_proto, z, step_slow)
            entry.recent_proto = self._update_proto(entry.recent_proto, z, step_rec)
            if aux_norm is not None:
                za = aux_norm[j]
                entry.aux_ema_proto = self._update_proto(entry.aux_ema_proto, za, step_slow)
                entry.aux_recent_proto = self._update_proto(entry.aux_recent_proto, za, step_rec)
            entry.clean_count += 1

        return ids
