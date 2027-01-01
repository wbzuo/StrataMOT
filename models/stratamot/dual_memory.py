"""Strictly online Read-Only Dormant Identity Bank (L3) with diverse prototypes & Hungarian reactivation."""
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F


@dataclass
class IdentityEntry:
    track_id: int
    ema_proto: torch.Tensor | None = None
    recent_proto: torch.Tensor | None = None
    diverse_protos: list = field(default_factory=list)
    clean_count: int = 0
    last_time: float = 0.0


class DualTimescaleIdentityBank:
    """Per-sequence causal pure-visual identity bank for Birth-only reactivation."""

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
        max_prototypes: int = 3,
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
        self.max_prototypes = max(0, int(max_prototypes))
        self.use_roi_reid = bool(use_roi_reid)

        self.active_entries: dict[int, IdentityEntry] = {}
        self.dormant_pool: dict[int, IdentityEntry] = {}
        self.total_births: int = 0
        self.total_reactivations: int = 0

    @staticmethod
    def _update_proto(previous, value, step):
        if previous is None:
            return value.clone()
        return F.normalize((1.0 - step) * previous + step * value, dim=-1)

    def _update_diverse(self, entry: IdentityEntry, z: torch.Tensor) -> None:
        if self.max_prototypes <= 0:
            return
        gallery = entry.diverse_protos
        if len(gallery) < self.max_prototypes:
            if not gallery or max(float(torch.dot(g, z).item()) for g in gallery) < 0.90:
                gallery.append(z.clone())
            return
        sims = [float(torch.dot(g, z).item()) for g in gallery]
        if max(sims) >= 0.85:
            return
        # Replace the member of the most mutually redundant gallery pair to preserve view diversity.
        g_mat = torch.stack(gallery, dim=0)
        pair_sim = g_mat @ g_mat.T
        pair_sim.fill_diagonal_(-2.0)
        flat = int(pair_sim.argmax().item())
        p_i, p_j = flat // len(gallery), flat % len(gallery)
        if float(pair_sim[p_i, p_j].item()) > max(sims):
            gallery[p_j] = z.clone()

    def _dual_sim(self, query_vecs: torch.Tensor, entries: list[IdentityEntry]) -> torch.Tensor:
        if not entries or query_vecs.numel() == 0:
            return query_vecs.new_empty((len(query_vecs), len(entries)))
        device = query_vecs.device
        slow = torch.stack([e.ema_proto for e in entries], dim=0).to(device=device, dtype=torch.float32)
        sim = query_vecs @ slow.T
        if self.dual_ema_mode in ("max", "mean"):
            rec = torch.stack(
                [e.recent_proto if e.recent_proto is not None else e.ema_proto for e in entries],
                dim=0,
            ).to(device=device, dtype=torch.float32)
            sim_rec = query_vecs @ rec.T
            sim = torch.maximum(sim, sim_rec) if self.dual_ema_mode == "max" else 0.5 * (sim + sim_rec)
        if self.max_prototypes > 0:
            div_vecs, div_owner = [], []
            for ci, e in enumerate(entries):
                for p in e.diverse_protos:
                    div_vecs.append(p)
                    div_owner.append(ci)
            if div_vecs:
                d_mat = torch.stack(div_vecs, dim=0).to(device=device, dtype=torch.float32)
                d_sim = query_vecs @ d_mat.T
                owner_t = torch.tensor(div_owner, dtype=torch.long, device=device)[None, :].expand(len(query_vecs), -1)
                sim = sim.clone()
                sim.scatter_reduce_(1, owner_t, d_sim, reduce="amax", include_self=True)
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
        self.dormant_pool.pop(old_tid, None)
        new_rec.track_id = old_tid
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
    ) -> torch.Tensor:
        now = float(frame_idx)
        curr_records = {r.track_id: r for r in memory.records}

        for tid in set(prev_records.keys()) - set(curr_records.keys()):
            entry = self.active_entries.pop(tid, None)
            if entry is not None and entry.ema_proto is not None and entry.clean_count >= self.min_clean_obs:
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
        birth_set = set(birth_indices)
        valid_births = [j for j in birth_indices if 0 <= j < len(ids_list) and ids_list[j] >= 0]
        self.total_births += len(valid_births)
        matched_tids = {tid for j, tid in enumerate(ids_list) if tid >= 0 and j not in birth_set}
        cand_entries = list(self.dormant_pool.values())

        if valid_births and cand_entries and self.cos_thresh <= 1.0:
            b_vecs = F.normalize(id_feats[valid_births].detach().float(), dim=-1)
            sim = self._dual_sim(b_vecs, cand_entries)
            sim_np = sim.detach().cpu().numpy().astype(np.float64)
            n_b, n_c = sim_np.shape

            active_mu_np = active_std_np = None
            need_z = self.zscore_thresh > -9.0
            if need_z:
                act_entries = [
                    self.active_entries[t] for t in matched_tids
                    if t in self.active_entries and self.active_entries[t].clean_count >= 1
                ]
                if len(act_entries) >= 2:
                    act_sim = self._dual_sim(b_vecs, act_entries)
                    active_mu_np = act_sim.mean(dim=1).detach().cpu().numpy().astype(np.float64)
                    active_std_np = act_sim.std(dim=1, unbiased=False).clamp_min(0.03).detach().cpu().numpy().astype(np.float64)

            # Sparse-frame guard: when <2 active entries prevent z-score calibration, tighten absolute threshold slightly.
            eff_cos_thresh = min(0.95, self.cos_thresh + 0.05) if (need_z and active_mu_np is None) else self.cos_thresh

            # Build global optimal Hungarian assignment over valid (birth, dormant) pairs.
            large_cost = 1e6
            cost = np.full((n_b, n_c), large_cost, dtype=np.float64)
            for bi in range(n_b):
                row = sim_np[bi]
                for ci in range(n_c):
                    s_val = float(row[ci])
                    if s_val < eff_cos_thresh:
                        continue
                    if active_mu_np is not None:
                        z_val = (s_val - float(active_mu_np[bi])) / float(active_std_np[bi])
                        if z_val < self.zscore_thresh:
                            continue
                    cost[bi, ci] = -s_val

            row_ind, col_ind = linear_sum_assignment(cost)
            chosen = [
                (bi, ci) for bi, ci in zip(row_ind.tolist(), col_ind.tolist())
                if cost[bi, ci] < large_cost * 0.5
            ]
            owner_of_c = {ci: bi for bi, ci in chosen}
            used_b, used_c = set(), set()
            for bi, ci in chosen:
                s_val = float(sim_np[bi, ci])
                if n_c >= 2 and self.min_margin > 0.0:
                    # Reject if another dormant entry is a close competitor (excluding entries decisively owned by another birth).
                    ambiguous = False
                    for cj in range(n_c):
                        if cj == ci:
                            continue
                        other_b = owner_of_c.get(cj)
                        if other_b is not None and (float(sim_np[other_b, cj]) - float(sim_np[bi, cj])) >= self.min_margin:
                            continue
                        if (s_val - float(sim_np[bi, cj])) < self.min_margin:
                            ambiguous = True
                            break
                    if ambiguous:
                        continue
                self._commit_reactivation(
                    bi, ci, valid_births, cand_entries, curr_records,
                    ids, ids_list, now, used_b, used_c,
                )

        feats_norm = F.normalize(id_feats.detach().float(), dim=-1) if len(id_feats) else None
        step_slow, step_rec = 1.0 - self.ema, 1.0 - self.recent_ema
        for j, tid in enumerate(ids_list):
            if tid < 0:
                continue
            entry = self.active_entries.get(tid)
            if entry is None:
                entry = IdentityEntry(track_id=tid)
                self.active_entries[tid] = entry
            entry.last_time = now
            if max_other_iou[j] >= self.clean_iou_max or scores_list[j] < self.clean_score_min:
                continue
            z = feats_norm[j]
            entry.ema_proto = self._update_proto(entry.ema_proto, z, step_slow)
            entry.recent_proto = self._update_proto(entry.recent_proto, z, step_rec)
            self._update_diverse(entry, z)
            entry.clean_count += 1

        return ids
