"""One-to-one output decoding with explicit birth, rejection and miss hypotheses."""
import numpy as np
import torch
from scipy.special import softmax
from scipy.optimize import linear_sum_assignment


class StructuredAssignment:
    def __init__(self, min_birth_score=0.0, *, bootstrap_empty=False, dual_softmax=False, reject_bias=0.0,
                 strict_birth=True, protocol="hungarian", id_thresh=0.2):
        if not 0 <= min_birth_score <= 1:
            raise ValueError('min_birth_score must be a probability')
        if protocol not in ("hungarian", "object-max"):
            raise ValueError(f"Unknown assignment protocol: {protocol}")
        if protocol == "object-max" and dual_softmax:
            raise ValueError("dual_softmax applies only to Hungarian assignment")
        if not 0 <= id_thresh <= 1:
            raise ValueError("id_thresh must be a probability")
        self.protocol = protocol
        self.id_thresh = float(id_thresh)
        self.strict_birth = bool(strict_birth)
        self.min_birth_score = float(min_birth_score)
        self.bootstrap_empty = bool(bootstrap_empty)
        self.dual_softmax = bool(dual_softmax)
        self.reject_bias = float(reject_bias)

    @torch.no_grad()
    def batch(self, streams):
        """Pack one frame across independent streams, keeping each assignment problem separate."""
        if not streams:
            return []
        keys = ('assoc_logits', 'birth_logits', 'miss_logits')
        parts = []
        for out, scores in streams:
            parts.extend(out[key].detach() for key in keys)
            parts.append(scores.detach())
        device = parts[0].device
        # A single device-to-host barrier for all streams, including ragged and empty ones.
        packed = torch.cat([x.reshape(-1).float() for x in parts]).cpu()
        chunks = packed.split([x.numel() for x in parts])
        views = iter(chunk.view_as(x) for x, chunk in zip(parts, chunks))
        results = []
        for _ in streams:
            cpu_out = {key: next(views) for key in keys}
            results.append(self(cpu_out, next(views)))
        if device.type != 'cpu':
            indices = ('matches', 'births', 'rejects', 'misses')
            tensors = [result[key] for result in results for key in indices]
            flat = torch.cat([x.reshape(-1) for x in tensors]).to(device, non_blocking=True)
            chunks = iter(flat.split([x.numel() for x in tensors]))
            for result in results:
                for key in indices:
                    result[key] = next(chunks).view_as(result[key])
        return results

    @torch.no_grad()
    def __call__(self, outputs, det_scores=None):
        assoc = outputs['assoc_logits'].detach().float()
        birth = outputs['birth_logits'].detach().float()
        miss = outputs['miss_logits'].detach().float()
        # A fixed zero background energy anchors Birth calibration.
        n, m = assoc.shape
        device = assoc.device
        if birth.shape != (n,) or miss.shape != (m,):
            raise ValueError('Association, birth and miss dimensions must agree')

        # Single device-to-host barrier for assoc/birth/miss (+ optional tensor det_scores).
        score_tensor = det_scores.detach().float() if isinstance(det_scores, torch.Tensor) else None
        if device.type != 'cpu':
            parts = [assoc.reshape(-1), birth.reshape(-1), miss.reshape(-1)]
            if score_tensor is not None and score_tensor.device == device:
                parts.append(score_tensor.reshape(-1))
                packed_cpu = torch.cat(parts).cpu()
                off_a, off_b, off_m = assoc.numel(), birth.numel(), miss.numel()
                assoc_np = packed_cpu[:off_a].view(n, m).numpy()
                birth_np = packed_cpu[off_a:off_a + off_b].view(n).numpy()
                miss_np = packed_cpu[off_a + off_b:off_a + off_b + off_m].view(m).numpy()
                scores_np = packed_cpu[off_a + off_b + off_m:].view_as(score_tensor).numpy()
            else:
                packed_cpu = torch.cat(parts).cpu()
                off_a, off_b = assoc.numel(), birth.numel()
                assoc_np = packed_cpu[:off_a].view(n, m).numpy()
                birth_np = packed_cpu[off_a:off_a + off_b].view(n).numpy()
                miss_np = packed_cpu[off_a + off_b:].view(m).numpy()
                scores_np = (score_tensor.cpu().numpy() if score_tensor is not None
                             else (np.asarray(det_scores, dtype=np.float32) if det_scores is not None else None))
        else:
            assoc_np = assoc.numpy()
            birth_np = birth.numpy()
            miss_np = miss.numpy()
            scores_np = (score_tensor.cpu().numpy() if score_tensor is not None
                         else (np.asarray(det_scores, dtype=np.float32) if det_scores is not None else None))
        reject_np = np.full(n, self.reject_bias, dtype=np.float32)

        if not np.isfinite(birth_np).all() or not np.isfinite(miss_np).all():
            raise ValueError('Birth and miss logits must be finite')
        if np.isnan(assoc_np).any() or np.isposinf(assoc_np).any():
            raise ValueError('Association logits may contain only finite values or -inf')

        available_birth = np.ones(n, dtype=bool)
        if scores_np is not None:
            if scores_np.shape != (n,) or not np.isfinite(scores_np).all():
                raise ValueError('Detection scores must be finite and align with detections')
            available_birth = (scores_np > np.float32(self.min_birth_score) if self.strict_birth
                               else scores_np >= self.min_birth_score)

        # Keep birth calibrated against 0.0 so negative reject_bias recovers crowded matches without spamming births.
        use_birth = available_birth & (birth_np > 0.0)
        if self.bootstrap_empty and m == 0 and det_scores is not None and not use_birth.any():
            use_birth = available_birth

        if self.protocol == "object-max":
            matches_np, unmatched_rows, miss_cols = self._object_max(assoc_np, birth_np, reject_np, available_birth)
        else:
            unmatched = np.where(use_birth, birth_np, reject_np)
            matches_np, unmatched_rows, miss_cols = self._hungarian(assoc_np, unmatched, miss_np)
        birth_rows = unmatched_rows[use_birth[unmatched_rows]]
        reject_rows = unmatched_rows[~use_birth[unmatched_rows]]
        birth_arr = birth_rows.astype(np.int64)
        return {
            'matches': torch.from_numpy(matches_np).to(device=device),
            'births': torch.from_numpy(birth_arr).to(device=device),
            'rejects': torch.from_numpy(reject_rows.astype(np.int64)).to(device=device),
            'misses': torch.from_numpy(miss_cols.astype(np.int64)).to(device=device),
            '_matches_list': matches_np.tolist(),
            '_births_list': birth_arr.tolist(),
        }

    def _object_max(self, assoc, birth, reject, available_birth):
        """MOTIP-style row probability decoding aligned with the (M + 2) training CE [assoc, birth, reject].

        Eligible rows keep both birth and reject slots in the softmax denominator (matching
        StrataMOTCriterion with BIRTH_ALIGN_SCORE=True); ineligible rows mask birth to -inf.
        Duplicate track claims go to the highest confidence, with earlier detections winning exact ties.
        """
        n, m = assoc.shape
        if n == 0:
            return np.empty((0, 2), dtype=np.int64), np.empty((0,), dtype=np.int64), np.arange(m, dtype=np.int64)
        b_eff = np.where(available_birth, birth, -np.inf)
        probs = softmax(np.column_stack((assoc, b_eff, reject)), axis=1)
        choices = probs.argmax(axis=1)
        scores = probs[np.arange(n), choices]
        winners = np.full(m, -1, dtype=np.int64)
        for j in np.flatnonzero((choices < m) & (scores >= self.id_thresh)):
            i = choices[j]
            if winners[i] < 0 or scores[j] > scores[winners[i]]:
                winners[i] = j
        matched = np.zeros(n, dtype=bool)
        matched[winners[winners >= 0]] = True
        rows = np.flatnonzero(matched)
        matches = np.column_stack((rows, choices[rows])).astype(np.int64, copy=False)
        return matches, np.flatnonzero(~matched), np.flatnonzero(winners < 0)

    def _hungarian(self, assoc_np, unmatched, miss_np):
        n, m = assoc_np.shape
        cost = np.full((n + m, m + n), np.inf, dtype=np.float64)
        if self.dual_softmax and n > 0 and m > 0:
            row_logits = np.concatenate((assoc_np.astype(np.float64), unmatched[:, None].astype(np.float64)), axis=1)
            row_exp = np.exp(row_logits - np.max(row_logits, axis=1, keepdims=True))
            row_prob = row_exp / np.sum(row_exp, axis=1, keepdims=True)
            col_logits = np.concatenate((assoc_np.astype(np.float64), miss_np[None, :].astype(np.float64)), axis=0)
            col_exp = np.exp(col_logits - np.max(col_logits, axis=0, keepdims=True))
            col_prob = col_exp / np.sum(col_exp, axis=0, keepdims=True)
            finite_mask = np.isfinite(assoc_np)
            gm = np.sqrt(row_prob[:, :m] * col_prob[:n, :])
            cost[:n, :m] = np.where(finite_mask, -gm, np.inf)
            j = np.arange(n)
            cost[j, m + j] = -0.5 * row_prob[:, m]
            i = np.arange(m)
            cost[n + i, i] = -0.5 * col_prob[n, :]
        else:
            if n > 0 and m > 0:
                cost[:n, :m] = -assoc_np
            if n > 0:
                j = np.arange(n)
                cost[j, m + j] = -unmatched
            if m > 0:
                i = np.arange(m)
                cost[n + i, i] = -miss_np
        cost[n:, m:] = 0.0

        row, col = linear_sum_assignment(cost)
        matched = (row < n) & (col < m)
        unmatched_rows = row[(row < n) & (col >= m)]
        miss_cols = col[(row >= n) & (col < m)]

        matches_np = np.stack((row[matched], col[matched]), axis=-1).astype(np.int64) if matched.any() else np.empty((0, 2), dtype=np.int64)
        return matches_np, unmatched_rows, miss_cols


def teacher_assignment(det_ids, track_gt_ids):
    """Training-only supervision; never insert this mapping into model memory.

    False positives are ignored by teacher writeback. Duplicate track ownership
    after a closed-loop error is resolved in stable slot order, one-to-one.
    """
    matches, births, used = [], [], set()
    det_list = det_ids.detach().cpu().tolist()
    trk_list = track_gt_ids.detach().cpu().tolist()
    by_id = {}
    for i, tid in enumerate(trk_list):
        if tid >= 0:
            by_id.setdefault(tid, []).append(i)
    for j, identity in enumerate(det_list):
        if identity < 0:
            continue
        free = next((i for i in by_id.get(identity, ()) if i not in used), None)
        if free is None:
            births.append(j)
        else:
            matches.append((j, free))
            used.add(free)
    device = det_ids.device
    return {
        'matches': torch.tensor(matches, dtype=torch.long, device=device).reshape(-1, 2),
        'births': torch.tensor(births, dtype=torch.long, device=device),
        'rejects': (det_ids < 0).nonzero(as_tuple=True)[0],
        'misses': torch.tensor([i for i in range(len(trk_list)) if i not in used],
                               dtype=torch.long, device=device),
    }
