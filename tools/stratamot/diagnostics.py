"""Post-forward, training-only identity diagnostics with explicit denominators.

These functions read GT labels only after inference. No GT-derived quantities
are returned to the model or used to modify its candidate set or memory.
"""
import torch
from models.stratamot.assignment import StructuredAssignment
from models.stratamot.track_memory import resolve_assignment_protocol


def _bidirectional_mask(scores, k):
    n, m = scores.shape
    result = torch.zeros_like(scores, dtype=torch.bool)
    if not n or not m:
        return result
    rows = scores.topk(min(k, m), dim=1).indices
    cols = scores.topk(min(k, n), dim=0).indices
    result.scatter_(1, rows, True)
    result.scatter_(0, cols, True)
    return result & torch.isfinite(scores)


@torch.no_grad()
def identity_diagnostics(outputs, det_ids, track_gt_ids, det_scores=None, min_birth_score=.6, config=None):
    """Return scalar sums/counts; callers must sum counts before taking ratios.

    Recall@K uses the union of both directed top-K sets before GT injection.
    Ranks include feasible Birth, rank 1 is best. Both comparisons use the same
    natural candidate mask, excluding any GT-forced edges. Missing correct IDs
    receive rank M+1 in both comparisons; rank_full_before_sum separately
    records the unpruned coarse rank. Recovery/conflict decisions apply the
    exact online assignment, including score-gated births and Reject. Coarse
    confidence uses the same final birth hypothesis and a neutral Reject logit,
    so these statistics measure scoring refinement, not an isolated relation
    intervention.
    Conflicts are groups whose coarse best hypothesis is the same existing
    track. Report both detection-level and completely-correct-group counts.
    """
    coarse = outputs['coarse_logits'].detach().float()
    assoc = outputs['assoc_logits'].detach().float()
    birth = outputs['birth_logits'].detach().float()
    n, m = coarse.shape
    device = coarse.device
    det_ids = torch.as_tensor(det_ids, dtype=torch.long, device=device)
    track_gt_ids = torch.as_tensor(track_gt_ids, dtype=torch.long, device=device)
    if assoc.shape != (n,m) or det_ids.shape != (n,) or track_gt_ids.shape != (m,):
        raise ValueError('Diagnostic identities and scores must align')
    names = ('candidate_recalled_8','candidate_recalled_16','candidate_total',
             'rank_before_sum','rank_after_sum','rank_count','recovery_count','recovery_total',
             'conflict_correct','conflict_total','conflict_group_correct','conflict_group_total',
             'c1_conflict_correct','c1_conflict_total',
             'rank_full_before_sum','rank_natural_missing','rank_natural_count')
    result = {name: coarse.new_zeros(()) for name in names}
    if not n:
        return result
    valid = det_ids >= 0
    target = torch.full((n,),m,dtype=torch.long,device=device)
    for j in valid.nonzero(as_tuple=True)[0].tolist():
        matches = ((track_gt_ids == det_ids[j]) & (track_gt_ids >= 0)).nonzero(as_tuple=True)[0]
        if len(matches):
            target[j] = matches[0]
    continuing = valid & (target < m)
    rows = continuing.nonzero(as_tuple=True)[0]
    result['candidate_total'] = continuing.sum().float()
    for k in (8,16):
        mask = _bidirectional_mask(coarse,k)
        result[f'candidate_recalled_{k}'] = mask[rows,target[rows]].sum().float()
    config = config or {}
    strict = bool(config.get("RIDE_MOTIP_PROTOCOL", False))
    natural = outputs.get('natural_candidate_mask', torch.isfinite(assoc)).to(device=device, dtype=torch.bool)
    if natural.shape != coarse.shape:
        raise ValueError('Natural candidate mask must align with association scores')
    # Old or synthetic outputs without an explicit natural mask can only expose
    # the finite candidate set. Never invent candidates from dense coarse scores.
    if det_scores is not None:
        det_scores = torch.as_tensor(det_scores, device=device, dtype=torch.float32)
        if det_scores.shape != (n,):
            raise ValueError('Detection scores must align with detection rows')
        ineligible = det_scores <= min_birth_score if strict else det_scores < min_birth_score
        feasible_birth = birth.masked_fill(ineligible, -torch.inf)
    else:
        feasible_birth = birth
    before = torch.cat((coarse.masked_fill(~natural, -torch.inf), feasible_birth[:,None]), dim=1)
    after = torch.cat((assoc.masked_fill(~natural, -torch.inf), feasible_birth[:,None]), dim=1)
    full_before = torch.cat((coarse, feasible_birth[:,None]), dim=1)
    # Only continuing IDs have an identity rank. Comparisons use strict score
    # inequalities: tied hypotheses share their best rank consistently.
    if len(rows):
        truth_before = before[rows,target[rows]]
        truth_after = after[rows,target[rows]]
        rank_before = 1+(before[rows] > truth_before[:,None]).sum(1)
        rank_after = 1+(after[rows] > truth_after[:,None]).sum(1)
        present = natural[rows, target[rows]]
        rank_before = torch.where(present & torch.isfinite(truth_before),rank_before,m+1)
        rank_after = torch.where(present & torch.isfinite(truth_after),rank_after,m+1)
        full_truth = full_before[rows, target[rows]]
        full_rank = 1 + (full_before[rows] > full_truth[:,None]).sum(1)
        full_rank = torch.where(torch.isfinite(full_truth), full_rank, m+1)
        result['rank_full_before_sum'] = full_rank.sum().float()
        result['rank_natural_missing'] = (~present).sum().float()
        result['rank_natural_count'] = present.sum().float()
        result['rank_before_sum'] = rank_before.sum().float()
        result['rank_after_sum'] = rank_after.sum().float()
        result['rank_count'] = coarse.new_tensor(len(rows))
    # Reject is a separate neutral decision, never mistaken for a GT newborn.
    decision_before = torch.cat((before, coarse.new_zeros(n, 1)), dim=1)
    confidence, prediction = decision_before.softmax(1).max(1)
    before_correct = torch.zeros(n,dtype=torch.bool,device=device)
    old = prediction < m
    before_correct[old] = track_gt_ids[prediction[old]] == det_ids[old]
    newborn = prediction == m
    before_correct[newborn] = target[newborn] == m
    decoded_outputs = dict(outputs, assoc_logits=assoc.masked_fill(~natural, -torch.inf))
    decoded = StructuredAssignment(
        min_birth_score=min_birth_score, strict_birth=strict,
        protocol=resolve_assignment_protocol(config),
        id_thresh=float(config.get("ID_THRESH", 0.2)),
    )(decoded_outputs, det_scores=det_scores)
    assigned = torch.full((n,),-1,dtype=torch.long,device=device)
    if len(decoded['matches']):
        j, i = decoded['matches'].unbind(1)
        assigned[j] = i
    assigned[decoded['births']] = m
    after_correct = torch.zeros(n,dtype=torch.bool,device=device)
    matched = (assigned >= 0) & (assigned < m)
    after_correct[matched] = track_gt_ids[assigned[matched]] == det_ids[matched]
    born = assigned == m
    after_correct[born] = target[born] == m
    high_wrong = valid & (confidence > .8) & ~before_correct
    result['recovery_total'] = high_wrong.sum().float()
    result['recovery_count'] = (high_wrong & after_correct).sum().float()
    for i in range(m):
        group = valid & (prediction == i)
        size = int(group.sum())
        if size >= 2:
            correct = after_correct[group].sum()
            result['conflict_total'] += size
            result['conflict_correct'] += correct
            result['conflict_group_total'] += 1
            result['conflict_group_correct'] += (correct == size).float()
        # C1 conflict: unmatched/duplicate detections competing with a GT-matched detection for track i
        unmatched_comp = (~valid) & (prediction == i)
        if size >= 1 and int(unmatched_comp.sum()) >= 1:
            result['c1_conflict_total'] += 1
            no_fp_stole = not bool((assigned[unmatched_comp] == i).any())
            valid_ok = bool(after_correct[group].all())
            result['c1_conflict_correct'] += float(no_fp_stole and valid_ok)
    return result
