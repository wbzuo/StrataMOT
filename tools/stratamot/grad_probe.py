#!/usr/bin/env python3
"""Measure per-loss gradient norms and pairwise cosine similarities on shared detector weights.

Answers directly whether weighted auxiliary objectives (Orth-QSC, RoI-ReID) dominate or
conflict with detection supervision on the exact same real training clips, without mutating
any loss weights or model parameters.

Example:
    PYTHONPATH=. python tools/stratamot/grad_probe.py \
        --config-path configs/stratamot/experiments/p0_dt_e1_3ep.yaml \
        --checkpoint ./outputs/stratamot/p0_dt_e1_3ep/epoch_2_checkpoint.pth \
        --num-batches 8 --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import statistics
import sys

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _SCRIPT_DIR]
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import build_dataset
from data.naive_sampler import NaiveSampler
from data.util import collate_fn
from tools.stratamot.build import build_model, load_config, load_ours_state_dict
from tools.stratamot.criterion import RIDECriterion
from tools.stratamot.parallel_engine import compute_clip_parallel


def _flat_grad_vector(params, loss, *, retain_graph=True):
    if not torch.is_tensor(loss) or not loss.requires_grad:
        return None
    grads = torch.autograd.grad(loss, params, retain_graph=retain_graph, allow_unused=True)
    parts = [
        (g.detach().float().reshape(-1) if g is not None else torch.zeros(p.numel(), dtype=torch.float32, device=p.device))
        for p, g in zip(params, grads)
    ]
    return torch.cat(parts, dim=0)


def _cosine(a, b):
    if a is None or b is None:
        return float("nan")
    na = float(a.norm().item())
    nb = float(b.norm().item())
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(torch.dot(a, b).item() / (na * nb))


def probe_batch_gradients(model, batch, detector_criterion, criterion, config, *, seed=42):
    """Run controlled identical-RNG single-term forward passes to isolate each loss's gradient on DETR."""
    detr_params = [p for p in model.detector.parameters() if p.requires_grad]
    terms = {
        "det": dict(
            config,
            DETR_LOSS_WEIGHT=1.0,
            RIDE_QUERY_SUPCON_WEIGHT=0.0,
            RIDE_ROI_REID_LOSS_WEIGHT=0.0,
            RIDE_ROI_REID_FG_BCE_WEIGHT=0.0,
            RIDE_ASSOC_LOSS_WEIGHT=0.0,
            RIDE_COARSE_LOSS_WEIGHT=0.0,
            RIDE_UNMATCHED_LOSS_WEIGHT=0.0,
            RIDE_BIRTH_LOSS_WEIGHT=0.0,
            RIDE_MISS_LOSS_WEIGHT=0.0,
            RIDE_MOTION_LOSS_WEIGHT=0.0,
        ),
        "qsc": dict(
            config,
            DETR_LOSS_WEIGHT=0.0,
            RIDE_ROI_REID_LOSS_WEIGHT=0.0,
            RIDE_ROI_REID_FG_BCE_WEIGHT=0.0,
            RIDE_ASSOC_LOSS_WEIGHT=0.0,
            RIDE_COARSE_LOSS_WEIGHT=0.0,
            RIDE_UNMATCHED_LOSS_WEIGHT=0.0,
            RIDE_BIRTH_LOSS_WEIGHT=0.0,
            RIDE_MISS_LOSS_WEIGHT=0.0,
            RIDE_MOTION_LOSS_WEIGHT=0.0,
        ),
        "reid": dict(
            config,
            DETR_LOSS_WEIGHT=0.0,
            RIDE_QUERY_SUPCON_WEIGHT=0.0,
            RIDE_ASSOC_LOSS_WEIGHT=0.0,
            RIDE_COARSE_LOSS_WEIGHT=0.0,
            RIDE_UNMATCHED_LOSS_WEIGHT=0.0,
            RIDE_BIRTH_LOSS_WEIGHT=0.0,
            RIDE_MISS_LOSS_WEIGHT=0.0,
            RIDE_MOTION_LOSS_WEIGHT=0.0,
        ),
        "track": dict(
            config,
            DETR_LOSS_WEIGHT=0.0,
            RIDE_QUERY_SUPCON_WEIGHT=0.0,
            RIDE_ROI_REID_LOSS_WEIGHT=0.0,
            RIDE_ROI_REID_FG_BCE_WEIGHT=0.0,
        ),
    }
    vecs = {}
    losses = {}
    for name, cfg_term in terms.items():
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        crit_t = RIDECriterion(cfg_term)
        model.zero_grad(set_to_none=True)
        loss, _ = compute_clip_parallel(
            model, batch, detector_criterion, crit_t, cfg_term, epoch=0, run_diagnostics=False
        )
        losses[name] = float(loss.detach().item())
        vecs[name] = _flat_grad_vector(detr_params, loss, retain_graph=False)

    norms = {k: (float(v.norm().item()) if v is not None else 0.0) for k, v in vecs.items()}
    cos = {
        "cos(det,qsc)": _cosine(vecs["det"], vecs["qsc"]),
        "cos(det,reid)": _cosine(vecs["det"], vecs["reid"]),
        "cos(det,track)": _cosine(vecs["det"], vecs["track"]),
        "cos(qsc,reid)": _cosine(vecs["qsc"], vecs["reid"]),
        "ratio(qsc/det)": norms["qsc"] / max(norms["det"], 1e-12),
        "ratio(reid/det)": norms["reid"] / max(norms["det"], 1e-12),
        "ratio(track/det)": norms["track"] / max(norms["det"], 1e-12),
    }
    return {"losses": losses, "grad_norms": norms, "relations": cos}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config-path", required=True)
    p.add_argument("--checkpoint", default=None, help="Optional checkpoint; defaults to DETR_PRETRAIN in config.")
    p.add_argument("--num-batches", type=int, default=8)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-json", default=None)
    args = p.parse_args()

    cfg = load_config(args.config_path)
    device = torch.device(args.device)
    model, det_crit = build_model(cfg, load_pretrain=(args.checkpoint is None))
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        load_ours_state_dict(model, ckpt.get("model", ckpt), strict=True)
    model.to(device).train()
    det_crit.to(device)
    crit = RIDECriterion(cfg)

    ds = build_dataset(cfg)
    sampler = NaiveSampler(
        ds, cfg["SAMPLE_STEPS"], cfg["SAMPLE_LENGTHS"], cfg["SAMPLE_INTERVALS"],
        cfg.get("LENGTH_PER_ITERATION"), seed=int(cfg.get("RIDE_SAMPLER_SEED", 1025)),
    )
    sampler.prepare_for_epoch(0)
    loader = DataLoader(ds, batch_size=int(cfg.get("BATCH_SIZE", 1)), sampler=sampler,
                        collate_fn=collate_fn, num_workers=2)

    records = []
    for idx, batch in enumerate(loader):
        if idx >= args.num_batches:
            break
        batch["images"] = batch["images"].to(device)
        rec = probe_batch_gradients(model, batch, det_crit, crit, cfg, seed=args.seed + idx)
        records.append(rec)
        gn = rec["grad_norms"]
        rel = rec["relations"]
        print(
            f"[batch {idx:02d}] ||g_det||={gn['det']:.3f} ||g_qsc||={gn['qsc']:.3f} "
            f"||g_reid||={gn['reid']:.3f} ||g_trk||={gn['track']:.3f} | "
            f"qsc/det={rel['ratio(qsc/det)']:.2f}x reid/det={rel['ratio(reid/det)']:.2f}x | "
            f"cos(det,qsc)={rel['cos(det,qsc)']:+.3f} cos(det,reid)={rel['cos(det,reid)']:+.3f}",
            flush=True,
        )

    summary = {"config": args.config_path, "checkpoint": args.checkpoint, "num_batches": len(records), "summary": {}}
    for section in ("grad_norms", "relations", "losses"):
        summary["summary"][section] = {}
        for k in records[0][section]:
            vals = [r[section][k] for r in records if not np.isnan(r[section][k])]
            if vals:
                summary["summary"][section][k] = {
                    "mean": round(statistics.mean(vals), 4),
                    "median": round(statistics.median(vals), 4),
                }
    print("\n=== GRADIENT PROBE SUMMARY (MEDIAN / MEAN) ===")
    print(json.dumps(summary["summary"], indent=2))
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
