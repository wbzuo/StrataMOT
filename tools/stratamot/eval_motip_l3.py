"""Multi-GPU evaluator attaching P0 L3 Dormant Bank (DETR or Quadrant RoI) to official MOTIP."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import time

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _SCRIPT_DIR]
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from data.seq_dataset import SeqDataset
from models.misc import load_checkpoint
from models.motip import build as build_motip
from models.stratamot.appearance import PureVisualAppearanceHead, pairwise_box_iou
from models.stratamot.dual_memory import DualTimescaleIdentityBank
from models.runtime_tracker import RuntimeTracker
from tools.stratamot.build import load_config
from tools.stratamot.dormant_bank import (
    add_dormant_arguments, dormant_cli_overrides, resolve_dormant_parameters,
)
from tools.stratamot.eval import merge_shard_trackers
from tools.stratamot.evaluate import _iter_sequence_frames, mot_rows, read_summary, split_dataset, trackeval_command
from utils.box_ops import box_cxcywh_to_xywh


@dataclass
class _MotipTrackRecord:
    """Minimal record view expected by DualTimescaleIdentityBank."""
    track_id: int
    anchor_feature: object = None
    query: object = None
    reid_proto: object = None
    reid_count: int = 0


class _MotipMemoryAdapter:
    def __init__(self, track_ids):
        self.records = [_MotipTrackRecord(track_id=int(tid)) for tid in track_ids]


def _max_other_iou(boxes: torch.Tensor) -> list[float]:
    n = len(boxes)
    if n <= 1:
        return [0.0] * n
    iou = pairwise_box_iou(boxes.float()).clone()
    iou.fill_diagonal_(0.0)
    return iou.max(dim=1).values.cpu().tolist()


def resolve_motip_l3_mode(
    no_l3: bool,
    roi_reid_ckpt: str | None = None,
    dormant_feature_source: str = "auto",
) -> str | None:
    """Resolve effective L3 feature source ('detr', 'roi', or None for T0 no-L3)."""
    if no_l3:
        return None
    source = str(dormant_feature_source or "auto").lower()
    if source == "auto":
        return "roi" if roi_reid_ckpt else "detr"
    if source not in ("detr", "roi"):
        raise ValueError(f"Unsupported dormant_feature_source: {dormant_feature_source!r}")
    if source == "roi" and not roi_reid_ckpt:
        raise ValueError("--dormant-feature-source roi requires --roi-reid-ckpt")
    return source


def resolve_motip_dormant_parameters(cfg, args=None, *, feature_source: str | None = None) -> dict:
    """Resolve L3 bank parameters for official MOTIP (no Ours anchor/query state to restore)."""
    if args is not None:
        if getattr(args, "restore_anchor", None) is True:
            raise ValueError("Official MOTIP does not support --restore-anchor (no Ours anchor slot).")
        q_alpha = getattr(args, "restore_query_alpha", None)
        if q_alpha is not None and float(q_alpha) > 0.0:
            raise ValueError("Official MOTIP does not support --restore-query-alpha > 0.")
    params = resolve_dormant_parameters(cfg, args)
    params["restore_anchor"] = False
    params["restore_query_alpha"] = 0.0
    if feature_source is not None:
        params["use_roi_reid"] = (feature_source == "roi")
    return params


def build_motip_dormant_bank(cfg, args=None, *, feature_source: str | None = None) -> DualTimescaleIdentityBank:
    params = resolve_motip_dormant_parameters(cfg, args, feature_source=feature_source)
    params.pop("dormant_age_mult", None)
    return DualTimescaleIdentityBank(**params)


def load_roi_reid_head(
    ckpt_path: str | Path,
    *,
    default_out_dim: int = 256,
    default_fpn_dim: int = 128,
) -> PureVisualAppearanceHead:
    """Load a standalone Stage-2 PureVisualAppearanceHead (or extract appearance.* from a full checkpoint)."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    app_cfg = {}
    if isinstance(payload, dict) and isinstance(payload.get("appearance"), dict):
        state_dict = payload["appearance"]
        app_cfg = payload.get("appearance_config") or {}
        cfg_block = payload.get("config") or {}
    elif isinstance(payload, dict):
        raw_sd = payload.get("model", payload)
        if any(k.startswith("appearance.") for k in raw_sd):
            state_dict = {
                k.removeprefix("appearance."): v
                for k, v in raw_sd.items()
                if k.startswith("appearance.")
            }
        else:
            state_dict = dict(raw_sd)
        cfg_block = payload.get("config") or {}
    else:
        raise ValueError(f"Unsupported RoI-ReID checkpoint payload type: {type(payload).__name__}")

    state_dict = {k.replace("._orig_mod.", "."): v for k, v in state_dict.items()}
    if not state_dict:
        raise ValueError(f"No appearance weights found in checkpoint: {ckpt_path}")

    fpn_dim = int(
        app_cfg.get("fpn_dim")
        or cfg_block.get("RIDE_ROI_REID_FPN_DIM")
        or (state_dict["gated_c234.projs.0.0.weight"].shape[0]
            if "gated_c234.projs.0.0.weight" in state_dict else default_fpn_dim)
    )
    out_dim = int(
        app_cfg.get("out_dim")
        or cfg_block.get("DETR_HIDDEN_DIM")
        or (state_dict["proj.4.weight"].shape[0]
            if "proj.4.weight" in state_dict else default_out_dim)
    )
    c2_dim = int(app_cfg.get("c2_dim", 256))
    c3_dim = int(app_cfg.get("c3_dim", 512))
    c4_dim = int(app_cfg.get("c4_dim", 1024))

    head = PureVisualAppearanceHead(
        out_dim=out_dim,
        fpn_dim=fpn_dim,
        c2_dim=c2_dim,
        c3_dim=c3_dim,
        c4_dim=c4_dim,
    )
    head.load_state_dict(state_dict, strict=True)
    for p in head.parameters():
        p.requires_grad_(False)
    return head.float().eval()


class MotipL3Tracker(RuntimeTracker):
    """Official RuntimeTracker wrapped with Birth-only L3 Dormant Identity Bank (DETR or RoI features)."""

    def __init__(
        self,
        *args,
        dormant_bank=None,
        appearance_head=None,
        dormant_feature_source: str = "detr",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        source = str(dormant_feature_source or "detr").lower()
        if source not in ("detr", "roi"):
            raise ValueError(f"Unsupported dormant_feature_source: {dormant_feature_source!r}")
        if dormant_bank is not None:
            if source == "roi" and appearance_head is None:
                raise ValueError("dormant_feature_source='roi' requires a non-None appearance_head.")
            # Official MOTIP tracks have no Ours anchor/query slot; guard against default bank settings.
            dormant_bank.restore_anchor = False
            dormant_bank.restore_query_alpha = 0.0
        self.dormant_bank = dormant_bank
        self.dormant_feature_source = source
        # Keep PureVisualAppearanceHead strictly in FP32 even if RuntimeTracker casts model to FP16.
        self.appearance_head = appearance_head.float().eval() if appearance_head is not None else None
        self._frame_counter = 0

    def _active_track_ids(self) -> set[int]:
        if self.trajectory_id_labels.shape[0] == 0 or self.trajectory_id_labels.shape[1] == 0:
            return set()
        labels = self.trajectory_id_labels[0].tolist()
        return {self.id_label_to_id[int(lbl)] for lbl in labels if int(lbl) in self.id_label_to_id}

    @torch.no_grad()
    def update(self, image, frame_idx: float | None = None):
        if frame_idx is None:
            frame_idx = float(self._frame_counter)
        self._frame_counter += 1

        prev_records = (
            self.dormant_bank.snapshot_before_step(_MotipMemoryAdapter(self._active_track_ids()))
            if self.dormant_bank is not None else None
        )

        use_roi = (self.dormant_bank is not None and self.dormant_feature_source == "roi")
        if use_roi:
            from models.stratamot.detection_adapter import run_detector_with_backbone_feats
            detr_out = run_detector_with_backbone_feats(self.model.detr, image, return_backbone_feats=True)
        else:
            detr_out = self.model(frames=image, part="detr")
        scores, categories, boxes, output_embeds = self._get_activate_detections(detr_out=detr_out)
        if self.only_detr:
            id_pred_labels = self.num_id_vocabulary * torch.ones(boxes.shape[0], dtype=torch.int64, device=boxes.device)
        else:
            id_pred_labels = self._get_id_pred_labels(boxes=boxes, output_embeds=output_embeds)

        keep_idxs = (id_pred_labels != self.num_id_vocabulary) | (scores > self.newborn_thresh)
        scores = scores[keep_idxs]
        categories = categories[keep_idxs]
        boxes = boxes[keep_idxs]
        output_embeds = output_embeds[keep_idxs]
        id_pred_labels = id_pred_labels[keep_idxs]

        n_activate_id_labels = 0
        n_newborn_targets = 0
        for i in range(len(id_pred_labels)):
            if id_pred_labels[i].item() != self.num_id_vocabulary:
                n_activate_id_labels += 1
                self.id_queue.add(id_pred_labels[i].item())
            else:
                n_newborn_targets += 1

        n_remaining_ids = len(self.id_queue) - n_activate_id_labels
        if n_newborn_targets > n_remaining_ids:
            keep_mask = torch.ones(len(id_pred_labels), dtype=torch.bool, device=id_pred_labels.device)
            newborn_idxs = id_pred_labels == self.num_id_vocabulary
            newborn_keep = torch.ones(int(newborn_idxs.sum().item()), dtype=torch.bool, device=id_pred_labels.device)
            newborn_keep[n_remaining_ids:] = False
            keep_mask[newborn_idxs] = newborn_keep
            scores = scores[keep_mask]
            categories = categories[keep_mask]
            boxes = boxes[keep_mask]
            output_embeds = output_embeds[keep_mask]
            id_pred_labels = id_pred_labels[keep_mask]

        birth_indices = [i for i, lbl in enumerate(id_pred_labels.tolist()) if lbl == self.num_id_vocabulary]
        id_labels = self._assign_newborn_id_labels(pred_id_labels=id_pred_labels)
        if len(torch.unique(id_labels)) != len(id_labels):
            raise RuntimeError(f"Duplicate id_labels assigned: {id_labels.tolist()}")

        ids = torch.tensor(
            [self.id_label_to_id[int(lbl)] for lbl in id_labels.tolist()],
            dtype=torch.int64,
        )

        for lbl in id_labels.tolist():
            self.id_queue.add(int(lbl))
        self._update_trajectory_infos(boxes=boxes, output_embeds=output_embeds, id_labels=id_labels)
        self._filter_out_inactive_tracks()

        if self.dormant_bank is not None:
            if use_roi:
                if len(boxes) > 0:
                    id_feats = self.appearance_head(
                        detr_out,
                        boxes,
                        detr_out["valid_hw"],
                        detr_out["padded_hw"],
                        batch_index=0,
                    )
                else:
                    id_feats = output_embeds.new_empty((0, self.appearance_head.out_dim), dtype=torch.float32)
                aux_feats = output_embeds
            else:
                id_feats = output_embeds
                aux_feats = None

            curr_adapter = _MotipMemoryAdapter(self._active_track_ids())
            new_ids = self.dormant_bank.step(
                memory=curr_adapter,
                prev_records=prev_records,
                ids=ids.clone(),
                id_feats=id_feats,
                det_scores=scores,
                max_other_iou=_max_other_iou(boxes),
                birth_indices=birth_indices,
                frame_idx=float(frame_idx),
                det_boxes=boxes,
                aux_feats=aux_feats,
            )
            labels_list = id_labels.tolist()
            for j in birth_indices:
                old_tid = int(new_ids[j].item())
                if old_tid != int(ids[j].item()):
                    self.id_label_to_id[int(labels_list[j])] = old_tid
                    ids[j] = old_tid

        self.current_track_results = {
            "score": scores,
            "category": categories,
            "bbox": box_cxcywh_to_xywh(boxes) * self.bbox_unnorm,
            "boxes_cxcywh": boxes,
            "id": ids,
        }


@torch.no_grad()
def run_shard(args):
    cfg = load_config(args.config_path)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    build_cfg = dict(cfg, DEVICE=str(device))
    model, _ = build_motip(config=build_cfg)
    load_checkpoint(model, path=args.checkpoint)
    model.to(device).eval()

    feature_source = resolve_motip_l3_mode(args.no_l3, args.roi_reid_ckpt, args.dormant_feature_source)
    appearance_head = None
    if feature_source == "roi":
        appearance_head = load_roi_reid_head(
            args.roi_reid_ckpt,
            default_out_dim=int(cfg.get("DETR_HIDDEN_DIM", 256)),
            default_fpn_dim=int(cfg.get("RIDE_ROI_REID_FPN_DIM", 128)),
        ).to(device).float().eval()

    split = args.split or cfg.get("INFERENCE_SPLIT", "val")
    ds_obj = split_dataset(cfg, split)
    all_seqs = sorted(ds_obj.sequence_infos.keys())
    seqs = [s for idx, s in enumerate(all_seqs) if idx % args.num_shards == args.shard_id]

    out_dir = Path(args.output_dir)
    tracker_dir = out_dir / "tracker"
    tracker_dir.mkdir(parents=True, exist_ok=True)

    dtype_str = str(cfg.get("INFERENCE_DTYPE", "FP32")).upper()
    dtype = torch.float16 if dtype_str == "FP16" else torch.float32
    max_longer = int(cfg.get("INFERENCE_MAX_LONGER") or 1440)
    max_shorter = min(int(cfg.get("INFERENCE_MAX_SHORTER") or 800), max_longer - 1)
    area_thresh = float(cfg.get("AREA_THRESH", 0))
    total_births = total_reactivations = 0

    for seq in seqs:
        seq_ds = SeqDataset(
            seq_info=ds_obj.sequence_infos[seq],
            image_paths=ds_obj.image_paths[seq],
            max_shorter=max_shorter,
            max_longer=max_longer,
            size_divisibility=int(cfg.get("SIZE_DIVISIBILITY", 0)),
            dtype=dtype,
        )
        orig_hw = seq_ds.seq_hw()
        bank = None if feature_source is None else build_motip_dormant_bank(cfg, args, feature_source=feature_source)
        tracker = MotipL3Tracker(
            model=model,
            sequence_hw=orig_hw,
            use_sigmoid=bool(cfg.get("USE_FOCAL_LOSS", False)),
            assignment_protocol=str(cfg.get("ASSIGNMENT_PROTOCOL", "hungarian")),
            miss_tolerance=int(cfg["MISS_TOLERANCE"]),
            det_thresh=float(cfg["DET_THRESH"]),
            newborn_thresh=float(cfg["NEWBORN_THRESH"]),
            id_thresh=float(cfg["ID_THRESH"]),
            area_thresh=int(area_thresh),
            only_detr=bool(cfg.get("INFERENCE_ONLY_DETR") or cfg.get("ONLY_DETR", False)),
            dtype=dtype,
            dormant_bank=bank,
            appearance_head=appearance_head,
            dormant_feature_source=feature_source or "detr",
        )
        with (tracker_dir / f"{seq}.txt").open("w") as f_out:
            for image, image_path in _iter_sequence_frames(seq_ds, len(seq_ds), num_workers=2):
                frame_idx = int(Path(image_path).stem)
                tracker.update(image.to(device), frame_idx=frame_idx)
                res = tracker.get_track_results()
                for row in mot_rows(frame_idx, res["id"].cpu(), res["boxes_cxcywh"], res["score"], orig_hw, area_threshold=0.0):
                    f_out.write(row)
        if bank is not None:
            total_births += bank.total_births
            total_reactivations += bank.total_reactivations

    stats = {
        "total_births": total_births,
        "total_reactivations": total_reactivations,
        "dormant_feature_source": feature_source,
    }
    (out_dir / "shard_stats.json").write_text(json.dumps(stats))


def run_multi_gpu(args):
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpus:
        raise ValueError("--gpus must contain at least one GPU identifier")
    feature_source = resolve_motip_l3_mode(args.no_l3, args.roi_reid_ckpt, args.dormant_feature_source)
    if feature_source == "roi" and not Path(args.roi_reid_ckpt).is_file():
        raise FileNotFoundError(f"RoI-ReID checkpoint not found: {args.roi_reid_ckpt}")

    out = Path(args.output_dir).resolve()
    root = Path(__file__).resolve().parents[2]
    cfg = load_config(args.config_path)
    name = cfg["INFERENCE_DATASET"]
    split = args.split or cfg.get("INFERENCE_SPLIT", "val")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Evaluation output directory is not empty: {out}")
    expected = sorted(split_dataset(cfg, split).sequence_infos)
    if not expected:
        raise ValueError(f"No sequences in {name}/{split}")
    params = None if feature_source is None else resolve_motip_dormant_parameters(cfg, args, feature_source=feature_source)
    tracker_dir = out / "tracker"
    tracker_dir.mkdir(parents=True)

    t0 = time.perf_counter()
    procs, handles = [], []
    try:
        for sid, gpu in enumerate(gpus):
            sdir = out / f"shard_{sid}"
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--config-path", str(args.config_path),
                "--checkpoint", str(args.checkpoint),
                "--output-dir", str(sdir),
                "--split", split,
                "--device", "cuda:0",
                "--shard-id", str(sid),
                "--num-shards", str(len(gpus)),
                "--dormant-feature-source", str(args.dormant_feature_source),
                *(["--roi-reid-ckpt", str(args.roi_reid_ckpt)] if args.roi_reid_ckpt else []),
                *dormant_cli_overrides(args),
                *(["--no-l3"] if args.no_l3 else []),
                "--worker",
            ]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONPATH=str(root), MKL_THREADING_LAYER="GNU")
            env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
            h = (out / f"shard_{sid}.log").open("w")
            handles.append(h)
            procs.append((sid, subprocess.Popen(cmd, cwd=root, env=env, stdout=h, stderr=subprocess.STDOUT)))
        failures = [(sid, rc) for sid, p in procs if (rc := p.wait()) != 0]
    except BaseException:
        for _, process in procs:
            if process.poll() is None:
                process.terminate()
        for _, process in procs:
            process.wait()
        raise
    finally:
        for handle in handles:
            handle.close()
    if failures:
        details = ", ".join(f"shard {sid} rc={rc} ({out / f'shard_{sid}.log'})" for sid, rc in failures)
        raise RuntimeError(f"Evaluation failed: {details}")

    seqs = merge_shard_trackers(out, expected, len(gpus))
    tot_b = tot_r = 0
    for sid in range(len(gpus)):
        st = json.loads((out / f"shard_{sid}" / "shard_stats.json").read_text())
        tot_b += st["total_births"]
        tot_r += st["total_reactivations"]

    seqmap = out / "seqmap.txt"
    seqmap.write_text("name\n" + "\n".join(seqs) + "\n")
    metrics = None
    if not args.skip_trackeval:
        cmd = trackeval_command(root, cfg["DATA_ROOT"], name, split, tracker_dir, seqmap, parallel_cores=min(8, len(gpus)))
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        metrics = read_summary(tracker_dir / "pedestrian_summary.txt")

    mode_str = (
        "official_motip_no_l3"
        if feature_source is None
        else f"official_motip_plus_l3_{feature_source}"
    )
    summary = {
        "mode": mode_str,
        "dataset": name,
        "split": split,
        "checkpoint": str(args.checkpoint),
        "roi_reid_ckpt": str(Path(args.roi_reid_ckpt).resolve()) if args.roi_reid_ckpt else None,
        "dormant_feature_source": feature_source,
        "l3_parameters": params,
        "expected_sequence_count": len(expected),
        "total_births": tot_b,
        "total_reactivations": tot_r,
        "num_sequences": len(seqs),
        "total_seconds": time.perf_counter() - t0,
        "metrics": metrics,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    tag = (
        "no-L3"
        if feature_source is None
        else f"{feature_source.upper()}-L3 cos={params['cos_thresh']:.2f} react={tot_r}/{tot_b}"
    )
    if metrics is not None:
        print(
            f"[MOTIP {name}/{split} | {tag}] "
            f"HOTA={metrics['HOTA']:.3f} DetA={metrics['DetA']:.3f} AssA={metrics['AssA']:.3f} "
            f"AssRe={metrics['AssRe']:.3f} AssPr={metrics['AssPr']:.3f} IDF1={metrics['IDF1']:.3f} "
            f"IDs={int(metrics['IDs'])} IDSW={int(metrics['IDSW'])} ({summary['total_seconds']:.1f}s)",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config-path", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--split", default=None)
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--no-l3", action="store_true")
    p.add_argument("--roi-reid-ckpt", default=None, help="Stage-2 PureVisualAppearanceHead checkpoint for T2 RoI-L3.")
    p.add_argument(
        "--dormant-feature-source",
        choices=("auto", "detr", "roi"),
        default="auto",
        help="L3 dormant bank feature source ('auto' uses 'roi' if --roi-reid-ckpt is set else 'detr').",
    )
    add_dormant_arguments(p)
    p.add_argument("--skip-trackeval", action="store_true")
    p.add_argument("--worker", action="store_true")
    args = p.parse_args()
    if args.worker:
        run_shard(args)
    else:
        run_multi_gpu(args)


if __name__ == "__main__":
    main()
