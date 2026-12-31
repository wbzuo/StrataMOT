"""Multi-GPU strictly causal online evaluator with L3 Read-Only Dormant Identity Bank."""
import argparse
import json
import os
from pathlib import Path
import shutil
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
from models.stratamot.detection_adapter import run_detector_with_backbone_feats
from models.stratamot.unified_memory import UnifiedIdentityMemory
from tools.stratamot.build import build_model, load_config, load_stratamot_state_dict, validate_model_config
from tools.stratamot.dormant_bank import (
    add_dormant_arguments, build_dormant_bank, dormant_cli_overrides, resolve_dormant_parameters,
)
from tools.stratamot.evaluate import (
    _iter_sequence_frames, evaluation_provenance, inference_settings, mot_rows, read_summary,
    split_dataset, trackeval_command,
)


def merge_shard_trackers(out, expected, num_shards):
    expected = set(expected)
    if not expected:
        raise ValueError("Evaluation split has no sequences")
    files = {}
    for sid in range(num_shards):
        for path in (out / f"shard_{sid}" / "tracker").glob("*.txt"):
            if path.stem in files:
                raise ValueError(f"Duplicate tracker sequence across shards: {path.stem}")
            files[path.stem] = path
    missing = sorted(expected - files.keys())
    extra = sorted(files.keys() - expected)
    if missing or extra:
        raise ValueError(f"Incomplete tracker split: missing={missing}, unexpected={extra}")
    tracker_dir = out / "tracker"
    for path in files.values():
        shutil.copy2(path, tracker_dir / path.name)
    if {p.stem for p in tracker_dir.glob("*.txt")} != expected:
        raise ValueError("Merged tracker directory differs from the expected split")
    return sorted(expected)


@torch.no_grad()
def run_shard(args):
    cfg = load_config(args.config_path)
    allow_tf32 = bool(cfg.get("ALLOW_TF32", False))
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = allow_tf32

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    validate_model_config(ckpt["config"], cfg)
    model, _ = build_model(cfg, load_pretrain=False)
    model_use_roi_reid = bool(getattr(model, "use_roi_reid", False))
    load_stratamot_state_dict(model, ckpt["model"], strict=True)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    model.to(device).eval()

    split = args.split or cfg.get("INFERENCE_SPLIT", "val")
    ds_obj = split_dataset(cfg, split)
    all_seqs = sorted(ds_obj.sequence_infos.keys())
    seqs = [s for idx, s in enumerate(all_seqs) if idx % args.num_shards == args.shard_id]

    area_thresh = float(cfg.get("AREA_THRESH", 0))
    vel_ema = float(cfg.get("VELOCITY_EMA", 0.6)) if args.velocity_ema is None else float(args.velocity_ema)
    vel_jump_gate = bool(args.velocity_jump_gate or cfg.get("VELOCITY_JUMP_GATE", False))
    reject_bias = float(cfg.get("REJECT_BIAS", 0.0)) if args.reject_bias is None else float(args.reject_bias)

    out_dir = Path(args.output_dir)
    tracker_dir = out_dir / "tracker"
    tracker_dir.mkdir(parents=True, exist_ok=True)

    total_births = total_reactivations = 0
    params = resolve_dormant_parameters(cfg, args)
    dormant_enabled = False
    motip_protocol = bool(cfg.get("MOTIP_PROTOCOL", True))

    max_longer = int(cfg.get("INFERENCE_MAX_LONGER") or 1440)
    max_shorter = min(int(cfg.get("INFERENCE_MAX_SHORTER") or 800), max_longer - 1)
    for seq in seqs:
        seq_ds = SeqDataset(
            seq_info=ds_obj.sequence_infos[seq],
            image_paths=ds_obj.image_paths[seq],
            max_shorter=max_shorter,
            max_longer=max_longer,
            size_divisibility=int(cfg.get("SIZE_DIVISIBILITY", 0)),
        )
        orig_hw = seq_ds.seq_hw()
        bank = build_dormant_bank(cfg, args)
        dormant_enabled = bank is not None
        memory = UnifiedIdentityMemory.from_config(
            cfg,
            dormant_bank=bank,
            velocity_ema=vel_ema,
            dual_softmax=bool(args.dual_softmax or cfg.get("DUAL_SOFTMAX", False)),
            velocity_jump_gate=vel_jump_gate,
            reject_bias=reject_bias,
        )

        with (tracker_dir / f"{seq}.txt").open("w") as f_out:
            frames = _iter_sequence_frames(seq_ds, len(seq_ds), num_workers=2)
            for frame_no, (image, image_path) in enumerate(frames, 1):
                frame_idx = frame_no if motip_protocol else int(Path(image_path).stem)
                raw = run_detector_with_backbone_feats(
                    model.detector, image.to(device), return_backbone_feats=model_use_roi_reid
                )
                if motip_protocol or area_thresh > 0:
                    sel = model.detection_adapter.select(raw, batch_index=0, image_hw=orig_hw, area_threshold=area_thresh)
                else:
                    sel = model.detection_adapter.select(raw, batch_index=0)
                feats, boxes, scores = sel["features"], sel["boxes"], sel["scores"]
                det_reid = (model.extract_roi_reid(raw, boxes, raw["valid_hw"], raw["padded_hw"], batch_index=0)
                            if model_use_roi_reid else None)
                hist = memory.read(frame_idx, device=device, dtype=feats.dtype)
                out = model(feats, boxes, scores, hist, det_reid=det_reid)
                ids = memory.write(model, out, feats, boxes, scores, frame_idx, det_reid=det_reid)
                for row in mot_rows(frame_idx, ids.cpu(), boxes, scores, orig_hw,
                                    area_threshold=area_thresh, motip_protocol=motip_protocol):
                    f_out.write(row)

        seq_stats = memory.lifecycle_stats()
        total_births += seq_stats["total_births"]
        total_reactivations += seq_stats["total_reactivations"]

    stats = {
        "total_births": total_births,
        "total_reactivations": total_reactivations,
        "dormant_enabled": dormant_enabled,
        "use_roi_dormant": dormant_enabled and params["use_roi_reid"] and model_use_roi_reid,
    }
    (out_dir / "shard_stats.json").write_text(json.dumps(stats))


def run_multi_gpu(args):
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpus:
        raise ValueError("--gpus must contain at least one GPU identifier")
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
    params = resolve_dormant_parameters(cfg, args)
    tracker_dir = out / "tracker"
    tracker_dir.mkdir(parents=True)
    checkpoint_path = Path(args.checkpoint).resolve()
    provenance = evaluation_provenance(cfg, checkpoint_path, root, out)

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
                *dormant_cli_overrides(args),
                *(["--dual-softmax"] if args.dual_softmax else []),
                *(["--velocity-ema", str(args.velocity_ema)] if args.velocity_ema is not None else []),
                *(["--velocity-jump-gate"] if args.velocity_jump_gate else []),
                *(["--reject-bias", str(args.reject_bias)] if args.reject_bias is not None else []),
                "--worker",
            ]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONPATH=str(root), MKL_THREADING_LAYER="GNU")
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
    used_roi_dormant = dormant_enabled = False
    for sid in range(len(gpus)):
        st = json.loads((out / f"shard_{sid}" / "shard_stats.json").read_text())
        tot_b += st["total_births"]
        tot_r += st["total_reactivations"]
        dormant_enabled = dormant_enabled or st["dormant_enabled"]
        used_roi_dormant = used_roi_dormant or bool(st["use_roi_dormant"])

    seqmap = out / "seqmap.txt"
    seqmap.write_text("name\n" + "\n".join(seqs) + "\n")
    metrics = None
    if not args.skip_trackeval:
        cmd = trackeval_command(root, cfg["DATA_ROOT"], name, split, tracker_dir, seqmap, parallel_cores=min(8, len(gpus)))
        with (out / "trackeval.log").open("w") as log:
            subprocess.run(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
        metrics = read_summary(tracker_dir / "pedestrian_summary.txt")
    zip_out = None
    if args.zip_name:
        import zipfile
        zip_path = out / args.zip_name
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for txt in sorted(tracker_dir.glob("*.txt")):
                if txt.name not in ("pedestrian_summary.txt", "pedestrian_detailed.csv"):
                    zf.write(txt, arcname=txt.name)
        zip_out = str(zip_path)
    summary = {
        "dataset": name,
        "split": split,
        "checkpoint": str(checkpoint_path),
        **provenance,
        **inference_settings(cfg, dormant_enabled),
        "dormant_feature_source": ("roi_reid" if used_roi_dormant else "detr") if dormant_enabled else None,
        "l3_parameters": params if dormant_enabled else None,
        "expected_sequence_count": len(expected),
        "total_births": tot_b,
        "total_reactivations": tot_r,
        "num_sequences": len(seqs),
        "zip_path": zip_out,
        "total_seconds": time.perf_counter() - t0,
        "metrics": metrics,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if metrics is not None:
        bank_label = f"cos={params['cos_thresh']:.2f}" if dormant_enabled else "no-dormant"
        print(
            f"[{name}/{split} {bank_label} | react={tot_r}/{tot_b}] "
            f"HOTA={metrics['HOTA']:.3f} DetA={metrics['DetA']:.3f} AssA={metrics['AssA']:.3f} "
            f"AssRe={metrics['AssRe']:.3f} AssPr={metrics['AssPr']:.3f} IDF1={metrics['IDF1']:.3f} "
            f"IDs={int(metrics['IDs'])} IDSW={int(metrics['IDSW'])} ({summary['total_seconds']:.1f}s)",
            flush=True,
        )
    else:
        print(
            f"[{name}/{split} seqs={len(seqs)} | react={tot_r}/{tot_b}] "
            f"zip={zip_out} ({summary['total_seconds']:.1f}s)",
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
    add_dormant_arguments(p)
    p.add_argument("--dual-softmax", action="store_true")
    p.add_argument("--velocity-ema", type=float, default=None)
    p.add_argument("--velocity-jump-gate", action="store_true")
    p.add_argument("--reject-bias", type=float, default=None)
    p.add_argument("--skip-trackeval", action="store_true")
    p.add_argument("--zip-name", default=None)
    p.add_argument("--worker", action="store_true")
    args = p.parse_args()
    if args.worker:
        run_shard(args)
    else:
        run_multi_gpu(args)


if __name__ == "__main__":
    main()
