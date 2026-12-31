"""Run strictly causal online tracking and, for complete sequences, TrackEval."""

import argparse
import hashlib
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


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluation_provenance(config, checkpoint, root, destination):
    import yaml

    inference_dtype = str(config.get("INFERENCE_DTYPE", "FP32")).upper()
    if inference_dtype != "FP32":
        raise ValueError("Evaluation currently supports INFERENCE_DTYPE=FP32 only")
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    destination = Path(destination)
    (destination / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (destination / "config.json").write_text(json.dumps(config, sort_keys=True, indent=2) + "\n")
    git = dict(commit=None, dirty=None)
    try:
        git["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                                       capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain=v1"], cwd=root,
                                capture_output=True, check=True).stdout
        git["dirty"] = bool(status)
    except (OSError, subprocess.CalledProcessError):
        pass
    return dict(resolved_config="config.yaml",
                resolved_config_sha256=hashlib.sha256(canonical.encode()).hexdigest(),
                checkpoint_sha256=_file_sha256(checkpoint), inference_dtype="FP32", git=git)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default=None)
    parser.add_argument("--sequences", nargs="+")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--max-longer", type=int)
    parser.add_argument("--bootstrap-empty", action="store_true")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--skip-trackeval", action="store_true")
    parser.add_argument("--device")
    args = parser.parse_args(argv)
    for name in ("max_frames", "max_longer"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        parser.error("--shard-id must be in [0, --num-shards)")
    return args


def split_dataset(config, split):
    from data.bft import BFT
    from data.dancetrack import DanceTrack
    from data.sportsmot import SportsMOT

    name = config["INFERENCE_DATASET"]
    classes = {"DanceTrack": DanceTrack, "SportsMOT": SportsMOT, "BFT": BFT}
    if name not in classes:
        raise ValueError(f"Evaluation supports DanceTrack/SportsMOT/BFT, got {name}")
    return classes[name](data_root=config["DATA_ROOT"], split=split, load_annotation=False)


def select_sequences(available, requested=None):
    available = set(available)
    if requested is None:
        selected = sorted(available)
    else:
        if len(set(requested)) != len(requested):
            raise ValueError("Sequence subset contains duplicate names")
        unknown = set(requested) - available
        if unknown:
            raise ValueError(f"Unknown evaluation sequences: {sorted(unknown)}")
        selected = sorted(requested)
    if not selected:
        raise ValueError("No evaluation sequences selected")
    return selected


def inference_settings(config, dormant_enabled):
    from models.stratamot.track_memory import resolve_assignment_protocol

    assignment = resolve_assignment_protocol(config)
    return {
        "motip_protocol": bool(config.get("RIDE_MOTIP_PROTOCOL", False)),
        "assignment_protocol": assignment,
        "id_thresh": float(config.get("ID_THRESH", 0.2)) if assignment == "object-max" else None,
        "dormant_enabled": dormant_enabled,
    }


def mot_rows(frame_number, track_ids, boxes, scores, image_hw, area_threshold=0, *, motip_protocol=False):
    if frame_number < 1:
        raise ValueError("MOT frame numbers start at 1")
    if len(track_ids) != len(boxes) or len(scores) != len(boxes):
        raise ValueError("Track IDs, boxes and scores must have matching lengths")
    height, width = image_hw
    if min(height, width) <= 0:
        raise ValueError("Image dimensions must be positive")
    if motip_protocol:
        from utils.box_ops import box_cxcywh_to_xywh

        # Keep the official tensor arithmetic before converting to Python floats.
        xywh = box_cxcywh_to_xywh(boxes) * boxes.new_tensor([width, height, width, height])
        valid = (boxes[:, 2] * width * boxes[:, 3] * height) > area_threshold
        return [
            f"{frame_number},{identity},{x},{y},{w},{h},1,-1,-1,-1\n"
            for identity, (x, y, w, h), keep in zip(track_ids.tolist(), xywh.tolist(), valid.tolist())
            if identity >= 0 and keep
        ]
    rows = []
    for identity, box, score in zip(track_ids.tolist(), boxes.detach().cpu().tolist(), scores.detach().cpu().tolist()):
        if identity < 0:
            continue
        cx, cy, bw, bh = box
        x, y = (cx - bw / 2) * width, (cy - bh / 2) * height
        bw, bh = bw * width, bh * height
        if bw <= 0 or bh <= 0 or bw * bh < area_threshold:
            continue
        rows.append(f"{frame_number},{identity},{x:.4f},{y:.4f},{bw:.4f},{bh:.4f},{score:.6f},-1,-1,-1\n")
    return rows


def trackeval_command(root, data_root, dataset, split, tracker_dir, seqmap_path, *, parallel_cores=1):
    return [
        sys.executable, str(Path(root) / "TrackEval/scripts/run_mot_challenge.py"),
        "--SPLIT_TO_EVAL", split, "--METRICS", "HOTA", "CLEAR", "Identity",
        "--GT_FOLDER", str(Path(data_root) / dataset / split),
        "--SEQMAP_FILE", str(seqmap_path), "--SKIP_SPLIT_FOL", "True",
        "--TRACKERS_TO_EVAL", "", "--TRACKER_SUB_FOLDER", "",
        "--USE_PARALLEL", str(parallel_cores > 1), "--NUM_PARALLEL_CORES", str(parallel_cores),
        "--PLOT_CURVES", "False",
        "--TRACKERS_FOLDER", str(tracker_dir),
    ]


def read_summary(path):
    lines = Path(path).read_text().splitlines()
    if len(lines) < 2:
        raise ValueError(f"Incomplete TrackEval summary: {path}")
    names, values = lines[0].split(), lines[1].split()
    if len(names) != len(values):
        raise ValueError(f"Malformed TrackEval summary: {path}")
    return dict(zip(names, map(float, values)))


def _iter_sequence_frames(sequence_dataset, limit, num_workers=0):
    if num_workers > 0 and limit > 1:
        from torch.utils.data import DataLoader, Dataset, Subset
        if isinstance(sequence_dataset, Dataset):
            subset = sequence_dataset if limit == len(sequence_dataset) else Subset(sequence_dataset, range(limit))
            loader = DataLoader(subset, batch_size=None, num_workers=num_workers, prefetch_factor=2)
            yield from loader
            return
    for index in range(limit):
        yield sequence_dataset[index]


def run_sequence(model, adapter, updater, sequence_dataset, config, device, destination,
                 max_frames=None, num_workers=0):
    import torch
    from models.stratamot.detection_adapter import run_detector_with_backbone_feats
    from models.stratamot.track_memory import TrackMemory, active_max_age, resolve_history_length
    from tools.stratamot.dormant_bank import build_dormant_bank

    dormant_bank = build_dormant_bank(config)
    memory = TrackMemory(
        hidden_dim=int(config.get("RIDE_DIM", config.get("FEATURE_DIM", 256))),
        history_length=resolve_history_length(config),
        max_age=active_max_age(config),
        dormant_bank=dormant_bank,
        anchor_grace_frames=float(config.get("RIDE_ANCHOR_GRACE_FRAMES", 0.0)),
        anchor_halflife=float(config.get("RIDE_ANCHOR_HALFLIFE", 0.0)),
    )
    limit = len(sequence_dataset) if max_frames is None else min(len(sequence_dataset), max_frames)
    area_threshold = float(config.get("AREA_THRESH", 0))
    image_hw = sequence_dataset.seq_hw()
    motip_protocol = bool(config.get("RIDE_MOTIP_PROTOCOL", False))
    use_roi_reid = bool(getattr(model, "use_roi_reid", False))
    compute_seconds = 0.0
    start = time.perf_counter()
    with Path(destination).open("w") as output, torch.no_grad():
        frames = _iter_sequence_frames(sequence_dataset, limit, num_workers=num_workers)
        for frame_no, (image, image_path) in enumerate(frames, 1):
            image = image.to(device)
            timestamp = frame_no if motip_protocol else int(Path(image_path).stem)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            frame_start = time.perf_counter()
            det_raw = run_detector_with_backbone_feats(model.detector, image, return_backbone_feats=use_roi_reid)
            if motip_protocol or area_threshold > 0:
                detections = adapter.select(det_raw, batch_index=0, image_hw=image_hw, area_threshold=area_threshold)
            else:
                detections = adapter.select(det_raw, batch_index=0)
            features, boxes, scores = detections["features"], detections["boxes"], detections["scores"]
            det_reid = (model.extract_roi_reid(det_raw, boxes, det_raw["valid_hw"], det_raw["padded_hw"], batch_index=0)
                        if use_roi_reid else None)
            state = memory.as_dict(timestamp, device=device, dtype=features.dtype)
            predictions = model(features, boxes, scores, state, det_reid=det_reid)
            identities = updater(memory, model, predictions, features, boxes, scores, timestamp, det_reid=det_reid)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            compute_seconds += time.perf_counter() - frame_start
            output.writelines(mot_rows(timestamp, identities.cpu(), boxes, scores, image_hw,
                                       area_threshold=area_threshold, motip_protocol=motip_protocol))
    elapsed = time.perf_counter() - start
    stats = {"frames": limit, "sequence_length": len(sequence_dataset), "wall_seconds": elapsed,
             "compute_seconds": compute_seconds, "fps_including_io": limit / elapsed if elapsed else 0,
             "fps_model_and_tracker": limit / compute_seconds if compute_seconds else 0}
    if dormant_bank is not None:
        stats["dormant_stats"] = {
            "total_births": dormant_bank.total_births,
            "total_reactivations": dormant_bank.total_reactivations,
        }
    return stats


def main(argv=None):
    args = arguments(argv)
    root = Path(__file__).resolve().parents[2]
    import torch
    from data.seq_dataset import SeqDataset
    from models.stratamot.detection_adapter import DetectionAdapter, run_detector_with_backbone_feats
    from models.stratamot.track_memory import resolve_assignment_protocol
    from models.stratamot.track_updater import TrackUpdater
    from tools.stratamot.build import build_model, load_config, load_ours_state_dict, validate_model_config

    config = load_config(args.config_path)
    config["RIDE_BOOTSTRAP_EMPTY"] = args.bootstrap_empty or bool(config.get("RIDE_BOOTSTRAP_EMPTY", False))
    allow_tf32 = bool(config.get("ALLOW_TF32", False))
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.set_num_threads(int(config.get("RIDE_CPU_THREADS", 4)))
    if args.device:
        config["DEVICE"] = args.device
    if args.max_longer is not None:
        config["INFERENCE_MAX_LONGER"] = args.max_longer
    device = torch.device(config.get("DEVICE", "cuda"))
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; pass --device cpu for smoke tests")
        torch.cuda.set_device(device)
    name, split = config["INFERENCE_DATASET"], args.split or config.get("INFERENCE_SPLIT", "val")
    dataset = split_dataset(config, split)
    sequences = select_sequences(dataset.sequence_infos, args.sequences)
    if args.num_shards > 1:
        sequences = sequences[args.shard_id::args.num_shards]
    checkpoint_path = Path(args.checkpoint).resolve()
    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Evaluation output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    tracker_dir = output_dir / "tracker"
    tracker_dir.mkdir()
    protocol = dict(
        checkpoint=str(checkpoint_path), dataset=name, split=split, device=str(device),
        sequences=list(sequences), expected_sequence_count=len(dataset.sequence_infos),
        **evaluation_provenance(config, checkpoint_path, root, output_dir),
        **inference_settings(config, bool(config.get("RIDE_DORMANT_ENABLED", False))),
    )
    model, _ = build_model(config, load_pretrain=False)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("config"):
        validate_model_config(checkpoint["config"], config)
    load_ours_state_dict(model, checkpoint.get("model", checkpoint), strict=True)
    model.to(device).eval()
    adapter = DetectionAdapter(config=config)
    updater = TrackUpdater(
        min_birth_score=float(config.get("NEWBORN_THRESH", 0.6)),
        bootstrap_empty=config["RIDE_BOOTSTRAP_EMPTY"],
        strict_birth=bool(config.get("RIDE_MOTIP_PROTOCOL", False)),
        protocol=resolve_assignment_protocol(config),
        id_thresh=float(config.get("ID_THRESH", 0.2)),
        velocity_ema=float(config.get("RIDE_VELOCITY_EMA", 1.0)),
    )
    statistics = {}
    max_longer = int(config.get("INFERENCE_MAX_LONGER") or 1440)
    max_shorter = min(int(config.get("INFERENCE_MAX_SHORTER") or 800), max_longer - 1)
    for sequence in sequences:
        frames = SeqDataset(
            seq_info=dataset.sequence_infos[sequence], image_paths=dataset.image_paths[sequence],
            max_shorter=max_shorter,
            max_longer=max_longer,
            size_divisibility=int(config.get("SIZE_DIVISIBILITY", 0)),
        )
        statistics[sequence] = run_sequence(model, adapter, updater, frames, config, device,
                                            tracker_dir / f"{sequence}.txt", args.max_frames,
                                            num_workers=args.num_workers)
    protocol["sequence_statistics"] = statistics
    has_gt = (split != "test") or (Path(config["DATA_ROOT"]) / name / split / sequences[0] / "gt" / "gt.txt").is_file()
    if args.max_frames is None and args.num_shards == 1 and has_gt and not args.skip_trackeval:
        seqmap = output_dir / "seqmap.txt"
        seqmap.write_text("name\n" + "\n".join(sequences) + "\n")
        with (output_dir / "trackeval.log").open("w") as log:
            subprocess.run(trackeval_command(root, config["DATA_ROOT"], name, split, tracker_dir, seqmap),
                           cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
        protocol["metrics"] = read_summary(tracker_dir / "pedestrian_summary.txt")
    (output_dir / "evaluation_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(json.dumps(protocol, indent=2), flush=True)


if __name__ == "__main__":
    main()
