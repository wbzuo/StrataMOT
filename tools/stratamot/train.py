"""Train causal OursTracker clips (single-device or torchrun DDP, optional AMP).

Checkpoints resume at epoch boundaries and store raw OursTracker weights so
single-GPU and multi-GPU checkpoints are interchangeable.
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _SCRIPT_DIR]
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def seed_loader_worker(worker_id):
    """DataLoader assigns a rank/epoch-specific torch seed to every new worker."""
    import numpy as np
    import torch
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_loader_epoch(generator, seed, rank, epoch):
    # A dedicated generator keeps worker creation out of the model/sampling RNG.
    generator.manual_seed(int(seed) + 1000003 * int(epoch) + 10007 * int(rank))


def dataset_fingerprint(dataset):
    manifest = [(name, split, sequence, len(annotations))
                for name, splits in sorted(dataset.annotations.items())
                for split, sequences in sorted(splits.items())
                for sequence, annotations in sorted(sequences.items())]
    return hashlib.sha256(json.dumps(manifest, separators=(",", ":")).encode()).hexdigest()


def merge_window_metrics(records):
    from tools.stratamot.engine import DERIVED_METRIC_KEYS
    merged = {}
    for record in records:
        for key, value in record.items():
            if key in DERIVED_METRIC_KEYS or key == "sampling_probability":
                continue
            if key.endswith("_max"):
                merged[key] = max(merged.get(key, float("-inf")), float(value))
            else:
                merged[key] = merged.get(key, 0.0) + float(value)
    return merged


def reduce_metrics(record, device):
    """Sum count numerators across ranks before calculating diagnostic ratios."""
    import torch
    import torch.distributed as dist
    from tools.stratamot.engine import finalize_metrics
    if not dist.is_available() or not dist.is_initialized():
        return finalize_metrics(record)
    rank_keys = [None] * dist.get_world_size()
    dist.all_gather_object(rank_keys, sorted(record))
    keys = sorted(set().union(*map(set, rank_keys)))
    result = {}
    for maximum in (False, True):
        selected = [key for key in keys if (key.endswith("_max") or key.startswith("grad_norm")
                                            or key == "skipped_step") == maximum]
        if not selected:
            continue
        values = torch.tensor([record.get(key, float("-inf") if maximum else 0.) for key in selected],
                              dtype=torch.float64, device=device)
        dist.all_reduce(values, op=dist.ReduceOp.MAX if maximum else dist.ReduceOp.SUM)
        for key, value in zip(selected, values.tolist()):
            if key == "loss" or key.startswith("loss_") or key in ("sampling_probability", "amp_scale"):
                value /= dist.get_world_size()
            result[key] = value
    return finalize_metrics(result)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-path", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--resume")
    parser.add_argument(
        "--allow-stage-switch",
        action="store_true",
        help="When using --resume, allow switching RIDE_TRAIN_MODE / RIDE_PARALLEL_EPOCHS "
             "(for controlled Stage A -> Stage B Hybrid ablations with identical optimizer/scheduler/RNG).",
    )
    parser.add_argument("--init-from", help="Warm-start model weights (strict=False) with fresh optimizer/epoch 0")
    parser.add_argument("--init-shared-from",
                        help="Copy same-name, same-shape tensors from a baseline init snapshot and align post-build RNG")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--train-sequences", nargs="+")
    parser.add_argument("--device")
    parser.add_argument("--amp", choices=("none", "bf16", "fp16"), default=None,
                        help="Mixed precision mode (overrides RIDE_AMP in config)")
    parser.add_argument("--stop-after-epoch", type=int, default=None,
                        help="Exit cleanly after saving this epoch checkpoint")
    return parser.parse_args()


def is_norm_selfattn_detr_param(name):
    """Exact 82-tensor subset updated in SportsMOT sm_ep7_77.479 (Norm + Self-Attn + query/level embeds)."""
    if name in ("query_embed.weight", "transformer.level_embed"):
        return True
    if name.startswith("input_proj.") and (name.endswith(".1.weight") or name.endswith(".1.bias")):
        return True
    if (name.startswith("transformer.encoder.layers.") or name.startswith("transformer.decoder.layers.")) and (
        ".norm1." in name or ".norm2." in name or ".norm3." in name
    ):
        return True
    if name.startswith("transformer.decoder.layers.") and (
        name.endswith(".self_attn.in_proj_weight") or name.endswith(".self_attn.in_proj_bias")
    ):
        return True
    return False


def _is_frozen_resnet_stem_param(name):
    """Official Deformable DETR / MOTIP always freezes ResNet stem + layer1 (11 tensors)."""
    return (
        name.startswith("backbone.0.body.")
        and "layer2" not in name
        and "layer3" not in name
        and "layer4" not in name
    )


def apply_detr_peft_mode(detector, mode="full"):
    """Apply explicit detector freezing policy: 'full', 'frozen', or 'norm_selfattn'."""
    mode = str(mode or "full").strip().lower()
    if mode not in ("full", "frozen", "norm_selfattn"):
        raise ValueError(f"Unsupported DETR_PEFT_MODE: {mode!r}")
    trainable = 0
    for name, p in detector.named_parameters():
        if mode == "full":
            flag = not _is_frozen_resnet_stem_param(name)
        elif mode == "frozen":
            flag = False
        else:
            flag = is_norm_selfattn_detr_param(name)
        p.requires_grad_(flag)
        if flag:
            trainable += 1
    if mode == "frozen":
        detector.eval()
    return trainable


def build_lr_scheduler(optimizer, config):
    """Build MultiStepLR (default) or ratio-preserving Cosine LambdaLR."""
    import torch

    sched_type = str(config.get("RIDE_LR_SCHEDULER", "multistep")).strip().lower()
    if sched_type == "multistep":
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer, config.get("SCHEDULER_MILESTONES", [6, 9]),
            gamma=float(config.get("SCHEDULER_GAMMA", 0.1)),
        )
    if sched_type == "cosine":
        t_max = max(1, int(config.get("EPOCHS", 10)))
        min_ratio = float(config.get("RIDE_MIN_LR_RATIO", 0.01))
        if not 0.0 <= min_ratio <= 1.0:
            raise ValueError("RIDE_MIN_LR_RATIO must be in [0, 1]")

        def _cosine_ratio(ep):
            progress = min(max(float(ep), 0.0), float(t_max)) / float(t_max)
            return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_cosine_ratio)
    raise ValueError(f"Unsupported RIDE_LR_SCHEDULER: {sched_type!r}")


def build_param_groups(model, config):
    """Group parameters matching DETR backbone/linear-proj LR scales and RIDE scale."""
    base_lr = float(config.get("LR", 1e-4))
    backbone_names = tuple(config.get("LR_BACKBONE_NAMES", ("backbone.0",)))
    backbone_scale = float(config.get("LR_BACKBONE_SCALE", 0.1))
    linear_proj_names = tuple(config.get("LR_LINEAR_PROJ_NAMES", ("reference_points", "sampling_offsets")))
    linear_proj_scale = float(config.get("LR_LINEAR_PROJ_SCALE", 0.05))
    ride_scale = float(config.get("RIDE_LR_SCALE", 1.0))
    qsc_proj_scale = config.get("RIDE_QUERY_SUPCON_PROJ_LR_SCALE")
    roi_reid_scale = config.get("RIDE_ROI_REID_LR_SCALE")

    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if qsc_proj_scale is not None and name.startswith("qsc_proj."):
            scale = float(qsc_proj_scale)
        elif roi_reid_scale is not None and name.startswith("appearance."):
            scale = float(roi_reid_scale)
        elif any(k in name for k in linear_proj_names):
            scale = linear_proj_scale
        elif any(k in name for k in backbone_names) or "backbone" in name:
            scale = backbone_scale
        elif not name.startswith("detector."):
            scale = ride_scale
        else:
            scale = 1.0
        groups.setdefault(scale, []).append(parameter)
    return [{"params": params, "lr": base_lr * scale, "lr_scale": scale} for scale, params in groups.items()]


def clip_gradients(model, config, accelerator=None):
    """Clip detector and RIDE association gradients separately when SEPARATE_CLIP_NORM is set."""
    import torch

    def clip(params, limit):
        if accelerator is not None and config.get("USE_ACCELERATE_CLIP_NORM", True):
            return accelerator.clip_grad_norm_(params, limit)
        return torch.nn.utils.clip_grad_norm_(params, limit, error_if_nonfinite=True)

    max_norm = float(config.get("MAX_CLIP_NORM", 0.1))
    separate = bool(config.get("SEPARATE_CLIP_NORM", False))
    if not separate:
        norm = float(clip(model.parameters(), max_norm))
        return {"grad_norm": norm}

    det_max_norm = float(config.get("DETR_MAX_CLIP_NORM", max_norm))
    ride_max_norm = float(config.get("RIDE_MAX_CLIP_NORM", max_norm))
    split_reid = bool(config.get("RIDE_ROI_REID_DETACH_BACKBONE", False))
    clip_by_group = bool(config.get("DETR_CLIP_BY_GROUP", False))
    backbone_names = tuple(config.get("LR_BACKBONE_NAMES", ("backbone.0",)))
    linear_proj_names = tuple(config.get("LR_LINEAR_PROJ_NAMES", ("reference_points", "sampling_offsets")))

    det_params, det_linproj, det_backbone, det_trans = [], [], [], []
    ride_params, reid_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad or p.grad is None:
            continue
        if name.startswith("detector."):
            if clip_by_group:
                if any(k in name for k in linear_proj_names):
                    det_linproj.append(p)
                elif any(k in name for k in backbone_names) or "backbone" in name:
                    det_backbone.append(p)
                else:
                    det_trans.append(p)
            else:
                det_params.append(p)
        elif split_reid and name.startswith("appearance."):
            reid_params.append(p)
        else:
            ride_params.append(p)

    ride_norm = float(clip(ride_params, ride_max_norm)) if ride_params else 0.0
    if clip_by_group:
        linproj_max = float(config.get("DETR_LINPROJ_CLIP_NORM", det_max_norm))
        backbone_max = float(config.get("DETR_BACKBONE_CLIP_NORM", det_max_norm))
        linproj_norm = float(clip(det_linproj, linproj_max)) if det_linproj else 0.0
        backbone_norm = float(clip(det_backbone, backbone_max)) if det_backbone else 0.0
        trans_norm = float(clip(det_trans, det_max_norm)) if det_trans else 0.0
        det_norm = max(linproj_norm, backbone_norm, trans_norm)
        out = {
            "grad_norm": max(det_norm, ride_norm),
            "grad_norm_det": det_norm,
            "grad_norm_det_linproj": linproj_norm,
            "grad_norm_det_backbone": backbone_norm,
            "grad_norm_det_trans": trans_norm,
            "grad_norm_ride": ride_norm,
        }
    else:
        det_norm = float(clip(det_params, det_max_norm)) if det_params else 0.0
        out = {"grad_norm": max(det_norm, ride_norm), "grad_norm_det": det_norm, "grad_norm_ride": ride_norm}

    if split_reid:
        reid_norm = float(clip(reid_params, ride_max_norm)) if reid_params else 0.0
        out["grad_norm_reid"] = reid_norm
        out["grad_norm"] = max(out["grad_norm"], reid_norm)
    return out


def _skipped_grad_norms(config):
    norms = {"grad_norm": 0.}
    if config.get("SEPARATE_CLIP_NORM", False):
        norms.update(grad_norm_det=0., grad_norm_ride=0.)
        if config.get("DETR_CLIP_BY_GROUP", False):
            norms.update(grad_norm_det_linproj=0., grad_norm_det_backbone=0., grad_norm_det_trans=0.)
        if config.get("RIDE_ROI_REID_DETACH_BACKBONE", False):
            norms["grad_norm_reid"] = 0.
    return norms


def safe_optimizer_step(model, optimizer, config, scaler=None, accelerator=None):
    """Let expected loss-scaling overflow skip an update on every DDP rank."""
    import torch
    import torch.distributed as dist

    if scaler is None or not scaler.is_enabled():
        parameters = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        if parameters:
            norms_per_param = torch._foreach_norm([p.grad for p in parameters])
            finite = torch.isfinite(torch.stack(norms_per_param)).all().to(dtype=torch.int32)
        else:
            finite = torch.ones((), dtype=torch.int32, device=next(model.parameters()).device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if not bool(finite):
            optimizer.zero_grad(set_to_none=True)
            return dict(_skipped_grad_norms(config), skipped_step=1, amp_scale=1.)
        norms = clip_gradients(model, config, accelerator)
        optimizer.step()
        return dict(norms, skipped_step=0, amp_scale=1.)

    scaler.unscale_(optimizer)
    parameters = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
    if parameters:
        norms_per_param = torch._foreach_norm([p.grad for p in parameters])
        finite = torch.isfinite(torch.stack(norms_per_param)).all().to(dtype=torch.int32)
    else:
        finite = torch.ones((), dtype=torch.int32, device=next(model.parameters()).device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if not bool(finite):
        # A rank with locally finite gradients must also skip if a peer overflowed.
        # update(new_scale) clears the optimizer stage using only public scaler
        # APIs. Reset the serialized growth tracker so isolated finite iterations
        # before this overflow cannot cause premature scale growth afterwards.
        state = scaler.state_dict()
        scaler.update(new_scale=float(state["scale"] * state["backoff_factor"]))
        state = scaler.state_dict()
        state["_growth_tracker"] = 0
        scaler.load_state_dict(state)
        return dict(_skipped_grad_norms(config), skipped_step=1, amp_scale=float(scaler.get_scale()))

    norms = clip_gradients(model, config)
    scaler.step(optimizer)
    scaler.update()
    return dict(norms, skipped_step=0, amp_scale=float(scaler.get_scale()))


def shard_indices(indices, rank, world_size):
    """Drop tail remainder so every DDP rank executes the exact same number of steps."""
    if world_size <= 1:
        return list(indices)
    usable = (len(indices) // world_size) * world_size
    return list(indices[:usable])[rank::world_size]


class DistributedClipSampler:
    """Wrap NaiveSampler so all ranks share the same epoch shuffle and step count."""

    def __init__(self, base_sampler, rank=0, world_size=1, batch_size=1, balance_load=False, seed=42):
        self.base_sampler = base_sampler
        self.rank = rank
        self.world_size = world_size
        self.batch_size = max(1, int(batch_size))
        self.balance_load = bool(balance_load)
        self.seed = int(seed)
        self._indices = []

    def _clip_density(self, info):
        anns = self.base_sampler.data_source.annotations[info["dataset"]][info["split"]][info["sequence"]]
        frames = info["frame_idxs"]
        if not frames:
            return 0
        probes = (frames[0], frames[len(frames) // 2], frames[-1])
        return sum(len(anns[f]["id"]) for f in probes)

    def prepare_for_epoch(self, epoch):
        self.base_sampler.prepare_for_epoch(epoch)
        items = list(self.base_sampler)
        if self.balance_load and self.world_size > 1 and items and isinstance(items[0], dict):
            group_size = self.world_size * self.batch_size
            usable = (len(items) // group_size) * group_size
            items = items[:usable]
            # Sort by crowd density, pack similar-density clips into each global step, then shuffle steps.
            items.sort(key=self._clip_density)
            groups = [items[i:i + group_size] for i in range(0, usable, group_size)]
            rng = random.Random(self.seed + 1000003 * int(epoch))
            rng.shuffle(groups)
            ordered = []
            for g in groups:
                sync_seed = rng.randrange(2 ** 31)
                # Assign interleaved per rank so each rank gets batch_size similar-density clips
                # and all ranks in the same global step share one target resize scale.
                for b_i in range(self.batch_size):
                    for r_i in range(self.world_size):
                        item = dict(g[r_i * self.batch_size + b_i])
                        item["sync_resize_seed"] = sync_seed
                        ordered.append(item)
            self._indices = shard_indices(ordered, self.rank, self.world_size)
        else:
            self._indices = shard_indices(items, self.rank, self.world_size)

    def __iter__(self):
        return iter(self._indices)

    def __len__(self):
        return len(self._indices)


def make_clip_wrapper(model, detector_criterion, criterion, config):
    """Wrap OursTracker clip forward into a single nn.Module.forward for clean DDP sync."""
    from torch import nn
    from tools.stratamot.engine import compute_clip
    from tools.stratamot.parallel_engine import compute_clip_parallel

    class _RIDEClipWrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
            self.detector_criterion = detector_criterion
            self.criterion = criterion
            self.config = config

        def forward(self, batch, epoch=0, memories=None, start=0, stop=None, run_diagnostics=True, mode="sequential"):
            if mode == "parallel":
                return compute_clip_parallel(
                    self.model, batch, self.detector_criterion, self.criterion, self.config,
                    epoch=epoch, run_diagnostics=run_diagnostics,
                )
            return compute_clip(self.model, batch, self.detector_criterion, self.criterion, self.config, epoch,
                                memories=memories, start=start, stop=stop, run_diagnostics=run_diagnostics)

    return _RIDEClipWrapper()


def main():
    args = arguments()
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    import yaml
    from torch.utils.data import DataLoader
    from data import build_dataset
    from data.naive_sampler import NaiveSampler
    from data.util import collate_fn
    from tools.stratamot.build import build_model, load_config, load_ours_state_dict, load_shared_state_dict
    from tools.stratamot.criterion import RIDECriterion
    from tools.stratamot.checkpoint import gather_rng_states, restore_rng_state, select_resume_rng
    from tools.stratamot.engine import sampling_probability

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_distributed = world_size > 1
    is_main = rank == 0

    if args.init_from and args.init_shared_from:
        raise ValueError("--init-from and --init-shared-from are mutually exclusive")
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("--max-steps must be positive")
    config = load_config(args.config_path)
    amp_mode = (args.amp or config.get("RIDE_AMP") or "none").lower()
    if amp_mode not in ("none", "bf16", "fp16"):
        raise ValueError(f"Unsupported AMP mode: {amp_mode}")
    config["RIDE_AMP"] = amp_mode

    accelerator = None
    if config.get("RIDE_USE_ACCELERATE", False):
        from accelerate import Accelerator, DistributedDataParallelKwargs
        if amp_mode == "fp16" or config.get("RIDE_BALANCE_LOAD", False):
            raise ValueError("Use the native backend for manual FP16 scaling or density-balanced sharding")
        ddp = DistributedDataParallelKwargs(find_unused_parameters=bool(config.get("RIDE_DDP_FIND_UNUSED", True)))
        accelerator = Accelerator(cpu=(args.device or config.get("DEVICE")) == "cpu",
                                  mixed_precision="no" if amp_mode == "none" else amp_mode,
                                  kwargs_handlers=[ddp])
        world_size, rank = accelerator.num_processes, accelerator.process_index
        local_rank = accelerator.local_process_index
        is_distributed, is_main = world_size > 1, accelerator.is_main_process

    checkpoint = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if not checkpoint.get("epoch_complete", False):
            raise ValueError("A smoke snapshot is not an exact epoch-boundary resume checkpoint")
        if args.train_sequences is None:
            args.train_sequences = checkpoint["config"].get("RIDE_TRAIN_SEQUENCES")
    config["RIDE_TRAIN_SEQUENCES"] = sorted(args.train_sequences) if args.train_sequences else None
    if checkpoint:
        runtime_keys = {"DEVICE", "OUTPUTS_DIR", "PREFETCH_FACTOR", "EPOCHS",
                        "RIDE_CPU_THREADS", "SUPER_CONFIG_PATH",
                        "RIDE_DIAGNOSTICS_INTERVAL", "RIDE_CONTEXT_DETR_CHUNK", "RIDE_DETR_GRAD_CHUNK",
                        "RIDE_PARALLEL_FRAME_CHUNK", "RIDE_DECODER_CKPT_EDGE_THRESH",
                        "RIDE_PAIR_HIST_CKPT", "RIDE_ROI_REID_CKPT", "RIDE_COARSE_GEOM_CKPT",
                        "RIDE_FUSED_ADAMW", "RIDE_BALANCE_LOAD", "RIDE_EVAL_AFTER_EPOCH",
                        "RIDE_EVAL_TEST_CONFIG", "RIDE_EVAL_VAL_GPUS", "RIDE_EVAL_TEST_GPUS"}
        if args.allow_stage_switch:
            runtime_keys = runtime_keys | {"RIDE_TRAIN_MODE", "RIDE_PARALLEL_EPOCHS"}
        saved = checkpoint["config"]
        from models.stratamot.detection_adapter import resolve_max_detections
        from models.stratamot.track_memory import resolve_assignment_protocol, resolve_history_length

        def _eff_val(cfg, k):
            if k == "RIDE_HISTORY_LENGTH":
                return resolve_history_length(cfg, default=None)
            if k == "RIDE_MAX_DETECTIONS":
                return resolve_max_detections(cfg, default=None)
            if k in ("RIDE_ASSIGNMENT_PROTOCOL", "ASSIGNMENT_PROTOCOL"):
                return resolve_assignment_protocol(cfg, default=None)
            if k == "RIDE_PARALLEL_GROUPS":
                return cfg.get(k, cfg.get("AUG_NUM_GROUPS"))
            if k == "RIDE_PARALLEL_OCCLUSION_PROB":
                return cfg.get(k, cfg.get("AUG_TRAJECTORY_OCCLUSION_PROB"))
            if k == "RIDE_SAMPLER_SEED":
                return cfg.get(k, 1025 if cfg.get("RIDE_MOTIP_PROTOCOL") else cfg.get("SEED"))
            if k == "RIDE_MATCHER_SOURCE":
                return cfg.get(k, "official_aux" if cfg.get("RIDE_MOTIP_PROTOCOL") else None)
            if k == "RIDE_DETR_FULL_CLIP_NORM":
                return cfg.get(k, True if cfg.get("RIDE_MOTIP_PROTOCOL") else None)
            return cfg.get(k)

        for key in (set(saved) | set(config)) - runtime_keys:
            if _eff_val(saved, key) != _eff_val(config, key):
                raise ValueError(f"Resume training configuration changed: {key}")
        select_resume_rng(checkpoint, rank, world_size)

    config["DEVICE"] = args.device or config.get("DEVICE", "cuda")
    torch.multiprocessing.set_sharing_strategy("file_system")
    allow_tf32 = bool(config.get("ALLOW_TF32", False))
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = allow_tf32
    device = accelerator.device if accelerator is not None else torch.device(config["DEVICE"])
    if accelerator is None and device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use --device cpu only for bounded validation")
        if is_distributed:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
    if accelerator is None and is_distributed and not dist.is_initialized():
        import datetime
        backend = "nccl" if device.type == "cuda" else "gloo"
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(minutes=30))

    try:
        seed = int(config.get("SEED", 42))
        random.seed(seed + rank)
        np.random.seed(seed + rank)
        torch.manual_seed(seed + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed(seed + rank)
        torch.set_num_threads(int(config.get("RIDE_CPU_THREADS", 4)))

        output = Path(args.output_dir or config["OUTPUTS_DIR"]).resolve()
        if is_main:
            if output.exists() and any(output.glob("*checkpoint.pth")) and not args.resume:
                raise FileExistsError(f"Existing checkpoint in {output}; choose a new directory or --resume")
            output.mkdir(parents=True, exist_ok=True)
            (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        if is_distributed:
            dist.barrier()

        dataset = build_dataset(config)
        if any(split != "train" for split in config["DATASET_SPLITS"]):
            raise ValueError("Training entry point only accepts train splits")
        if args.train_sequences:
            selected, found = set(args.train_sequences), set()
            for name in dataset.annotations:
                for split, sequences in dataset.annotations[name].items():
                    found.update(selected.intersection(sequences))
                    dataset.annotations[name][split] = {k: v for k, v in sequences.items() if k in selected}
            if found != selected:
                raise ValueError(f"Unknown train sequences: {sorted(selected - found)}")
        active_collate_fn = collate_fn

        default_sampler_seed = 1025 if bool(config.get("RIDE_MOTIP_PROTOCOL", False)) else seed
        sampler_seed = int(config.get("RIDE_SAMPLER_SEED", default_sampler_seed))
        base_sampler = NaiveSampler(dataset, config["SAMPLE_STEPS"], config["SAMPLE_LENGTHS"],
                                    config["SAMPLE_INTERVALS"], config.get("LENGTH_PER_ITERATION"), seed=sampler_seed)
        # Accelerate must see the complete sampler to shard and pad exactly once.
        sampler = base_sampler if accelerator is not None else DistributedClipSampler(
            base_sampler, rank=rank, world_size=world_size,
            batch_size=int(config.get("BATCH_SIZE", 1)),
            balance_load=bool(config.get("RIDE_BALANCE_LOAD", False)),
            seed=seed,
        )
        sampler.prepare_for_epoch(0)
        if not len(sampler):
            raise ValueError("No legal chronological clips for this rank")
        dataset_signature = dataset_fingerprint(dataset)
        if checkpoint and checkpoint.get("dataset_signature", dataset_signature) != dataset_signature:
            raise ValueError("Resume dataset sequence manifest changed")
        loader_generator = torch.Generator()
        seed_loader_epoch(loader_generator, seed, rank, 0)
        num_workers = int(config.get("NUM_WORKERS", 0))
        loader_kwargs = dict(
            batch_size=int(config.get("BATCH_SIZE", 1)),
            sampler=sampler,
            collate_fn=active_collate_fn,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            generator=loader_generator,
            worker_init_fn=seed_loader_worker,
            persistent_workers=(num_workers > 0),
        )
        if num_workers > 0 and config.get("PREFETCH_FACTOR") is not None:
            loader_kwargs["prefetch_factor"] = int(config["PREFETCH_FACTOR"])
        loader = DataLoader(dataset, **loader_kwargs)
        if accelerator is not None:
            # Keep ragged annotations on CPU. The clip engine moves tensors on demand.
            loader = accelerator.prepare_data_loader(loader, device_placement=False)
            if is_main:
                print(f"[accelerate] world_size={world_size} precision={accelerator.mixed_precision} "
                      f"clips={len(sampler)} batches_per_rank={len(loader)} even_batches={accelerator.even_batches}",
                      flush=True)

        model, detector_criterion = build_model(config, load_pretrain=not bool(args.resume or args.init_from))
        if args.init_from and not args.resume:
            init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
            missing, unexpected = load_ours_state_dict(model, init_ckpt.get("model", init_ckpt), strict=False)
            if is_main:
                print(f"[init-from] Loaded {args.init_from} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
        if args.init_shared_from and not args.resume:
            init_ckpt = torch.load(args.init_shared_from, map_location="cpu", weights_only=False)
            ckpt_seed = init_ckpt.get("seed")
            if ckpt_seed is not None and int(ckpt_seed) != seed:
                raise ValueError(
                    f"--init-shared-from seed ({ckpt_seed}) differs from config SEED ({seed})"
                )
            shared_stats = load_shared_state_dict(model, init_ckpt.get("model", init_ckpt))
            rng_by_rank = init_ckpt.get("post_build_rng_by_rank")
            rng_aligned = False
            if isinstance(rng_by_rank, list) and rank < len(rng_by_rank):
                rank_entry = rng_by_rank[rank]
                if "python" in rank_entry:
                    random.setstate(rank_entry["python"])
                if "numpy" in rank_entry:
                    np.random.set_state(rank_entry["numpy"])
                if "torch" in rank_entry:
                    torch.set_rng_state(rank_entry["torch"])
                rng_aligned = True
            if is_main:
                fresh_tracker = [k for k in shared_stats["fresh_new"] if not k.startswith("detector.")]
                print(
                    f"[init-shared-from] Loaded {args.init_shared_from} "
                    f"(loaded={shared_stats['loaded']}, skipped_shape={len(shared_stats['skipped_shape'])}, "
                    f"skipped_extra={len(shared_stats['skipped_extra'])}, fresh_tracker={len(fresh_tracker)}, "
                    f"rng_aligned={rng_aligned})",
                    flush=True,
                )
        detr_peft_mode = str(config.get("DETR_PEFT_MODE", "full")).strip().lower()
        if detr_peft_mode not in ("full", "frozen", "norm_selfattn"):
            raise ValueError(f"Unsupported DETR_PEFT_MODE: {detr_peft_mode!r}")
        freeze_detr = (
            detr_peft_mode == "frozen"
            or (config.get("DETR_NUM_TRAIN_FRAMES") is not None and int(config["DETR_NUM_TRAIN_FRAMES"]) == 0)
        )
        effective_peft = "frozen" if freeze_detr else detr_peft_mode
        trainable_detr_tensors = apply_detr_peft_mode(model.detector, effective_peft)
        if is_main:
            total_detr_tensors = sum(1 for _ in model.detector.parameters())
            print(f"[detr-peft] mode={effective_peft} trainable_tensors={trainable_detr_tensors}/{total_detr_tensors}", flush=True)
        model, detector_criterion = model.to(device), detector_criterion.to(device)
        criterion = RIDECriterion(config)

        param_groups = [
            {**g, "params": [p for p in g["params"] if p.requires_grad]}
            for g in build_param_groups(model, config)
        ]
        param_groups = [g for g in param_groups if g["params"]]
        use_fused_adamw = (
            device.type == "cuda"
            and bool(config.get("RIDE_FUSED_ADAMW", True))
            and all(p.is_cuda and p.is_floating_point() for g in param_groups for p in g["params"])
        )
        try:
            optimizer = torch.optim.AdamW(
                param_groups,
                weight_decay=float(config.get("WEIGHT_DECAY", 5e-4)),
                fused=use_fused_adamw,
            )
        except (TypeError, RuntimeError):
            optimizer = torch.optim.AdamW(
                param_groups,
                weight_decay=float(config.get("WEIGHT_DECAY", 5e-4)),
            )
        scheduler = build_lr_scheduler(optimizer, config)
        warmup_epochs = float(config.get("LR_WARMUP_EPOCHS", 0))
        acc_steps_init = max(1, int(config.get("ACCUMULATE_STEPS", 1)))
        opt_steps_per_epoch = max(1, math.ceil(len(loader) / float(acc_steps_init)))
        warmup_steps = max(0, int(round(warmup_epochs * opt_steps_per_epoch)))
        base_group_lrs = [group["lr"] for group in optimizer.param_groups]

        use_amp = accelerator is None and amp_mode != "none"
        amp_dtype = torch.bfloat16 if amp_mode == "bf16" else torch.float16
        use_scaler = amp_mode == "fp16" and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

        start_epoch, steps, optimizer_steps = 0, 0, 0
        if args.resume:
            load_ours_state_dict(model, checkpoint["model"], strict=True)
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            if use_scaler and checkpoint.get("scaler") is not None:
                scaler.load_state_dict(checkpoint["scaler"])
            start_epoch, steps = checkpoint["epoch"] + 1, checkpoint["steps"]
            optimizer_steps = int(checkpoint.get("optimizer_steps", steps))

        if bool(config.get("RIDE_COMPILE", False)) and hasattr(torch, "compile"):
            compile_mode = str(config.get("RIDE_COMPILE_MODE", "default"))
            if model.temporal_encoder is not None:
                model.temporal_encoder = torch.compile(model.temporal_encoder, dynamic=True, mode=compile_mode)
            model.layers = torch.nn.ModuleList(
                torch.compile(layer, dynamic=True, mode=compile_mode) for layer in model.layers
            )
            if is_main:
                print(f"[compile] Enabled torch.compile(dynamic=True, mode={compile_mode}) on RIDE temporal+relational layers", flush=True)

        wrapper = make_clip_wrapper(model, detector_criterion, criterion, config)
        find_unused = bool(config.get("RIDE_DDP_FIND_UNUSED", True))
        if accelerator is not None:
            # As in MOTIP, keep the epoch scheduler outside prepare().
            runner, optimizer = accelerator.prepare(wrapper, optimizer)
        else:
            runner = (DDP(wrapper, device_ids=[local_rank] if device.type == "cuda" else None,
                          find_unused_parameters=find_unused) if is_distributed else wrapper)
        # Building the model, DDP wrapper and optimizer may consume random
        # numbers. Restore every rank only after all initialization is finished.
        if checkpoint:
            restore_rng_state(select_resume_rng(checkpoint, rank, world_size), loader_generator, device)

        def _clean_state_dict(mod):
            return {k.replace("._orig_mod.", "."): v for k, v in mod.state_dict().items()}

        def save(path, epoch, epoch_complete):
            rank_rng = gather_rng_states(loader_generator, device)
            if not is_main:
                return
            payload = {
                "model": _clean_state_dict(model),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if use_scaler else None,
                "config": config,
                "epoch": epoch,
                "steps": steps,
                "optimizer_steps": optimizer_steps,
                "epoch_complete": epoch_complete,
                "world_size": world_size,
                "rng_by_rank": rank_rng,
                "rng": rank_rng[0],
                "dataset_signature": dataset_signature,
                "sampler_size_per_rank": len(sampler),
                "batches_per_rank": len(loader),
            }
            temporary = Path(str(path) + ".tmp")
            torch.save(payload, temporary)
            temporary.replace(path)

        train_mode = str(config.get("RIDE_TRAIN_MODE", "sequential")).strip().lower()
        if train_mode not in ("sequential", "parallel", "hybrid"):
            raise ValueError(f"Unsupported RIDE_TRAIN_MODE: {train_mode!r}")
        total_epochs = int(config.get("EPOCHS", 10))
        parallel_epochs = int(config.get("RIDE_PARALLEL_EPOCHS", max(1, total_epochs - 2)))
        acc_steps = max(1, int(config.get("ACCUMULATE_STEPS", 1)))
        use_roi_reid_m = bool(getattr(model, "use_roi_reid", False))
        need_context_reid_m = use_roi_reid_m and (
            bool(getattr(model, "use_pair_reid", False))
            or bool(getattr(model, "use_reid_gate_bias", False))
            or bool(getattr(model, "use_roi_rerank", False))
        )

        runner.train()
        if freeze_detr:
            model.detector.eval()
        run_steps = 0
        for epoch in range(start_epoch, total_epochs):
            use_parallel = (train_mode == "parallel") or (train_mode == "hybrid" and epoch < parallel_epochs)
            if is_main and train_mode != "sequential":
                print(f"[train-mode] epoch={epoch} mode={'parallel' if use_parallel else 'closed_loop_sequential'}", flush=True)
            sampler.prepare_for_epoch(epoch)
            seed_loader_epoch(loader_generator, seed, rank, epoch)
            if checkpoint and epoch == start_epoch:
                # Validate the saved epoch itself, since sample schedules may
                # intentionally change at the next epoch.
                sampler.prepare_for_epoch(int(checkpoint["epoch"]))
                if checkpoint.get("sampler_size_per_rank", len(sampler)) != len(sampler):
                    raise ValueError("Resume sampler size changed at the saved epoch")
                if checkpoint.get("batches_per_rank", len(loader)) != len(loader):
                    raise ValueError("Resume loader batch count changed at the saved epoch")
                sampler.prepare_for_epoch(epoch)
            optimizer.zero_grad(set_to_none=True)
            num_batches = len(loader)
            for batch_idx, batch in enumerate(loader):
                is_acc_boundary = ((batch_idx + 1) % acc_steps == 0) or (batch_idx + 1 == num_batches)
                if warmup_steps > 0 and optimizer_steps < warmup_steps:
                    warmup_factor = float(optimizer_steps + 1) / float(warmup_steps)
                    for group, base_lr in zip(optimizer.param_groups, base_group_lrs):
                        group["lr"] = base_lr * warmup_factor
                batch["images"] = batch["images"].to(device)
                input_h, input_w = int(batch["images"].tensors.shape[-2]), int(batch["images"].tensors.shape[-1])
                mem_ctx_peak_mb = 0.0
                mem_bwd_peak_mb = 0.0
                diag_interval = max(1, int(config.get("RIDE_DIAGNOSTICS_INTERVAL", 1)))
                run_diagnostics = (steps % diag_interval == 0)
                records = []
                clip_loss = 0.0

                try:
                    if use_parallel:
                        if device.type == "cuda":
                            torch.cuda.reset_peak_memory_stats(device)
                        amp_ctx = (torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=True)
                                   if use_amp else contextlib.nullcontext())
                        sync_ctx = (runner.no_sync() if (is_distributed and not is_acc_boundary)
                                    else contextlib.nullcontext())
                        with sync_ctx:
                            with amp_ctx:
                                loss, par_record = runner(batch, epoch, run_diagnostics=run_diagnostics, mode="parallel")
                            step_finite = torch.isfinite(loss).to(dtype=torch.int32)
                            if is_distributed:
                                dist.all_reduce(step_finite, op=dist.ReduceOp.MIN)
                            if not bool(step_finite):
                                raise FloatingPointError(f"Nonfinite parallel clip loss: {par_record}")
                            scaled_loss = loss / float(acc_steps) if acc_steps > 1 else loss
                            if accelerator is not None:
                                accelerator.backward(scaled_loss)
                            elif use_scaler:
                                scaler.scale(scaled_loss).backward()
                            else:
                                scaled_loss.backward()
                        clip_loss = float(loss.detach())
                        records.append(par_record)
                        del loss, scaled_loss
                        if device.type == "cuda":
                            mem_bwd_peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                    else:
                        unroll = int(config.get("RIDE_TBPTT_STEPS", 4))
                        if unroll < 1:
                            raise ValueError("RIDE_TBPTT_STEPS must be positive")
                        memories = []
                        length = batch["images"].tensors.shape[1]
                        context_frames = int(config.get("RIDE_CONTEXT_FRAMES", 0))
                        zero_ctx_prob = float(config.get("RIDE_ZERO_CONTEXT_PROB", 0.0))
                        skip_context = (
                            context_frames > 0 and zero_ctx_prob > 0.0
                            and random.Random(seed + 1000003 * epoch + steps).random() < zero_ctx_prob
                        )
                        if freeze_detr:
                            from tools.stratamot.engine import precompute_frozen_detr
                            amp_ctx = (torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=True)
                                       if use_amp else contextlib.nullcontext())
                            with amp_ctx:
                                pre_raw, pre_matches = {}, {}
                                if context_frames > 0 and not skip_context:
                                    cr, cm = precompute_frozen_detr(
                                        model, batch, detector_criterion, config,
                                        start=0, stop=min(context_frames, length),
                                        need_backbone_feats=need_context_reid_m,
                                    )
                                    pre_raw.update(cr)
                                    pre_matches.update(cm)
                                sr, sm = precompute_frozen_detr(
                                    model, batch, detector_criterion, config,
                                    start=context_frames, stop=length,
                                    need_backbone_feats=use_roi_reid_m,
                                )
                                pre_raw.update(sr)
                                pre_matches.update(sm)
                                batch["_cached_detr"] = (pre_raw, pre_matches)
                        if context_frames > 0 and not skip_context:
                            if device.type == "cuda":
                                torch.cuda.reset_peak_memory_stats(device)
                            amp_ctx = (torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=True)
                                       if use_amp else contextlib.nullcontext())
                            with torch.no_grad(), amp_ctx:
                                _, ctx_record = wrapper(batch, epoch, memories, 0, min(context_frames, length))
                            if device.type == "cuda":
                                mem_ctx_peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                            records.append(ctx_record)
                        if device.type == "cuda":
                            torch.cuda.reset_peak_memory_stats(device)
                        sup_windows = list(range(context_frames, length, unroll))
                        step_finite = torch.ones((), dtype=torch.int32, device=device)
                        for w_idx, start in enumerate(sup_windows):
                            is_last_window = (w_idx == len(sup_windows) - 1)
                            amp_ctx = (torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=True)
                                       if use_amp else contextlib.nullcontext())
                            sync_ctx = (runner.no_sync() if (is_distributed and (not is_last_window or not is_acc_boundary))
                                        else contextlib.nullcontext())
                            with sync_ctx:
                                with amp_ctx:
                                    loss, window_record = runner(batch, epoch, memories, start, min(start + unroll, length),
                                                                 run_diagnostics=run_diagnostics)
                                step_finite &= torch.isfinite(loss).to(dtype=torch.int32)
                                if is_last_window:
                                    if is_distributed:
                                        dist.all_reduce(step_finite, op=dist.ReduceOp.MIN)
                                    if not bool(step_finite):
                                        raise FloatingPointError(f"Nonfinite window loss: {window_record}")
                                scaled_loss = loss / float(acc_steps) if acc_steps > 1 else loss
                                if accelerator is not None:
                                    accelerator.backward(scaled_loss)
                                elif use_scaler:
                                    scaler.scale(scaled_loss).backward()
                                else:
                                    scaled_loss.backward()
                            clip_loss += float(loss.detach())
                            records.append(window_record)
                            del loss, scaled_loss
                        batch.pop("_cached_detr", None)
                        if device.type == "cuda":
                            mem_bwd_peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                except torch.OutOfMemoryError:
                    alloc_mb = torch.cuda.memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
                    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
                    res_mb = torch.cuda.memory_reserved(device) / (1024 ** 2) if device.type == "cuda" else 0.0
                    gt_cnt = sum(len(t["id"]) for ann in batch["annotations"] for t in ann)
                    print(
                        f"[OOM] rank={rank} epoch={epoch} step={steps + 1} mode={'parallel' if use_parallel else 'sequential'} "
                        f"hw=({input_h},{input_w}) gt={gt_cnt} alloc_mb={alloc_mb:.1f} peak_mb={peak_mb:.1f} reserved_mb={res_mb:.1f}",
                        file=sys.stderr, flush=True,
                    )
                    raise

                if is_acc_boundary:
                    norms = safe_optimizer_step(model, optimizer, config, scaler if use_scaler else None, accelerator)
                    optimizer.zero_grad(set_to_none=True)
                    optimizer_steps += 1 - int(norms["skipped_step"])
                else:
                    norms = dict(_skipped_grad_norms(config), skipped_step=0, amp_scale=1.0)
                steps += 1
                run_steps += 1
                record = merge_window_metrics(records)
                record.update(
                    loss=clip_loss,
                    sampling_probability=(0.0 if use_parallel else sampling_probability(config, epoch)),
                    input_pixels_max=float(input_h * input_w),
                    mem_ctx_peak_mb_max=float(mem_ctx_peak_mb),
                    mem_bwd_peak_mb_max=float(mem_bwd_peak_mb),
                    mem_alloc_mb_max=(torch.cuda.memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0),
                    mem_reserved_mb_max=(torch.cuda.memory_reserved(device) / (1024 ** 2) if device.type == "cuda" else 0.0),
                    **norms,
                )
                record = reduce_metrics(record, device)
                if is_main:
                    record.update(epoch=epoch, step=steps, optimizer_steps=optimizer_steps,
                                  world_size=world_size, amp=amp_mode)
                    line = json.dumps(record, allow_nan=False)
                    print(line, flush=True)
                    with (output / "train.jsonl").open("a") as handle:
                        handle.write(line + "\n")
                if args.max_steps and run_steps >= args.max_steps:
                    if is_distributed:
                        dist.barrier()
                    save(output / "smoke_checkpoint.pth", epoch, False)
                    if is_distributed:
                        dist.barrier()
                    return
            scheduler.step()
            if is_distributed:
                dist.barrier()
            save(output / f"epoch_{epoch}_checkpoint.pth", epoch, True)
            save(output / "latest_checkpoint.pth", epoch, True)
            if is_distributed:
                dist.barrier()
            if bool(config.get("RIDE_EVAL_AFTER_EPOCH", False)):
                import subprocess
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if is_distributed:
                    dist.barrier()
                if is_main:
                    ckpt_path = str(output / f"epoch_{epoch}_checkpoint.pth")
                    eval_script = str(Path(__file__).resolve().parent / "eval_dual_memory.py")
                    test_cfg = config.get("RIDE_EVAL_TEST_CONFIG")
                    default_val_gpus = "0,1,2,3" if test_cfg else ",".join(str(i) for i in range(max(1, world_size)))
                    val_gpus = str(config.get("RIDE_EVAL_VAL_GPUS", default_val_gpus))
                    val_dir = output / f"eval_val_ep{epoch}"
                    eval_env = dict(os.environ, MKL_THREADING_LAYER="GNU")
                    procs = []
                    if not val_dir.exists():
                        val_log = (output / f"eval_val_ep{epoch}.log").open("w")
                        p_val = subprocess.Popen(
                            [sys.executable, eval_script, "--config-path", str(args.config_path),
                             "--checkpoint", ckpt_path, "--output-dir", str(val_dir), "--gpus", val_gpus],
                            stdout=val_log, stderr=subprocess.STDOUT, env=eval_env,
                        )
                        procs.append(("val", p_val, val_log, output / f"eval_val_ep{epoch}.log"))
                    test_cfg = config.get("RIDE_EVAL_TEST_CONFIG")
                    if test_cfg:
                        test_gpus = str(config.get("RIDE_EVAL_TEST_GPUS", "4,5,6,7"))
                        test_dir = output / f"eval_test_ep{epoch}"
                        if not test_dir.exists():
                            test_log = (output / f"eval_test_ep{epoch}.log").open("w")
                            p_test = subprocess.Popen(
                                [sys.executable, eval_script, "--config-path", str(test_cfg),
                                 "--checkpoint", ckpt_path, "--output-dir", str(test_dir), "--gpus", test_gpus],
                                stdout=test_log, stderr=subprocess.STDOUT, env=eval_env,
                            )
                            procs.append(("test", p_test, test_log, output / f"eval_test_ep{epoch}.log"))
                    for tag, proc, log_fh, log_path in procs:
                        rc = proc.wait()
                        log_fh.close()
                        print(f"[post-epoch-eval] ep{epoch} {tag} rc={rc} log={log_path}", flush=True)
                if is_distributed:
                    dist.barrier()
            if args.stop_after_epoch is not None and epoch >= args.stop_after_epoch:
                return
    finally:
        if accelerator is not None:
            accelerator.end_training()
        elif is_distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
