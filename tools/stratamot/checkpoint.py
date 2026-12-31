"""Rank-local random streams needed for exact epoch-boundary continuation."""
import random

import numpy as np
import torch
import torch.distributed as dist


def capture_rng_state(loader_generator=None, device=None):
    device = torch.device(device or "cpu")
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "device_type": device.type,
            "loader": loader_generator.get_state() if loader_generator is not None else None}


def restore_rng_state(state, loader_generator=None, device=None):
    device = torch.device(device or "cpu")
    if state.get("device_type", device.type) != device.type:
        raise ValueError("Exact resume requires the saved training device type")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if device.type == "cuda" and state.get("cuda") is not None:
        cuda = state["cuda"]
        # Legacy single-device files stored all visible CUDA RNG streams.
        if isinstance(cuda, list):
            index = device.index if device.index is not None else torch.cuda.current_device()
            cuda = cuda[index]
        torch.cuda.set_rng_state(cuda.cpu(), device)
    if loader_generator is not None and state.get("loader") is not None:
        loader_generator.set_state(state["loader"].cpu())


def gather_rng_states(loader_generator=None, device=None):
    state = capture_rng_state(loader_generator, device)
    if not dist.is_available() or not dist.is_initialized():
        return [state]
    states = [None] * dist.get_world_size()
    dist.all_gather_object(states, state)
    return states


def select_resume_rng(checkpoint, rank=0, world_size=1):
    saved_world_size = int(checkpoint.get("world_size", 1))
    if saved_world_size != world_size:
        raise ValueError(f"Exact resume world size changed: {saved_world_size} -> {world_size}; "
                         "load weights for a new run instead")
    states = checkpoint.get("rng_by_rank")
    if states is None:
        if world_size == 1 and "rng" in checkpoint:
            return checkpoint["rng"]
        raise ValueError("Checkpoint lacks the per-rank random state required for exact DDP resume")
    if len(states) != world_size or not 0 <= rank < world_size:
        raise ValueError("Checkpoint rank random states do not match the current process group")
    return states[rank]
