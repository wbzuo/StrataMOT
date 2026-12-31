"""Unified Identity Memory: single Active (L1+L2) <-> Dormant (L3 pure-visual) -> Expired lifecycle."""
from __future__ import annotations

from .dual_memory import DualTimescaleIdentityBank
from .track_memory import (
    TrackMemory,
    active_max_age,
    resolve_assignment_protocol,
    resolve_history_length,
)
from .track_updater import TrackUpdater


class UnifiedIdentityMemory:
    """Single-lifecycle identity memory unifying L1 (fast GRU slot), L2 (window + clean anchor),
    and L3 (position-invariant pure-visual dormant bank).
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        history_length: int = 29,
        max_age: float = 30,
        *,
        min_birth_score: float = 0.6,
        strict_birth: bool = True,
        protocol: str = "object-max",
        id_thresh: float = 0.2,
        bootstrap_empty: bool = False,
        velocity_ema: float = 0.6,
        reid_ema_min: float = 0.01,
        dual_softmax: bool = False,
        velocity_jump_gate: bool = False,
        reject_bias: float = 0.0,
        anchor_grace_frames: float = 0.0,
        anchor_halflife: float = 0.0,
        dormant_bank: DualTimescaleIdentityBank | None = None,
    ):
        self.active = TrackMemory(
            hidden_dim=hidden_dim,
            history_length=history_length,
            max_age=max_age,
            dormant_bank=dormant_bank,
            anchor_grace_frames=anchor_grace_frames,
            anchor_halflife=anchor_halflife,
        )
        self.updater = TrackUpdater(
            min_birth_score=min_birth_score,
            strict_birth=strict_birth,
            protocol=protocol,
            id_thresh=id_thresh,
            bootstrap_empty=bootstrap_empty,
            velocity_ema=velocity_ema,
            reid_ema_min=reid_ema_min,
            dual_softmax=dual_softmax,
            velocity_jump_gate=velocity_jump_gate,
            reject_bias=reject_bias,
        )

    @staticmethod
    def pure_visual_dormant_defaults() -> dict:
        """Frozen P0 pure-visual L3 defaults (zero spatial/anchor poisoning)."""
        return {
            "aux_weight": 0.0,
            "spatial_vel": 0.0,
            "spatial_penalty": 0.0,
            "restore_anchor": False,
            "restore_query_alpha": 0.0,
        }

    @classmethod
    def from_config(
        cls,
        cfg: dict,
        *,
        dormant_bank: DualTimescaleIdentityBank | None = None,
        velocity_ema: float | None = None,
        dual_softmax: bool = False,
        velocity_jump_gate: bool = False,
        reject_bias: float | None = None,
    ) -> "UnifiedIdentityMemory":
        return cls(
            hidden_dim=int(cfg.get("DETR_HIDDEN_DIM", cfg.get("FEATURE_DIM", 256))),
            history_length=resolve_history_length(cfg),
            max_age=active_max_age(cfg),
            strict_birth=bool(cfg.get("MOTIP_PROTOCOL", True)),
            protocol=resolve_assignment_protocol(cfg),
            id_thresh=float(cfg.get("ID_THRESH", 0.2)),
            min_birth_score=float(cfg.get("NEWBORN_THRESH", 0.6)),
            bootstrap_empty=bool(cfg.get("BOOTSTRAP_EMPTY", False)),
            velocity_ema=float(cfg.get("VELOCITY_EMA", 0.6)) if velocity_ema is None else float(velocity_ema),
            dual_softmax=bool(dual_softmax or cfg.get("DUAL_SOFTMAX", False)),
            velocity_jump_gate=bool(velocity_jump_gate or cfg.get("VELOCITY_JUMP_GATE", False)),
            reject_bias=float(cfg.get("REJECT_BIAS", 0.0)) if reject_bias is None else float(reject_bias),
            anchor_grace_frames=float(cfg.get("ANCHOR_GRACE_FRAMES", 0.0)),
            anchor_halflife=float(cfg.get("ANCHOR_HALFLIFE", 0.0)),
            dormant_bank=dormant_bank,
        )

    @property
    def dormant(self) -> DualTimescaleIdentityBank | None:
        return self.active.dormant_bank

    @property
    def records(self):
        return self.active.records

    @property
    def track_ids(self):
        return self.active.track_ids

    @property
    def gt_ids(self):
        return self.active.gt_ids

    def __len__(self) -> int:
        return len(self.active)

    def detach_(self) -> "UnifiedIdentityMemory":
        self.active.detach_()
        return self

    def lifecycle_stats(self) -> dict[str, int]:
        bank = self.dormant
        return {
            "active_slots": len(self.active.records),
            "dormant_slots": len(bank.dormant_pool) if bank is not None else 0,
            "total_births": int(bank.total_births) if bank is not None else 0,
            "total_reactivations": int(bank.total_reactivations) if bank is not None else 0,
        }

    def read(self, current_time: float, device=None, dtype=None) -> dict:
        """Causal read of active L1+L2 track states for the current frame."""
        return self.active.as_dict(current_time, device=device, dtype=dtype)

    def write(
        self,
        model,
        outputs,
        det_features,
        det_boxes,
        det_scores,
        current_time: float,
        *,
        assignment=None,
        det_gt_ids=None,
        det_reid=None,
    ):
        """Causal writeback: L1+L2 update, Active->Dormant eviction, and Dormant->Active reactivation."""
        return self.updater(
            self.active,
            model,
            outputs,
            det_features,
            det_boxes,
            det_scores,
            current_time,
            assignment=assignment,
            det_gt_ids=det_gt_ids,
            det_reid=det_reid,
        )
