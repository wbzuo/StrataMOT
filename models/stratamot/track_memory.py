"""Per-stream causal observations and recurrent state, outside model parameters."""
from dataclasses import dataclass, field
import torch


QUALITY_DIM = 7


def active_max_age(config):
    """MOTIP retains T-1 preceding frames. The dormant horizon still uses T."""
    tolerance = float(config.get("MISS_TOLERANCE", 30))
    return tolerance - 1 if config.get("RIDE_MOTIP_PROTOCOL", False) else tolerance


def resolve_history_length(config, default=29):
    """Resolve L2 history window length; inherits active_max_age(config) when MISS_TOLERANCE is set."""
    explicit = config.get("RIDE_HISTORY_LENGTH")
    if explicit is not None:
        return int(explicit)
    if config.get("MISS_TOLERANCE") is not None:
        return max(1, int(active_max_age(config)))
    return None if default is None else int(default)


def resolve_assignment_protocol(config, default="hungarian"):
    """Resolve assignment protocol; prefers RIDE_ASSIGNMENT_PROTOCOL, else official ASSIGNMENT_PROTOCOL."""
    val = config.get("RIDE_ASSIGNMENT_PROTOCOL")
    if val is not None:
        return str(val)
    val = config.get("ASSIGNMENT_PROTOCOL")
    if val is not None:
        return str(val)
    return None if default is None else str(default)


def last_valid_indices(masks: torch.Tensor) -> torch.Tensor:
    """Return index of the latest valid (unmasked) observation slot per track, clamped >= 0."""
    m, k = masks.shape
    positions = torch.arange(k, device=masks.device)[None].expand(m, -1)
    return positions.masked_fill(masks, -1).amax(-1).clamp_min(0)


@dataclass
class TrackRecord:
    track_id: int
    gt_id: int
    query: torch.Tensor
    velocity: torch.Tensor
    last_time: float
    features: list = field(default_factory=list)
    boxes: list = field(default_factory=list)
    times: list = field(default_factory=list)
    qualities: list = field(default_factory=list)
    reid_proto: object = None
    reid_count: int = 0
    # Persistent cleanest historical anchor (never evicted by FIFO window)
    anchor_feature: object = None
    anchor_box: object = None
    anchor_time: float = 0.0
    anchor_quality: object = None
    anchor_score: float = -1.0
    anchor_version: int = 0
    # Optional GPU-resident pre-allocated history buffers (synced by append_obs)
    _buf_features: object = field(default=None, repr=False)
    _buf_boxes: object = field(default=None, repr=False)
    _buf_times: object = field(default=None, repr=False)
    _buf_qualities: object = field(default=None, repr=False)
    _buf_count: int = field(default=0, repr=False)
    _buf_cap: int = field(default=0, repr=False)

    def init_buffers(self, history_length):
        """Pre-allocate fixed [K, ...] GPU tensors from initial observation lists."""
        k = int(history_length)
        count = len(self.features)
        if count == 0:
            return
        device = self.features[0].device
        dtype = self.features[0].dtype
        c = self.features[0].shape[-1]
        self._buf_features = torch.zeros((k, c), device=device, dtype=dtype)
        self._buf_boxes = torch.zeros((k, 4), device=device, dtype=torch.float32)
        self._buf_times = torch.zeros((k,), device=device, dtype=torch.float32)
        self._buf_qualities = torch.zeros((k, QUALITY_DIM), device=device, dtype=torch.float32)
        take = min(count, k)
        self._buf_features[:take] = torch.stack(self.features[-take:])
        self._buf_boxes[:take] = torch.stack(self.boxes[-take:]).float()
        self._buf_times[:take] = torch.tensor(self.times[-take:], device=device, dtype=torch.float32)
        if len(self.qualities) == count:
            q_stack = torch.stack(self.qualities[-take:]).float()
            q_dim = min(q_stack.shape[-1], QUALITY_DIM)
            self._buf_qualities[:take, :q_dim] = q_stack[:, :q_dim]
        if self.anchor_feature is None:
            self.anchor_feature = self.features[0]
            self.anchor_box = self.boxes[0].detach().float()
            self.anchor_time = float(self.times[0])
            if len(self.qualities) == count:
                q0 = self.qualities[0].detach().float()
                if q0.shape[-1] < QUALITY_DIM:
                    q0 = torch.nn.functional.pad(q0, (0, QUALITY_DIM - q0.shape[-1]))
                self.anchor_quality = q0[:QUALITY_DIM]
            else:
                self.anchor_quality = torch.zeros(QUALITY_DIM, device=device, dtype=torch.float32)
            self.anchor_version += 1
        self._buf_count = take
        self._buf_cap = k

    def _record_obs(self, feature, box, timestamp, q_vec, k, cleanliness, *, box_det=None,
                    anchor_grace_frames=0.0, anchor_halflife=0.0):
        self.features.append(feature)
        self.boxes.append(box)
        self.times.append(timestamp)
        self.qualities.append(q_vec)
        if len(self.features) > k:
            self.features = self.features[-k:]
            self.boxes = self.boxes[-k:]
            self.times = self.times[-k:]
            self.qualities = self.qualities[-k:]

        # Update persistent cleanest anchor whenever a strictly cleaner observation arrives.
        # Optional grace-period decay refreshes stale anchors on long sequences while keeping
        # sequences shorter than anchor_grace_frames bit-identical to never-decaying mode.
        eff_anchor_score = self.anchor_score
        if self.anchor_feature is not None and anchor_halflife > 0.0:
            dt_anc = max(0.0, float(timestamp) - float(self.anchor_time) - float(anchor_grace_frames))
            if dt_anc > 0.0:
                eff_anchor_score = float(self.anchor_score) * (2.0 ** (-dt_anc / float(anchor_halflife)))
        if self.anchor_feature is None or (cleanliness is not None and float(cleanliness) > eff_anchor_score):
            self.anchor_feature = feature
            self.anchor_box = box_det if box_det is not None else (
                box if (not box.requires_grad and box.dtype == torch.float32) else box.detach().float()
            )
            self.anchor_time = float(timestamp)
            self.anchor_quality = q_vec
            if cleanliness is not None:
                self.anchor_score = float(cleanliness)
            self.anchor_version += 1

    def append_obs(self, feature, box, timestamp, quality, history_length, cleanliness=None, *,
                   time_tensor=None, anchor_grace_frames=0.0, anchor_halflife=0.0):
        """Append one accepted observation to both public lists and GPU buffers."""
        k = int(history_length)
        q_vec = quality if (not quality.requires_grad and quality.dtype == torch.float32) else quality.detach().float()
        if q_vec.shape[-1] < QUALITY_DIM:
            q_vec = torch.nn.functional.pad(q_vec, (0, QUALITY_DIM - q_vec.shape[-1]))
        elif q_vec.shape[-1] > QUALITY_DIM:
            q_vec = q_vec[:QUALITY_DIM]
        box_det = box if (not box.requires_grad and box.dtype == torch.float32) else box.detach().float()
        self._record_obs(
            feature, box, timestamp, q_vec, k, cleanliness, box_det=box_det,
            anchor_grace_frames=anchor_grace_frames, anchor_halflife=anchor_halflife,
        )

        if self._buf_features is None or self._buf_cap != k or self._buf_features.device != feature.device:
            self.init_buffers(k)
            return

        feat_cast = feature if feature.dtype == self._buf_features.dtype else feature.to(dtype=self._buf_features.dtype)
        # Out-of-place shift avoids breaking autograd if older slots require_grad.
        if self._buf_count < k:
            idx = self._buf_count
            if feat_cast.requires_grad or self._buf_features.requires_grad:
                buf_f = self._buf_features.clone()
                buf_f[idx] = feat_cast
                self._buf_features = buf_f
            else:
                self._buf_features[idx] = feat_cast
            self._buf_boxes[idx] = box_det
            self._buf_times[idx] = time_tensor if time_tensor is not None else float(timestamp)
            self._buf_qualities[idx] = q_vec
            self._buf_count = idx + 1
        else:
            self._buf_features = torch.cat((self._buf_features[1:], feat_cast[None]), dim=0)
            self._buf_boxes = torch.cat((self._buf_boxes[1:], box_det[None]), dim=0)
            t_new = time_tensor[None] if time_tensor is not None else self._buf_times.new_tensor([float(timestamp)])
            self._buf_times = torch.cat((self._buf_times[1:], t_new), dim=0)
            self._buf_qualities = torch.cat((self._buf_qualities[1:], q_vec[None]), dim=0)


def append_observations(records, features, boxes, timestamp, qualities, history_length, clean_scores, *,
                        anchor_grace_frames=0.0, anchor_halflife=0.0):
    """Write one frame of independent matches; metadata stays local to each identity."""
    n, k = len(records), int(history_length)
    newborn = all(not r.features and r._buf_features is None for r in records)
    if not newborn and (n < 2 or any(
        r._buf_cap != k or r._buf_features is None or r._buf_features.device != features.device
        or r._buf_features.dtype != features.dtype for r in records
    )):
        for r, f, b, q, score in zip(records, features, boxes, qualities, clean_scores):
            r.append_obs(f, b, timestamp, q, k, score,
                         anchor_grace_frames=anchor_grace_frames, anchor_halflife=anchor_halflife)
        return

    if not n:
        return
    q = qualities.detach().float()[:, :QUALITY_DIM]
    if q.shape[-1] < QUALITY_DIM:
        q = torch.nn.functional.pad(q, (0, QUALITY_DIM - q.shape[-1]))
    counts = [r._buf_count for r in records]
    same_length = min(counts) == max(counts)
    if not same_length:
        # Read from the flattened old rows followed by the N incoming values.
        # Full rows drop the oldest slot; other rows keep their padding intact.
        rows = torch.arange(n, device=features.device)[:, None]
        cols = torch.arange(k, device=features.device)[None, :]
        lengths = torch.tensor(counts, device=features.device)[:, None]
        slots = cols + (lengths == k).long()
        index = torch.where(slots == lengths, n * k + rows, k * rows + slots).flatten()

    def push(old, values):
        if newborn:
            buf = values.new_zeros(n, k, *values.shape[1:])
            buf[:, 0] = values
            return buf
        if not same_length:
            packed = torch.cat([*old, values], dim=0)
            return packed.index_select(0, index).view(n, k, *values.shape[1:])
        buf = torch.stack(old)
        if counts[0] == k:
            return torch.cat((buf[:, 1:], values[:, None]), dim=1)
        buf[:, counts[0]] = values
        return buf

    history = push([r._buf_features for r in records], features)
    geometry = push([r._buf_boxes for r in records], boxes.float() if newborn else boxes.detach().float())
    times = push([r._buf_times for r in records], boxes.new_full((n,), timestamp, dtype=torch.float32))
    quality = push([r._buf_qualities for r in records], q)
    for i, r in enumerate(records):
        r._record_obs(features[i], boxes[i], timestamp, q[i], k, clean_scores[i],
                      anchor_grace_frames=anchor_grace_frames, anchor_halflife=anchor_halflife)
        r._buf_features = history[i]
        r._buf_boxes = geometry[i]
        r._buf_times = times[i]
        r._buf_qualities = quality[i]
        r._buf_cap = k
        r._buf_count = min(k, counts[i] + 1)


class TrackMemory:
    def __init__(self, hidden_dim=256, history_length=29, max_age=30, *, dormant_bank=None,
                 anchor_grace_frames=0.0, anchor_halflife=0.0):
        if hidden_dim < 1 or history_length < 1 or max_age < 0:
            raise ValueError('Positive dimensions/history and nonnegative max_age required')
        if anchor_grace_frames < 0 or anchor_halflife < 0:
            raise ValueError('Anchor grace frames and halflife must be nonnegative')
        self.hidden_dim = int(hidden_dim)
        self.history_length = int(history_length)
        self.max_age = float(max_age)
        self.anchor_grace_frames = float(anchor_grace_frames)
        self.anchor_halflife = float(anchor_halflife)
        self.records = []
        self.next_id = 1
        self.current_time = None
        self.dormant_bank = dormant_bank
        self._prev_records = {}

    def __len__(self):
        return len(self.records)

    @property
    def track_ids(self):
        return [r.track_id for r in self.records]

    @property
    def gt_ids(self):
        # Supervision metadata is deliberately excluded from as_dict().
        return [r.gt_id for r in self.records]

    def expire_(self, current_time):
        """Remove stale slots before scoring, preventing late identity revival."""
        now = float(current_time)
        self.records = [r for r in self.records if now-r.last_time <= self.max_age]
        return self

    def as_dict(self, current_time, device=None, dtype=None, *, include_reid=True):
        current_time = float(current_time)
        if self.current_time is not None and current_time <= self.current_time:
            raise ValueError('Stream timestamps must strictly increase')
        if self.dormant_bank is not None:
            self._prev_records = self.dormant_bank.snapshot_before_step(self)
        self.expire_(current_time)
        if self.records:
            device = device or self.records[0].query.device
            dtype = dtype or self.records[0].query.dtype
        dtype = dtype or torch.float32
        empty = torch.empty(0, device=device, dtype=dtype)
        geometry_empty = torch.empty(0, device=device, dtype=torch.float32)
        k, c = self.history_length, self.hidden_dim
        if not self.records:
            out = dict(queries=empty.reshape(0, c), features=empty.reshape(0, k, c),
                       boxes=geometry_empty.reshape(0, k, 4), times=geometry_empty.reshape(0, k),
                       qualities=geometry_empty.reshape(0, k, QUALITY_DIM),
                       masks=torch.empty(0, k, device=device, dtype=torch.bool),
                       anchor_features=empty.reshape(0, c),
                       anchor_boxes=geometry_empty.reshape(0, 4),
                       anchor_times=geometry_empty,
                       anchor_qualities=geometry_empty.reshape(0, QUALITY_DIM),
                       anchor_valid=torch.empty(0, device=device, dtype=torch.bool),
                       ages=geometry_empty, visibility=empty, velocities=geometry_empty.reshape(0, 4),
                       all_valid=True,
                       current_time=current_time)
            if include_reid:
                out['reid_protos'] = geometry_empty.reshape(0, c)
                out['reid_counts'] = geometry_empty
            return out

        has_reid_proto = include_reid and any(r.reid_proto is not None for r in self.records)
        features, boxes, times, qualities, counts = [], [], [], [], []
        anc_features, anc_boxes, anc_times, anc_qualities = [], [], [], []
        reid_protos, reid_counts = [], []
        for r in self.records:
            count = len(r.features)
            counts.append(count)
            if (r._buf_features is not None and r._buf_cap == k and r._buf_count == count
                    and r._buf_features.device == device):
                features.append(r._buf_features)
                boxes.append(r._buf_boxes)
                times.append(r._buf_times)
                qualities.append(r._buf_qualities)
            else:
                features.append(torch.cat((torch.stack(r.features), r.features[0].new_zeros(k - count, c))))
                boxes.append(torch.cat((torch.stack(r.boxes), r.boxes[0].new_zeros(k - count, 4))))
                times.append(torch.tensor(r.times + [0.] * (k - count), device=device, dtype=torch.float32))
                if len(r.qualities) == count:
                    q_list = []
                    for q in r.qualities:
                        qt = q.to(device=device, dtype=torch.float32)
                        if qt.shape[-1] < QUALITY_DIM:
                            qt = torch.nn.functional.pad(qt, (0, QUALITY_DIM - qt.shape[-1]))
                        q_list.append(qt[:QUALITY_DIM])
                    q_stack = torch.stack(q_list)
                    qualities.append(torch.cat((q_stack, torch.zeros(k - count, QUALITY_DIM, device=device, dtype=torch.float32))))
                else:
                    qualities.append(torch.zeros(k, QUALITY_DIM, device=device, dtype=torch.float32))
            if r.anchor_feature is not None:
                anc_features.append(r.anchor_feature if r.anchor_feature.device == device else r.anchor_feature.to(device=device))
                anc_boxes.append(r.anchor_box if r.anchor_box.device == device else r.anchor_box.to(device=device))
                anc_times.append(float(r.anchor_time))
                aq = r.anchor_quality if r.anchor_quality.device == device else r.anchor_quality.to(device=device)
                if aq.shape[-1] < QUALITY_DIM:
                    aq = torch.nn.functional.pad(aq, (0, QUALITY_DIM - aq.shape[-1]))
                elif aq.shape[-1] > QUALITY_DIM:
                    aq = aq[:QUALITY_DIM]
                anc_qualities.append(aq)
            else:
                f0 = r.features[0]
                b0 = r.boxes[0]
                anc_features.append(f0 if f0.device == device else f0.to(device=device))
                anc_boxes.append(b0 if b0.device == device else b0.to(device=device))
                anc_times.append(float(r.times[0]))
                anc_qualities.append(torch.zeros(QUALITY_DIM, device=device, dtype=torch.float32))
            if has_reid_proto:
                if r.reid_proto is not None:
                    reid_protos.append(r.reid_proto.to(device=device, dtype=torch.float32))
                    reid_counts.append(float(r.reid_count))
                else:
                    reid_protos.append(torch.zeros(c, device=device, dtype=torch.float32))
                    reid_counts.append(0.0)

        # One transfer for per-track host metadata. Keep lengths integral when building masks.
        meta_rows = [
            anc_times,
            [current_time - r.last_time for r in self.records],
            [float(r.last_time == self.current_time) for r in self.records],
        ]
        if include_reid:
            meta_rows.append(reid_counts if has_reid_proto else [0.0] * len(self.records))
        host_meta = torch.tensor(meta_rows, dtype=torch.float32, device=device)
        counts_t = torch.tensor(counts, device=device, dtype=torch.long)[:, None]
        masks = torch.arange(k, device=device)[None, :] >= counts_t
        out = dict(queries=torch.stack([r.query for r in self.records]).to(device=device, dtype=dtype),
                   features=torch.stack(features).to(device=device, dtype=dtype),
                   boxes=torch.stack(boxes).to(device=device, dtype=torch.float32),
                   times=torch.stack(times).to(device=device, dtype=torch.float32),
                   qualities=torch.stack(qualities).to(device=device, dtype=torch.float32),
                   masks=masks,
                   anchor_features=torch.stack(anc_features).to(device=device, dtype=dtype),
                   anchor_boxes=torch.stack(anc_boxes).to(device=device, dtype=torch.float32),
                   anchor_times=host_meta[0],
                   anchor_qualities=torch.stack(anc_qualities).to(device=device, dtype=torch.float32),
                   anchor_valid=torch.ones(len(self.records), device=device, dtype=torch.bool),
                   ages=host_meta[1],
                   visibility=host_meta[2].to(dtype=dtype),
                   velocities=torch.stack([r.velocity for r in self.records]).to(device=device, dtype=torch.float32),
                   all_valid=(min(counts) > 0),
                   current_time=current_time)
        if include_reid:
            out['reid_protos'] = (torch.stack(reid_protos) if has_reid_proto
                                  else torch.zeros((len(self.records), c), device=device, dtype=torch.float32))
            out['reid_counts'] = host_meta[3]
        return out

    def detach_(self):
        """Truncate BPTT without changing accepted histories or ownership labels."""
        for r in self.records:
            if r.query.requires_grad:
                r.query = r.query.detach()
            if r.velocity.requires_grad:
                r.velocity = r.velocity.detach()
            if any(f.requires_grad for f in r.features):
                r.features = [f.detach() if f.requires_grad else f for f in r.features]
            if any(b.requires_grad for b in r.boxes):
                r.boxes = [b.detach() if b.requires_grad else b for b in r.boxes]
            if any(q.requires_grad for q in r.qualities):
                r.qualities = [q.detach() if q.requires_grad else q for q in r.qualities]
            if r.anchor_feature is not None:
                if r.anchor_feature.requires_grad:
                    r.anchor_feature = r.anchor_feature.detach()
                if r.anchor_box.requires_grad:
                    r.anchor_box = r.anchor_box.detach()
                if r.anchor_quality.requires_grad:
                    r.anchor_quality = r.anchor_quality.detach()
            if r._buf_features is not None:
                if r._buf_features.requires_grad:
                    r._buf_features = r._buf_features.detach()
                if r._buf_boxes.requires_grad:
                    r._buf_boxes = r._buf_boxes.detach()
                if r._buf_times.requires_grad:
                    r._buf_times = r._buf_times.detach()
                if r._buf_qualities.requires_grad:
                    r._buf_qualities = r._buf_qualities.detach()
            if r.reid_proto is not None and r.reid_proto.requires_grad:
                r.reid_proto = r.reid_proto.detach()
        return self
