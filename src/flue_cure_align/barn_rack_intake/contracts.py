"""Public contracts for tobacco barn rack telemetry intake and causal window gating."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Tuple


VALID_ZONES: Tuple[str, ...] = ("upper", "middle", "lower")
SENTINEL_FLOOR_C: float = -90.0
MAX_TEMP_C: float = 150.0
MIN_TEMP_C: float = -10.0


class SampleMaskReason(str, Enum):
    """Reason why a rack telemetry sample is masked out of numeric aggregation."""

    ACTIVE = "active"
    INACTIVE_FLAG = "inactive_flag"
    PADDING_SLOT = "padding_slot"
    FAULTY_PROBE = "faulty_probe"
    NON_FINITE_VALUE = "non_finite_value"
    OUT_OF_RANGE_SENTINEL = "out_of_range_sentinel"
    FUTURE_WATERMARK_FENCE = "future_watermark_fence"
    EXPIRED_LATE_WINDOW = "expired_late_window"
    INVALID_ZONE = "invalid_zone"


@dataclass(frozen=True)
class RackSample:
    """Single telemetry reading from a tobacco curing barn rack probe."""

    sample_id: str
    rack_id: str
    zone: str
    shard_id: str
    event_ts: int
    dry_bulb_c: float
    wet_bulb_c: float
    leaf_moisture_pct: float
    prev_moisture_pct: float
    duration_hr: float = 1.0
    is_active: bool = True
    probe_ok: bool = True
    is_padding: bool = False


@dataclass(frozen=True)
class IntakePolicy:
    """Causal watermark fence and physical range validation policy."""

    watermark_ts: int
    max_lateness_s: int = 3600
    allow_late_retract_candidates: bool = True
    max_chunk_size: int = 256
    temp_offset_limit: float = 1e12


@dataclass(frozen=True)
class CanonicalRackRecord:
    """Validated, masked, and canonically ordered rack record."""

    sample_id: str
    rack_id: str
    zone: str
    shard_id: str
    event_ts: int
    dry_bulb_c: float
    wet_bulb_c: float
    leaf_moisture_pct: float
    prev_moisture_pct: float
    duration_hr: float
    mask_weight: int
    mask_reason: SampleMaskReason
    is_late_arrival: bool = False

    @property
    def is_valid(self) -> bool:
        """Return True when this record participates in numeric aggregation."""
        return self.mask_weight == 1

    @property
    def canonical_key(self) -> Tuple[str, int, str, str, str]:
        """Deterministic sort key ensuring partition and order invariance."""
        return (self.zone, self.event_ts, self.shard_id, self.rack_id, self.sample_id)


@dataclass(frozen=True)
class IntakeSummary:
    """Diagnostic counters produced by intake normalization."""

    total_received: int
    active_count: int
    masked_count: int
    future_fenced_count: int
    late_arrival_count: int
    expired_dropped_count: int
    watermark_ts: int
    zone_active_counts: Tuple[Tuple[str, int], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class IntakeBatchResult:
    """Canonicalized records paired with intake audit summary."""

    records: Tuple[CanonicalRackRecord, ...]
    summary: IntakeSummary
