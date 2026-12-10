"""Public contracts for fixed-point zone reduction, per-rack partitioning, and retention."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Tuple


FIXED_SCALE: int = 10**9


class RuleVersionMismatchError(ValueError):
    """Raised when attempting to merge or retract accumulators across rule versions."""


class ShardRetractionUnavailableError(ValueError):
    """Raised when a shard's per-rack detail was compacted outside the retraction window."""


class RetentionMode(str, Enum):
    """Retention adjudication outcome for archived per-shard rack detail."""

    FULL = "full_retention"
    COMPACTED = "compacted"


@dataclass(frozen=True)
class ZoneFixedAccumulator:
    """Exact integer-scaled fixed-point accumulator for one barn curing zone."""

    zone: str
    rule_version: int
    active_count: int = 0
    sum_loss_rate_q: int = 0
    sum_dry_bulb_q: int = 0
    sum_wet_bulb_q: int = 0
    sum_depression_q: int = 0
    sum_moisture_q: int = 0

    @property
    def is_empty(self) -> bool:
        return self.active_count == 0


@dataclass(frozen=True)
class ShardZoneContribution:
    """Exact fixed-point contribution of one shard within one curing zone."""

    shard_id: str
    zone: str
    rule_version: int
    active_count: int = 0
    sum_loss_rate_q: int = 0
    sum_dry_bulb_q: int = 0
    sum_wet_bulb_q: int = 0
    sum_depression_q: int = 0
    sum_moisture_q: int = 0
    max_event_ts: int = 0


@dataclass(frozen=True)
class RackZoneContribution:
    """Exact fixed-point contribution of one shard for one rack partition."""

    shard_id: str
    rack_id: str
    zone: str
    rule_version: int
    active_count: int = 0
    sum_loss_rate_q: int = 0
    sum_dry_bulb_q: int = 0
    sum_wet_bulb_q: int = 0
    sum_depression_q: int = 0
    sum_moisture_q: int = 0
    max_event_ts: int = 0


@dataclass(frozen=True)
class RackFixedAccumulator:
    """Compacted exact integer totals for one rack partition.

    Older per-shard rack cells are folded into this accumulator when the retention
    policy truncates shard-level retraction lookback.  The rack totals remain
    byte-for-byte identical to full retention; only per-shard detail is lost.
    """

    rack_id: str
    zone: str
    rule_version: int
    active_count: int = 0
    sum_loss_rate_q: int = 0
    sum_dry_bulb_q: int = 0
    sum_wet_bulb_q: int = 0
    sum_depression_q: int = 0
    sum_moisture_q: int = 0
    compacted_shard_count: int = 0
    max_event_ts: int = 0


@dataclass(frozen=True)
class ZoneMetricSummary:
    """Finalized floating-point metrics derived from an exact zone accumulator."""

    zone: str
    rule_version: int
    active_count: int
    mean_loss_rate: float
    mean_dry_bulb_c: float
    mean_wet_bulb_c: float
    mean_depression_c: float
    mean_moisture_pct: float
    total_loss_rate: float


@dataclass(frozen=True)
class RackMetricSummary:
    """Per-rack dehydration summary, isolated from adjacent rack partitions."""

    rack_id: str
    zone: str
    rule_version: int
    active_count: int
    mean_loss_rate: float
    total_loss_rate: float
    mean_dry_bulb_c: float
    mean_wet_bulb_c: float
    mean_depression_c: float
    mean_moisture_pct: float
    shard_ids: Tuple[str, ...] = field(default_factory=tuple)
    retraction_lookback_truncated: bool = False


@dataclass(frozen=True)
class ZoneReductionState:
    """Complete per-zone, per-rack, and per-shard exact reduction state."""

    rule_version: int
    zone_accumulators: Dict[str, ZoneFixedAccumulator]
    shard_contributions: Dict[Tuple[str, str], ShardZoneContribution] = field(
        default_factory=dict
    )
    retracted_shards: Tuple[str, ...] = field(default_factory=tuple)
    canonical_digest: str = ""
    rack_contributions: Dict[Tuple[str, str, str], RackZoneContribution] = field(
        default_factory=dict
    )
    compacted_rack_accumulators: Dict[Tuple[str, str], RackFixedAccumulator] = field(
        default_factory=dict
    )
    compacted_shards: Tuple[str, ...] = field(default_factory=tuple)
    rack_canonical_digest: str = ""


@dataclass(frozen=True)
class RetentionPolicy:
    """System-adjudicated retention boundary for archived per-shard rack detail."""

    enabled: bool = True
    full_retention_max_cells: int = 4096
    recent_lookback_s: int = 6 * 3600
    min_retained_shards: int = 8


@dataclass(frozen=True)
class RetentionDecision:
    """Auditable record of one retention adjudication with exact before/after digests."""

    rule_version: int
    watermark_ts: int
    mode: RetentionMode
    cells_before: int
    cells_after: int
    shards_retained: Tuple[str, ...]
    shards_compacted: Tuple[str, ...]
    compacted_shards_total: Tuple[str, ...]
    policy: RetentionPolicy
    zone_digest_before: str
    zone_digest_after: str
    rack_digest_before: str
    rack_digest_after: str
    rack_totals_digest: str
    reason: str
    proof_digest: str = ""
