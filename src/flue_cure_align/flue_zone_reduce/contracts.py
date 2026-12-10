"""Public contracts for fixed-point zone reduction and shard retraction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


FIXED_SCALE: int = 10**9


class RuleVersionMismatchError(ValueError):
    """Raised when attempting to merge or retract accumulators across rule versions."""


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
class ZoneReductionState:
    """Complete per-zone and per-shard exact reduction state for an active rule version."""

    rule_version: int
    zone_accumulators: Dict[str, ZoneFixedAccumulator]
    shard_contributions: Dict[Tuple[str, str], ShardZoneContribution] = field(
        default_factory=dict
    )
    retracted_shards: Tuple[str, ...] = field(default_factory=tuple)
    canonical_digest: str = ""
