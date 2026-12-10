"""Public contracts for large-offset shifted-center telemetry scaling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


MOMENT_SCALE: int = 10**9
DEFAULT_VARIANCE_EPS: float = 1e-12


@dataclass(frozen=True)
class ShiftedMomentState:
    """Exact integer-scaled shifted-center moment accumulator for one scalar channel."""

    count: int = 0
    anchor_q: int = 0
    sum_dx_q: int = 0
    sum_dx2_q: int = 0

    @property
    def is_empty(self) -> bool:
        return self.count == 0


@dataclass(frozen=True)
class FeatureScaleStats:
    """Finalized scale statistics with zero-variance and empty-bucket flags."""

    count: int
    mean: float
    variance: float
    std: float
    zero_variance_guarded: bool
    empty_bucket: bool


@dataclass(frozen=True)
class ZoneMomentBundle:
    """Per-zone shifted-center moment accumulators for dry bulb, wet bulb, and loss rate."""

    zone: str
    dry_bulb: ShiftedMomentState = ShiftedMomentState()
    wet_bulb: ShiftedMomentState = ShiftedMomentState()
    moisture_loss: ShiftedMomentState = ShiftedMomentState()


@dataclass(frozen=True)
class ScaledRackRecord:
    """Rack record enriched with moisture loss rate and shifted-center scaled features."""

    sample_id: str
    rack_id: str
    zone: str
    shard_id: str
    event_ts: int
    dry_bulb_c: float
    wet_bulb_c: float
    wet_bulb_depression_c: float
    leaf_moisture_pct: float
    loss_rate_pct_per_hr: float
    dry_z_score: float
    wet_z_score: float
    loss_z_score: float
    mask_weight: int
    is_late_arrival: bool

    @property
    def is_valid(self) -> bool:
        return self.mask_weight == 1


@dataclass(frozen=True)
class ScalingBatchOutput:
    """Scaled rack records paired with finalized per-zone moment bundles and stats."""

    records: Tuple[ScaledRackRecord, ...]
    zone_bundles: Dict[str, ZoneMomentBundle]
    zone_stats: Dict[str, Dict[str, FeatureScaleStats]]
