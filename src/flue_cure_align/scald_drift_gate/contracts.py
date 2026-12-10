"""Public contracts for scald/green-lock drift detection and overflow-safe trust gating."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Tuple


class DriftAlertKind(str, Enum):
    """Thermal curing risk classification for a shard or barn zone."""

    NONE = "none"
    SCALD_RISK = "scald_risk"
    GREEN_LOCK_RISK = "green_lock_risk"
    COMBINED_DRIFT = "combined_drift"


class ShardGateStatus(str, Enum):
    """Trust gating decision applied to a shard."""

    TRUSTED = "trusted"
    DOWNWEIGHTED = "downweighted"
    QUARANTINED = "quarantined"


@dataclass(frozen=True)
class CuringCurveRule:
    """Versioned tobacco curing curve target and drift threshold rule."""

    rule_version: int
    stage_name: str
    target_dry_c: float
    target_wet_c: float
    target_loss_rate: float
    scald_temp_limit_c: float = 68.0
    scald_wet_limit_c: float = 43.0
    green_fix_min_c: float = 34.0
    soft_drift_threshold: float = 4.0
    quarantine_threshold: float = 12.0
    weight_temperature: float = 2.0


@dataclass(frozen=True)
class ShardDriftAssessment:
    """Drift assessment and normalized trust weight for one shard."""

    shard_id: str
    rule_version: int
    sample_count: int
    mean_dry_bulb_c: float
    mean_wet_bulb_c: float
    mean_loss_rate: float
    drift_score: float
    affinity_score: float
    trust_weight: float
    status: ShardGateStatus
    alert_kind: DriftAlertKind


@dataclass(frozen=True)
class DriftGateReport:
    """Aggregated drift gating result across all shards in the current curing window."""

    rule_version: int
    shard_assessments: Tuple[ShardDriftAssessment, ...]
    shard_weights: Dict[str, float]
    quarantined_shards: Tuple[str, ...] = field(default_factory=tuple)
    downweighted_shards: Tuple[str, ...] = field(default_factory=tuple)
    zone_alerts: Dict[str, DriftAlertKind] = field(default_factory=dict)
    all_quarantined: bool = False
    trusted_loss_rate: float = 0.0
