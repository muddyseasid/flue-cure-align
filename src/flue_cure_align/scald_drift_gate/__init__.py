"""Public facade for scald_drift_gate."""

from flue_cure_align.scald_drift_gate.contracts import (
    CuringCurveRule,
    DriftAlertKind,
    DriftGateReport,
    ShardDriftAssessment,
    ShardGateStatus,
)
from flue_cure_align.scald_drift_gate.service import (
    ScaldDriftGateService,
    classify_thermal_risk,
    compute_safe_trust_weights,
)

__all__ = [
    "CuringCurveRule",
    "DriftAlertKind",
    "DriftGateReport",
    "ScaldDriftGateService",
    "ShardDriftAssessment",
    "ShardGateStatus",
    "classify_thermal_risk",
    "compute_safe_trust_weights",
]
