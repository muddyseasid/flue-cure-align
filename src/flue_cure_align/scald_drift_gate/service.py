"""Overflow-safe trust weighting, scald/green-lock detection, and outlier shard gating."""

from __future__ import annotations

from decimal import Decimal
import math
from typing import Dict, List, Mapping, Sequence, Tuple

from flue_cure_align.barn_rack_intake.contracts import VALID_ZONES
from flue_cure_align.flue_zone_reduce.contracts import (
    FIXED_SCALE,
    RuleVersionMismatchError,
    ShardZoneContribution,
    ZoneReductionState,
)
from flue_cure_align.scald_drift_gate.contracts import (
    CuringCurveRule,
    DriftAlertKind,
    DriftGateReport,
    ShardDriftAssessment,
    ShardGateStatus,
)


def compute_safe_trust_weights(
    affinity_by_shard: Mapping[str, float],
    status_by_shard: Mapping[str, ShardGateStatus],
    temperature: float = 2.0,
    downweight_factor: float = 0.25,
) -> Dict[str, float]:
    """Compute overflow/underflow-safe normalized trust weights with quarantine masking."""
    temp = max(1e-6, float(temperature))
    sorted_ids = sorted(affinity_by_shard.keys())
    active_ids = [
        sid
        for sid in sorted_ids
        if status_by_shard.get(sid) is not ShardGateStatus.QUARANTINED
    ]
    if not active_ids:
        return {sid: 0.0 for sid in sorted_ids}

    finite_affinities = {
        sid: (
            affinity_by_shard[sid]
            if math.isfinite(affinity_by_shard[sid])
            else -1e9
        )
        for sid in active_ids
    }
    max_affinity = max(finite_affinities.values())

    unnormalized: Dict[str, float] = {}
    total_mass = 0.0
    for sid in active_ids:
        shifted = (finite_affinities[sid] - max_affinity) / temp
        clamped = max(-700.0, min(0.0, shifted))
        weight = math.exp(clamped)
        if status_by_shard.get(sid) is ShardGateStatus.DOWNWEIGHTED:
            weight *= downweight_factor
        unnormalized[sid] = weight
        total_mass += weight

    if total_mass <= 0.0 or not math.isfinite(total_mass):
        uniform = 1.0 / len(active_ids)
        return {
            sid: (uniform if sid in active_ids else 0.0) for sid in sorted_ids
        }

    weights: Dict[str, float] = {}
    for sid in sorted_ids:
        if sid not in unnormalized:
            weights[sid] = 0.0
        else:
            weights[sid] = unnormalized[sid] / total_mass
    return weights


def classify_thermal_risk(
    mean_dry_c: float,
    mean_wet_c: float,
    mean_loss_rate: float,
    rule: CuringCurveRule,
) -> DriftAlertKind:
    """Identify scald (over-temp/over-wet) or green-lock (under-temp/low dehydration) risks."""
    is_scald = (
        mean_dry_c > rule.scald_temp_limit_c
        or mean_wet_c > rule.scald_wet_limit_c
        or (mean_dry_c - rule.target_dry_c > 8.0 and mean_wet_c - rule.target_wet_c > 4.0)
    )
    is_green_lock = (
        mean_dry_c < rule.green_fix_min_c
        and mean_loss_rate < max(0.05, rule.target_loss_rate * 0.4)
    )
    if is_scald and is_green_lock:
        return DriftAlertKind.COMBINED_DRIFT
    if is_scald:
        return DriftAlertKind.SCALD_RISK
    if is_green_lock:
        return DriftAlertKind.GREEN_LOCK_RISK
    return DriftAlertKind.NONE


def _aggregate_shard_metrics(
    contributions: Sequence[ShardZoneContribution],
) -> Tuple[int, float, float, float]:
    total_count = sum(c.active_count for c in contributions)
    if total_count == 0:
        return 0, 0.0, 0.0, 0.0
    denom = Decimal(total_count) * Decimal(FIXED_SCALE)
    mean_dry = float(Decimal(sum(c.sum_dry_bulb_q for c in contributions)) / denom)
    mean_wet = float(Decimal(sum(c.sum_wet_bulb_q for c in contributions)) / denom)
    mean_loss = float(Decimal(sum(c.sum_loss_rate_q for c in contributions)) / denom)
    return total_count, mean_dry, mean_wet, mean_loss


class ScaldDriftGateService:
    """Evaluates per-shard curing drift, isolates outliers, and assigns safe trust weights."""

    def evaluate_state(
        self,
        state: ZoneReductionState,
        rule: CuringCurveRule,
    ) -> DriftGateReport:
        """Assess all active shards and barn zones against the active curing curve rule."""
        if state.rule_version != rule.rule_version:
            raise RuleVersionMismatchError(
                f"Drift gate rule version mismatch: state v{state.rule_version} != rule v{rule.rule_version}"
            )

        grouped: Dict[str, List[ShardZoneContribution]] = {}
        for (shard_id, _zone), contrib in state.shard_contributions.items():
            if contrib.active_count > 0:
                grouped.setdefault(shard_id, []).append(contrib)

        raw_entries: Dict[str, Tuple[int, float, float, float, float, float, DriftAlertKind]] = {}
        status_map: Dict[str, ShardGateStatus] = {}
        affinity_map: Dict[str, float] = {}

        for shard_id in sorted(grouped.keys()):
            count, mean_dry, mean_wet, mean_loss = _aggregate_shard_metrics(
                grouped[shard_id]
            )
            dry_err = abs(mean_dry - rule.target_dry_c)
            wet_err = abs(mean_wet - rule.target_wet_c)
            loss_err = abs(mean_loss - rule.target_loss_rate) * 2.5
            drift_score = dry_err + 1.5 * wet_err + loss_err
            alert_kind = classify_thermal_risk(mean_dry, mean_wet, mean_loss, rule)

            if alert_kind in (DriftAlertKind.SCALD_RISK, DriftAlertKind.COMBINED_DRIFT):
                drift_score += 4.5
            elif alert_kind is DriftAlertKind.GREEN_LOCK_RISK:
                drift_score += 2.5

            if drift_score >= rule.quarantine_threshold:
                status = ShardGateStatus.QUARANTINED
            elif drift_score >= rule.soft_drift_threshold:
                status = ShardGateStatus.DOWNWEIGHTED
            else:
                status = ShardGateStatus.TRUSTED

            affinity = -drift_score
            status_map[shard_id] = status
            affinity_map[shard_id] = affinity
            raw_entries[shard_id] = (
                count,
                mean_dry,
                mean_wet,
                mean_loss,
                drift_score,
                affinity,
                alert_kind,
            )

        weights = compute_safe_trust_weights(
            affinity_by_shard=affinity_map,
            status_by_shard=status_map,
            temperature=rule.weight_temperature,
        )

        assessments: List[ShardDriftAssessment] = []
        quarantined: List[str] = []
        downweighted: List[str] = []
        trusted_loss_rate = 0.0

        for shard_id in sorted(raw_entries.keys()):
            count, mean_dry, mean_wet, mean_loss, drift_score, affinity, alert = (
                raw_entries[shard_id]
            )
            status = status_map[shard_id]
            weight = weights[shard_id]
            if status is ShardGateStatus.QUARANTINED:
                quarantined.append(shard_id)
            elif status is ShardGateStatus.DOWNWEIGHTED:
                downweighted.append(shard_id)
            trusted_loss_rate += weight * mean_loss
            assessments.append(
                ShardDriftAssessment(
                    shard_id=shard_id,
                    rule_version=rule.rule_version,
                    sample_count=count,
                    mean_dry_bulb_c=mean_dry,
                    mean_wet_bulb_c=mean_wet,
                    mean_loss_rate=mean_loss,
                    drift_score=drift_score,
                    affinity_score=affinity,
                    trust_weight=weight,
                    status=status,
                    alert_kind=alert,
                )
            )

        zone_alerts: Dict[str, DriftAlertKind] = {}
        for zone in VALID_ZONES:
            acc = state.zone_accumulators[zone]
            if acc.active_count == 0:
                zone_alerts[zone] = DriftAlertKind.NONE
                continue
            denom = Decimal(acc.active_count) * Decimal(FIXED_SCALE)
            z_dry = float(Decimal(acc.sum_dry_bulb_q) / denom)
            z_wet = float(Decimal(acc.sum_wet_bulb_q) / denom)
            z_loss = float(Decimal(acc.sum_loss_rate_q) / denom)
            zone_alerts[zone] = classify_thermal_risk(z_dry, z_wet, z_loss, rule)

        all_quarantined = bool(raw_entries) and len(quarantined) == len(raw_entries)
        return DriftGateReport(
            rule_version=rule.rule_version,
            shard_assessments=tuple(assessments),
            shard_weights=weights,
            quarantined_shards=tuple(quarantined),
            downweighted_shards=tuple(downweighted),
            zone_alerts=zone_alerts,
            all_quarantined=all_quarantined,
            trusted_loss_rate=trusted_loss_rate,
        )
