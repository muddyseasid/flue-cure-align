"""Shifted-center moment scaling with zero-variance protection and mask isolation."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN
import math
from typing import Dict, Iterable, List, Mapping

from flue_cure_align.barn_rack_intake.contracts import CanonicalRackRecord, VALID_ZONES
from flue_cure_align.leaf_moisture_scale.contracts import (
    DEFAULT_VARIANCE_EPS,
    FeatureScaleStats,
    MOMENT_SCALE,
    ScaledRackRecord,
    ScalingBatchOutput,
    ShiftedMomentState,
    ZoneMomentBundle,
)


def quantize_value(value: float) -> int:
    """Convert a finite float to exact integer nano-units for associative accumulation."""
    dec = Decimal(f"{value:.12f}") * MOMENT_SCALE
    return int(dec.to_integral_value(rounding=ROUND_HALF_EVEN))


def compute_loss_rate(prev_moisture_pct: float, leaf_moisture_pct: float, duration_hr: float) -> float:
    """Compute hourly leaf moisture loss rate in percentage points per hour."""
    return 0.0 if duration_hr <= 0.0 else (prev_moisture_pct - leaf_moisture_pct) / duration_hr


def merge_moment_states(left: ShiftedMomentState, right: ShiftedMomentState) -> ShiftedMomentState:
    """Exact associative and commutative merge of two shifted-center moment states."""
    if left.count == 0:
        return right
    if right.count == 0:
        return left
    new_anchor = min(left.anchor_q, right.anchor_q)
    d_l, d_r = left.anchor_q - new_anchor, right.anchor_q - new_anchor
    s_l = left.sum_dx_q + left.count * d_l
    ss_l = left.sum_dx2_q + 2 * d_l * left.sum_dx_q + left.count * d_l * d_l
    s_r = right.sum_dx_q + right.count * d_r
    ss_r = right.sum_dx2_q + 2 * d_r * right.sum_dx_q + right.count * d_r * d_r
    return ShiftedMomentState(count=left.count + right.count, anchor_q=new_anchor, sum_dx_q=s_l + s_r, sum_dx2_q=ss_l + ss_r)


def merge_zone_bundles(left: ZoneMomentBundle, right: ZoneMomentBundle) -> ZoneMomentBundle:
    """Merge per-zone shifted-center moment bundles across micro-batches or shards."""
    if left.zone != right.zone:
        raise ValueError(f"Zone mismatch during bundle merge: {left.zone} != {right.zone}")
    return ZoneMomentBundle(
        zone=left.zone,
        dry_bulb=merge_moment_states(left.dry_bulb, right.dry_bulb),
        wet_bulb=merge_moment_states(left.wet_bulb, right.wet_bulb),
        moisture_loss=merge_moment_states(left.moisture_loss, right.moisture_loss),
    )


def finalize_moment_stats(state: ShiftedMomentState, variance_eps: float = DEFAULT_VARIANCE_EPS) -> FeatureScaleStats:
    """Convert shifted-center integer moments to stable mean/variance/std with guards."""
    if state.count == 0:
        return FeatureScaleStats(count=0, mean=0.0, variance=0.0, std=1.0, zero_variance_guarded=True, empty_bucket=True)
    scale_dec, count_dec = Decimal(MOMENT_SCALE), Decimal(state.count)
    mean_val = float((Decimal(state.anchor_q) + Decimal(state.sum_dx_q) / count_dec) / scale_dec)
    numerator = max(0, state.count * state.sum_dx2_q - state.sum_dx_q * state.sum_dx_q)
    variance_val = float(Decimal(numerator) / (count_dec * count_dec * scale_dec * scale_dec))
    if variance_val <= variance_eps:
        return FeatureScaleStats(count=state.count, mean=mean_val, variance=0.0, std=1.0, zero_variance_guarded=True, empty_bucket=False)
    return FeatureScaleStats(count=state.count, mean=mean_val, variance=variance_val, std=math.sqrt(variance_val), zero_variance_guarded=False, empty_bucket=False)


class LeafMoistureScaleService:
    """Computes shifted-center zone moments and scales active rack telemetry records."""

    def __init__(self, variance_eps: float = DEFAULT_VARIANCE_EPS) -> None:
        self._variance_eps = variance_eps

    def accumulate_zone_moments(self, records: Iterable[CanonicalRackRecord]) -> Dict[str, ZoneMomentBundle]:
        """Accumulate exact shifted-center moments per zone, ignoring masked records."""
        bundles = {z: ZoneMomentBundle(zone=z) for z in VALID_ZONES}
        for rec in records:
            if not rec.is_valid or rec.zone not in bundles:
                continue
            loss_rate = compute_loss_rate(rec.prev_moisture_pct, rec.leaf_moisture_pct, rec.duration_hr)
            cur = bundles[rec.zone]
            bundles[rec.zone] = ZoneMomentBundle(
                zone=rec.zone,
                dry_bulb=merge_moment_states(cur.dry_bulb, ShiftedMomentState(1, quantize_value(rec.dry_bulb_c), 0, 0)),
                wet_bulb=merge_moment_states(cur.wet_bulb, ShiftedMomentState(1, quantize_value(rec.wet_bulb_c), 0, 0)),
                moisture_loss=merge_moment_states(cur.moisture_loss, ShiftedMomentState(1, quantize_value(loss_rate), 0, 0)),
            )
        return bundles

    def merge_zone_maps(self, bundle_maps: Iterable[Mapping[str, ZoneMomentBundle]]) -> Dict[str, ZoneMomentBundle]:
        """Merge multiple per-zone moment maps in any order into identical canonical totals."""
        merged = {z: ZoneMomentBundle(zone=z) for z in VALID_ZONES}
        for bmap in bundle_maps:
            for z in VALID_ZONES:
                if z in bmap:
                    merged[z] = merge_zone_bundles(merged[z], bmap[z])
        return merged

    def finalize_all_stats(self, bundles: Mapping[str, ZoneMomentBundle]) -> Dict[str, Dict[str, FeatureScaleStats]]:
        """Finalize dry bulb, wet bulb, and moisture loss stats for every curing zone."""
        result: Dict[str, Dict[str, FeatureScaleStats]] = {}
        for z in VALID_ZONES:
            b = bundles.get(z, ZoneMomentBundle(zone=z))
            result[z] = {
                "dry_bulb": finalize_moment_stats(b.dry_bulb, self._variance_eps),
                "wet_bulb": finalize_moment_stats(b.wet_bulb, self._variance_eps),
                "moisture_loss": finalize_moment_stats(b.moisture_loss, self._variance_eps),
            }
        return result

    def transform_records(
        self, records: Iterable[CanonicalRackRecord], bundles: Mapping[str, ZoneMomentBundle] | None = None,
    ) -> ScalingBatchOutput:
        """Compute or reuse shifted-center zone moments and emit scaled records."""
        rec_list: List[CanonicalRackRecord] = list(records)
        resolved = dict(bundles) if bundles is not None else self.accumulate_zone_moments(rec_list)
        zone_stats = self.finalize_all_stats(resolved)
        scaled: List[ScaledRackRecord] = []
        for rec in rec_list:
            if not rec.is_valid or rec.zone not in zone_stats:
                scaled.append(
                    ScaledRackRecord(rec.sample_id, rec.rack_id, rec.zone, rec.shard_id, rec.event_ts, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, rec.is_late_arrival)
                )
                continue
            loss_rate = compute_loss_rate(rec.prev_moisture_pct, rec.leaf_moisture_pct, rec.duration_hr)
            st = zone_stats[rec.zone]
            dry_z = 0.0 if st["dry_bulb"].zero_variance_guarded else (rec.dry_bulb_c - st["dry_bulb"].mean) / st["dry_bulb"].std
            wet_z = 0.0 if st["wet_bulb"].zero_variance_guarded else (rec.wet_bulb_c - st["wet_bulb"].mean) / st["wet_bulb"].std
            loss_z = 0.0 if st["moisture_loss"].zero_variance_guarded else (loss_rate - st["moisture_loss"].mean) / st["moisture_loss"].std
            scaled.append(
                ScaledRackRecord(
                    rec.sample_id, rec.rack_id, rec.zone, rec.shard_id, rec.event_ts,
                    rec.dry_bulb_c, rec.wet_bulb_c, rec.dry_bulb_c - rec.wet_bulb_c,
                    rec.leaf_moisture_pct, loss_rate, dry_z, wet_z, loss_z, 1, rec.is_late_arrival,
                )
            )
        return ScalingBatchOutput(records=tuple(scaled), zone_bundles=resolved, zone_stats=zone_stats)
