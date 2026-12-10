"""Exact fixed-point micro-batch/shard reduction and retraction service."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import json
from typing import Dict, Iterable, Mapping, Sequence, Tuple

from flue_cure_align.barn_rack_intake.contracts import VALID_ZONES
from flue_cure_align.flue_zone_reduce.contracts import (
    FIXED_SCALE,
    RuleVersionMismatchError,
    ShardZoneContribution,
    ZoneFixedAccumulator,
    ZoneMetricSummary,
    ZoneReductionState,
)
from flue_cure_align.leaf_moisture_scale.contracts import ScaledRackRecord


def to_fixed_units(value: float) -> int:
    """Quantize a float into exact 10**9 fixed-point integer micro-units."""
    dec = Decimal(f"{value:.12f}") * FIXED_SCALE
    return int(dec.to_integral_value(rounding=ROUND_HALF_EVEN))


def from_fixed_units(units: int) -> float:
    """Convert exact fixed-point integer units back to IEEE-754 float."""
    return float(Decimal(units) / Decimal(FIXED_SCALE))


def compute_state_digest(rule_version: int, zone_accumulators: Mapping[str, ZoneFixedAccumulator]) -> str:
    """Compute canonical SHA-256 digest solely from exact quantized zone totals."""
    payload = {
        "rule_version": rule_version,
        "zones": {
            z: {
                "count": zone_accumulators[z].active_count, "loss_q": zone_accumulators[z].sum_loss_rate_q,
                "dry_q": zone_accumulators[z].sum_dry_bulb_q, "wet_q": zone_accumulators[z].sum_wet_bulb_q,
                "dep_q": zone_accumulators[z].sum_depression_q, "moist_q": zone_accumulators[z].sum_moisture_q,
            }
            for z in VALID_ZONES if z in zone_accumulators
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def empty_reduction_state(rule_version: int) -> ZoneReductionState:
    """Construct a clean zero-initialized zone reduction state for a rule version."""
    zones = {z: ZoneFixedAccumulator(zone=z, rule_version=rule_version) for z in VALID_ZONES}
    return ZoneReductionState(
        rule_version=rule_version, zone_accumulators=zones, shard_contributions={},
        retracted_shards=(), canonical_digest=compute_state_digest(rule_version, zones),
    )


def merge_zone_accumulator(left: ZoneFixedAccumulator, right: ZoneFixedAccumulator) -> ZoneFixedAccumulator:
    """Commutative, associative exact addition of two zone accumulators."""
    if left.zone != right.zone:
        raise ValueError(f"Zone mismatch: {left.zone} != {right.zone}")
    if left.rule_version != right.rule_version:
        raise RuleVersionMismatchError(f"Cannot merge zone accumulator v{left.rule_version} with v{right.rule_version}")
    return ZoneFixedAccumulator(
        zone=left.zone, rule_version=left.rule_version,
        active_count=left.active_count + right.active_count,
        sum_loss_rate_q=left.sum_loss_rate_q + right.sum_loss_rate_q,
        sum_dry_bulb_q=left.sum_dry_bulb_q + right.sum_dry_bulb_q,
        sum_wet_bulb_q=left.sum_wet_bulb_q + right.sum_wet_bulb_q,
        sum_depression_q=left.sum_depression_q + right.sum_depression_q,
        sum_moisture_q=left.sum_moisture_q + right.sum_moisture_q,
    )


def merge_shard_contribution(left: ShardZoneContribution, right: ShardZoneContribution) -> ShardZoneContribution:
    """Exact additive merge for two partial snapshots of the same shard and zone."""
    if left.shard_id != right.shard_id or left.zone != right.zone:
        raise ValueError("Shard/zone key mismatch during contribution merge")
    if left.rule_version != right.rule_version:
        raise RuleVersionMismatchError(f"Shard contribution version mismatch: v{left.rule_version} != v{right.rule_version}")
    return ShardZoneContribution(
        shard_id=left.shard_id, zone=left.zone, rule_version=left.rule_version,
        active_count=left.active_count + right.active_count,
        sum_loss_rate_q=left.sum_loss_rate_q + right.sum_loss_rate_q,
        sum_dry_bulb_q=left.sum_dry_bulb_q + right.sum_dry_bulb_q,
        sum_wet_bulb_q=left.sum_wet_bulb_q + right.sum_wet_bulb_q,
        sum_depression_q=left.sum_depression_q + right.sum_depression_q,
        sum_moisture_q=left.sum_moisture_q + right.sum_moisture_q,
    )


class FlueZoneReduceService:
    """Deterministic fixed-point zone reducer supporting micro-batches, shards, and retractions."""

    def reduce_records(self, records: Iterable[ScaledRackRecord], rule_version: int) -> ZoneReductionState:
        """Reduce scaled rack records into exact fixed-point zone and shard totals."""
        zones = {z: ZoneFixedAccumulator(zone=z, rule_version=rule_version) for z in VALID_ZONES}
        shards: Dict[Tuple[str, str], ShardZoneContribution] = {}
        for rec in records:
            if not rec.is_valid or rec.zone not in zones:
                continue
            loss_q, dry_q, wet_q = to_fixed_units(rec.loss_rate_pct_per_hr), to_fixed_units(rec.dry_bulb_c), to_fixed_units(rec.wet_bulb_c)
            dep_q, moist_q = to_fixed_units(rec.wet_bulb_depression_c), to_fixed_units(rec.leaf_moisture_pct)
            cur = zones[rec.zone]
            zones[rec.zone] = ZoneFixedAccumulator(
                zone=rec.zone, rule_version=rule_version, active_count=cur.active_count + 1,
                sum_loss_rate_q=cur.sum_loss_rate_q + loss_q, sum_dry_bulb_q=cur.sum_dry_bulb_q + dry_q,
                sum_wet_bulb_q=cur.sum_wet_bulb_q + wet_q, sum_depression_q=cur.sum_depression_q + dep_q,
                sum_moisture_q=cur.sum_moisture_q + moist_q,
            )
            s_key = (rec.shard_id, rec.zone)
            prev = shards.get(s_key, ShardZoneContribution(rec.shard_id, rec.zone, rule_version))
            shards[s_key] = ShardZoneContribution(
                shard_id=rec.shard_id, zone=rec.zone, rule_version=rule_version, active_count=prev.active_count + 1,
                sum_loss_rate_q=prev.sum_loss_rate_q + loss_q, sum_dry_bulb_q=prev.sum_dry_bulb_q + dry_q,
                sum_wet_bulb_q=prev.sum_wet_bulb_q + wet_q, sum_depression_q=prev.sum_depression_q + dep_q,
                sum_moisture_q=prev.sum_moisture_q + moist_q,
            )
        return ZoneReductionState(
            rule_version=rule_version, zone_accumulators=zones, shard_contributions=shards,
            retracted_shards=(), canonical_digest=compute_state_digest(rule_version, zones),
        )

    def merge_states(self, left: ZoneReductionState, right: ZoneReductionState) -> ZoneReductionState:
        """Merge two reduction states from micro-batches or shards with version isolation."""
        if left.rule_version != right.rule_version:
            raise RuleVersionMismatchError(f"Version mismatch in merge_states: v{left.rule_version} != v{right.rule_version}")
        merged_zones = {z: merge_zone_accumulator(left.zone_accumulators[z], right.zone_accumulators[z]) for z in VALID_ZONES}
        merged_shards = dict(left.shard_contributions)
        for key, contrib in right.shard_contributions.items():
            merged_shards[key] = merge_shard_contribution(merged_shards[key], contrib) if key in merged_shards else contrib
        retracted = tuple(sorted(set(left.retracted_shards) | set(right.retracted_shards)))
        return ZoneReductionState(
            rule_version=left.rule_version, zone_accumulators=merged_zones, shard_contributions=merged_shards,
            retracted_shards=retracted, canonical_digest=compute_state_digest(left.rule_version, merged_zones),
        )

    def merge_many(self, states: Sequence[ZoneReductionState], rule_version: int) -> ZoneReductionState:
        """Fold a sequence of reduction states into a single order-invariant state."""
        acc = empty_reduction_state(rule_version)
        for st in states:
            acc = self.merge_states(acc, st)
        return acc

    def retract_shard(self, state: ZoneReductionState, shard_id: str) -> ZoneReductionState:
        """Subtract a late or corrupted shard cleanly using exact integer subtraction."""
        if shard_id in state.retracted_shards:
            return state
        zones = dict(state.zone_accumulators)
        remaining: Dict[Tuple[str, str], ShardZoneContribution] = {}
        found_any = False
        for key, contrib in state.shard_contributions.items():
            s_id, zone = key
            if s_id != shard_id:
                remaining[key] = contrib
                continue
            found_any = True
            cur = zones[zone]
            if cur.active_count < contrib.active_count:
                raise ValueError(f"Cannot retract shard {shard_id} from zone {zone}: count underflow")
            zones[zone] = ZoneFixedAccumulator(
                zone=zone, rule_version=cur.rule_version, active_count=cur.active_count - contrib.active_count,
                sum_loss_rate_q=cur.sum_loss_rate_q - contrib.sum_loss_rate_q, sum_dry_bulb_q=cur.sum_dry_bulb_q - contrib.sum_dry_bulb_q,
                sum_wet_bulb_q=cur.sum_wet_bulb_q - contrib.sum_wet_bulb_q, sum_depression_q=cur.sum_depression_q - contrib.sum_depression_q,
                sum_moisture_q=cur.sum_moisture_q - contrib.sum_moisture_q,
            )
        retracted = tuple(sorted(set(state.retracted_shards) | {shard_id})) if found_any else state.retracted_shards
        return ZoneReductionState(
            rule_version=state.rule_version, zone_accumulators=zones, shard_contributions=remaining,
            retracted_shards=retracted, canonical_digest=compute_state_digest(state.rule_version, zones),
        )

    def summarize_zones(self, state: ZoneReductionState) -> Dict[str, ZoneMetricSummary]:
        """Finalize per-zone floating-point summaries from exact accumulators."""
        summaries: Dict[str, ZoneMetricSummary] = {}
        for z in VALID_ZONES:
            acc = state.zone_accumulators[z]
            if acc.active_count == 0:
                summaries[z] = ZoneMetricSummary(z, acc.rule_version, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                continue
            denom = Decimal(acc.active_count) * Decimal(FIXED_SCALE)
            summaries[z] = ZoneMetricSummary(
                zone=z, rule_version=acc.rule_version, active_count=acc.active_count,
                mean_loss_rate=float(Decimal(acc.sum_loss_rate_q) / denom),
                mean_dry_bulb_c=float(Decimal(acc.sum_dry_bulb_q) / denom),
                mean_wet_bulb_c=float(Decimal(acc.sum_wet_bulb_q) / denom),
                mean_depression_c=float(Decimal(acc.sum_depression_q) / denom),
                mean_moisture_pct=float(Decimal(acc.sum_moisture_q) / denom),
                total_loss_rate=from_fixed_units(acc.sum_loss_rate_q),
            )
        return summaries
