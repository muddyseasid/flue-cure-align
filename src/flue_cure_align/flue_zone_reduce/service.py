"""Exact fixed-point micro-batch/shard reduction, per-rack partitioning, and retention."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import json
from typing import Dict, Iterable, Mapping, Sequence, Tuple

from flue_cure_align.barn_rack_intake.contracts import VALID_ZONES
from flue_cure_align.flue_zone_reduce.contracts import (
    FIXED_SCALE,
    RackFixedAccumulator,
    RackMetricSummary,
    RackZoneContribution,
    RetentionDecision,
    RetentionMode,
    RetentionPolicy,
    RuleVersionMismatchError,
    ShardRetractionUnavailableError,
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


def _rack_digest_payload(state: ZoneReductionState) -> dict:
    cells = {}
    for (rack_id, zone, shard_id), contrib in state.rack_contributions.items():
        key = f"{rack_id}\x1f{zone}\x1f{shard_id}"
        cells[key] = {
            "rack": rack_id, "zone": zone, "shard": shard_id,
            "count": contrib.active_count, "loss_q": contrib.sum_loss_rate_q,
            "dry_q": contrib.sum_dry_bulb_q, "wet_q": contrib.sum_wet_bulb_q,
            "dep_q": contrib.sum_depression_q, "moist_q": contrib.sum_moisture_q,
        }
    folded = {}
    for (rack_id, zone), acc in state.compacted_rack_accumulators.items():
        key = f"{rack_id}\x1f{zone}"
        folded[key] = {
            "rack": rack_id, "zone": zone, "count": acc.active_count,
            "loss_q": acc.sum_loss_rate_q, "dry_q": acc.sum_dry_bulb_q,
            "wet_q": acc.sum_wet_bulb_q, "dep_q": acc.sum_depression_q,
            "moist_q": acc.sum_moisture_q,
        }
    return {"rule_version": state.rule_version, "cells": cells, "folded": folded}


def compute_rack_digest(state: ZoneReductionState) -> str:
    """Compute SHA-256 digest over the full per-rack partition layout."""
    encoded = json.dumps(_rack_digest_payload(state), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_rack_totals(state: ZoneReductionState) -> Dict[Tuple[str, str], Dict[str, int]]:
    """Aggregate the exact per-rack totals from live cells and compacted accumulators."""
    totals: Dict[Tuple[str, str], Dict[str, int]] = {}
    for (rack_id, zone, _shard), contrib in state.rack_contributions.items():
        key = (rack_id, zone)
        cell = totals.setdefault(
            key,
            {"count": 0, "loss_q": 0, "dry_q": 0, "wet_q": 0, "dep_q": 0, "moist_q": 0, "max_event_ts": 0},
        )
        cell["count"] += contrib.active_count
        cell["loss_q"] += contrib.sum_loss_rate_q
        cell["dry_q"] += contrib.sum_dry_bulb_q
        cell["wet_q"] += contrib.sum_wet_bulb_q
        cell["dep_q"] += contrib.sum_depression_q
        cell["moist_q"] += contrib.sum_moisture_q
        cell["max_event_ts"] = max(cell["max_event_ts"], contrib.max_event_ts)
    for (rack_id, zone), acc in state.compacted_rack_accumulators.items():
        cell = totals.setdefault(
            (rack_id, zone),
            {"count": 0, "loss_q": 0, "dry_q": 0, "wet_q": 0, "dep_q": 0, "moist_q": 0, "max_event_ts": 0},
        )
        cell["count"] += acc.active_count
        cell["loss_q"] += acc.sum_loss_rate_q
        cell["dry_q"] += acc.sum_dry_bulb_q
        cell["wet_q"] += acc.sum_wet_bulb_q
        cell["dep_q"] += acc.sum_depression_q
        cell["moist_q"] += acc.sum_moisture_q
        cell["max_event_ts"] = max(cell["max_event_ts"], acc.max_event_ts)
    return totals


def compute_rack_totals_digest(state: ZoneReductionState) -> str:
    """Digest over rack totals only, invariant to retention mode."""
    totals = compute_rack_totals(state)
    flat = {
        f"{rack_id}\x1f{zone}": {
            "count": cell["count"], "loss_q": cell["loss_q"], "dry_q": cell["dry_q"],
            "wet_q": cell["wet_q"], "dep_q": cell["dep_q"], "moist_q": cell["moist_q"],
        }
        for (rack_id, zone), cell in sorted(totals.items())
    }
    encoded = json.dumps(
        {"rule_version": state.rule_version, "rack_totals": flat},
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def empty_reduction_state(rule_version: int) -> ZoneReductionState:
    """Construct a clean zero-initialized zone reduction state for a rule version."""
    zones = {z: ZoneFixedAccumulator(zone=z, rule_version=rule_version) for z in VALID_ZONES}
    state = ZoneReductionState(
        rule_version=rule_version, zone_accumulators=zones, shard_contributions={},
        retracted_shards=(), canonical_digest=compute_state_digest(rule_version, zones),
        rack_contributions={}, compacted_rack_accumulators={},
    )
    return ZoneReductionState(
        rule_version=state.rule_version, zone_accumulators=state.zone_accumulators,
        shard_contributions=state.shard_contributions, retracted_shards=state.retracted_shards,
        canonical_digest=state.canonical_digest,
        rack_contributions=state.rack_contributions,
        compacted_rack_accumulators=state.compacted_rack_accumulators,
        rack_canonical_digest=compute_rack_totals_digest(state),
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
        max_event_ts=max(left.max_event_ts, right.max_event_ts),
    )


def merge_rack_contribution(left: RackZoneContribution, right: RackZoneContribution) -> RackZoneContribution:
    """Exact additive merge for two partial snapshots of the same rack cell."""
    if left.shard_id != right.shard_id or left.rack_id != right.rack_id or left.zone != right.zone:
        raise ValueError("Rack cell key mismatch during contribution merge")
    if left.rule_version != right.rule_version:
        raise RuleVersionMismatchError(f"Rack contribution version mismatch: v{left.rule_version} != v{right.rule_version}")
    return RackZoneContribution(
        shard_id=left.shard_id, rack_id=left.rack_id, zone=left.zone, rule_version=left.rule_version,
        active_count=left.active_count + right.active_count,
        sum_loss_rate_q=left.sum_loss_rate_q + right.sum_loss_rate_q,
        sum_dry_bulb_q=left.sum_dry_bulb_q + right.sum_dry_bulb_q,
        sum_wet_bulb_q=left.sum_wet_bulb_q + right.sum_wet_bulb_q,
        sum_depression_q=left.sum_depression_q + right.sum_depression_q,
        sum_moisture_q=left.sum_moisture_q + right.sum_moisture_q,
        max_event_ts=max(left.max_event_ts, right.max_event_ts),
    )


def _fold_rack_accumulator(acc: RackFixedAccumulator, contrib: RackZoneContribution) -> RackFixedAccumulator:
    return RackFixedAccumulator(
        rack_id=acc.rack_id, zone=acc.zone, rule_version=acc.rule_version,
        active_count=acc.active_count + contrib.active_count,
        sum_loss_rate_q=acc.sum_loss_rate_q + contrib.sum_loss_rate_q,
        sum_dry_bulb_q=acc.sum_dry_bulb_q + contrib.sum_dry_bulb_q,
        sum_wet_bulb_q=acc.sum_wet_bulb_q + contrib.sum_wet_bulb_q,
        sum_depression_q=acc.sum_depression_q + contrib.sum_depression_q,
        sum_moisture_q=acc.sum_moisture_q + contrib.sum_moisture_q,
        compacted_shard_count=acc.compacted_shard_count + 1,
        max_event_ts=max(acc.max_event_ts, contrib.max_event_ts),
    )


def _build_state(
    rule_version: int,
    zones: Dict[str, ZoneFixedAccumulator],
    shards: Dict[Tuple[str, str], ShardZoneContribution],
    racks: Dict[Tuple[str, str, str], RackZoneContribution],
    folded: Dict[Tuple[str, str], RackFixedAccumulator],
    retracted: Sequence[str],
    compacted_shards: Sequence[str] = (),
) -> ZoneReductionState:
    digest = compute_state_digest(rule_version, zones)
    state = ZoneReductionState(
        rule_version=rule_version, zone_accumulators=zones, shard_contributions=shards,
        retracted_shards=tuple(sorted(set(retracted))), canonical_digest=digest,
        rack_contributions=racks, compacted_rack_accumulators=folded,
        compacted_shards=tuple(sorted(set(compacted_shards))),
    )
    return ZoneReductionState(
        rule_version=state.rule_version, zone_accumulators=state.zone_accumulators,
        shard_contributions=state.shard_contributions, retracted_shards=state.retracted_shards,
        canonical_digest=state.canonical_digest,
        rack_contributions=state.rack_contributions,
        compacted_rack_accumulators=state.compacted_rack_accumulators,
        compacted_shards=state.compacted_shards,
        rack_canonical_digest=compute_rack_totals_digest(state),
    )


class FlueZoneReduceService:
    """Deterministic fixed-point zone/rack reducer supporting micro-batches and retractions."""

    def reduce_records(self, records: Iterable[ScaledRackRecord], rule_version: int) -> ZoneReductionState:
        """Reduce scaled rack records into exact fixed-point zone, rack, and shard totals."""
        zones = {z: ZoneFixedAccumulator(zone=z, rule_version=rule_version) for z in VALID_ZONES}
        shards: Dict[Tuple[str, str], ShardZoneContribution] = {}
        racks: Dict[Tuple[str, str, str], RackZoneContribution] = {}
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
                sum_moisture_q=prev.sum_moisture_q + moist_q, max_event_ts=max(prev.max_event_ts, rec.event_ts),
            )
            r_key = (rec.rack_id, rec.zone, rec.shard_id)
            prev_r = racks.get(r_key, RackZoneContribution(rec.shard_id, rec.rack_id, rec.zone, rule_version))
            racks[r_key] = RackZoneContribution(
                shard_id=rec.shard_id, rack_id=rec.rack_id, zone=rec.zone, rule_version=rule_version,
                active_count=prev_r.active_count + 1,
                sum_loss_rate_q=prev_r.sum_loss_rate_q + loss_q, sum_dry_bulb_q=prev_r.sum_dry_bulb_q + dry_q,
                sum_wet_bulb_q=prev_r.sum_wet_bulb_q + wet_q, sum_depression_q=prev_r.sum_depression_q + dep_q,
                sum_moisture_q=prev_r.sum_moisture_q + moist_q, max_event_ts=max(prev_r.max_event_ts, rec.event_ts),
            )
        return _build_state(rule_version, zones, shards, racks, {}, ())

    def merge_states(self, left: ZoneReductionState, right: ZoneReductionState) -> ZoneReductionState:
        """Merge two reduction states from micro-batches or shards with version isolation."""
        if left.rule_version != right.rule_version:
            raise RuleVersionMismatchError(f"Version mismatch in merge_states: v{left.rule_version} != v{right.rule_version}")
        merged_zones = {z: merge_zone_accumulator(left.zone_accumulators[z], right.zone_accumulators[z]) for z in VALID_ZONES}
        merged_shards = dict(left.shard_contributions)
        for key, contrib in right.shard_contributions.items():
            merged_shards[key] = merge_shard_contribution(merged_shards[key], contrib) if key in merged_shards else contrib
        merged_racks = dict(left.rack_contributions)
        for key, contrib in right.rack_contributions.items():
            merged_racks[key] = merge_rack_contribution(merged_racks[key], contrib) if key in merged_racks else contrib
        merged_folded: Dict[Tuple[str, str], RackFixedAccumulator] = {}
        for source in (left.compacted_rack_accumulators, right.compacted_rack_accumulators):
            for key, acc in source.items():
                if key in merged_folded:
                    prev = merged_folded[key]
                    merged_folded[key] = RackFixedAccumulator(
                        rack_id=prev.rack_id, zone=prev.zone, rule_version=prev.rule_version,
                        active_count=prev.active_count + acc.active_count,
                        sum_loss_rate_q=prev.sum_loss_rate_q + acc.sum_loss_rate_q,
                        sum_dry_bulb_q=prev.sum_dry_bulb_q + acc.sum_dry_bulb_q,
                        sum_wet_bulb_q=prev.sum_wet_bulb_q + acc.sum_wet_bulb_q,
                        sum_depression_q=prev.sum_depression_q + acc.sum_depression_q,
                        sum_moisture_q=prev.sum_moisture_q + acc.sum_moisture_q,
                        compacted_shard_count=prev.compacted_shard_count + acc.compacted_shard_count,
                        max_event_ts=max(prev.max_event_ts, acc.max_event_ts),
                    )
                else:
                    merged_folded[key] = acc
        retracted = tuple(sorted(set(left.retracted_shards) | set(right.retracted_shards)))
        compacted = tuple(sorted(set(left.compacted_shards) | set(right.compacted_shards)))
        return _build_state(
            left.rule_version, merged_zones, merged_shards, merged_racks, merged_folded,
            retracted, compacted,
        )

    def merge_many(self, states: Sequence[ZoneReductionState], rule_version: int) -> ZoneReductionState:
        """Fold a sequence of reduction states into a single order-invariant state."""
        acc = empty_reduction_state(rule_version)
        for st in states:
            acc = self.merge_states(acc, st)
        return acc

    def retract_shard(self, state: ZoneReductionState, shard_id: str) -> ZoneReductionState:
        """Subtract a late or corrupted shard cleanly using exact integer subtraction.

        A shard whose per-rack cells were already folded into a compacted rack
        accumulator can no longer be isolated; retraction raises
        ``ShardRetractionUnavailableError`` instead of silently corrupting the
        per-rack partition totals.
        """
        if shard_id in state.retracted_shards:
            return state
        in_zone_totals = any(sid == shard_id for (sid, _zone) in state.shard_contributions)
        if not in_zone_totals:
            return state
        if shard_id in state.compacted_shards or not any(
            key[2] == shard_id for key in state.rack_contributions
        ):
            raise ShardRetractionUnavailableError(
                f"Shard {shard_id} rack detail was compacted outside the retraction window"
            )
        zones = dict(state.zone_accumulators)
        remaining: Dict[Tuple[str, str], ShardZoneContribution] = {}
        remaining_racks: Dict[Tuple[str, str, str], RackZoneContribution] = {}
        for key, contrib in state.rack_contributions.items():
            if key[2] != shard_id:
                remaining_racks[key] = contrib
        for key, contrib in state.shard_contributions.items():
            s_id, zone = key
            if s_id != shard_id:
                remaining[key] = contrib
                continue
            cur = zones[zone]
            if cur.active_count < contrib.active_count:
                raise ValueError(f"Cannot retract shard {shard_id} from zone {zone}: count underflow")
            zones[zone] = ZoneFixedAccumulator(
                zone=zone, rule_version=cur.rule_version, active_count=cur.active_count - contrib.active_count,
                sum_loss_rate_q=cur.sum_loss_rate_q - contrib.sum_loss_rate_q, sum_dry_bulb_q=cur.sum_dry_bulb_q - contrib.sum_dry_bulb_q,
                sum_wet_bulb_q=cur.sum_wet_bulb_q - contrib.sum_wet_bulb_q, sum_depression_q=cur.sum_depression_q - contrib.sum_depression_q,
                sum_moisture_q=cur.sum_moisture_q - contrib.sum_moisture_q,
            )
        retracted = tuple(sorted(set(state.retracted_shards) | {shard_id}))
        return _build_state(
            state.rule_version, zones, remaining, remaining_racks,
            dict(state.compacted_rack_accumulators), retracted, state.compacted_shards,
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

    def summarize_racks(self, state: ZoneReductionState) -> Dict[str, RackMetricSummary]:
        """Finalize per-rack dehydration summaries with empty-rack safety.

        Rack identity is ``(rack_id, zone)`` so a rack identifier reused across
        adjacent zones cannot leak one rack's moisture totals into another.  The
        result is keyed by ``rack_id``; the rare cross-zone reuse is disambiguated
        as ``"{zone}/{rack_id}"``.
        """
        totals = compute_rack_totals(state)
        retained_shards: Dict[Tuple[str, str], set] = {}
        for (rack_id, zone, shard_id) in state.rack_contributions:
            retained_shards.setdefault((rack_id, zone), set()).add(shard_id)
        truncated = set(state.compacted_rack_accumulators)
        zones_by_rack: Dict[str, set] = {}
        for (rack_id, zone) in totals:
            zones_by_rack.setdefault(rack_id, set()).add(zone)

        summaries: Dict[str, RackMetricSummary] = {}
        for (rack_id, zone), cell in sorted(totals.items()):
            out_key = rack_id if len(zones_by_rack[rack_id]) == 1 else f"{zone}/{rack_id}"
            count = cell["count"]
            shard_ids = tuple(sorted(retained_shards.get((rack_id, zone), set())))
            if count == 0:
                summaries[out_key] = RackMetricSummary(
                    rack_id=rack_id, zone=zone, rule_version=state.rule_version, active_count=0,
                    mean_loss_rate=0.0, total_loss_rate=0.0, mean_dry_bulb_c=0.0, mean_wet_bulb_c=0.0,
                    mean_depression_c=0.0, mean_moisture_pct=0.0, shard_ids=shard_ids,
                    retraction_lookback_truncated=(rack_id, zone) in truncated,
                )
                continue
            denom = Decimal(count) * Decimal(FIXED_SCALE)
            summaries[out_key] = RackMetricSummary(
                rack_id=rack_id, zone=zone, rule_version=state.rule_version, active_count=count,
                mean_loss_rate=float(Decimal(cell["loss_q"]) / denom),
                total_loss_rate=from_fixed_units(cell["loss_q"]),
                mean_dry_bulb_c=float(Decimal(cell["dry_q"]) / denom),
                mean_wet_bulb_c=float(Decimal(cell["wet_q"]) / denom),
                mean_depression_c=float(Decimal(cell["dep_q"]) / denom),
                mean_moisture_pct=float(Decimal(cell["moist_q"]) / denom),
                shard_ids=shard_ids,
                retraction_lookback_truncated=(rack_id, zone) in truncated,
            )
        return summaries

    def adjudicate_retention(
        self,
        state: ZoneReductionState,
        watermark_ts: int,
        policy: RetentionPolicy | None = None,
    ) -> Tuple[ZoneReductionState, RetentionDecision]:
        """Decide whether to compact old per-shard rack cells, preserving rack totals exactly.

        The system retains full per-shard rack detail for recently active shards and while
        the live cell count stays within the policy bound.  Otherwise it folds older shard
        cells into per-rack accumulators, shrinking memory and archive size while keeping
        the zone digest and per-rack totals byte-identical.  A proof-bearing decision is
        returned for audit; the caller persists it as a receipt.
        """
        active_policy = policy or RetentionPolicy()
        zone_digest_before = compute_state_digest(state.rule_version, state.zone_accumulators)
        rack_digest_before = compute_rack_digest(state)
        rack_totals_before = compute_rack_totals_digest(state)
        cells_before = len(state.rack_contributions)

        if not active_policy.enabled or cells_before <= active_policy.full_retention_max_cells:
            decision = RetentionDecision(
                rule_version=state.rule_version, watermark_ts=watermark_ts,
                mode=RetentionMode.FULL, cells_before=cells_before, cells_after=cells_before,
                shards_retained=tuple(sorted({key[2] for key in state.rack_contributions})),
                shards_compacted=(), compacted_shards_total=state.compacted_shards,
                policy=active_policy, zone_digest_before=zone_digest_before,
                zone_digest_after=zone_digest_before, rack_digest_before=rack_digest_before,
                rack_digest_after=rack_digest_before, rack_totals_digest=rack_totals_before,
                reason=(
                    "retention_disabled"
                    if not active_policy.enabled
                    else "within_full_retention_bound"
                ),
            )
            return state, self._seal_decision(decision, rack_totals_before)

        cutoff_ts = watermark_ts - max(0, active_policy.recent_lookback_s)
        shards_by_recent: Dict[str, int] = {}
        for (_rack_id, _zone, shard_id), contrib in state.rack_contributions.items():
            shards_by_recent[shard_id] = max(shards_by_recent.get(shard_id, 0), contrib.max_event_ts)
        recent = {sid for sid, ts in shards_by_recent.items() if ts >= cutoff_ts}
        # Always retain the most recently active shards to keep near-term retraction live.
        by_recency = sorted(shards_by_recent.items(), key=lambda kv: (-kv[1], kv[0]))
        for sid, _ts in by_recency[: max(0, active_policy.min_retained_shards)]:
            recent.add(sid)

        if compute_rack_totals_digest(state) != rack_totals_before:  # pragma: no cover - defensive
            raise AssertionError("Retention adjudication baseline mismatch")
        new_racks: Dict[Tuple[str, str, str], RackZoneContribution] = {}
        folded: Dict[Tuple[str, str], RackFixedAccumulator] = dict(state.compacted_rack_accumulators)
        newly_compacted: set = set()
        for key, contrib in state.rack_contributions.items():
            if key[2] in recent:
                new_racks[key] = contrib
                continue
            rack_key = (contrib.rack_id, contrib.zone)
            prev = folded.get(
                rack_key,
                RackFixedAccumulator(
                    rack_id=contrib.rack_id, zone=contrib.zone, rule_version=state.rule_version
                ),
            )
            folded[rack_key] = _fold_rack_accumulator(prev, contrib)
            newly_compacted.add(key[2])
        all_compacted = set(state.compacted_shards) | newly_compacted
        new_state = _build_state(
            state.rule_version, dict(state.zone_accumulators), dict(state.shard_contributions),
            new_racks, folded, state.retracted_shards, all_compacted,
        )
        if not newly_compacted:
            # Over the cell bound, but every live shard is still inside the recent
            # retraction window, so no detail may be dropped.  Report an identity
            # decision rather than claiming a compaction that did not occur.
            decision = RetentionDecision(
                rule_version=state.rule_version, watermark_ts=watermark_ts,
                mode=RetentionMode.FULL, cells_before=cells_before, cells_after=cells_before,
                shards_retained=tuple(sorted({key[2] for key in state.rack_contributions})),
                shards_compacted=(), compacted_shards_total=state.compacted_shards,
                policy=active_policy, zone_digest_before=zone_digest_before,
                zone_digest_after=zone_digest_before, rack_digest_before=rack_digest_before,
                rack_digest_after=rack_digest_before, rack_totals_digest=rack_totals_before,
                reason="all_live_shards_within_recent_retraction_window",
            )
            return state, self._seal_decision(decision, rack_totals_before)
        mode = RetentionMode.COMPACTED
        shards_compacted = tuple(sorted(newly_compacted))
        reason = "cell_bound_exceeded_compacted_older_shards"

        if compute_state_digest(new_state.rule_version, new_state.zone_accumulators) != zone_digest_before:
            raise AssertionError("Retention compaction altered exact zone totals")
        if compute_rack_totals_digest(new_state) != rack_totals_before:
            raise AssertionError("Retention compaction altered exact rack totals")
        decision = RetentionDecision(
            rule_version=new_state.rule_version, watermark_ts=watermark_ts, mode=mode,
            cells_before=cells_before, cells_after=len(new_state.rack_contributions),
            shards_retained=tuple(sorted({key[2] for key in new_state.rack_contributions})),
            shards_compacted=shards_compacted, compacted_shards_total=new_state.compacted_shards,
            policy=active_policy,
            zone_digest_before=zone_digest_before,
            zone_digest_after=compute_state_digest(new_state.rule_version, new_state.zone_accumulators),
            rack_digest_before=rack_digest_before, rack_digest_after=compute_rack_digest(new_state),
            rack_totals_digest=rack_totals_before, reason=reason,
        )
        return new_state, self._seal_decision(decision, rack_totals_before)

    @staticmethod
    def _seal_decision(decision: RetentionDecision, rack_totals_digest: str) -> RetentionDecision:
        payload = {
            "rv": decision.rule_version, "wm": decision.watermark_ts, "mode": decision.mode.value,
            "cells_before": decision.cells_before, "cells_after": decision.cells_after,
            "retained": list(decision.shards_retained), "compacted": list(decision.shards_compacted),
            "compacted_total": list(decision.compacted_shards_total),
            "policy": {
                "full_max": decision.policy.full_retention_max_cells,
                "lookback": decision.policy.recent_lookback_s,
                "min_retained": decision.policy.min_retained_shards,
            },
            "zone_before": decision.zone_digest_before, "zone_after": decision.zone_digest_after,
            "rack_before": decision.rack_digest_before, "rack_after": decision.rack_digest_after,
            "rack_totals": rack_totals_digest, "reason": decision.reason,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return RetentionDecision(
            rule_version=decision.rule_version, watermark_ts=decision.watermark_ts,
            mode=decision.mode, cells_before=decision.cells_before, cells_after=decision.cells_after,
            shards_retained=decision.shards_retained, shards_compacted=decision.shards_compacted,
            compacted_shards_total=decision.compacted_shards_total,
            policy=decision.policy, zone_digest_before=decision.zone_digest_before,
            zone_digest_after=decision.zone_digest_after,
            rack_digest_before=decision.rack_digest_before, rack_digest_after=decision.rack_digest_after,
            rack_totals_digest=decision.rack_totals_digest,
            reason=decision.reason, proof_digest=hashlib.sha256(encoded).hexdigest(),
        )
