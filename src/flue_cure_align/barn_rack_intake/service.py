"""Intake normalization, causal watermark gating, and deterministic ordering service."""

from __future__ import annotations

import math
from typing import Dict, Iterable, Iterator, List, Mapping, Sequence, Tuple

from flue_cure_align.barn_rack_intake.contracts import (
    CanonicalRackRecord,
    IntakeBatchResult,
    IntakePolicy,
    IntakeSummary,
    RackSample,
    SampleMaskReason,
    SENTINEL_FLOOR_C,
    VALID_ZONES,
)


def parse_rack_sample(payload: Mapping[str, object]) -> RackSample:
    """Build a RackSample from a JSON-compatible dictionary."""
    return RackSample(
        sample_id=str(payload["sample_id"]),
        rack_id=str(payload["rack_id"]),
        zone=str(payload["zone"]).lower(),
        shard_id=str(payload["shard_id"]),
        event_ts=int(payload["event_ts"]),
        dry_bulb_c=float(payload["dry_bulb_c"]),
        wet_bulb_c=float(payload["wet_bulb_c"]),
        leaf_moisture_pct=float(payload["leaf_moisture_pct"]),
        prev_moisture_pct=float(payload["prev_moisture_pct"]),
        duration_hr=float(payload.get("duration_hr", 1.0)),
        is_active=bool(payload.get("is_active", True)),
        probe_ok=bool(payload.get("probe_ok", True)),
        is_padding=bool(payload.get("is_padding", False)),
    )


def _all_finite(values: Sequence[float]) -> bool:
    return all(math.isfinite(val) for val in values)


class BarnRackIntakeService:
    """Validates, masks, fences, and canonically sorts rack telemetry batches."""

    def __init__(self, strict_zone_check: bool = True) -> None:
        self._strict_zone_check = strict_zone_check

    def classify_sample(
        self,
        sample: RackSample,
        policy: IntakePolicy,
    ) -> CanonicalRackRecord:
        """Apply probe mask, sentinel filter, and causal watermark fence to one sample."""
        zone = sample.zone.lower().strip()
        if self._strict_zone_check and zone not in VALID_ZONES:
            return self._masked_record(sample, zone, SampleMaskReason.INVALID_ZONE)

        if sample.is_padding:
            return self._masked_record(sample, zone, SampleMaskReason.PADDING_SLOT)

        if not sample.is_active:
            return self._masked_record(sample, zone, SampleMaskReason.INACTIVE_FLAG)

        if not sample.probe_ok:
            return self._masked_record(sample, zone, SampleMaskReason.FAULTY_PROBE)

        numeric_fields = (
            sample.dry_bulb_c,
            sample.wet_bulb_c,
            sample.leaf_moisture_pct,
            sample.prev_moisture_pct,
            sample.duration_hr,
        )
        if not _all_finite(numeric_fields):
            return self._masked_record(sample, zone, SampleMaskReason.NON_FINITE_VALUE)

        if (
            sample.dry_bulb_c <= SENTINEL_FLOOR_C
            or sample.wet_bulb_c <= SENTINEL_FLOOR_C
            or abs(sample.dry_bulb_c) > policy.temp_offset_limit
            or abs(sample.wet_bulb_c) > policy.temp_offset_limit
            or sample.leaf_moisture_pct < 0.0
            or sample.leaf_moisture_pct > 100.0
            or sample.prev_moisture_pct < 0.0
            or sample.prev_moisture_pct > 100.0
            or sample.duration_hr <= 0.0
        ):
            return self._masked_record(
                sample, zone, SampleMaskReason.OUT_OF_RANGE_SENTINEL
            )

        if sample.event_ts > policy.watermark_ts:
            return self._masked_record(
                sample, zone, SampleMaskReason.FUTURE_WATERMARK_FENCE
            )

        min_allowed_ts = policy.watermark_ts - max(0, policy.max_lateness_s)
        is_late = sample.event_ts < min_allowed_ts
        if is_late and not policy.allow_late_retract_candidates:
            return self._masked_record(
                sample, zone, SampleMaskReason.EXPIRED_LATE_WINDOW, is_late=True
            )

        return CanonicalRackRecord(
            sample_id=sample.sample_id,
            rack_id=sample.rack_id,
            zone=zone,
            shard_id=sample.shard_id,
            event_ts=sample.event_ts,
            dry_bulb_c=sample.dry_bulb_c,
            wet_bulb_c=sample.wet_bulb_c,
            leaf_moisture_pct=sample.leaf_moisture_pct,
            prev_moisture_pct=sample.prev_moisture_pct,
            duration_hr=sample.duration_hr,
            mask_weight=1,
            mask_reason=SampleMaskReason.ACTIVE,
            is_late_arrival=is_late,
        )

    def ingest_batch(
        self,
        samples: Iterable[RackSample],
        policy: IntakePolicy,
    ) -> IntakeBatchResult:
        """Normalize a batch into canonically sorted records with diagnostic counts."""
        records: List[CanonicalRackRecord] = []
        active_count = 0
        masked_count = 0
        future_fenced_count = 0
        late_arrival_count = 0
        expired_dropped_count = 0
        zone_counts: Dict[str, int] = {z: 0 for z in VALID_ZONES}

        for sample in samples:
            rec = self.classify_sample(sample, policy)
            records.append(rec)
            if rec.is_valid:
                active_count += 1
                if rec.zone in zone_counts:
                    zone_counts[rec.zone] += 1
                if rec.is_late_arrival:
                    late_arrival_count += 1
            else:
                masked_count += 1
                if rec.mask_reason is SampleMaskReason.FUTURE_WATERMARK_FENCE:
                    future_fenced_count += 1
                elif rec.mask_reason is SampleMaskReason.EXPIRED_LATE_WINDOW:
                    expired_dropped_count += 1

        records.sort(key=lambda r: r.canonical_key)
        summary = IntakeSummary(
            total_received=len(records),
            active_count=active_count,
            masked_count=masked_count,
            future_fenced_count=future_fenced_count,
            late_arrival_count=late_arrival_count,
            expired_dropped_count=expired_dropped_count,
            watermark_ts=policy.watermark_ts,
            zone_active_counts=tuple((z, zone_counts[z]) for z in VALID_ZONES),
        )
        return IntakeBatchResult(records=tuple(records), summary=summary)

    def iter_streaming_chunks(
        self,
        samples: Iterable[RackSample],
        policy: IntakePolicy,
    ) -> Iterator[IntakeBatchResult]:
        """Yield bounded-memory normalized chunks without buffering full input streams."""
        chunk_limit = max(1, policy.max_chunk_size)
        buffer: List[RackSample] = []
        for sample in samples:
            buffer.append(sample)
            if len(buffer) >= chunk_limit:
                yield self.ingest_batch(buffer, policy)
                buffer.clear()
        if buffer:
            yield self.ingest_batch(buffer, policy)
            buffer.clear()

    @staticmethod
    def _masked_record(
        sample: RackSample,
        zone: str,
        reason: SampleMaskReason,
        is_late: bool = False,
    ) -> CanonicalRackRecord:
        return CanonicalRackRecord(
            sample_id=sample.sample_id,
            rack_id=sample.rack_id,
            zone=zone if zone in VALID_ZONES else "invalid",
            shard_id=sample.shard_id,
            event_ts=sample.event_ts,
            dry_bulb_c=0.0,
            wet_bulb_c=0.0,
            leaf_moisture_pct=0.0,
            prev_moisture_pct=0.0,
            duration_hr=1.0,
            mask_weight=0,
            mask_reason=reason,
            is_late_arrival=is_late,
        )
