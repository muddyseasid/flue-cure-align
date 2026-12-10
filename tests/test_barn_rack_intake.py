"""Unit tests for barn_rack_intake normalization, masking, and causal watermarking."""

from __future__ import annotations

import math
import unittest

from flue_cure_align.barn_rack_intake import (
    BarnRackIntakeService,
    IntakePolicy,
    RackSample,
    SampleMaskReason,
    parse_rack_sample,
)


class TestBarnRackIntake(unittest.TestCase):
    """Covers probe masking, watermark fencing, canonical sorting, and streaming chunks."""

    def setUp(self) -> None:
        self.svc = BarnRackIntakeService()
        self.policy = IntakePolicy(watermark_ts=1000, max_lateness_s=300)

    def _sample(self, **overrides: object) -> RackSample:
        base = dict(
            sample_id="s-01",
            rack_id="rack-01",
            zone="upper",
            shard_id="shard-a",
            event_ts=950,
            dry_bulb_c=42.5,
            wet_bulb_c=37.0,
            leaf_moisture_pct=68.0,
            prev_moisture_pct=70.0,
            duration_hr=1.0,
            is_active=True,
            probe_ok=True,
            is_padding=False,
        )
        base.update(overrides)
        return RackSample(**base)

    def test_valid_sample_passes_and_parses_dict(self) -> None:
        parsed = parse_rack_sample(
            {
                "sample_id": "s-dict",
                "rack_id": "rack-02",
                "zone": "MIDDLE",
                "shard_id": "shard-b",
                "event_ts": 980,
                "dry_bulb_c": 41.2,
                "wet_bulb_c": 36.5,
                "leaf_moisture_pct": 65.0,
                "prev_moisture_pct": 67.0,
            }
        )
        rec = self.svc.classify_sample(parsed, self.policy)
        self.assertTrue(rec.is_valid)
        self.assertEqual(rec.zone, "middle")
        self.assertEqual(rec.mask_weight, 1)
        self.assertEqual(rec.mask_reason, SampleMaskReason.ACTIVE)

    def test_masks_padding_inactive_and_faulty_probes(self) -> None:
        samples = [
            self._sample(sample_id="pad", is_padding=True),
            self._sample(sample_id="off", is_active=False),
            self._sample(sample_id="bad", probe_ok=False),
        ]
        res = self.svc.ingest_batch(samples, self.policy)
        self.assertEqual(res.summary.active_count, 0)
        self.assertEqual(res.summary.masked_count, 3)
        reasons = {r.sample_id: r.mask_reason for r in res.records}
        self.assertEqual(reasons["pad"], SampleMaskReason.PADDING_SLOT)
        self.assertEqual(reasons["off"], SampleMaskReason.INACTIVE_FLAG)
        self.assertEqual(reasons["bad"], SampleMaskReason.FAULTY_PROBE)
        for rec in res.records:
            self.assertEqual(rec.mask_weight, 0)
            self.assertEqual(rec.dry_bulb_c, 0.0)

    def test_masks_non_finite_and_sentinel_values(self) -> None:
        samples = [
            self._sample(sample_id="nan", dry_bulb_c=math.nan),
            self._sample(sample_id="inf", wet_bulb_c=math.inf),
            self._sample(sample_id="sentinel", dry_bulb_c=-99.9),
            self._sample(sample_id="bad-moist", leaf_moisture_pct=120.0),
            self._sample(sample_id="bad-dur", duration_hr=0.0),
        ]
        res = self.svc.ingest_batch(samples, self.policy)
        self.assertEqual(res.summary.active_count, 0)
        self.assertEqual(res.summary.masked_count, 5)

    def test_causal_watermark_fences_future_events(self) -> None:
        samples = [
            self._sample(sample_id="at-wm", event_ts=1000),
            self._sample(sample_id="future-1", event_ts=1001),
            self._sample(sample_id="future-2", event_ts=1500),
        ]
        res = self.svc.ingest_batch(samples, self.policy)
        self.assertEqual(res.summary.active_count, 1)
        self.assertEqual(res.summary.future_fenced_count, 2)
        fenced = [r for r in res.records if r.mask_reason is SampleMaskReason.FUTURE_WATERMARK_FENCE]
        self.assertEqual(len(fenced), 2)

    def test_late_arrival_flag_and_strict_expiration_policy(self) -> None:
        late = self._sample(sample_id="late-1", event_ts=500)
        res_allow = self.svc.ingest_batch([late], self.policy)
        self.assertEqual(res_allow.summary.active_count, 1)
        self.assertEqual(res_allow.summary.late_arrival_count, 1)
        self.assertTrue(res_allow.records[0].is_late_arrival)

        strict_policy = IntakePolicy(
            watermark_ts=1000,
            max_lateness_s=300,
            allow_late_retract_candidates=False,
        )
        res_drop = self.svc.ingest_batch([late], strict_policy)
        self.assertEqual(res_drop.summary.active_count, 0)
        self.assertEqual(res_drop.summary.expired_dropped_count, 1)

    def test_canonical_ordering_is_order_invariant(self) -> None:
        samples = [
            self._sample(sample_id="s-3", zone="upper", event_ts=960, shard_id="shard-b"),
            self._sample(sample_id="s-1", zone="lower", event_ts=940, shard_id="shard-a"),
            self._sample(sample_id="s-2", zone="middle", event_ts=950, shard_id="shard-a"),
        ]
        res_fwd = self.svc.ingest_batch(samples, self.policy)
        res_rev = self.svc.ingest_batch(list(reversed(samples)), self.policy)
        self.assertEqual(
            [r.sample_id for r in res_fwd.records],
            [r.sample_id for r in res_rev.records],
        )
        self.assertEqual([r.sample_id for r in res_fwd.records], ["s-1", "s-2", "s-3"])

    def test_streaming_chunks_preserve_totals_with_bounded_chunk_size(self) -> None:
        samples = [self._sample(sample_id=f"s-{i}", event_ts=900 + i) for i in range(11)]
        chunk_policy = IntakePolicy(watermark_ts=1000, max_chunk_size=4)
        chunks = list(self.svc.iter_streaming_chunks(samples, chunk_policy))
        self.assertEqual([len(c.records) for c in chunks], [4, 4, 3])
        self.assertEqual(sum(c.summary.active_count for c in chunks), 11)


if __name__ == "__main__":
    unittest.main()
