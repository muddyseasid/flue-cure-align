"""Unit tests for leaf_moisture_scale shifted-center stats and mask isolation."""

from __future__ import annotations

import unittest

from flue_cure_align.barn_rack_intake import CanonicalRackRecord, SampleMaskReason
from flue_cure_align.leaf_moisture_scale import (
    LeafMoistureScaleService,
    ShiftedMomentState,
    finalize_moment_stats,
    merge_moment_states,
    quantize_value,
)


class TestLeafMoistureScale(unittest.TestCase):
    """Covers large-offset precision, zero-variance/empty guards, merge invariance, and masking."""

    def setUp(self) -> None:
        self.svc = LeafMoistureScaleService()

    def _rec(
        self,
        sample_id: str,
        zone: str,
        dry: float,
        wet: float,
        prev_m: float = 70.0,
        curr_m: float = 68.0,
        mask_weight: int = 1,
    ) -> CanonicalRackRecord:
        return CanonicalRackRecord(
            sample_id=sample_id,
            rack_id="rack-01",
            zone=zone,
            shard_id="shard-a",
            event_ts=900,
            dry_bulb_c=dry,
            wet_bulb_c=wet,
            leaf_moisture_pct=curr_m,
            prev_moisture_pct=prev_m,
            duration_hr=1.0,
            mask_weight=mask_weight,
            mask_reason=SampleMaskReason.ACTIVE if mask_weight else SampleMaskReason.PADDING_SLOT,
        )

    def test_large_offset_avoids_catastrophic_cancellation(self) -> None:
        offset = 1e9
        vals = [offset + 1.0, offset + 2.0, offset + 3.0, offset + 4.0]
        records = [
            self._rec(f"s-{i}", "upper", dry=v, wet=offset + 0.5 * i)
            for i, v in enumerate(vals)
        ]
        out = self.svc.transform_records(records)
        dry_stats = out.zone_stats["upper"]["dry_bulb"]
        expected_var = 1.25
        self.assertAlmostEqual(dry_stats.variance, expected_var, places=12)
        self.assertFalse(dry_stats.zero_variance_guarded)

    def test_zero_variance_bucket_is_guarded_without_nan(self) -> None:
        records = [
            self._rec("s-1", "middle", dry=42.0, wet=37.0, prev_m=70.0, curr_m=68.0),
            self._rec("s-2", "middle", dry=42.0, wet=37.0, prev_m=70.0, curr_m=68.0),
        ]
        out = self.svc.transform_records(records)
        stats = out.zone_stats["middle"]["dry_bulb"]
        self.assertTrue(stats.zero_variance_guarded)
        self.assertFalse(stats.empty_bucket)
        self.assertEqual(stats.std, 1.0)
        for rec in out.records:
            self.assertEqual(rec.dry_z_score, 0.0)

    def test_empty_zone_bucket_returns_safe_defaults(self) -> None:
        records = [self._rec("s-1", "upper", dry=42.0, wet=37.0)]
        out = self.svc.transform_records(records)
        lower_stats = out.zone_stats["lower"]["dry_bulb"]
        self.assertTrue(lower_stats.empty_bucket)
        self.assertTrue(lower_stats.zero_variance_guarded)
        self.assertEqual(lower_stats.count, 0)
        self.assertEqual(lower_stats.std, 1.0)

    def test_masked_records_have_zero_contribution(self) -> None:
        active = [
            self._rec("a-1", "upper", dry=40.0, wet=35.0, prev_m=70.0, curr_m=68.0),
            self._rec("a-2", "upper", dry=44.0, wet=39.0, prev_m=70.0, curr_m=66.0),
        ]
        with_masked = active + [
            self._rec("m-1", "upper", dry=9999.0, wet=8888.0, prev_m=99.0, curr_m=1.0, mask_weight=0)
        ]
        out_clean = self.svc.transform_records(active)
        out_masked = self.svc.transform_records(with_masked)
        self.assertEqual(out_clean.zone_bundles["upper"], out_masked.zone_bundles["upper"])
        self.assertEqual(out_masked.records[-1].mask_weight, 0)
        self.assertEqual(out_masked.records[-1].dry_z_score, 0.0)
        self.assertEqual(out_masked.records[-1].loss_rate_pct_per_hr, 0.0)

    def test_moment_merge_is_commutative_and_associative(self) -> None:
        vals = [1e8 + 1.25, 1e8 + 2.5, 1e8 + 3.75, 1e8 + 5.0, 1e8 + 6.25]
        singles = [
            ShiftedMomentState(count=1, anchor_q=quantize_value(v), sum_dx_q=0, sum_dx2_q=0)
            for v in vals
        ]
        left_fold = singles[0]
        for s in singles[1:]:
            left_fold = merge_moment_states(left_fold, s)

        right_fold = singles[-1]
        for s in reversed(singles[:-1]):
            right_fold = merge_moment_states(s, right_fold)

        self.assertEqual(left_fold, right_fold)
        stats_l = finalize_moment_stats(left_fold)
        stats_r = finalize_moment_stats(right_fold)
        self.assertEqual(stats_l, stats_r)

    def test_merge_zone_maps_matches_single_pass_transform(self) -> None:
        records = [
            self._rec(f"r-{i}", ("upper", "middle", "lower")[i % 3], 40.0 + i * 0.3, 35.0 + i * 0.2)
            for i in range(9)
        ]
        full_bundles = self.svc.accumulate_zone_moments(records)
        part_a = self.svc.accumulate_zone_moments(records[:4])
        part_b = self.svc.accumulate_zone_moments(records[4:])
        merged = self.svc.merge_zone_maps([part_b, part_a])
        self.assertEqual(full_bundles, merged)

    def test_wet_bulb_depression_and_loss_rate_calculation(self) -> None:
        rec = self._rec("s-1", "lower", dry=45.5, wet=38.0, prev_m=72.0, curr_m=69.5)
        out = self.svc.transform_records([rec])
        scaled = out.records[0]
        self.assertAlmostEqual(scaled.wet_bulb_depression_c, 7.5, places=12)
        self.assertAlmostEqual(scaled.loss_rate_pct_per_hr, 2.5, places=12)


if __name__ == "__main__":
    unittest.main()
