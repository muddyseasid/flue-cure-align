"""Unit tests for flue_zone_reduce exact fixed-point reduction and shard retraction."""

from __future__ import annotations

import random
import unittest

from flue_cure_align.flue_zone_reduce import (
    FlueZoneReduceService,
    RuleVersionMismatchError,
    empty_reduction_state,
)
from flue_cure_align.leaf_moisture_scale import ScaledRackRecord


class TestFlueZoneReduce(unittest.TestCase):
    """Verifies five-mode exact numerical equivalence, version isolation, and shard retraction."""

    def setUp(self) -> None:
        self.svc = FlueZoneReduceService()

    def _scaled(
        self,
        idx: int,
        zone: str,
        shard_id: str,
        dry: float,
        wet: float,
        loss: float,
        mask_weight: int = 1,
    ) -> ScaledRackRecord:
        return ScaledRackRecord(
            sample_id=f"rec-{idx}",
            rack_id=f"rack-{idx % 4}",
            zone=zone,
            shard_id=shard_id,
            event_ts=1000 + idx,
            dry_bulb_c=dry,
            wet_bulb_c=wet,
            wet_bulb_depression_c=dry - wet,
            leaf_moisture_pct=65.0 - loss,
            loss_rate_pct_per_hr=loss,
            dry_z_score=0.0,
            wet_z_score=0.0,
            loss_z_score=0.0,
            mask_weight=mask_weight,
            is_late_arrival=False,
        )

    def _sample_dataset(self) -> list[ScaledRackRecord]:
        zones = ("upper", "middle", "lower")
        shards = ("shard-a", "shard-b", "shard-c")
        return [
            self._scaled(
                i,
                zones[i % 3],
                shards[i % 3],
                dry=41.1234567 + i * 0.137,
                wet=36.0543219 + i * 0.089,
                loss=1.5555555 + i * 0.041,
            )
            for i in range(18)
        ]

    def test_single_micro_full_shuffled_sharded_are_bit_identical(self) -> None:
        data = self._sample_dataset()
        full_st = self.svc.reduce_records(data, rule_version=1)

        single_states = [self.svc.reduce_records([r], rule_version=1) for r in data]
        single_st = self.svc.merge_many(single_states, rule_version=1)

        micro_states = [
            self.svc.reduce_records(data[i : i + 4], rule_version=1)
            for i in range(0, len(data), 4)
        ]
        micro_st = self.svc.merge_many(micro_states, rule_version=1)

        shuffled = list(data)
        random.Random(99).shuffle(shuffled)
        shuffled_st = self.svc.reduce_records(shuffled, rule_version=1)

        shard_states = [
            self.svc.reduce_records([r for r in data if r.shard_id == sid], rule_version=1)
            for sid in ("shard-c", "shard-a", "shard-b")
        ]
        sharded_st = self.svc.merge_many(shard_states, rule_version=1)

        for st in (single_st, micro_st, shuffled_st, sharded_st):
            self.assertEqual(st.canonical_digest, full_st.canonical_digest)
            self.assertEqual(st.zone_accumulators, full_st.zone_accumulators)

    def test_masked_records_ignored_during_reduction(self) -> None:
        data = self._sample_dataset()
        clean = self.svc.reduce_records(data, rule_version=1)
        dirty = data + [
            self._scaled(999, "upper", "shard-pad", 99.9, 88.8, 12.3, mask_weight=0)
        ]
        reduced_dirty = self.svc.reduce_records(dirty, rule_version=1)
        self.assertEqual(clean.canonical_digest, reduced_dirty.canonical_digest)
        self.assertNotIn(("shard-pad", "upper"), reduced_dirty.shard_contributions)

    def test_retract_shard_restores_exact_pre_shard_state(self) -> None:
        data = self._sample_dataset()
        base_only = [r for r in data if r.shard_id != "shard-c"]
        base_state = self.svc.reduce_records(base_only, rule_version=1)
        full_state = self.svc.reduce_records(data, rule_version=1)

        retracted = self.svc.retract_shard(full_state, "shard-c")
        self.assertEqual(retracted.canonical_digest, base_state.canonical_digest)
        self.assertEqual(retracted.zone_accumulators, base_state.zone_accumulators)
        self.assertIn("shard-c", retracted.retracted_shards)

    def test_retract_shard_is_idempotent(self) -> None:
        data = self._sample_dataset()
        full_state = self.svc.reduce_records(data, rule_version=1)
        once = self.svc.retract_shard(full_state, "shard-b")
        twice = self.svc.retract_shard(once, "shard-b")
        self.assertEqual(once, twice)

    def test_cross_version_merge_raises_mismatch_error(self) -> None:
        data = self._sample_dataset()[:3]
        v1 = self.svc.reduce_records(data, rule_version=1)
        v2 = self.svc.reduce_records(data, rule_version=2)
        with self.assertRaises(RuleVersionMismatchError):
            self.svc.merge_states(v1, v2)

    def test_empty_zone_summary_has_safe_zeros(self) -> None:
        empty = empty_reduction_state(rule_version=3)
        summaries = self.svc.summarize_zones(empty)
        self.assertEqual(len(summaries), 3)
        for z_sum in summaries.values():
            self.assertEqual(z_sum.active_count, 0)
            self.assertEqual(z_sum.mean_loss_rate, 0.0)
            self.assertEqual(z_sum.rule_version, 3)

    def test_summarize_zones_matches_expected_means(self) -> None:
        recs = [
            self._scaled(1, "upper", "shard-a", dry=40.0, wet=36.0, loss=1.5),
            self._scaled(2, "upper", "shard-b", dry=44.0, wet=38.0, loss=2.5),
        ]
        st = self.svc.reduce_records(recs, rule_version=1)
        summary = self.svc.summarize_zones(st)["upper"]
        self.assertEqual(summary.active_count, 2)
        self.assertAlmostEqual(summary.mean_dry_bulb_c, 42.0, places=12)
        self.assertAlmostEqual(summary.mean_wet_bulb_c, 37.0, places=12)
        self.assertAlmostEqual(summary.mean_loss_rate, 2.0, places=12)
        self.assertAlmostEqual(summary.total_loss_rate, 4.0, places=12)


if __name__ == "__main__":
    unittest.main()
