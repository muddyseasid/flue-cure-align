"""Unit tests for per-rack partition summaries, retention adjudication, and archive restart."""

from __future__ import annotations

import os
import tempfile
import unittest

from flue_cure_align.curing_ckpt_wal import CuringCheckpointWalStore
from flue_cure_align.flue_zone_reduce import (
    FlueZoneReduceService,
    RetentionMode,
    RetentionPolicy,
    ShardRetractionUnavailableError,
    compute_rack_totals_digest,
    empty_reduction_state,
)
from flue_cure_align.leaf_moisture_scale import ScaledRackRecord
from flue_cure_align.pipeline import FlueCurePipeline


def _rec(
    idx: int,
    rack_id: str,
    zone: str,
    shard_id: str,
    dry: float,
    wet: float,
    loss: float,
    event_ts: int = 1000,
    mask_weight: int = 1,
) -> ScaledRackRecord:
    return ScaledRackRecord(
        sample_id=f"s-{idx}",
        rack_id=rack_id,
        zone=zone,
        shard_id=shard_id,
        event_ts=event_ts,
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


class TestRackPartitionReduce(unittest.TestCase):
    """Per-rack partitions must be exactly equivalent to whole-batch reduction."""

    def setUp(self) -> None:
        self.svc = FlueZoneReduceService()

    def _dataset(self) -> list[ScaledRackRecord]:
        zones = ("upper", "middle", "lower")
        shards = ("shard-a", "shard-b", "shard-c")
        records = []
        for i in range(24):
            records.append(
                _rec(
                    i,
                    rack_id=f"rack-{(i % 5) + 1:02d}",
                    zone=zones[i % 3],
                    shard_id=shards[i % 3],
                    dry=41.0 + i * 0.13,
                    wet=36.5 + i * 0.07,
                    loss=1.7 + i * 0.03,
                )
            )
        return records

    def test_rack_digest_identical_across_batching_modes(self) -> None:
        data = self._dataset()
        full = self.svc.reduce_records(data, rule_version=1)
        micro = self.svc.merge_many(
            [self.svc.reduce_records(data[i : i + 4], rule_version=1) for i in range(0, len(data), 4)],
            rule_version=1,
        )
        singles = self.svc.merge_many(
            [self.svc.reduce_records([r], rule_version=1) for r in data], rule_version=1
        )
        by_rack = self.svc.merge_many(
            [
                self.svc.reduce_records([r for r in data if r.rack_id == rid], rule_version=1)
                for rid in sorted({r.rack_id for r in data})
            ],
            rule_version=1,
        )
        for state in (micro, singles, by_rack):
            self.assertEqual(state.rack_canonical_digest, full.rack_canonical_digest)
            self.assertEqual(state.canonical_digest, full.canonical_digest)
            self.assertEqual(state.rack_contributions, full.rack_contributions)

    def test_rack_summaries_isolate_adjacent_racks(self) -> None:
        data = [
            _rec(1, "rack-01", "upper", "shard-a", dry=40.0, wet=36.0, loss=1.0),
            _rec(2, "rack-01", "upper", "shard-a", dry=42.0, wet=38.0, loss=3.0),
            _rec(3, "rack-02", "upper", "shard-a", dry=50.0, wet=45.0, loss=8.0),
        ]
        state = self.svc.reduce_records(data, rule_version=1)
        summaries = self.svc.summarize_racks(state)
        self.assertAlmostEqual(summaries["rack-01"].mean_loss_rate, 2.0, places=12)
        self.assertAlmostEqual(summaries["rack-01"].total_loss_rate, 4.0, places=12)
        self.assertAlmostEqual(summaries["rack-02"].mean_loss_rate, 8.0, places=12)
        self.assertEqual(summaries["rack-01"].active_count, 2)
        self.assertEqual(summaries["rack-02"].active_count, 1)

    def test_same_rack_id_in_two_zones_does_not_cross_contaminate(self) -> None:
        data = [
            _rec(1, "rack-01", "upper", "shard-a", dry=40.0, wet=36.0, loss=1.0),
            _rec(2, "rack-01", "lower", "shard-a", dry=44.0, wet=39.0, loss=5.0),
        ]
        state = self.svc.reduce_records(data, rule_version=1)
        summaries = self.svc.summarize_racks(state)
        self.assertAlmostEqual(summaries["upper/rack-01"].mean_loss_rate, 1.0, places=12)
        self.assertAlmostEqual(summaries["lower/rack-01"].mean_loss_rate, 5.0, places=12)

    def test_empty_and_masked_racks_do_not_change_totals(self) -> None:
        data = self._dataset()
        clean = self.svc.reduce_records(data, rule_version=1)
        dirty = data + [
            _rec(999, "rack-empty", "upper", "shard-a", dry=99.0, wet=88.0, loss=9.0, mask_weight=0)
        ]
        reduced = self.svc.reduce_records(dirty, rule_version=1)
        self.assertEqual(reduced.rack_canonical_digest, clean.rack_canonical_digest)
        self.assertNotIn("rack-empty", self.svc.summarize_racks(reduced))
        self.assertEqual(empty_reduction_state(1).rack_canonical_digest, empty_reduction_state(1).rack_canonical_digest)

    def test_retract_shard_restores_rack_totals_exactly(self) -> None:
        data = self._dataset()
        base = [r for r in data if r.shard_id != "shard-c"]
        base_state = self.svc.reduce_records(base, rule_version=1)
        full_state = self.svc.reduce_records(data, rule_version=1)
        retracted = self.svc.retract_shard(full_state, "shard-c")
        self.assertEqual(retracted.canonical_digest, base_state.canonical_digest)
        self.assertEqual(retracted.rack_canonical_digest, base_state.rack_canonical_digest)
        self.assertEqual(retracted.rack_contributions, base_state.rack_contributions)
        self.assertIn("shard-c", retracted.retracted_shards)

    def test_compacted_state_rejects_retraction_of_aged_shard(self) -> None:
        old = [
            _rec(i, f"rack-{i:02d}", "upper", "shard-old", 42.0, 37.0, 1.8, event_ts=100)
            for i in range(6)
        ]
        recent = [
            _rec(100 + i, f"rack-r{i:02d}", "upper", "shard-new", 42.0, 37.0, 1.8, event_ts=9000)
            for i in range(6)
        ]
        state = self.svc.reduce_records(old + recent, rule_version=1)
        tight = RetentionPolicy(enabled=True, full_retention_max_cells=3, recent_lookback_s=1000, min_retained_shards=1)
        compacted, decision = self.svc.adjudicate_retention(state, watermark_ts=9000, policy=tight)
        self.assertEqual(decision.mode, RetentionMode.COMPACTED)
        self.assertIn("shard-old", decision.shards_compacted)
        with self.assertRaises(ShardRetractionUnavailableError):
            self.svc.retract_shard(compacted, "shard-old")
        # Recent shard stays retractable after compaction.
        retracted = self.svc.retract_shard(compacted, "shard-new")
        self.assertNotIn("shard-new", {k[2] for k in retracted.rack_contributions})


class TestRetentionAdjudication(unittest.TestCase):
    """Retention must preserve exact zone and rack totals while shrinking detail."""

    def setUp(self) -> None:
        self.svc = FlueZoneReduceService()
        self.data = [
            _rec(
                i,
                rack_id=f"rack-{i % 4:02d}",
                zone=("upper", "middle", "lower")[i % 3],
                shard_id=f"shard-{i % 5}",
                dry=41.0 + i * 0.1,
                wet=36.0 + i * 0.05,
                loss=1.5 + i * 0.02,
                event_ts=1000 + i * 10,
            )
            for i in range(40)
        ]

    def test_full_retention_within_bound_is_identity(self) -> None:
        state = self.svc.reduce_records(self.data, rule_version=1)
        loose = RetentionPolicy(enabled=True, full_retention_max_cells=10_000)
        same, decision = self.svc.adjudicate_retention(state, watermark_ts=5000, policy=loose)
        self.assertIs(same, state)
        self.assertEqual(decision.mode, RetentionMode.FULL)
        self.assertEqual(decision.cells_before, decision.cells_after)
        self.assertEqual(decision.proof_digest, decision.proof_digest.strip())
        self.assertEqual(decision.zone_digest_before, decision.zone_digest_after)
        self.assertEqual(decision.rack_digest_before, decision.rack_digest_after)

    def test_compaction_preserves_totals_and_emits_proof(self) -> None:
        state = self.svc.reduce_records(self.data, rule_version=1)
        tight = RetentionPolicy(enabled=True, full_retention_max_cells=4, recent_lookback_s=60, min_retained_shards=1)
        compacted, decision = self.svc.adjudicate_retention(state, watermark_ts=100000, policy=tight)
        self.assertEqual(decision.mode, RetentionMode.COMPACTED)
        self.assertLess(decision.cells_after, decision.cells_before)
        self.assertEqual(decision.zone_digest_before, decision.zone_digest_after)
        self.assertEqual(decision.zone_digest_after, compacted.canonical_digest)
        self.assertEqual(compute_rack_totals_digest(compacted), compute_rack_totals_digest(state))
        self.assertTrue(decision.proof_digest)
        self.assertEqual(decision.reason, "cell_bound_exceeded_compacted_older_shards")
        before = self.svc.summarize_racks(state)
        after = self.svc.summarize_racks(compacted)
        for key in before:
            self.assertEqual(before[key].active_count, after[key].active_count)
            self.assertEqual(before[key].total_loss_rate, after[key].total_loss_rate)
            self.assertEqual(before[key].zone, after[key].zone)

    def test_compacted_then_merged_with_fresh_batch_stays_exact(self) -> None:
        state = self.svc.reduce_records(self.data, rule_version=1)
        tight = RetentionPolicy(enabled=True, full_retention_max_cells=4, recent_lookback_s=60, min_retained_shards=1)
        compacted, _ = self.svc.adjudicate_retention(state, watermark_ts=100000, policy=tight)
        extra = [_rec(500, "rack-99", "upper", "shard-9", 42.0, 37.0, 1.9, event_ts=2000)]
        fresh = self.svc.reduce_records(extra, rule_version=1)
        merged = self.svc.merge_states(compacted, fresh)
        full = self.svc.merge_states(state, fresh)
        self.assertEqual(merged.canonical_digest, full.canonical_digest)
        self.assertEqual(compute_rack_totals_digest(merged), compute_rack_totals_digest(full))
        self.assertAlmostEqual(
            self.svc.summarize_racks(merged)["rack-99"].mean_loss_rate,
            self.svc.summarize_racks(full)["rack-99"].mean_loss_rate,
            places=12,
        )


class TestArchiveRestart(unittest.TestCase):
    """File-backed archive restarts must not lose rack records or retention receipts."""

    def test_restart_preserves_rack_cells_and_retraction_capability(self) -> None:
        svc = FlueZoneReduceService()
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "cure.db")
            records = [
                _rec(i, f"rack-{i % 3:02d}", ("upper", "middle", "lower")[i % 3], f"shard-{i % 2}",
                     41.0 + i, 36.0 + i, 1.5 + i)
                for i in range(9)
            ]
            state = svc.reduce_records(records, rule_version=1)

            store = CuringCheckpointWalStore(db_path)
            try:
                ckpt = store.load_active_checkpoint()
                store.commit_batch_checkpoint(
                    "archive-b1", ckpt.lock_version, 1000, state, ckpt.damper_state, 9, 0, ()
                )
            finally:
                store.close()

            store2 = CuringCheckpointWalStore(db_path)
            try:
                restored = store2.load_active_checkpoint()
                self.assertEqual(restored.reduction_state.canonical_digest, state.canonical_digest)
                self.assertEqual(restored.reduction_state.rack_contributions, state.rack_contributions)
                self.assertEqual(
                    restored.reduction_state.rack_canonical_digest, state.rack_canonical_digest
                )
                retracted = svc.retract_shard(restored.reduction_state, "shard-1")
                receipt = store2.record_shard_retraction(
                    "shard-1", restored.lock_version, retracted, restored.damper_state, ()
                )
                again = store2.load_active_checkpoint()
                self.assertEqual(again.canonical_digest, receipt.new_digest)
                self.assertNotIn("shard-1", {k[2] for k in again.reduction_state.rack_contributions})
            finally:
                store2.close()

    def test_retention_receipts_are_audited(self) -> None:
        svc = FlueZoneReduceService()
        records = [
            _rec(i, f"rack-{i % 3:02d}", "upper", f"shard-{i % 4}", 41.0 + i, 36.0 + i, 1.5 + i,
                 event_ts=1000 + i * 10)
            for i in range(20)
        ]
        state = svc.reduce_records(records, rule_version=1)
        tight = RetentionPolicy(enabled=True, full_retention_max_cells=2, recent_lookback_s=30, min_retained_shards=1)
        compacted, decision = svc.adjudicate_retention(state, watermark_ts=1200, policy=tight)

        store = CuringCheckpointWalStore(":memory:")
        try:
            ckpt = store.load_active_checkpoint()
            store.commit_batch_checkpoint(
                "retention-b1", ckpt.lock_version, 1200, compacted, ckpt.damper_state, 20, 0, (),
                retention_decision=decision,
            )
            audit = store.list_audit_snapshot(limit=10)
            self.assertEqual(len(audit.recent_retention), 1)
            receipt = audit.recent_retention[0]
            self.assertEqual(receipt["proof_digest"], decision.proof_digest)
            self.assertEqual(receipt["mode"], RetentionMode.COMPACTED.value)
            self.assertEqual(receipt["zone_digest_before"], receipt["zone_digest_after"])
            self.assertEqual(receipt["rack_digest_after"], decision.rack_digest_after)
        finally:
            store.close()


class TestPipelineRackReporting(unittest.TestCase):
    """The existing reporting entry points must expose per-rack summaries end-to-end."""

    def _payload(self, rack_id: str, zone: str, sample: str) -> dict:
        return {
            "sample_id": sample,
            "rack_id": rack_id,
            "zone": zone,
            "shard_id": "shard-a",
            "event_ts": 1699999900,
            "dry_bulb_c": 42.3,
            "wet_bulb_c": 37.1,
            "leaf_moisture_pct": 66.0,
            "prev_moisture_pct": 68.0,
        }

    def test_submit_batch_reports_isolated_rack_summaries(self) -> None:
        pipeline = FlueCurePipeline()
        try:
            records = [
                self._payload("rack-01", "upper", "u1"),
                self._payload("rack-01", "upper", "u2"),
                self._payload("rack-02", "middle", "m1"),
            ]
            out = pipeline.submit_batch("rack-batch-1", records, watermark_ts=1700000000)
            self.assertEqual(set(out["racks"]), {"rack-01", "rack-02"})
            self.assertEqual(out["racks"]["rack-01"]["zone"], "upper")
            self.assertEqual(out["racks"]["rack-02"]["zone"], "middle")
            self.assertEqual(out["racks"]["rack-01"]["active_count"], 2)
            self.assertEqual(out["retention"]["mode"], RetentionMode.FULL.value)
            state = pipeline.get_state()
            self.assertIn("rack-01", state["racks"])
            self.assertTrue(state["rack_canonical_digest"])
        finally:
            pipeline.close()

    def test_retract_reports_rack_summaries_and_missing_shard_is_safe(self) -> None:
        pipeline = FlueCurePipeline()
        try:
            pipeline.submit_batch(
                "rack-batch-2",
                [self._payload("rack-01", "upper", "u1"), self._payload("rack-02", "middle", "m1")],
                watermark_ts=1700000000,
            )
            out = pipeline.retract_shard("shard-a")
            self.assertEqual(out["racks"], {})
            self.assertIn("zones", out)
        finally:
            pipeline.close()

    def test_bad_probe_and_empty_rack_do_not_change_partition_stats(self) -> None:
        clean = [self._payload("rack-01", "upper", "u1")]
        polluted = clean + [
            {**self._payload("rack-02", "upper", "bad"), "probe_ok": False},
            {**self._payload("rack-03", "upper", "pad"), "is_padding": True},
            {**self._payload("rack-04", "upper", "off"), "is_active": False},
        ]
        a = FlueCurePipeline()
        b = FlueCurePipeline()
        try:
            out_a = a.submit_batch("clean", clean, watermark_ts=1700000000)
            out_b = b.submit_batch("polluted", polluted, watermark_ts=1700000000)
            self.assertEqual(out_a["racks"], out_b["racks"])
            self.assertEqual(a.get_state()["rack_canonical_digest"],
                             b.get_state()["rack_canonical_digest"])
        finally:
            a.close()
            b.close()

    def test_out_of_order_and_late_arrival_preserve_partition_stats(self) -> None:
        records = [
            self._payload("rack-01", "upper", "u1"),
            self._payload("rack-02", "upper", "u2"),
            self._payload("rack-01", "upper", "u3"),
        ]
        # Late/out-of-order arrival: oldest record delivered last and still inside window.
        reordered = [records[1], records[2], records[0]]
        a = FlueCurePipeline()
        b = FlueCurePipeline()
        try:
            out_a = a.submit_batch("ordered", records, watermark_ts=1700000000)
            out_b = b.submit_batch("late-order", reordered, watermark_ts=1700000000)
            self.assertEqual(out_a["racks"], out_b["racks"])
            self.assertEqual(a.get_state()["rack_canonical_digest"],
                             b.get_state()["rack_canonical_digest"])
        finally:
            a.close()
            b.close()

    def test_compaction_persists_receipt_and_blocks_old_retraction(self) -> None:
        from flue_cure_align.http_api import CuringApiRouter
        import json

        tight = RetentionPolicy(
            enabled=True, full_retention_max_cells=1, recent_lookback_s=0, min_retained_shards=1
        )
        pipeline = FlueCurePipeline(retention_policy=tight)
        try:
            base = 1700000000
            for i in range(4):
                rec = {
                    "sample_id": f"x{i}",
                    "rack_id": f"rack-{i:02d}",
                    "zone": "upper",
                    "shard_id": f"shard-old{i}",
                    "event_ts": base + i * 10,
                    "dry_bulb_c": 42.0,
                    "wet_bulb_c": 37.0,
                    "leaf_moisture_pct": 60.0,
                    "prev_moisture_pct": 61.0,
                }
                out = pipeline.submit_batch(f"cmp-{i}", [rec], watermark_ts=base + i * 10)
            self.assertEqual(out["retention"]["mode"], RetentionMode.COMPACTED.value)
            audit = pipeline.get_audit(50)
            self.assertGreaterEqual(len(audit["recent_retention"]), 1)
            router = CuringApiRouter(pipeline)
            old_code, old_err = router.dispatch(
                "POST", "/api/v1/curing/retract",
                json.dumps({"shard_id": "shard-old0"}).encode("utf-8"),
            )
            self.assertEqual(old_code, 409)
            self.assertEqual(old_err["error"], "retraction_unavailable")
            recent_code, _ = router.dispatch(
                "POST", "/api/v1/curing/retract",
                json.dumps({"shard_id": "shard-old3"}).encode("utf-8"),
            )
            self.assertEqual(recent_code, 200)
        finally:
            pipeline.close()


if __name__ == "__main__":
    unittest.main()
