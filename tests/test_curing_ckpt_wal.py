"""Unit tests for curing_ckpt_wal SQLite WAL persistence, locking, idempotency, and rollbacks."""

from __future__ import annotations

import os
import tempfile
import unittest

from flue_cure_align.curing_ckpt_wal import (
    CuringCheckpointWalStore,
    OptimisticLockConflictError,
    RuleNotFoundError,
)
from flue_cure_align.damper_grad_step import DamperControlState
from flue_cure_align.flue_zone_reduce import FlueZoneReduceService, RuleVersionMismatchError
from flue_cure_align.leaf_moisture_scale import ScaledRackRecord
from flue_cure_align.scald_drift_gate import CuringCurveRule


class TestCuringCkptWal(unittest.TestCase):
    """Verifies WAL mode, BEGIN IMMEDIATE optimistic locking, idempotent replay, and rollback."""

    def setUp(self) -> None:
        self.store = CuringCheckpointWalStore(":memory:")
        self.reducer = FlueZoneReduceService()

    def tearDown(self) -> None:
        self.store.close()

    def _rec(self, idx: int, shard: str = "shard-a") -> ScaledRackRecord:
        return ScaledRackRecord(
            sample_id=f"w-{idx}",
            rack_id="rack-01",
            zone=("upper", "middle", "lower")[idx % 3],
            shard_id=shard,
            event_ts=1000 + idx,
            dry_bulb_c=42.5,
            wet_bulb_c=37.2,
            wet_bulb_depression_c=5.3,
            leaf_moisture_pct=65.0,
            loss_rate_pct_per_hr=1.9,
            dry_z_score=0.0,
            wet_z_score=0.0,
            loss_z_score=0.0,
            mask_weight=1,
            is_late_arrival=False,
        )

    def test_file_backed_store_enables_wal_journal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = os.path.join(tmpdir, "curing.db")
            disk_store = CuringCheckpointWalStore(db_file)
            try:
                self.assertEqual(disk_store.journal_mode, "wal")
                ckpt = disk_store.load_active_checkpoint()
                self.assertEqual(ckpt.rule.rule_version, 1)
                self.assertEqual(ckpt.lock_version, 1)
            finally:
                disk_store.close()

    def test_idempotent_batch_key_replay_does_not_double_commit(self) -> None:
        ckpt0 = self.store.load_active_checkpoint()
        red = self.reducer.reduce_records([self._rec(1), self._rec(2)], rule_version=1)
        damper = DamperControlState(rule_version=1, step_index=1, intake_damper_pct=44.5)

        first = self.store.commit_batch_checkpoint(
            batch_key="batch-idem-1",
            expected_lock_version=ckpt0.lock_version,
            watermark_ts=1100,
            reduction_state=red,
            damper_state=damper,
            active_samples=2,
            masked_samples=0,
            quarantined_shards=(),
        )
        replay = self.store.commit_batch_checkpoint(
            batch_key="batch-idem-1",
            expected_lock_version=ckpt0.lock_version,
            watermark_ts=1100,
            reduction_state=red,
            damper_state=damper,
            active_samples=2,
            masked_samples=0,
            quarantined_shards=(),
        )
        self.assertFalse(first.replayed)
        self.assertTrue(replay.replayed)
        self.assertEqual(first.checkpoint_digest, replay.checkpoint_digest)
        self.assertEqual(self.store.load_active_checkpoint().lock_version, first.lock_version)

    def test_optimistic_lock_conflict_rejects_stale_writer(self) -> None:
        ckpt0 = self.store.load_active_checkpoint()
        red = self.reducer.reduce_records([self._rec(1)], rule_version=1)
        self.store.commit_batch_checkpoint(
            batch_key="batch-ok",
            expected_lock_version=ckpt0.lock_version,
            watermark_ts=1100,
            reduction_state=red,
            damper_state=DamperControlState(rule_version=1),
            active_samples=1,
            masked_samples=0,
            quarantined_shards=(),
        )
        with self.assertRaises(OptimisticLockConflictError):
            self.store.commit_batch_checkpoint(
                batch_key="batch-stale",
                expected_lock_version=ckpt0.lock_version,
                watermark_ts=1200,
                reduction_state=red,
                damper_state=DamperControlState(rule_version=1),
                active_samples=1,
                masked_samples=0,
                quarantined_shards=(),
            )

    def test_record_shard_retraction_updates_checkpoint_and_audit_log(self) -> None:
        ckpt0 = self.store.load_active_checkpoint()
        red_all = self.reducer.reduce_records(
            [self._rec(1, "shard-a"), self._rec(2, "shard-late")], rule_version=1
        )
        self.store.commit_batch_checkpoint(
            batch_key="batch-with-late",
            expected_lock_version=ckpt0.lock_version,
            watermark_ts=1150,
            reduction_state=red_all,
            damper_state=DamperControlState(rule_version=1),
            active_samples=2,
            masked_samples=0,
            quarantined_shards=(),
        )
        ckpt1 = self.store.load_active_checkpoint()
        retracted = self.reducer.retract_shard(ckpt1.reduction_state, "shard-late")
        receipt = self.store.record_shard_retraction(
            shard_id="shard-late",
            expected_lock_version=ckpt1.lock_version,
            updated_reduction=retracted,
            damper_state=ckpt1.damper_state,
            quarantined_shards=(),
            reason="late_probe_fault",
        )
        self.assertNotEqual(receipt.previous_digest, receipt.new_digest)
        audit = self.store.list_audit_snapshot()
        self.assertEqual(len(audit.recent_retractions), 1)
        self.assertEqual(audit.recent_retractions[0]["shard_id"], "shard-late")

    def test_register_and_rollback_rule_version_isolates_stale_accumulators(self) -> None:
        ckpt0 = self.store.load_active_checkpoint()
        red_v1 = self.reducer.reduce_records([self._rec(1)], rule_version=1)
        self.store.commit_batch_checkpoint(
            batch_key="batch-v1",
            expected_lock_version=ckpt0.lock_version,
            watermark_ts=1200,
            reduction_state=red_v1,
            damper_state=DamperControlState(rule_version=1, step_index=3),
            active_samples=1,
            masked_samples=0,
            quarantined_shards=(),
        )
        rule_v2 = CuringCurveRule(
            rule_version=2,
            stage_name="color_fix_v2",
            target_dry_c=52.0,
            target_wet_c=39.0,
            target_loss_rate=2.3,
        )
        ckpt_v2 = self.store.register_rule(rule_v2, activate=True)
        self.assertEqual(ckpt_v2.rule.rule_version, 2)
        self.assertEqual(ckpt_v2.damper_state.step_index, 0)

        ckpt_back = self.store.rollback_to_rule_version(1)
        self.assertEqual(ckpt_back.rule.rule_version, 1)
        self.assertEqual(ckpt_back.damper_state.step_index, 0)
        for acc in ckpt_back.reduction_state.zone_accumulators.values():
            self.assertEqual(acc.active_count, 0)

    def test_commit_rejects_mismatched_rule_version(self) -> None:
        ckpt0 = self.store.load_active_checkpoint()
        red_wrong = self.reducer.reduce_records([self._rec(1)], rule_version=99)
        with self.assertRaises(RuleVersionMismatchError):
            self.store.commit_batch_checkpoint(
                batch_key="batch-wrong-ver",
                expected_lock_version=ckpt0.lock_version,
                watermark_ts=1200,
                reduction_state=red_wrong,
                damper_state=DamperControlState(rule_version=99),
                active_samples=1,
                masked_samples=0,
                quarantined_shards=(),
            )

    def test_rollback_unknown_rule_raises_not_found(self) -> None:
        with self.assertRaises(RuleNotFoundError):
            self.store.rollback_to_rule_version(404)


if __name__ == "__main__":
    unittest.main()
