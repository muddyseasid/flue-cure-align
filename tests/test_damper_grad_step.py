"""Unit tests for damper_grad_step micro-batch gradient accumulation and version isolation."""

from __future__ import annotations

import unittest

from flue_cure_align.damper_grad_step import (
    DAMPER_MAX_PCT,
    DAMPER_MIN_PCT,
    DamperControlState,
    DamperGradStepService,
    DamperOptimizerConfig,
)
from flue_cure_align.flue_zone_reduce import FlueZoneReduceService, RuleVersionMismatchError
from flue_cure_align.leaf_moisture_scale import ScaledRackRecord
from flue_cure_align.scald_drift_gate import CuringCurveRule, DriftGateReport


class TestDamperGradStep(unittest.TestCase):
    """Verifies micro-batch parity, L2 clipping, LR decay, clamping, and version isolation."""

    def setUp(self) -> None:
        self.reducer = FlueZoneReduceService()
        self.svc = DamperGradStepService(
            DamperOptimizerConfig(base_lr=0.4, lr_decay=0.1, max_grad_norm=2.0)
        )
        self.rule = CuringCurveRule(
            rule_version=1,
            stage_name="yellowing_v1",
            target_dry_c=42.0,
            target_wet_c=37.0,
            target_loss_rate=1.8,
        )

    def _rec(self, idx: int, dry: float, wet: float, loss: float) -> ScaledRackRecord:
        return ScaledRackRecord(
            sample_id=f"d-{idx}",
            rack_id="rack-01",
            zone=("upper", "middle", "lower")[idx % 3],
            shard_id=f"shard-{idx % 2}",
            event_ts=1000 + idx,
            dry_bulb_c=dry,
            wet_bulb_c=wet,
            wet_bulb_depression_c=dry - wet,
            leaf_moisture_pct=65.0,
            loss_rate_pct_per_hr=loss,
            dry_z_score=0.0,
            wet_z_score=0.0,
            loss_z_score=0.0,
            mask_weight=1,
            is_late_arrival=False,
        )

    def test_single_micro_and_full_batch_produce_identical_damper_step(self) -> None:
        recs = [
            self._rec(i, dry=43.2 + i * 0.15, wet=38.1 + i * 0.05, loss=2.1 + i * 0.03)
            for i in range(12)
        ]
        init = self.svc.initial_state(1)

        full_red = self.reducer.reduce_records(recs, 1)
        full_acc = self.svc.accumulate_reduction(self.svc.empty_accumulator(1), full_red, self.rule)
        full_out = self.svc.apply_step(init, full_acc)

        micro_acc = self.svc.empty_accumulator(1)
        for i in range(0, len(recs), 3):
            sub_red = self.reducer.reduce_records(recs[i : i + 3], 1)
            micro_acc = self.svc.accumulate_reduction(micro_acc, sub_red, self.rule)
        micro_out = self.svc.apply_step(init, micro_acc)

        single_acc = self.svc.empty_accumulator(1)
        for r in recs:
            sub_red = self.reducer.reduce_records([r], 1)
            single_acc = self.svc.accumulate_reduction(single_acc, sub_red, self.rule)
        single_out = self.svc.apply_step(init, single_acc)

        self.assertEqual(full_out.new_state, micro_out.new_state)
        self.assertEqual(full_out.new_state, single_out.new_state)
        self.assertEqual(full_out.mean_gradients, single_out.mean_gradients)

    def test_large_gradient_triggers_l2_norm_clipping(self) -> None:
        recs = [self._rec(0, dry=62.0, wet=48.0, loss=6.5)]
        red = self.reducer.reduce_records(recs, 1)
        acc = self.svc.accumulate_reduction(self.svc.empty_accumulator(1), red, self.rule)
        out = self.svc.apply_step(self.svc.initial_state(1), acc)
        self.assertTrue(out.was_clipped)
        self.assertGreater(out.raw_grad_norm, 2.0)
        self.assertAlmostEqual(out.clipped_grad_norm, 2.0, places=12)

    def test_learning_rate_decays_across_steps(self) -> None:
        recs = [self._rec(0, dry=44.0, wet=38.0, loss=2.2)]
        red = self.reducer.reduce_records(recs, 1)
        acc = self.svc.accumulate_reduction(self.svc.empty_accumulator(1), red, self.rule)
        out0 = self.svc.apply_step(self.svc.initial_state(1), acc)
        out1 = self.svc.apply_step(out0.new_state, acc)
        self.assertAlmostEqual(out0.effective_lr, 0.4, places=12)
        self.assertAlmostEqual(out1.effective_lr, 0.4 / 1.1, places=12)
        self.assertEqual(out1.new_state.step_index, 2)

    def test_actuator_values_stay_clamped_within_safe_bounds(self) -> None:
        edge_state = DamperControlState(
            rule_version=1,
            step_index=0,
            intake_damper_pct=DAMPER_MIN_PCT + 0.05,
            exhaust_damper_pct=DAMPER_MAX_PCT - 0.05,
            fan_hz_offset=0.0,
        )
        recs = [self._rec(0, dry=60.0, wet=30.0, loss=5.0)]
        red = self.reducer.reduce_records(recs, 1)
        acc = self.svc.accumulate_reduction(self.svc.empty_accumulator(1), red, self.rule)
        out = self.svc.apply_step(edge_state, acc)
        self.assertGreaterEqual(out.new_state.intake_damper_pct, DAMPER_MIN_PCT)
        self.assertLessEqual(out.new_state.exhaust_damper_pct, DAMPER_MAX_PCT)

    def test_version_switch_isolates_and_clears_stale_accumulator(self) -> None:
        recs = [self._rec(0, dry=45.0, wet=39.0, loss=2.3)]
        red = self.reducer.reduce_records(recs, 1)
        acc_v1 = self.svc.accumulate_reduction(self.svc.empty_accumulator(1), red, self.rule)
        st_v2, acc_v2 = self.svc.reset_for_version(self.svc.initial_state(1), new_rule_version=2)
        self.assertEqual(st_v2.rule_version, 2)
        self.assertEqual(st_v2.step_index, 0)
        self.assertTrue(acc_v2.is_empty)
        with self.assertRaises(RuleVersionMismatchError):
            self.svc.apply_step(st_v2, acc_v1)

    def test_all_quarantined_drift_report_skips_actuator_update(self) -> None:
        recs = [self._rec(0, dry=45.0, wet=39.0, loss=2.2)]
        red = self.reducer.reduce_records(recs, 1)
        acc = self.svc.accumulate_reduction(self.svc.empty_accumulator(1), red, self.rule)
        init = self.svc.initial_state(1)
        quarantined_report = DriftGateReport(
            rule_version=1,
            shard_assessments=(),
            shard_weights={"shard-0": 0.0},
            quarantined_shards=("shard-0",),
            all_quarantined=True,
        )
        out = self.svc.apply_step(init, acc, drift_report=quarantined_report)
        self.assertFalse(out.applied_step)
        self.assertEqual(out.new_state, init)

    def test_merge_accumulators_combines_parallel_shards(self) -> None:
        recs_a = [self._rec(0, dry=43.0, wet=38.0, loss=2.0)]
        recs_b = [self._rec(1, dry=45.0, wet=39.0, loss=2.4)]
        acc_a = self.svc.accumulate_reduction(
            self.svc.empty_accumulator(1), self.reducer.reduce_records(recs_a, 1), self.rule
        )
        acc_b = self.svc.accumulate_reduction(
            self.svc.empty_accumulator(1), self.reducer.reduce_records(recs_b, 1), self.rule
        )
        merged = self.svc.merge_accumulators([acc_a, acc_b], rule_version=1)
        combined = self.svc.accumulate_reduction(
            self.svc.empty_accumulator(1),
            self.reducer.reduce_records(recs_a + recs_b, 1),
            self.rule,
        )
        self.assertEqual(merged.sum_intake_grad_q, combined.sum_intake_grad_q)
        self.assertEqual(merged.sample_count, 2)


if __name__ == "__main__":
    unittest.main()
